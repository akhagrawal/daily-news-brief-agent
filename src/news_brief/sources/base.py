"""Abstract news source interface and multi-provider ingestion orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol, Sequence
from urllib.parse import urlparse

from news_brief.config import BriefConfig, DomainConfig
from news_brief.models import RawArticle

logger = logging.getLogger(__name__)


class SourceFetchError(RuntimeError):
    """Raised when a news provider fails (e.g., auth error, rate limit, timeout)."""


class NewsSource(Protocol):
    """Pluggable interface for any news ingestion provider."""

    name: str

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        """Fetch raw articles for a single strategic domain."""
        ...


def ingest_articles(
    config: BriefConfig,
    *,
    newsapi_key: str | None = None,
    guardian_api_key: str | None = None,
    gemini_api_key: str | None = None,
    exa_api_key: str | None = None,
    podcast_model: str | None = None,
    podcast_fallback_models: Sequence[str] | None = None,
    podcast_cache_path: Path | str | None = None,
    search_model: str | None = None,
    search_fallback_models: Sequence[str] | None = None,
    demoted_models: set[str] | None = None,
    demo: bool = False,
) -> tuple[list[RawArticle], list[str]]:
    """Fetch articles across all configured domains using the selected source mode.

    Returns:
        Tuple of (articles, list of provider names actually used).
    """
    from news_brief.sources.demo import DemoNewsSource
    from news_brief.sources.exa import ExaNewsSource
    from news_brief.sources.gdelt import GDELTNewsSource
    from news_brief.sources.gemini_search import GeminiSearchSource
    from news_brief.sources.guardian import GuardianAPISource
    from news_brief.sources.newsapi import NewsAPISource
    from news_brief.sources.podcast import PodcastRSSSource
    from news_brief.sources.rss import RSSNewsSource

    if demo:
        demo_source = DemoNewsSource()
        articles: list[RawArticle] = []
        for domain in config.domains:
            articles.extend(
                demo_source.fetch_domain(
                    domain,
                    lookback_hours=config.brief.lookback_hours,
                    max_articles=config.brief.max_articles_per_domain,
                )
            )
        return articles, [demo_source.name]

    mode = config.sources.mode
    rss_source = RSSNewsSource()
    podcast_source = PodcastRSSSource(
        gemini_api_key=gemini_api_key,
        model=podcast_model or config.llm.podcast_model or config.llm.fact_extraction_model,
        fallback_models=(
            list(podcast_fallback_models)
            if podcast_fallback_models is not None
            else list(config.llm.fallback_models)
        ),
        cache_path=podcast_cache_path,
        demoted_models=demoted_models,
    )
    newsapi_source: NewsAPISource | None = None
    guardian_source: GuardianAPISource | None = (
        GuardianAPISource(api_key=guardian_api_key)
        if guardian_api_key and config.sources.enable_guardian_api
        else None
    )
    gdelt_source: GDELTNewsSource | None = (
        GDELTNewsSource(exclude_domains=config.sources.exclude_domains)
        if config.sources.enable_gdelt
        else None
    )
    gemini_search_source: GeminiSearchSource | None = (
        GeminiSearchSource(
            api_key=gemini_api_key,
            model=search_model or config.llm.fact_extraction_model,
            fallback_models=(
                list(search_fallback_models)
                if search_fallback_models is not None
                else list(config.llm.fallback_models)
            ),
            exclude_domains=config.sources.exclude_domains,
            demoted_models=demoted_models,
        )
        if gemini_api_key and config.sources.enable_gemini_search
        else None
    )
    exa_source: ExaNewsSource | None = (
        ExaNewsSource(
            api_key=exa_api_key,
            exclude_domains=config.sources.exclude_domains,
        )
        if exa_api_key and config.sources.enable_exa
        else None
    )
    if config.sources.enable_exa and not exa_api_key:
        logger.info("Exa News Search enabled in config, but EXA_API_KEY is not set; skipping Exa.")

    if newsapi_key and mode in ("newsapi_with_rss_fallback", "newsapi_and_rss", "newsapi_only"):
        newsapi_source = NewsAPISource(
            api_key=newsapi_key,
            language=config.sources.language,
            exclude_domains=config.sources.exclude_domains,
        )
    elif mode == "newsapi_only" and not newsapi_key:
        raise SourceFetchError(
            "sources.mode is set to 'newsapi_only' but NEWSAPI_KEY is not configured."
        )
    elif not newsapi_key and mode in ("newsapi_with_rss_fallback", "newsapi_and_rss"):
        logger.warning("NEWSAPI_KEY not set; automatically falling back to curated RSS feeds.")

    all_articles: list[RawArticle] = []
    providers_used: set[str] = set()

    for domain in config.domains:
        domain_articles: list[RawArticle] = []
        guardian_fetched: list[RawArticle] = []
        domain_lookback = domain.lookback_hours or config.brief.lookback_hours

        if domain.section_type == "podcast":
            try:
                pod_fetched = podcast_source.fetch_domain(
                    domain,
                    lookback_hours=domain_lookback,
                    max_articles=config.brief.max_articles_per_domain,
                )
                if pod_fetched:
                    domain_articles.extend(pod_fetched)
                    providers_used.add(podcast_source.name)
            except Exception as exc:
                logger.warning("Podcast fetch failed for domain '%s': %s", domain.id, exc)
        else:
            if guardian_source is not None and domain.guardian_sections:
                guardian_fetched = guardian_source.fetch_domain(
                    domain,
                    lookback_hours=domain_lookback,
                    max_articles=config.brief.max_articles_per_domain,
                )
                if guardian_fetched:
                    domain_articles.extend(guardian_fetched)
                    providers_used.add(guardian_source.name)

            if newsapi_source is not None and domain.newsapi_query.strip():
                try:
                    fetched = newsapi_source.fetch_domain(
                        domain,
                        lookback_hours=domain_lookback,
                        max_articles=config.brief.max_articles_per_domain,
                    )
                    if fetched:
                        domain_articles.extend(fetched)
                        providers_used.add(newsapi_source.name)
                except SourceFetchError as exc:
                    logger.warning(
                        "NewsAPI fetch failed for domain '%s' (%s); checking RSS fallback.",
                        domain.id,
                        exc,
                    )
                    if mode == "newsapi_only":
                        raise

            need_rss = (
                mode == "rss_only"
                or mode == "newsapi_and_rss"
                or (mode == "newsapi_with_rss_fallback" and len(domain_articles) < 3)
            )

            if need_rss:
                try:
                    exclude_substrings = ("theguardian.com",) if guardian_fetched else ()
                    rss_fetched = rss_source.fetch_domain(
                        domain,
                        lookback_hours=domain_lookback,
                        max_articles=config.brief.max_articles_per_domain,
                        exclude_url_substrings=exclude_substrings,
                    )
                    if rss_fetched:
                        domain_articles.extend(rss_fetched)
                        providers_used.add(rss_source.name)
                except SourceFetchError as exc:
                    logger.warning("RSS fetch failed for domain '%s': %s", domain.id, exc)

            if gdelt_source is not None and domain.gdelt_query:
                gdelt_fetched = gdelt_source.fetch_domain(
                    domain,
                    lookback_hours=domain_lookback,
                    max_articles=config.sources.gdelt_max_articles_per_domain,
                )
                if gdelt_fetched:
                    domain_articles.extend(gdelt_fetched)
                    providers_used.add(gdelt_source.name)

            has_search_query = bool(domain.search_query.strip() or domain.gdelt_query.strip())
            if gemini_search_source is not None and has_search_query:
                try:
                    search_fetched = gemini_search_source.fetch_domain(
                        domain,
                        lookback_hours=domain_lookback,
                        max_articles=config.sources.gemini_search_max_articles_per_domain,
                    )
                    if search_fetched:
                        domain_articles.extend(search_fetched)
                        providers_used.add(gemini_search_source.name)
                except Exception as exc:
                    logger.warning("Gemini Google Search failed for domain '%s': %s", domain.id, exc)

            if exa_source is not None and has_search_query:
                try:
                    exa_fetched = exa_source.fetch_domain(
                        domain,
                        lookback_hours=domain_lookback,
                        max_articles=config.sources.exa_max_articles_per_domain,
                    )
                    if exa_fetched:
                        domain_articles.extend(exa_fetched)
                        providers_used.add(exa_source.name)
                except Exception as exc:
                    logger.warning("Exa search failed for domain '%s': %s", domain.id, exc)

        if domain.required_keywords:
            kws = [kw.strip().lower() for kw in domain.required_keywords if kw.strip()]
            if kws:
                domain_articles = [
                    art
                    for art in domain_articles
                    if any(
                        kw
                        in f"{art.title} {art.description} {art.content} {urlparse(art.url).netloc}".lower()
                        for kw in kws
                    )
                ]

        logger.info(
            "Domain '%s': collected %d raw articles",
            domain.id,
            len(domain_articles),
        )
        all_articles.extend(domain_articles)

    if config.sources.corroboration_podcasts and gemini_api_key:
        try:
            corrob_items = podcast_source.fetch_corroboration_items(
                config.sources.corroboration_podcasts,
                lookback_hours=config.brief.lookback_hours,
            )
            if corrob_items:
                all_articles.extend(corrob_items)
                providers_used.add("Broadcast News Corroboration")
                logger.info(
                    "Broadcast corroboration: extracted %d headline item(s) across %d feed(s).",
                    len(corrob_items),
                    len(config.sources.corroboration_podcasts),
                )
        except Exception as exc:
            logger.warning("Broadcast corroboration fetch failed: %s", exc)

    return all_articles, sorted(providers_used)
