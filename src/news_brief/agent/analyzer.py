"""Two-pass Google Gemini agent with Pydantic structured outputs and URL provenance preservation."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Sequence, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from news_brief.agent.prompts import (
    PASS1_DEDICATED_SYSTEM_PROMPT,
    PASS1_SYSTEM_PROMPT,
    PASS2_SYSTEM_PROMPT,
    build_pass1_user_prompt,
    build_pass2_user_prompt,
)
from news_brief.config import BriefConfig
from news_brief.models import (
    BriefMetadata,
    DailyBrief,
    DomainBriefSection,
    EnrichedBriefStory,
    ExtractedFactStory,
    Pass1ExtractionOutput,
    Pass2SynthesisOutput,
    SourceCitation,
    StoryCluster,
)

from news_brief.pipeline.dedup import _weighted_tokens, normalize_url, story_text_similarity

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_IMPACT_ORDER = {"HIGH": 0, "MEDIUM": 1, "MONITOR": 2}


def _deduplicate_extracted_stories(
    stories: list[ExtractedFactStory],
    *,
    cluster_map: dict[str, StoryCluster],
    domain_cfg_map: dict[str, object],
    shared_news_ids: set[str],
    headline_similarity_threshold: float = 0.35,
    similarity_threshold: float = 0.42,
) -> list[ExtractedFactStory]:
    """Drop same-event duplicate stories across core news and dedicated topics before Pass 2.

    Podcasts and first-party lab blogs stay exempt so commentary and official posts are preserved.
    Dedicated topics win ties over core news so namesake sections keep their matching stories.
    """
    exempt: list[ExtractedFactStory] = []
    candidates: list[tuple[tuple[object, ...], ExtractedFactStory, set[str], str, set[str], str]] = []

    for story in stories:
        cluster = cluster_map.get(story.cluster_id)
        if cluster is None:
            continue
        cluster_cfg = domain_cfg_map.get(cluster.domain_id)
        cluster_type = getattr(cluster_cfg, "section_type", "news") if cluster_cfg is not None else "news"
        if cluster_type in ("first_party_blog", "podcast"):
            exempt.append(story)
            continue

        resolved_domain_id = (
            cluster.domain_id
            if cluster_type != "news"
            else (story.domain_id if story.domain_id in shared_news_ids else cluster.domain_id)
        )
        resolved_cfg = domain_cfg_map.get(resolved_domain_id)
        resolved_type = getattr(resolved_cfg, "section_type", "news") if resolved_cfg is not None else "news"
        urls = {normalize_url(a.url) for a in cluster.articles if a.url}
        headline = story.neutral_headline
        headline_tokens = set(_weighted_tokens(headline))
        sig = f"{headline} {' '.join(story.key_facts[:3])}"
        sort_key = (
            0 if resolved_type == "dedicated_topic" else 1,
            _IMPACT_ORDER.get(story.impact, 3),
            0 if cluster.is_corroborated else 1,
            -cluster.independent_outlet_count,
            headline,
        )
        candidates.append((sort_key, story, urls, headline, headline_tokens, sig))

    candidates.sort(key=lambda item: item[0])
    kept: list[ExtractedFactStory] = []
    kept_urls: set[str] = set()
    kept_meta: list[tuple[str, set[str], str]] = []
    dropped = 0

    for _, story, urls, headline, headline_tokens, sig in candidates:
        is_dup_url = bool(urls and (urls & kept_urls))
        is_dup_text = any(
            story_text_similarity(prev_headline, headline) >= headline_similarity_threshold
            or (
                len(headline_tokens & prev_headline_tokens) >= 2
                and story_text_similarity(prev_sig, sig) >= similarity_threshold
            )
            for prev_headline, prev_headline_tokens, prev_sig in kept_meta
        )
        if is_dup_url or is_dup_text:
            dropped += 1
            logger.debug(
                "Cross-section dedup dropped duplicate story (%s / %s): %s",
                story.domain_id,
                story.cluster_id,
                headline,
            )
            continue
        kept.append(story)
        kept_urls.update(urls)
        kept_meta.append((headline, headline_tokens, sig))

    if dropped:
        logger.info("Cross-section dedup removed %d duplicate extracted story/stories.", dropped)

    return [*kept, *exempt]


def _is_daily_quota_error(err_str: str) -> bool:
    lower = err_str.lower()
    has_429 = "429" in err_str or "resource_exhausted" in lower
    return has_429 and (
        "perday" in lower or "per day" in lower or "free_tier_requests" in lower
    )


def _is_model_unavailable_error(err_str: str) -> bool:
    return "404" in err_str or "NOT_FOUND" in err_str.upper()


def _is_deadline_timeout(err_str: str) -> bool:
    lower = err_str.lower()
    return any(tok in lower for tok in ("504", "deadline_exceeded", "timed out", "readtimeout"))


def _thinking_config_for_model(model: str, level: str = "LOW") -> types.ThinkingConfig | None:
    """Bound reasoning effort on thinking-enabled Gemini 3/4 models to avoid 504 timeouts."""
    lower = model.lower()
    if "flash-lite" in lower:
        return None
    if lower.startswith(("gemini-3.", "gemini-4-", "gemini-helium")):
        enum_val = getattr(types.ThinkingLevel, level.upper(), None)
        if enum_val is not None:
            return types.ThinkingConfig(thinking_level=enum_val)
    return None


def _is_transient_overload(err_str: str) -> bool:
    lower = err_str.lower()
    return any(
        tok in lower
        for tok in (
            "429",
            "resource_exhausted",
            "503",
            "unavailable",
            "504",
            "deadline_exceeded",
            "timed out",
            "timeout",
        )
    )


def _serialize_clusters(clusters: list[StoryCluster]) -> str:
    payload = []
    for c in clusters:
        payload.append(
            {
                "cluster_id": c.cluster_id,
                "domain_id": c.domain_id,
                "domain_name": c.domain_name,
                "source_count": len(c.source_names),
                "sources": c.source_names,
                "articles": [
                    {
                        "source": a.source_name,
                        "published_at": a.published_at.isoformat() if a.published_at else None,
                        "text": a.combined_text[: 8000 if idx == 0 else 1400],
                    }
                    for idx, a in enumerate(c.articles[:3])
                ],
            }
        )
    return json.dumps(payload, separators=(",", ":"))


_CORE_TECH_DOMAIN_IDS = frozenset(
    {"ai_cloud_compute", "semiconductors_supply_chain", "cybersecurity_enterprise"}
)


def _partition_core_domain_batches(
    core_domains: list[dict[str, object]],
    core_clusters: list[StoryCluster],
) -> list[tuple[list[dict[str, object]], list[StoryCluster]]]:
    """Split core news domains into two balanced batches to prevent output fatigue and timeouts."""
    counts_by_domain: dict[str, int] = {}
    for c in core_clusters:
        counts_by_domain[c.domain_id] = counts_by_domain.get(c.domain_id, 0) + 1

    active_domains = [
        d for d in core_domains if counts_by_domain.get(str(d["domain_id"]), 0) > 0
    ]
    if not active_domains:
        return []

    tech_group = [d for d in active_domains if str(d["domain_id"]) in _CORE_TECH_DOMAIN_IDS]
    other_group = [d for d in active_domains if str(d["domain_id"]) not in _CORE_TECH_DOMAIN_IDS]
    if tech_group and other_group:
        domain_groups = [tech_group, other_group]
    elif len(active_domains) > 3:
        mid = (len(active_domains) + 1) // 2
        domain_groups = [active_domains[:mid], active_domains[mid:]]
    else:
        domain_groups = [active_domains]

    batches: list[tuple[list[dict[str, object]], list[StoryCluster]]] = []
    for dom_group in domain_groups:
        ids = {str(d["domain_id"]) for d in dom_group}
        batch_clusters = [c for c in core_clusters if c.domain_id in ids]
        if batch_clusters:
            batches.append((dom_group, batch_clusters))
    return batches


def assemble_daily_brief(
    *,
    config: BriefConfig,
    clusters: list[StoryCluster],
    pass1: Pass1ExtractionOutput,
    pass2: Pass2SynthesisOutput,
    total_articles_ingested: int,
    sources_used: list[str],
    models_used: list[str],
    mode: str,
    full_text_articles_enriched: int = 0,
    brief_date: str | None = None,
) -> DailyBrief:
    """Combine Pass 1 facts, Pass 2 strategic synthesis, and verified source URLs into a DailyBrief."""
    cluster_map = {c.cluster_id: c for c in clusters}
    takeaway_map = {t.domain_id: t.bottom_line for t in pass2.domain_takeaways}
    domain_cfg_map = {d.id: d for d in config.domains}
    shared_news_ids = {d.id for d in config.domains if d.section_type == "news"}

    stories_by_domain: dict[str, list[EnrichedBriefStory]] = {}

    for item in pass1.stories:
        cluster = cluster_map.get(item.cluster_id)
        if cluster is None:
            logger.warning("Skipping extracted story with unknown cluster_id=%s", item.cluster_id)
            continue

        cluster_cfg = domain_cfg_map.get(cluster.domain_id)
        if cluster_cfg is not None and cluster_cfg.section_type != "news":
            resolved_domain_id = cluster.domain_id
        elif item.domain_id in shared_news_ids:
            resolved_domain_id = item.domain_id
        else:
            resolved_domain_id = cluster.domain_id

        # Deterministically enforce source citations & corroboration from actual ingested clusters
        seen_urls: set[str] = set()
        citations: list[SourceCitation] = []
        for art in cluster.articles:
            if art.url in seen_urls:
                continue
            seen_urls.add(art.url)
            citations.append(
                SourceCitation(
                    name=art.source_name,
                    url=art.url,
                    published_at=art.published_at.isoformat() if art.published_at else None,
                )
            )

        verified_status = "CORROBORATED" if cluster.is_corroborated else "SINGLE_SOURCE"

        enriched = EnrichedBriefStory(
            cluster_id=item.cluster_id,
            domain_id=resolved_domain_id,
            neutral_headline=item.neutral_headline,
            key_facts=item.key_facts,
            detailed_analysis=item.detailed_analysis,
            strategic_implication=item.strategic_implication,
            impact=item.impact,
            verification_status=verified_status,
            sources=citations,
        )
        stories_by_domain.setdefault(resolved_domain_id, []).append(enriched)

    domain_sections: list[DomainBriefSection] = []
    published_count = 0

    for domain_cfg in config.domains:
        domain_stories = stories_by_domain.get(domain_cfg.id, [])
        if not domain_stories:
            continue
        domain_stories.sort(key=lambda s: (_IMPACT_ORDER.get(s.impact, 3), s.neutral_headline))
        story_cap = domain_cfg.max_stories or config.brief.max_stories_per_domain_in_brief
        capped = domain_stories[:story_cap]
        published_count += len(capped)

        domain_sections.append(
            DomainBriefSection(
                domain_id=domain_cfg.id,
                domain_name=domain_cfg.name,
                short_label=domain_cfg.short_label,
                section_type=domain_cfg.section_type,
                bottom_line=takeaway_map.get(
                    domain_cfg.id,
                    capped[0].strategic_implication,
                ),
                stories=capped,
            )
        )

    corroborated_count = sum(
        1
        for sec in domain_sections
        for story in sec.stories
        if story.verification_status == "CORROBORATED"
    )

    now_utc = datetime.now(timezone.utc)
    resolved_date = brief_date or now_utc.strftime("%Y-%m-%d")

    metadata = BriefMetadata(
        brief_date=resolved_date,
        generated_at_utc=now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        total_articles_ingested=total_articles_ingested,
        total_clusters_analyzed=len(clusters),
        total_stories_published=published_count,
        corroborated_story_count=corroborated_count,
        full_text_articles_enriched=full_text_articles_enriched,
        sources_used=sources_used,
        models_used=models_used,
        mode=mode,
    )

    return DailyBrief(
        title=config.brief.title,
        subtitle=config.brief.subtitle,
        audience_role=config.brief.audience_role,
        metadata=metadata,
        executive_snapshot=pass2.executive_snapshot,
        cross_domain_connections=pass2.cross_domain_connections[
            : config.brief.max_cross_domain_connections
        ],
        domain_sections=domain_sections,
        watchlist=pass2.watchlist,
    )


class GeminiBriefAnalyzer:
    """Two-pass Google Gemini analyzer: Pass 1 de-bias/facts -> Pass 2 cross-story strategy."""

    def __init__(
        self,
        api_key: str,
        *,
        fact_model: str = "gemini-3.5-flash-lite",
        synthesis_model: str = "gemini-3.5-flash-lite",
        fallback_models: Sequence[str] = (),
        demoted_models: set[str] | None = None,
        temperature: float = 0.1,
        max_retries: int = 2,
        retry_base_wait_seconds: float = 12.0,
        client: genai.Client | None = None,
    ) -> None:
        self.fact_model = fact_model
        self.synthesis_model = synthesis_model
        self.fallback_models = list(fallback_models)
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_base_wait_seconds = retry_base_wait_seconds
        self._used_models: list[str] = []
        self._shared_demoted_models = demoted_models
        self._demoted_models: set[str] = (
            demoted_models if demoted_models is not None else set()
        )
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=150_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def _ordered_candidates(self, primary: str) -> list[str]:
        base = list(dict.fromkeys([primary, *self.fallback_models]))
        return [m for m in base if m not in self._demoted_models] + [
            m for m in base if m in self._demoted_models
        ]

    def _call_structured(
        self,
        *,
        model: str,
        system_instruction: str,
        user_prompt: str,
        schema: type[T],
        thinking_level: str = "LOW",
    ) -> T:
        candidates = self._ordered_candidates(model)
        last_error: Exception | None = None

        for idx, candidate in enumerate(candidates):
            if candidate in self._demoted_models:
                attempts = 1
            else:
                attempts = self.max_retries if idx == 0 else min(2, max(1, self.max_retries))
            for attempt in range(1, attempts + 1):
                try:
                    config_kwargs: dict[str, object] = {
                        "system_instruction": system_instruction,
                        "temperature": self.temperature,
                        "response_mime_type": "application/json",
                        "response_schema": schema,
                    }
                    thinking_cfg = _thinking_config_for_model(candidate, thinking_level)
                    if thinking_cfg is not None:
                        config_kwargs["thinking_config"] = thinking_cfg
                    response = self._client.models.generate_content(
                        model=candidate,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    if candidate not in self._used_models:
                        self._used_models.append(candidate)
                    if getattr(response, "parsed", None) is not None and isinstance(
                        response.parsed, schema
                    ):
                        return response.parsed
                    raw_text = response.text or ""
                    return schema.model_validate_json(raw_text)
                except Exception as exc:
                    last_error = exc
                    err_str = str(exc)
                    if _is_daily_quota_error(err_str) or _is_model_unavailable_error(err_str):
                        logger.warning(
                            "Gemini model '%s' unusable (%s); failing over immediately.",
                            candidate,
                            exc,
                        )
                        self._demoted_models.add(candidate)
                        break

                    if _is_deadline_timeout(err_str) and idx + 1 < len(candidates):
                        logger.warning(
                            "Gemini model '%s' timed out (%s); failing over immediately.",
                            candidate,
                            exc,
                        )
                        self._demoted_models.add(candidate)
                        break

                    if self.retry_base_wait_seconds <= 0:
                        wait_sec = 0.0
                    elif _is_transient_overload(err_str):
                        wait_sec = min(self.retry_base_wait_seconds * attempt, 60.0)
                    else:
                        wait_sec = min(float(2**attempt), 10.0)

                    if attempt < attempts:
                        logger.warning(
                            "Gemini call (%s) attempt %d/%d failed: %s. Retrying in %.0fs...",
                            candidate,
                            attempt,
                            attempts,
                            exc,
                            wait_sec,
                        )
                        if wait_sec > 0:
                            time.sleep(wait_sec)
                    else:
                        logger.warning(
                            "Gemini call (%s) attempt %d/%d failed: %s.",
                            candidate,
                            attempt,
                            attempts,
                            exc,
                        )

            self._demoted_models.add(candidate)
            if idx + 1 < len(candidates):
                logger.warning(
                    "Model '%s' exhausted after %d attempt(s); falling back to '%s'...",
                    candidate,
                    attempts,
                    candidates[idx + 1],
                )

        raise RuntimeError(
            f"Gemini structured call failed across {candidates}: {last_error}"
        ) from last_error

    def analyze(
        self,
        *,
        config: BriefConfig,
        clusters: list[StoryCluster],
        total_articles_ingested: int,
        sources_used: list[str],
        mode: str = "live",
        full_text_articles_enriched: int = 0,
        brief_date: str | None = None,
    ) -> DailyBrief:
        if not clusters:
            raise ValueError("Cannot generate a brief with zero story clusters.")
        self._used_models = []
        if self._shared_demoted_models is None:
            self._demoted_models = set()

        # Pass 1: Fact extraction & editorial neutralization (split cleanly into Core News vs. Dedicated batches)
        logger.info(
            "Pass 1 (%s): Extracting neutral facts & %d-paragraph deep briefs from %d story clusters...",
            self._ordered_candidates(self.fact_model)[0],
            config.brief.paragraphs_per_story,
            len(clusters),
        )
        domain_cfg_map = {d.id: d for d in config.domains}
        shared_news_ids = {d.id for d in config.domains if d.section_type == "news"}
        isolated_ids = {d.id for d in config.domains if d.section_type != "news"}

        cluster_counts_by_domain: dict[str, int] = {}
        for c in clusters:
            cluster_counts_by_domain[c.domain_id] = cluster_counts_by_domain.get(c.domain_id, 0) + 1

        def _domain_spec(d: object) -> dict[str, object]:
            max_cap = getattr(d, "max_stories", None) or config.brief.max_stories_per_domain_in_brief
            available = cluster_counts_by_domain.get(getattr(d, "id"), 0)
            return {
                "domain_id": getattr(d, "id"),
                "domain_name": getattr(d, "name"),
                "short_label": getattr(d, "short_label"),
                "section_type": getattr(d, "section_type"),
                "min_stories": min(2, available, max_cap),
                "max_stories": max_cap,
            }

        core_domains_payload = [
            _domain_spec(d)
            for d in config.domains
            if d.section_type == "news"
        ]

        core_clusters = [c for c in clusters if c.domain_id not in isolated_ids]
        dedicated_clusters = [c for c in clusters if c.domain_id in isolated_ids]

        pre_extracted_clusters: list[StoryCluster] = []
        dedicated_clusters_for_llm: list[StoryCluster] = []
        for c in dedicated_clusters:
            if len(c.articles) == 1 and c.articles[0].pre_extracted_story is not None:
                pre_extracted_clusters.append(c)
            else:
                dedicated_clusters_for_llm.append(c)

        extracted_stories: list[ExtractedFactStory] = []
        seen_cluster_ids: set[str] = set()
        for c in pre_extracted_clusters:
            draft = c.articles[0].pre_extracted_story
            assert draft is not None
            seen_cluster_ids.add(c.cluster_id)
            extracted_stories.append(
                ExtractedFactStory(
                    cluster_id=c.cluster_id,
                    domain_id=c.domain_id,
                    neutral_headline=draft.neutral_headline,
                    key_facts=draft.key_facts,
                    detailed_analysis=draft.detailed_analysis,
                    strategic_implication=draft.strategic_implication,
                    impact=draft.impact,
                )
            )
        if pre_extracted_clusters:
            logger.info(
                "Pass 1 Dedicated Batch: Reusing %d pre-extracted structured podcast stories (0 Pass 1 calls).",
                len(pre_extracted_clusters),
            )

        resolved_brief_date = brief_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

        if core_clusters:
            core_domains_for_prompt = core_domains_payload or [
                _domain_spec(d) for d in config.domains
            ]
            core_batches = _partition_core_domain_batches(core_domains_for_prompt, core_clusters)
            for batch_idx, (batch_domains, batch_clusters) in enumerate(core_batches, start=1):
                logger.info(
                    "Pass 1 Core Batch %d/%d (%s): Extracting neutral facts across %d clusters (%s)...",
                    batch_idx,
                    len(core_batches),
                    self._ordered_candidates(self.fact_model)[0],
                    len(batch_clusters),
                    ", ".join(str(d["domain_id"]) for d in batch_domains),
                )
                pass1_core_prompt = build_pass1_user_prompt(
                    clusters_json=_serialize_clusters(batch_clusters),
                    audience_role=config.brief.audience_role,
                    audience_focus=config.brief.audience_focus,
                    min_per_domain=2,
                    max_per_domain=max(
                        (int(d["max_stories"]) for d in batch_domains),
                        default=config.brief.max_stories_per_domain_in_brief,
                    ),
                    paragraphs_per_story=config.brief.paragraphs_per_story,
                    domains_json=json.dumps(batch_domains, separators=(",", ":")),
                    allow_reclassification=True,
                    brief_date=resolved_brief_date,
                    lookback_hours=config.brief.lookback_hours,
                )
                core_out = self._call_structured(
                    model=self.fact_model,
                    system_instruction=PASS1_SYSTEM_PROMPT,
                    user_prompt=pass1_core_prompt,
                    schema=Pass1ExtractionOutput,
                    thinking_level="LOW",
                )
                for story in core_out.stories:
                    if story.cluster_id not in seen_cluster_ids:
                        seen_cluster_ids.add(story.cluster_id)
                        extracted_stories.append(story)

        if dedicated_clusters_for_llm:
            needed_dedicated_ids = {c.domain_id for c in dedicated_clusters_for_llm}
            dedicated_domains_payload = [
                _domain_spec(d)
                for d in config.domains
                if d.id in needed_dedicated_ids
            ]
            dedicated_lookback = max(
                (
                    d.lookback_hours or config.brief.lookback_hours
                    for d in config.domains
                    if d.id in needed_dedicated_ids
                ),
                default=config.brief.lookback_hours,
            )
            logger.info(
                "Pass 1 Dedicated Batch (%s): Deep-dive extraction across %d dedicated/first-party clusters...",
                self._ordered_candidates(self.fact_model)[0],
                len(dedicated_clusters_for_llm),
            )
            pass1_dedicated_prompt = build_pass1_user_prompt(
                clusters_json=_serialize_clusters(dedicated_clusters_for_llm),
                audience_role=config.brief.audience_role,
                audience_focus=config.brief.audience_focus,
                min_per_domain=2,
                max_per_domain=max(
                    (int(d["max_stories"]) for d in dedicated_domains_payload),
                    default=config.brief.max_stories_per_domain_in_brief,
                ),
                paragraphs_per_story=config.brief.paragraphs_per_story,
                domains_json=json.dumps(dedicated_domains_payload, separators=(",", ":")),
                allow_reclassification=False,
                brief_date=resolved_brief_date,
                lookback_hours=dedicated_lookback,
            )
            dedicated_out = self._call_structured(
                model=self.fact_model,
                system_instruction=PASS1_DEDICATED_SYSTEM_PROMPT,
                user_prompt=pass1_dedicated_prompt,
                schema=Pass1ExtractionOutput,
                thinking_level="LOW",
            )
            for story in dedicated_out.stories:
                if story.cluster_id not in seen_cluster_ids:
                    seen_cluster_ids.add(story.cluster_id)
                    extracted_stories.append(story)

        cluster_map = {c.cluster_id: c for c in clusters}
        deduped_stories = _deduplicate_extracted_stories(
            extracted_stories,
            cluster_map=cluster_map,
            domain_cfg_map=domain_cfg_map,
            shared_news_ids=shared_news_ids,
        )
        pass1 = Pass1ExtractionOutput(stories=deduped_stories)

        # Pass 2: Cross-article strategic synthesis (slim, pre-capped stories without full paragraphs)
        resolved_by_domain: dict[str, list[dict[str, object]]] = {}
        for story in pass1.stories:
            cluster = cluster_map.get(story.cluster_id)
            if cluster is None:
                continue
            cluster_cfg = domain_cfg_map.get(cluster.domain_id)
            if cluster_cfg is not None and cluster_cfg.section_type != "news":
                resolved_domain_id = cluster.domain_id
            elif story.domain_id in shared_news_ids:
                resolved_domain_id = story.domain_id
            else:
                resolved_domain_id = cluster.domain_id
            resolved_cfg = domain_cfg_map.get(resolved_domain_id)
            item_dict: dict[str, object] = {
                "cluster_id": story.cluster_id,
                "domain_id": resolved_domain_id,
                "domain_name": resolved_cfg.name if resolved_cfg else cluster.domain_name,
                "section_type": resolved_cfg.section_type if resolved_cfg else "news",
                "neutral_headline": story.neutral_headline,
                "key_facts": story.key_facts,
                "strategic_implication": story.strategic_implication,
                "impact": story.impact,
                "verification_status": (
                    "CORROBORATED" if cluster.is_corroborated else "SINGLE_SOURCE"
                ),
            }
            resolved_by_domain.setdefault(resolved_domain_id, []).append(item_dict)

        pass2_stories_payload: list[dict[str, object]] = []
        active_domain_ids: set[str] = set()
        for dom_id, items in resolved_by_domain.items():
            items.sort(
                key=lambda d: (
                    _IMPACT_ORDER.get(str(d["impact"]), 3),
                    str(d["neutral_headline"]),
                )
            )
            dom_cfg = domain_cfg_map.get(dom_id)
            story_cap = (
                dom_cfg.max_stories
                if (dom_cfg is not None and dom_cfg.max_stories is not None)
                else config.brief.max_stories_per_domain_in_brief
            )
            capped_items = items[:story_cap]
            if capped_items:
                active_domain_ids.add(dom_id)
                pass2_stories_payload.extend(capped_items)

        logger.info(
            "Pass 2 (%s): Synthesizing cross-domain strategic connections across %d stories...",
            self._ordered_candidates(self.synthesis_model)[0],
            len(pass2_stories_payload),
        )
        domains_payload = [
            {
                "domain_id": d.id,
                "domain_name": d.name,
                "section_type": d.section_type,
            }
            for d in config.domains
            if d.id in active_domain_ids
        ]
        pass2_prompt = build_pass2_user_prompt(
            extracted_stories_json=json.dumps({"stories": pass2_stories_payload}, separators=(",", ":")),
            domains_json=json.dumps(domains_payload, separators=(",", ":")),
            audience_role=config.brief.audience_role,
            audience_focus=config.brief.audience_focus,
            max_connections=config.brief.max_cross_domain_connections,
        )
        pass2 = self._call_structured(
            model=self.synthesis_model,
            system_instruction=PASS2_SYSTEM_PROMPT,
            user_prompt=pass2_prompt,
            schema=Pass2SynthesisOutput,
            thinking_level="MEDIUM",
        )

        models_used = list(self._used_models) or list(
            dict.fromkeys([self.fact_model, self.synthesis_model])
        )
        return assemble_daily_brief(
            config=config,
            clusters=clusters,
            pass1=pass1,
            pass2=pass2,
            total_articles_ingested=total_articles_ingested,
            sources_used=sources_used,
            models_used=models_used,
            mode=mode,
            full_text_articles_enriched=full_text_articles_enriched,
            brief_date=brief_date,
        )
