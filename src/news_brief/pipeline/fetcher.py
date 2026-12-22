"""Lightweight full-article text fetcher to enrich short RSS snippets with deep factual context."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser

import httpx

from news_brief.models import RawArticle, StoryCluster

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (compatible; DailyStrategicBriefAgent/0.2; +https://github.com/daily-news-brief-agent)"
)
_WHITESPACE_RE = re.compile(r"\s+")
_BOILERPLATE_PHRASES = (
    "subscribe to continue",
    "sign up for our newsletter",
    "all rights reserved",
    "cookie policy",
    "privacy policy",
    "advertisement",
    "javascript is disabled",
    "enable cookies",
)


class _ArticleParagraphExtractor(HTMLParser):
    """Extract readable body paragraphs while skipping scripts, navs, headers, footers, and asides."""

    _SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_p = False
        self._in_article = 0
        self._current_chunks: list[str] = []
        self.article_paragraphs: list[str] = []
        self.all_paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("article", "main"):
            self._in_article += 1
        elif t == "p":
            self._in_p = True
            self._current_chunks = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t in ("article", "main"):
            self._in_article = max(0, self._in_article - 1)
        elif t == "p" and self._in_p:
            self._in_p = False
            text = _WHITESPACE_RE.sub(" ", "".join(self._current_chunks)).strip()
            self._current_chunks = []
            if len(text) >= 45 and not any(bp in text.lower() for bp in _BOILERPLATE_PHRASES):
                self.all_paragraphs.append(text)
                if self._in_article > 0:
                    self.article_paragraphs.append(text)

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._in_p:
            self._current_chunks.append(data)


def extract_readable_text(html_body: str, *, max_chars: int = 6000) -> str:
    """Extract clean article body paragraphs from raw HTML."""
    parser = _ArticleParagraphExtractor()
    parser.feed(html_body)
    paragraphs = parser.article_paragraphs if len(parser.article_paragraphs) >= 3 else parser.all_paragraphs
    if not paragraphs:
        return ""

    selected: list[str] = []
    total = 0
    for para in paragraphs:
        if total + len(para) > max_chars:
            break
        selected.append(para)
        total += len(para) + 2
    return "\n\n".join(selected)


def _fetch_single_article(
    article: RawArticle,
    *,
    timeout_seconds: float,
    max_chars: int,
    client: httpx.Client | None = None,
) -> tuple[str, str]:
    """Fetch a single article URL and return (url, extracted_text)."""
    if article.provider in ("demo", "podcast", "broadcast_corroboration") or not article.url.startswith(("http://", "https://")):
        return article.url, ""
    if len(article.content) >= 1200:
        return article.url, ""

    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        if client is not None:
            resp = client.get(article.url, headers=headers, timeout=timeout_seconds, follow_redirects=True)
        else:
            with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as local_client:
                resp = local_client.get(article.url, headers=headers)
        if resp.status_code != 200:
            return article.url, ""
        content_type = (resp.headers.get("content-type") or "").lower()
        if "html" not in content_type and "xml" not in content_type:
            return article.url, ""
        return article.url, extract_readable_text(resp.text, max_chars=max_chars)
    except Exception as exc:
        logger.debug("Full-text fetch skipped for %s: %s", article.url, exc)
        return article.url, ""


def enrich_clusters_with_full_text(
    clusters: list[StoryCluster],
    *,
    max_articles_per_cluster: int = 2,
    timeout_seconds: float = 8.0,
    max_chars: int = 6000,
    max_workers: int = 8,
    client: httpx.Client | None = None,
) -> int:
    """Concurrently fetch full article body text for clustered stories in place.

    Gracefully preserves RSS/NewsAPI snippets whenever a publisher blocks or paywalls scraping.
    Returns the number of articles successfully enriched with full body text.
    """
    candidates: list[RawArticle] = []
    for cluster in clusters:
        candidates.extend(cluster.articles[:max_articles_per_cluster])

    if not candidates:
        return 0

    enriched_count = 0
    article_by_url = {a.url: a for a in candidates}

    if client is not None:
        # Synchronous path for unit tests with injected httpx.MockTransport client
        for art in candidates:
            _, extracted = _fetch_single_article(
                art,
                timeout_seconds=timeout_seconds,
                max_chars=max_chars,
                client=client,
            )
            if extracted and len(extracted) > len(art.content):
                art.content = extracted
                enriched_count += 1
        return enriched_count

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _fetch_single_article,
                art,
                timeout_seconds=timeout_seconds,
                max_chars=max_chars,
            )
            for art in candidates
        ]
        for fut in as_completed(futures):
            url, extracted = fut.result()
            art = article_by_url.get(url)
            if art is not None and extracted and len(extracted) > len(art.content):
                art.content = extracted
                enriched_count += 1

    return enriched_count
