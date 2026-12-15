"""Curated RSS/Atom feed ingestion adapter (fallback and standalone provider)."""

from __future__ import annotations

import calendar
import html
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import feedparser
import httpx

from news_brief.config import DomainConfig
from news_brief.models import RawArticle

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_USER_AGENT = "DailyStrategicBriefAgent/0.1 (+https://github.com/daily-news-brief-agent)"


def _strip_html(text: str) -> str:
    if not text:
        return ""
    unescaped = html.unescape(text)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _parse_entry_time(entry: Any) -> datetime | None:
    struct_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if not struct_time:
        return None
    try:
        epoch = calendar.timegm(struct_time)
        return datetime.fromtimestamp(epoch, tz=timezone.utc)
    except (OverflowError, TypeError, ValueError):
        return None


class RSSNewsSource:
    """Fetches domain news from curated RSS/Atom feeds with resilient error handling."""

    name = "Curated RSS Feeds"

    def __init__(
        self,
        *,
        timeout_seconds: float = 12.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _fetch_feed_bytes(self, url: str) -> bytes | None:
        headers = {"User-Agent": _USER_AGENT, "Accept": "application/rss+xml, application/xml, text/xml"}
        try:
            if self._client is not None:
                resp = self._client.get(
                    url,
                    headers=headers,
                    timeout=self.timeout_seconds,
                    follow_redirects=True,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                    resp = client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.content
        except httpx.HTTPError as exc:
            logger.warning("Failed to fetch RSS feed %s: %s", url, exc)
            return None

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
        exclude_url_substrings: tuple[str, ...] = (),
    ) -> list[RawArticle]:
        if not domain.rss_feeds:
            return []

        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        fresh_by_feed: list[list[RawArticle]] = []
        recent_fallback: list[RawArticle] = []

        active_feeds = [
            feed_cfg
            for feed_cfg in domain.rss_feeds
            if not any(sub in feed_cfg.url.lower() for sub in exclude_url_substrings)
        ]
        if not active_feeds:
            return []

        per_feed_cap = max(3, (max_articles // len(active_feeds)) + 2)

        for feed_cfg in active_feeds:
            raw_bytes = self._fetch_feed_bytes(feed_cfg.url)
            if not raw_bytes:
                continue

            parsed = feedparser.parse(raw_bytes)
            feed_fresh: list[RawArticle] = []
            feed_count = 0
            for entry in parsed.entries:
                title = _strip_html(entry.get("title") or "")
                link = (entry.get("link") or "").strip()
                if not title or not link:
                    continue

                summary = _strip_html(entry.get("summary") or entry.get("description") or "")
                content_blocks = entry.get("content") or []
                content_text = (
                    _strip_html(content_blocks[0].get("value") or "")
                    if content_blocks and isinstance(content_blocks[0], dict)
                    else ""
                )
                source_name = feed_cfg.name
                if "news.google.com/rss" in feed_cfg.url.lower():
                    entry_source = entry.get("source")
                    pub_title = ""
                    if hasattr(entry_source, "get"):
                        pub_title = str(entry_source.get("title") or "").strip()
                    if pub_title:
                        source_name = pub_title
                        suffix = f" - {pub_title}"
                        if title.endswith(suffix):
                            title = title[: -len(suffix)].strip()
                published_at = _parse_entry_time(entry)

                article = RawArticle(
                    title=title,
                    description=summary[:1200],
                    content=content_text[:2000],
                    url=link,
                    source_name=source_name,
                    published_at=published_at,
                    domain_id=domain.id,
                    domain_name=domain.name,
                    provider="rss",
                )

                if published_at is None or published_at >= cutoff:
                    feed_fresh.append(article)
                else:
                    recent_fallback.append(article)

                feed_count += 1
                if feed_count >= per_feed_cap:
                    break

            if feed_fresh:
                feed_fresh.sort(
                    key=lambda a: a.published_at or datetime.min.replace(tzinfo=timezone.utc),
                    reverse=True,
                )
                fresh_by_feed.append(feed_fresh)

        # Round-robin interleave across feeds so high-volume outlets do not crowd out wire/regulatory feeds
        selected: list[RawArticle] = []
        if fresh_by_feed:
            max_len = max(len(items) for items in fresh_by_feed)
            for idx in range(max_len):
                for items in fresh_by_feed:
                    if idx < len(items):
                        selected.append(items[idx])
                        if len(selected) >= max_articles:
                            break
                if len(selected) >= max_articles:
                    break

        # If fewer than 2 fresh items, backfill with most recent feed entries
        if len(selected) < 2 and recent_fallback:
            recent_fallback.sort(
                key=lambda a: a.published_at or datetime.min.replace(tzinfo=timezone.utc),
                reverse=True,
            )
            needed = min(max_articles - len(selected), len(recent_fallback))
            selected.extend(recent_fallback[:needed])

        return selected[:max_articles]
