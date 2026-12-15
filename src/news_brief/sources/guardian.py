"""The Guardian Open Platform API adapter providing clean full article text without 403 scraping issues."""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime, timedelta, timezone

import httpx

from news_brief.config import DomainConfig
from news_brief.models import RawArticle

logger = logging.getLogger(__name__)

GUARDIAN_SEARCH_URL = "https://content.guardianapis.com/search"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: str | None) -> str:
    if not value:
        return ""
    unescaped = html.unescape(value)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


class GuardianAPISource:
    """Fetches clean full-text articles from The Guardian Open Platform API."""

    name = "The Guardian Open API"

    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 12.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        if not self.api_key or not domain.guardian_sections:
            return []

        from_dt = (datetime.now(timezone.utc) - timedelta(hours=max(1, lookback_hours))).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        params = {
            "section": "|".join(domain.guardian_sections),
            "from-date": from_dt,
            "order-by": "newest",
            "page-size": str(min(max(max_articles, 1), 20)),
            "show-fields": "trailText,bodyText",
            "api-key": self.api_key,
        }
        headers = {
            "User-Agent": "DailyStrategicBriefAgent/0.2 (+https://github.com/akhagrawal/daily-news-brief-agent)"
        }

        try:
            if self._client is not None:
                resp = self._client.get(
                    GUARDIAN_SEARCH_URL,
                    params=params,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                    resp = client.get(GUARDIAN_SEARCH_URL, params=params, headers=headers)
        except httpx.HTTPError as exc:
            logger.warning("Guardian API request failed for domain '%s': %s", domain.id, exc)
            return []

        if resp.status_code != 200:
            logger.warning(
                "Guardian API returned HTTP %d for domain '%s'; falling back to RSS.",
                resp.status_code,
                domain.id,
            )
            return []

        try:
            payload = resp.json()
        except ValueError as exc:
            logger.warning("Guardian API invalid JSON for domain '%s': %s", domain.id, exc)
            return []

        results = ((payload.get("response") or {}).get("results")) or []
        articles: list[RawArticle] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            title = _clean_text(item.get("webTitle"))
            url = (item.get("webUrl") or "").strip()
            if not title or not url:
                continue
            fields = item.get("fields") or {}
            trail = _clean_text(fields.get("trailText"))[:1200]
            body = _clean_text(fields.get("bodyText"))[:5500]
            articles.append(
                RawArticle(
                    title=title,
                    description=trail,
                    content=body,
                    url=url,
                    source_name="The Guardian",
                    published_at=_parse_iso_utc(item.get("webPublicationDate")),
                    domain_id=domain.id,
                    domain_name=domain.name,
                    provider="guardian_api",
                )
            )
            if len(articles) >= max_articles:
                break

        return articles
