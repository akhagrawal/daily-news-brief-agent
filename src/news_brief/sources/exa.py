"""Exa News Search API ingestion adapter (semantic news discovery + clean full text)."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from news_brief.config import DomainConfig
from news_brief.models import RawArticle
from news_brief.sources.freshness import check_article_staleness
from news_brief.sources.gdelt import _extract_host, _normalize_gdelt_outlet

logger = logging.getLogger(__name__)

EXA_SEARCH_URL = "https://api.exa.ai/search"
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: object, max_chars: int) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = _WHITESPACE_RE.sub(" ", value).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip()


def _parse_iso_datetime(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class ExaNewsSource:
    """Fetches recent news articles and clean full text via Exa POST /search."""

    name = "Exa News Search"

    def __init__(
        self,
        *,
        api_key: str,
        exclude_domains: list[str] | None = None,
        search_type: str = "auto",
        max_text_chars: int = 8000,
        timeout_seconds: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.exclude_domains = [
            d.strip().lower().removeprefix("www.")
            for d in (exclude_domains or [])
            if d.strip()
        ]
        self.search_type = search_type
        self.max_text_chars = max_text_chars
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._disabled = False

    def _is_excluded(self, url: str) -> bool:
        host = _extract_host(url)
        if not host:
            return False
        return any(host == ex or host.endswith(f".{ex}") for ex in self.exclude_domains)

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        query = (domain.search_query or domain.gdelt_query).strip()
        if not self.api_key or not query or self._disabled:
            return []

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=max(1, lookback_hours))
        body: dict[str, Any] = {
            "query": query,
            "type": self.search_type,
            "category": "news",
            "numResults": min(max(max_articles, 1), 10),
            "startPublishedDate": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endPublishedDate": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "contents": {"text": {"maxCharacters": self.max_text_chars}},
        }
        if self.exclude_domains:
            body["excludeDomains"] = self.exclude_domains

        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            if self._client is not None:
                resp = self._client.post(
                    EXA_SEARCH_URL,
                    json=body,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(EXA_SEARCH_URL, json=body, headers=headers)
        except httpx.HTTPError as exc:
            logger.warning("Exa request failed for domain '%s': %s", domain.id, exc)
            return []

        if resp.status_code in (401, 402, 403):
            self._disabled = True
            logger.warning(
                "Exa API returned HTTP %d (check EXA_API_KEY / credit balance); disabling Exa for remaining domains.",
                resp.status_code,
            )
            return []

        if resp.status_code != 200:
            logger.warning(
                "Exa returned HTTP %d for domain '%s'; skipping.",
                resp.status_code,
                domain.id,
            )
            return []

        try:
            payload = resp.json()
        except ValueError as exc:
            logger.warning("Exa returned invalid JSON for domain '%s': %s", domain.id, exc)
            return []

        if not isinstance(payload, dict):
            return []

        cost_info = payload.get("costDollars")
        if isinstance(cost_info, dict) and "total" in cost_info:
            logger.debug(
                "Exa search cost for domain '%s': $%s",
                domain.id,
                cost_info.get("total"),
            )

        articles: list[RawArticle] = []
        for item in payload.get("results") or []:
            if not isinstance(item, dict):
                continue
            title = (item.get("title") or "").strip()
            url = (item.get("url") or "").strip()
            if not title or not url:
                continue
            if self._is_excluded(url):
                continue
            full_text = _clean_text(item.get("text"), self.max_text_chars)
            published_at = _parse_iso_datetime(item.get("publishedDate"))
            stale_reason = check_article_staleness(
                url=url,
                text=full_text,
                published_at=published_at,
                cutoff=cutoff,
                now=now,
            )
            if stale_reason is not None:
                logger.info(
                    "Exa dropped stale result for '%s' (%s): %s",
                    domain.id,
                    url,
                    stale_reason,
                )
                continue
            description = full_text[:400]
            articles.append(
                RawArticle(
                    title=title,
                    description=description,
                    content=full_text,
                    url=url,
                    source_name=_normalize_gdelt_outlet("", url),
                    published_at=published_at,
                    domain_id=domain.id,
                    domain_name=domain.name,
                    provider="exa",
                )
            )
            if len(articles) >= max_articles:
                break

        return articles
