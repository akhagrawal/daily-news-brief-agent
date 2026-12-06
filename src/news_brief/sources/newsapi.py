"""NewsAPI.org ingestion adapter."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from news_brief.config import DomainConfig
from news_brief.models import RawArticle
from news_brief.sources.base import SourceFetchError

logger = logging.getLogger(__name__)

NEWSAPI_EVERYTHING_URL = "https://newsapi.org/v2/everything"


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class NewsAPISource:
    """Fetches domain-scoped news articles via NewsAPI.org /v2/everything."""

    name = "NewsAPI.org"

    def __init__(
        self,
        api_key: str,
        *,
        language: str = "en",
        exclude_domains: list[str] | None = None,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.language = language
        self.exclude_domains = exclude_domains or []
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        since = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
        params: dict[str, Any] = {
            "q": domain.newsapi_query,
            "from": since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "language": self.language,
            "sortBy": "relevancy",
            "pageSize": min(max(max_articles, 1), 100),
        }
        if self.exclude_domains:
            params["excludeDomains"] = ",".join(self.exclude_domains)

        headers = {"X-Api-Key": self.api_key}

        try:
            if self._client is not None:
                response = self._client.get(
                    NEWSAPI_EVERYTHING_URL,
                    params=params,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.get(
                        NEWSAPI_EVERYTHING_URL,
                        params=params,
                        headers=headers,
                    )
        except httpx.HTTPError as exc:
            raise SourceFetchError(f"Network error contacting NewsAPI.org: {exc}") from exc

        if response.status_code != 200:
            detail = ""
            try:
                payload = response.json()
                detail = payload.get("message") or payload.get("code") or ""
            except Exception:
                detail = response.text[:200]
            raise SourceFetchError(
                f"NewsAPI.org returned HTTP {response.status_code}: {detail}"
            )

        payload = response.json()
        if payload.get("status") != "ok":
            raise SourceFetchError(
                f"NewsAPI.org error: {payload.get('message', 'unknown error')}"
            )

        articles: list[RawArticle] = []
        for item in payload.get("articles", []):
            title = (item.get("title") or "").strip()
            url = (item.get("url") or "").strip()
            # NewsAPI occasionally returns "[Removed]" placeholders
            if not title or not url or title == "[Removed]":
                continue
            source_name = ((item.get("source") or {}).get("name") or "Unknown").strip()
            articles.append(
                RawArticle(
                    title=title,
                    description=(item.get("description") or "").strip(),
                    content=(item.get("content") or "").strip(),
                    url=url,
                    source_name=source_name,
                    published_at=_parse_iso_datetime(item.get("publishedAt")),
                    domain_id=domain.id,
                    domain_name=domain.name,
                    provider="newsapi",
                )
            )
            if len(articles) >= max_articles:
                break

        return articles
