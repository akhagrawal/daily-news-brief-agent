"""GDELT DOC 2.0 global news ingestion adapter (free, zero-key, global corroboration)."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx

from news_brief.config import DomainConfig
from news_brief.models import RawArticle

logger = logging.getLogger(__name__)

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

_DOMAIN_OUTLET_MAP = {
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press",
    "bloomberg.com": "Bloomberg",
    "ft.com": "Financial Times",
    "bbc.co.uk": "BBC",
    "bbc.com": "BBC",
    "cnbc.com": "CNBC",
    "theguardian.com": "The Guardian",
    "npr.org": "NPR",
    "wsj.com": "Wall Street Journal",
    "asia.nikkei.com": "Nikkei Asia",
    "nikkei.com": "Nikkei Asia",
    "techcrunch.com": "TechCrunch",
    "arstechnica.com": "Ars Technica",
    "thehill.com": "The Hill",
    "aljazeera.com": "Al Jazeera",
    "bleepingcomputer.com": "BleepingComputer",
    "thehackernews.com": "The Hacker News",
    "theregister.com": "The Register",
    "darkreading.com": "Dark Reading",
    "securityweek.com": "SecurityWeek",
    "eetimes.com": "EE Times",
    "semiengineering.com": "Semiconductor Engineering",
    "tomshardware.com": "Tom's Hardware",
    "paloaltonetworks.com": "Palo Alto Networks",
    "unit42.paloaltonetworks.com": "Palo Alto Networks",
    "gothamist.com": "Gothamist",
    "thecity.nyc": "THE CITY",
    "globalnews.ca": "Global News",
    "ctvnews.ca": "CTV News",
    "cp24.com": "CP24",
}


def _extract_host(url_or_domain: str) -> str:
    value = url_or_domain.strip().lower()
    if "://" in value:
        value = urlparse(value).netloc.lower()
    return value.removeprefix("www.")


def _normalize_gdelt_outlet(domain_str: str, url: str) -> str:
    host = _extract_host(domain_str or url)
    if not host:
        return "GDELT Source"
    for dom, label in _DOMAIN_OUTLET_MAP.items():
        if host == dom or host.endswith(f".{dom}"):
            return label
    return host


def _parse_gdelt_seendate(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip()
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


class GDELTNewsSource:
    """Fetches globally indexed news articles via GDELT DOC 2.0 API (zero key)."""

    name = "GDELT Global News"

    def __init__(
        self,
        *,
        exclude_domains: list[str] | None = None,
        timeout_seconds: float = 10.0,
        min_interval_seconds: float = 5.5,
        retry_wait_seconds: float = 6.0,
        max_retries: int = 1,
        client: httpx.Client | None = None,
    ) -> None:
        self.exclude_domains = [d.strip().lower().removeprefix("www.") for d in (exclude_domains or [])]
        self.timeout_seconds = timeout_seconds
        self.min_interval_seconds = min_interval_seconds
        self.retry_wait_seconds = retry_wait_seconds
        self.max_retries = max_retries
        self._client = client
        self._last_request_ts: float | None = None
        self._consecutive_network_errors = 0

    def _respect_rate_limit(self) -> None:
        if self._last_request_ts is not None and self.min_interval_seconds > 0:
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)

    def _is_excluded(self, domain_str: str, url: str) -> bool:
        host = _extract_host(domain_str or url)
        return any(host == ex or host.endswith(f".{ex}") for ex in self.exclude_domains)

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        query = domain.gdelt_query.strip()
        if not query or self._consecutive_network_errors >= 2:
            return []

        params = {
            "query": query,
            "mode": "ArtList",
            "maxrecords": str(min(max(max_articles, 1), 20)),
            "timespan": f"{max(1, lookback_hours)}h",
            "sort": "HybridRel",
            "format": "json",
        }
        headers = {
            "User-Agent": "DailyStrategicBriefAgent/0.2 (+https://github.com/akhagrawal/daily-news-brief-agent)"
        }

        payload: dict | None = None
        for attempt in range(self.max_retries + 1):
            self._respect_rate_limit()
            try:
                if self._client is not None:
                    resp = self._client.get(
                        GDELT_DOC_URL,
                        params=params,
                        headers=headers,
                        timeout=self.timeout_seconds,
                    )
                else:
                    with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                        resp = client.get(GDELT_DOC_URL, params=params, headers=headers)
            except httpx.HTTPError as exc:
                self._consecutive_network_errors += 1
                logger.warning("GDELT request failed for domain '%s': %s", domain.id, exc)
                if self._consecutive_network_errors == 2:
                    logger.warning("GDELT circuit breaker tripped after 2 consecutive network errors; skipping remaining domains.")
                return []
            finally:
                self._last_request_ts = time.monotonic()

            self._consecutive_network_errors = 0

            if resp.status_code == 429 and attempt < self.max_retries:
                logger.info(
                    "GDELT rate limit (429) for domain '%s'; waiting %.1fs to retry.",
                    domain.id,
                    self.retry_wait_seconds,
                )
                if self.retry_wait_seconds > 0:
                    time.sleep(self.retry_wait_seconds)
                continue

            if resp.status_code != 200:
                logger.warning(
                    "GDELT returned HTTP %d for domain '%s'; skipping.",
                    resp.status_code,
                    domain.id,
                )
                return []

            try:
                payload = resp.json()
            except ValueError as exc:
                logger.warning("GDELT returned invalid JSON for domain '%s': %s", domain.id, exc)
                return []
            break

        if not isinstance(payload, dict):
            return []

        articles: list[RawArticle] = []
        for item in payload.get("articles") or []:
            if not isinstance(item, dict):
                continue
            title = (item.get("title") or "").strip()
            url = (item.get("url") or "").strip()
            if not title or not url:
                continue
            lang = (item.get("language") or "").strip().lower()
            if lang and lang != "english":
                continue
            domain_str = (item.get("domain") or "").strip()
            if self._is_excluded(domain_str, url):
                continue

            articles.append(
                RawArticle(
                    title=title,
                    description="",
                    content="",
                    url=url,
                    source_name=_normalize_gdelt_outlet(domain_str, url),
                    published_at=_parse_gdelt_seendate(item.get("seendate")),
                    domain_id=domain.id,
                    domain_name=domain.name,
                    provider="gdelt",
                )
            )
            if len(articles) >= max_articles:
                break

        return articles
