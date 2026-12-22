"""Gemini Grounding with Google Search ingestion adapter (replaces flaky GDELT)."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import httpx
from google import genai
from google.genai import types

from news_brief.agent.analyzer import (
    _is_daily_quota_error,
    _is_model_unavailable_error,
    _is_transient_overload,
    _thinking_config_for_model,
)
from news_brief.config import DomainConfig
from news_brief.models import RawArticle
from news_brief.sources.gdelt import _DOMAIN_OUTLET_MAP, _extract_host, _normalize_gdelt_outlet

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "from",
        "this",
        "will",
        "into",
        "over",
        "after",
        "amid",
        "about",
        "more",
        "says",
        "new",
        "news",
        "report",
    }
)


def _normalize_outlet(source_hint: str, domain_str: str, url: str) -> str:
    host = _extract_host(domain_str or url)
    if host:
        for dom, label in _DOMAIN_OUTLET_MAP.items():
            if host == dom or host.endswith(f".{dom}"):
                return label
    cleaned_hint = source_hint.strip()
    if cleaned_hint:
        return cleaned_hint
    if host:
        return _normalize_gdelt_outlet(domain_str, url)
    return "Google Search Source"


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


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    if not text:
        return []
    text = _CODE_FENCE_RE.sub("", text).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end <= start:
            return []
        try:
            parsed = json.loads(text[start : end + 1])
        except ValueError:
            return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def _keyword_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def _is_invalid_argument_error(err_str: str) -> bool:
    lower = err_str.lower()
    return (
        "400" in err_str
        or "invalid_argument" in lower
        or "only supported in gemini enterprise" in lower
        or "not in gemini developer api" in lower
    )


class GeminiSearchSource:
    """Fetches grounded global news stories via Gemini Google Search tool."""

    name = "Gemini Google Search"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-4-helium",
        fallback_models: Sequence[str] = (),
        exclude_domains: list[str] | None = None,
        timeout_seconds: float = 45.0,
        retry_wait_seconds: float = 6.0,
        demoted_models: set[str] | None = None,
        resolve_redirects: bool = True,
        client: httpx.Client | None = None,
        genai_client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.fallback_models = list(fallback_models)
        self.exclude_domains = [
            d.strip().lower().removeprefix("www.")
            for d in (exclude_domains or [])
            if d.strip()
        ]
        self.timeout_seconds = timeout_seconds
        self.retry_wait_seconds = retry_wait_seconds
        self._demoted_models: set[str] = (
            demoted_models if demoted_models is not None else set()
        )
        self.resolve_redirects = resolve_redirects
        self._client = client
        self._genai_client = genai_client

    def _get_genai_client(self) -> Any | None:
        if self._genai_client is not None:
            return self._genai_client
        if not self.api_key:
            return None
        self._genai_client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        return self._genai_client

    def _ordered_candidates(self) -> list[str]:
        base = list(dict.fromkeys([self.model, *self.fallback_models]))
        return [m for m in base if m not in self._demoted_models] + [
            m for m in base if m in self._demoted_models
        ]

    def _is_excluded(self, domain_str: str, url: str) -> bool:
        host = _extract_host(domain_str or url)
        if not host:
            return False
        return any(host == ex or host.endswith(f".{ex}") for ex in self.exclude_domains)

    def _resolve_grounding_url(self, uri: str, http_client: httpx.Client | None) -> str:
        if not self.resolve_redirects or "vertexaisearch.cloud.google.com/grounding-api-redirect" not in uri:
            return uri
        if http_client is None:
            return uri
        try:
            resp = http_client.head(uri, follow_redirects=False, timeout=2.5)
            if resp.status_code == 405:
                with http_client.stream("GET", uri, follow_redirects=False, timeout=2.5) as get_resp:
                    loc = (get_resp.headers.get("location") or "").strip()
                    if get_resp.status_code in (301, 302, 303, 307, 308) and loc.startswith("http"):
                        return loc
                return uri
            loc = (resp.headers.get("location") or "").strip()
            if resp.status_code in (301, 302, 303, 307, 308) and loc.startswith("http"):
                return loc
        except httpx.HTTPError:
            return uri
        return uri

    def _build_prompt(
        self,
        *,
        domain: DomainConfig,
        query: str,
        lookback_hours: int,
        cutoff: datetime,
        max_articles: int,
    ) -> str:
        cutoff_str = cutoff.strftime("%Y-%m-%d %H:%M UTC")
        return (
            f"Run 1 to 2 concise Google searches for major verified news developments in "
            f"'{domain.name}' published within the last {lookback_hours} hours "
            f"(since {cutoff_str}) matching this focus: {query}.\n\n"
            f"Return ONLY a JSON array containing up to {max_articles} distinct, high-signal stories "
            f"(no markdown commentary outside the JSON). Each object must have exactly these fields:\n"
            f'- "title": concise neutral factual headline\n'
            f'- "source_name": publisher name\n'
            f'- "domain_hint": publisher domain (e.g. "reuters.com")\n'
            f'- "published_at": ISO-8601 UTC timestamp string or null\n'
            f'- "summary": 2 to 4 concrete factual sentences containing specific figures, entities, dates, and policy/market details from the grounded search results\n\n'
            f"Rules:\n"
            f"- Ground every story strictly in the Google Search results you just retrieved; do not invent facts or stories.\n"
            f"- Prefer authoritative wire and reporting outlets (Reuters, AP, Bloomberg, FT, WSJ, BBC, NYT, CNBC, TechCrunch, or reputable local outlets for regional topics)."
        )

    def _extract_grounding_chunks(
        self,
        response: Any,
        *,
        domain_id: str,
    ) -> tuple[list[dict[str, Any]], dict[int, list[str]]]:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return [], {}
        metadata = getattr(candidates[0], "grounding_metadata", None)
        if metadata is None:
            return [], {}

        web_queries = getattr(metadata, "web_search_queries", None) or []
        if web_queries:
            logger.debug(
                "Gemini Google Search executed %d query/queries for domain '%s': %s",
                len(web_queries),
                domain_id,
                web_queries,
            )

        raw_chunks = getattr(metadata, "grounding_chunks", None) or []
        raw_supports = getattr(metadata, "grounding_supports", None) or []

        support_snippets: dict[int, list[str]] = {}
        for support in raw_supports:
            segment = getattr(support, "segment", None)
            seg_text = (getattr(segment, "text", None) or "").strip() if segment else ""
            indices = getattr(support, "grounding_chunk_indices", None) or []
            if not seg_text:
                continue
            for idx in indices:
                if isinstance(idx, int):
                    support_snippets.setdefault(idx, []).append(seg_text)

        resolved_chunks: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        owns_client = self._client is None and self.resolve_redirects
        http_client: httpx.Client | None = self._client
        try:
            if owns_client:
                http_client = httpx.Client(
                    timeout=2.5,
                    follow_redirects=False,
                    headers={
                        "User-Agent": (
                            "DailyStrategicBriefAgent/0.2 "
                            "(+https://github.com/akhagrawal/daily-news-brief-agent)"
                        )
                    },
                )
            for idx, chunk in enumerate(raw_chunks):
                web = getattr(chunk, "web", None)
                if web is None:
                    continue
                raw_uri = (getattr(web, "uri", None) or "").strip()
                if not raw_uri or not raw_uri.startswith("http"):
                    continue
                chunk_domain = (getattr(web, "domain", None) or "").strip()
                chunk_title = (getattr(web, "title", None) or "").strip()
                resolved_url = self._resolve_grounding_url(raw_uri, http_client)
                if self._is_excluded(chunk_domain, resolved_url) or self._is_excluded("", raw_uri):
                    continue
                if resolved_url in seen_urls:
                    continue
                seen_urls.add(resolved_url)
                resolved_chunks.append(
                    {
                        "chunk_index": idx,
                        "url": resolved_url,
                        "raw_uri": raw_uri,
                        "title": chunk_title,
                        "domain": chunk_domain,
                        "host": _extract_host(resolved_url) or _extract_host(chunk_domain),
                        "snippets": support_snippets.get(idx, []),
                    }
                )
        finally:
            if owns_client and http_client is not None:
                http_client.close()

        return resolved_chunks, support_snippets

    def _match_chunk(
        self,
        item: dict[str, Any],
        chunks: list[dict[str, Any]],
        used_positions: set[int],
    ) -> int | None:
        domain_hint = _extract_host(str(item.get("domain_hint") or ""))
        source_hint = str(item.get("source_name") or "").strip().lower()
        title_tokens = _keyword_tokens(str(item.get("title") or ""))

        # 1. Exact/suffix host or outlet match
        if domain_hint or source_hint:
            for pos, chunk in enumerate(chunks):
                if pos in used_positions:
                    continue
                ch_host = str(chunk["host"] or "")
                ch_dom = _extract_host(str(chunk["domain"] or ""))
                ch_title = str(chunk["title"] or "").lower()
                if domain_hint and (
                    ch_host == domain_hint
                    or ch_host.endswith(f".{domain_hint}")
                    or domain_hint.endswith(f".{ch_host}")
                    or (ch_dom and (ch_dom == domain_hint or ch_dom.endswith(f".{domain_hint}")))
                ):
                    return pos
                if source_hint and (
                    source_hint in ch_title
                    or source_hint.replace(" ", "") in ch_host.replace(".", "")
                ):
                    return pos

        # 2. Keyword overlap between item title and chunk title / URL slug
        if title_tokens:
            best_pos: int | None = None
            best_score = 0
            for pos, chunk in enumerate(chunks):
                if pos in used_positions:
                    continue
                chunk_tokens = _keyword_tokens(f"{chunk['title']} {chunk['url']}")
                score = len(title_tokens & chunk_tokens)
                if score > best_score:
                    best_score = score
                    best_pos = pos
            if best_pos is not None and best_score >= 1:
                return best_pos

        # 3. Fallback to next unused verified grounding chunk
        for pos in range(len(chunks)):
            if pos not in used_positions:
                return pos
        return None

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        query = (domain.search_query or domain.gdelt_query).strip()
        if not query:
            return []
        gclient = self._get_genai_client()
        if gclient is None:
            return []

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=max(1, lookback_hours))
        prompt = self._build_prompt(
            domain=domain,
            query=query,
            lookback_hours=lookback_hours,
            cutoff=cutoff,
            max_articles=max_articles,
        )

        # Note: exclude_domains in types.GoogleSearch is Vertex/Enterprise-only in google-genai;
        # self.exclude_domains is strictly enforced client-side after redirect resolution.
        primary_tool = types.Tool(
            google_search=types.GoogleSearch(
                time_range_filter=types.Interval(start_time=cutoff, end_time=now),
            )
        )
        plain_tool = types.Tool(google_search=types.GoogleSearch())

        response: Any | None = None
        used_model = self.model
        candidates = self._ordered_candidates()

        for cand_idx, candidate_model in enumerate(candidates):
            thinking_cfg = _thinking_config_for_model(candidate_model, "LOW")
            tools_to_try = [primary_tool, plain_tool]
            failed_to_next_model = False

            for tool_idx, tool in enumerate(tools_to_try):
                config_kwargs: dict[str, Any] = {
                    "tools": [tool],
                    "temperature": 0.1,
                }
                if thinking_cfg is not None:
                    config_kwargs["thinking_config"] = thinking_cfg
                cfg = types.GenerateContentConfig(**config_kwargs)

                try:
                    response = gclient.models.generate_content(
                        model=candidate_model,
                        contents=prompt,
                        config=cfg,
                    )
                    used_model = candidate_model
                    break
                except Exception as exc:
                    err_str = str(exc)
                    if tool_idx == 0 and _is_invalid_argument_error(err_str):
                        logger.info(
                            "Gemini Google Search filter rejected for '%s' on %s (%s); retrying with plain GoogleSearch tool.",
                            domain.id,
                            candidate_model,
                            err_str[:160],
                        )
                        continue
                    if _is_daily_quota_error(err_str) or _is_model_unavailable_error(err_str):
                        self._demoted_models.add(candidate_model)
                        logger.warning(
                            "Gemini Google Search demoting model %s for domain '%s': %s",
                            candidate_model,
                            domain.id,
                            err_str[:200],
                        )
                        failed_to_next_model = True
                        break
                    if _is_transient_overload(err_str):
                        logger.warning(
                            "Gemini Google Search transient error on %s for domain '%s': %s",
                            candidate_model,
                            domain.id,
                            err_str[:200],
                        )
                        if cand_idx + 1 < len(candidates) and self.retry_wait_seconds > 0:
                            time.sleep(self.retry_wait_seconds)
                        failed_to_next_model = True
                        break
                    logger.warning(
                        "Gemini Google Search failed on %s for domain '%s': %s",
                        candidate_model,
                        domain.id,
                        err_str[:200],
                    )
                    failed_to_next_model = True
                    break

            if response is not None:
                break
            if not failed_to_next_model:
                break

        if response is None:
            return []

        chunks, _ = self._extract_grounding_chunks(response, domain_id=domain.id)
        if not chunks:
            logger.info(
                "Gemini Google Search returned 0 verified grounding chunks for domain '%s' (model=%s).",
                domain.id,
                used_model,
            )
            return []

        parsed_items = _extract_json_array(getattr(response, "text", None) or "")
        articles: list[RawArticle] = []
        used_positions: set[int] = set()

        for item in parsed_items:
            pos = self._match_chunk(item, chunks, used_positions)
            if pos is None:
                break
            used_positions.add(pos)
            chunk = chunks[pos]
            title = str(item.get("title") or chunk["title"] or "").strip()
            if not title:
                continue
            summary = str(item.get("summary") or "").strip()
            if not summary and chunk["snippets"]:
                summary = " ".join(chunk["snippets"]).strip()
            source_name = _normalize_outlet(
                str(item.get("source_name") or ""),
                str(chunk["domain"] or item.get("domain_hint") or ""),
                str(chunk["url"]),
            )
            articles.append(
                RawArticle(
                    title=title,
                    description=summary[:400],
                    content=summary,
                    url=str(chunk["url"]),
                    source_name=source_name,
                    published_at=_parse_iso_datetime(item.get("published_at")),
                    domain_id=domain.id,
                    domain_name=domain.name,
                    provider="gemini_search",
                )
            )
            if len(articles) >= max_articles:
                break

        if not articles:
            for chunk in chunks:
                title = str(chunk["title"] or "").strip()
                if not title:
                    continue
                summary = " ".join(chunk["snippets"]).strip()
                source_name = _normalize_outlet(
                    "",
                    str(chunk["domain"] or ""),
                    str(chunk["url"]),
                )
                articles.append(
                    RawArticle(
                        title=title,
                        description=summary[:400],
                        content=summary,
                        url=str(chunk["url"]),
                        source_name=source_name,
                        published_at=None,
                        domain_id=domain.id,
                        domain_name=domain.name,
                        provider="gemini_search",
                    )
                )
                if len(articles) >= max_articles:
                    break

        logger.info(
            "Gemini Google Search collected %d grounded article(s) for domain '%s' (model=%s, chunks=%d).",
            len(articles),
            domain.id,
            used_model,
            len(chunks),
        )
        return articles
