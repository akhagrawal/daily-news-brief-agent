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
from news_brief.sources.freshness import check_article_staleness
from news_brief.sources.gdelt import _DOMAIN_OUTLET_MAP, _extract_host, _normalize_gdelt_outlet

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_STORY_HEADER_RE = re.compile(r"(?im)^#{2,4}\s*STORY\b[^\n]*$")
_SOURCE_DOMAIN_RE = re.compile(r"^(.*?)\s*\(([^()]+)\)\s*$")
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
    if not cleaned or cleaned.lower() in ("null", "none", "unknown", "n/a"):
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
        try:
            return datetime.strptime(cleaned, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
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


def _parse_source_field(raw_source: str) -> tuple[str, str]:
    cleaned = raw_source.strip()
    if not cleaned:
        return "", ""
    m = _SOURCE_DOMAIN_RE.match(cleaned)
    if m:
        name = m.group(1).strip()
        dom = m.group(2).strip()
        return name, dom
    if "." in cleaned and " " not in cleaned:
        return "", cleaned
    return cleaned, ""


def _parse_story_blocks(text: str) -> list[dict[str, Any]]:
    """Parse repeating plain-text ### STORY blocks while preserving character spans."""
    if not text.strip():
        return []
    matches = list(_STORY_HEADER_RE.finditer(text))
    if not matches:
        return []

    stories: list[dict[str, Any]] = []
    for i, m in enumerate(matches):
        block_start = m.start()
        body_start = m.end()
        block_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:block_end]

        title = ""
        source_name = ""
        domain_hint = ""
        published_at = ""
        summary_lines: list[str] = []
        in_summary = False

        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            if lower.startswith("headline:"):
                title = line.split(":", 1)[1].strip()
                in_summary = False
            elif lower.startswith("source:"):
                source_name, domain_hint = _parse_source_field(line.split(":", 1)[1])
                in_summary = False
            elif lower.startswith("published:"):
                published_at = line.split(":", 1)[1].strip()
                in_summary = False
            elif lower.startswith("summary:"):
                val = line.split(":", 1)[1].strip()
                if val:
                    summary_lines.append(val)
                in_summary = True
            elif in_summary:
                summary_lines.append(line)

        summary = " ".join(summary_lines).strip()
        if title or summary:
            stories.append(
                {
                    "title": title,
                    "source_name": source_name,
                    "domain_hint": domain_hint,
                    "published_at": published_at,
                    "summary": summary,
                    "block_start": block_start,
                    "block_end": block_end,
                }
            )
    return stories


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
    """Fetches grounded global news stories via Gemini Google Search grounding."""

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
        if (
            not self.resolve_redirects
            or "vertexaisearch.cloud.google.com/grounding-api-redirect" not in uri
        ):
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
            f"Write up to {max_articles} distinct, high-signal stories in plain prose using this exact "
            f"repeating block format (no JSON, no intro or outro commentary):\n\n"
            f"### STORY\n"
            f"Headline: <concise neutral factual headline>\n"
            f"Source: <publisher name> (<publisher domain, e.g. reuters.com>)\n"
            f"Published: <YYYY-MM-DD or ISO-8601 UTC timestamp>\n"
            f"Summary: <2 to 4 concrete factual sentences containing specific figures, entities, dates, and policy/market details from the grounded search results>\n\n"
            f"Rules:\n"
            f"- Ground every story strictly in the Google Search results you just retrieved; do not invent facts or stories.\n"
            f"- Cite the publisher source directly on each summary sentence so every story is linked to its grounding source.\n"
            f"- Prefer authoritative wire and reporting outlets (Reuters, AP, Bloomberg, FT, WSJ, BBC, NYT, CNBC, TechCrunch, or reputable local outlets for regional topics)."
        )

    def _extract_interaction_grounding(
        self,
        interaction: Any,
        *,
        domain_id: str,
    ) -> tuple[str, list[dict[str, Any]], int, int]:
        """Extract text, span-anchored url_citation entries, query count, and step count."""
        steps = getattr(interaction, "steps", None) or []
        queries: list[str] = []
        text_parts: list[str] = []
        raw_citations: list[dict[str, Any]] = []
        base_offset = 0

        for step in steps:
            step_type = getattr(step, "type", None)
            if step_type == "google_search_call":
                args = getattr(step, "arguments", None)
                step_queries = getattr(args, "queries", None) if args is not None else None
                if step_queries:
                    queries.extend(str(q) for q in step_queries if q)
            elif step_type == "model_output":
                content_blocks = getattr(step, "content", None) or []
                for block in content_blocks:
                    if getattr(block, "type", None) != "text":
                        continue
                    block_text = getattr(block, "text", None) or ""
                    if text_parts:
                        text_parts.append("\n")
                        base_offset += 1
                    text_parts.append(block_text)
                    annotations = getattr(block, "annotations", None) or []
                    for ann in annotations:
                        if getattr(ann, "type", None) != "url_citation":
                            continue
                        raw_url = (getattr(ann, "url", None) or "").strip()
                        if not raw_url or not raw_url.startswith("http"):
                            continue
                        ann_title = (getattr(ann, "title", None) or "").strip()
                        start_idx = getattr(ann, "start_index", None)
                        end_idx = getattr(ann, "end_index", None)
                        snippet = ""
                        global_start: int | None = None
                        global_end: int | None = None
                        if (
                            isinstance(start_idx, int)
                            and isinstance(end_idx, int)
                            and 0 <= start_idx < end_idx <= len(block_text)
                        ):
                            snippet = block_text[start_idx:end_idx].strip()
                            global_start = base_offset + start_idx
                            global_end = base_offset + end_idx
                        raw_citations.append(
                            {
                                "raw_uri": raw_url,
                                "title": ann_title,
                                "start_index": global_start,
                                "end_index": global_end,
                                "snippet": snippet,
                            }
                        )
                    base_offset += len(block_text)

        combined_text = "".join(text_parts)
        if queries:
            logger.debug(
                "Gemini Google Search (interactions) executed %d query/queries for domain '%s': %s",
                len(queries),
                domain_id,
                queries,
            )

        if not raw_citations:
            return combined_text, [], len(queries), len(steps)

        chunks: list[dict[str, Any]] = []
        url_cache: dict[str, str] = {}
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
            for idx, cit in enumerate(raw_citations):
                raw_uri = cit["raw_uri"]
                if raw_uri in url_cache:
                    resolved_url = url_cache[raw_uri]
                else:
                    resolved_url = self._resolve_grounding_url(raw_uri, http_client)
                    url_cache[raw_uri] = resolved_url
                if self._is_excluded("", resolved_url) or self._is_excluded("", raw_uri):
                    continue
                host = _extract_host(resolved_url)
                chunks.append(
                    {
                        "chunk_index": idx,
                        "url": resolved_url,
                        "raw_uri": raw_uri,
                        "title": cit["title"],
                        "domain": host,
                        "host": host,
                        "start_index": cit["start_index"],
                        "end_index": cit["end_index"],
                        "snippets": [cit["snippet"]] if cit["snippet"] else [],
                    }
                )
        finally:
            if owns_client and http_client is not None:
                http_client.close()

        return combined_text, chunks, len(queries), len(steps)

    def _extract_grounding_chunks(
        self,
        response: Any,
        *,
        domain_id: str,
    ) -> tuple[list[dict[str, Any]], dict[int, list[str]]]:
        candidates = getattr(response, "candidates", None) or []
        resp_text = getattr(response, "text", None) or ""
        if not candidates:
            logger.info(
                "Gemini Google Search (generate_content) diagnostics for '%s': metadata_present=False, candidates=0, text_len=%d",
                domain_id,
                len(resp_text),
            )
            return [], {}
        metadata = getattr(candidates[0], "grounding_metadata", None)
        if metadata is None:
            logger.info(
                "Gemini Google Search (generate_content) diagnostics for '%s': metadata_present=False, web_queries=0, raw_chunks=0, text_len=%d",
                domain_id,
                len(resp_text),
            )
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
                        "start_index": None,
                        "end_index": None,
                        "snippets": support_snippets.get(idx, []),
                    }
                )
        finally:
            if owns_client and http_client is not None:
                http_client.close()

        if not resolved_chunks:
            logger.info(
                "Gemini Google Search (generate_content) diagnostics for '%s': metadata_present=True, web_queries=%d, raw_chunks=%d, text_len=%d",
                domain_id,
                len(web_queries),
                len(raw_chunks),
                len(resp_text),
            )

        return resolved_chunks, support_snippets

    def _chunk_matches_hint(self, chunk: dict[str, Any], domain_hint: str, source_hint: str) -> bool:
        ch_host = str(chunk["host"] or "")
        ch_dom = _extract_host(str(chunk["domain"] or ""))
        ch_title = str(chunk["title"] or "").lower()
        if domain_hint and (
            (ch_host and (ch_host == domain_hint or ch_host.endswith(f".{domain_hint}") or domain_hint.endswith(f".{ch_host}")))
            or (ch_dom and (ch_dom == domain_hint or ch_dom.endswith(f".{domain_hint}")))
        ):
            return True
        if source_hint and (
            source_hint in ch_title
            or source_hint.replace(" ", "") in ch_host.replace(".", "")
        ):
            return True
        return False

    def _match_chunk(
        self,
        item: dict[str, Any],
        chunks: list[dict[str, Any]],
        used_urls: set[str],
    ) -> int | None:
        domain_hint = _extract_host(str(item.get("domain_hint") or ""))
        source_hint = str(item.get("source_name") or "").strip().lower()
        title_tokens = _keyword_tokens(str(item.get("title") or ""))
        block_start = item.get("block_start")
        block_end = item.get("block_end")

        # 1. Span overlap first (for Interactions API url_citation annotations)
        if isinstance(block_start, int) and isinstance(block_end, int):
            overlapping: list[int] = []
            for pos, chunk in enumerate(chunks):
                if chunk["url"] in used_urls:
                    continue
                c_start = chunk.get("start_index")
                c_end = chunk.get("end_index")
                if isinstance(c_start, int) and isinstance(c_end, int):
                    if c_start < block_end and c_end > block_start:
                        overlapping.append(pos)
            if overlapping:
                if domain_hint or source_hint:
                    for pos in overlapping:
                        if self._chunk_matches_hint(chunks[pos], domain_hint, source_hint):
                            return pos
                return overlapping[0]

        # 2. Exact/suffix host or outlet match
        if domain_hint or source_hint:
            for pos, chunk in enumerate(chunks):
                if chunk["url"] in used_urls:
                    continue
                if self._chunk_matches_hint(chunk, domain_hint, source_hint):
                    return pos

        # 3. Keyword overlap between item title and chunk title / URL slug
        if title_tokens:
            best_pos: int | None = None
            best_score = 0
            for pos, chunk in enumerate(chunks):
                if chunk["url"] in used_urls:
                    continue
                chunk_tokens = _keyword_tokens(f"{chunk['title']} {chunk['url']}")
                score = len(title_tokens & chunk_tokens)
                if score > best_score:
                    best_score = score
                    best_pos = pos
            if best_pos is not None and best_score >= 1:
                return best_pos

        # 4. Fallback to next unused verified grounding chunk
        for pos, chunk in enumerate(chunks):
            if chunk["url"] not in used_urls:
                return pos
        return None

    def _call_interactions(
        self,
        gclient: Any,
        *,
        candidate_model: str,
        prompt: str,
        domain_id: str,
    ) -> tuple[bool, str, list[dict[str, Any]], str]:
        """Call Interactions API with google_search.

        Returns (succeeded, combined_text, chunks, used_model).
        Raises quota/unavailable/overload errors to the outer failover loop, or
        returns (False, "", [], candidate_model) to fall back to generate_content.
        """
        gen_cfg: dict[str, Any] = {"temperature": 0.1}
        if _thinking_config_for_model(candidate_model, "LOW") is not None:
            gen_cfg["thinking_level"] = "low"

        model_ids = [candidate_model]
        if candidate_model == "gemini-4-helium":
            model_ids.append("gemini-helium")

        last_err: Exception | None = None
        for idx, model_id in enumerate(model_ids):
            try:
                interaction = gclient.interactions.create(
                    model=model_id,
                    input=prompt,
                    tools=[{"type": "google_search"}],
                    generation_config=gen_cfg,
                    store=False,
                    timeout=self.timeout_seconds,
                )
            except Exception as exc:
                err_str = str(exc)
                if idx == 0 and len(model_ids) > 1 and _is_model_unavailable_error(err_str):
                    logger.info(
                        "Gemini Interactions API model '%s' returned 404 for '%s'; retrying alias '%s'.",
                        model_id,
                        domain_id,
                        model_ids[1],
                    )
                    last_err = exc
                    continue
                if (
                    _is_daily_quota_error(err_str)
                    or _is_model_unavailable_error(err_str)
                    or _is_transient_overload(err_str)
                ):
                    raise
                logger.warning(
                    "Gemini Interactions API rejected for domain '%s' on %s (%s); falling back to generate_content.",
                    domain_id,
                    model_id,
                    err_str[:240],
                )
                return False, "", [], model_id

            combined_text, chunks, query_count, step_count = self._extract_interaction_grounding(
                interaction,
                domain_id=domain_id,
            )
            if not chunks:
                logger.info(
                    "Gemini Google Search (interactions) returned 0 citations for domain '%s' (model=%s, steps=%d, queries=%d, text_len=%d).",
                    domain_id,
                    model_id,
                    step_count,
                    query_count,
                    len(combined_text),
                )
            return True, combined_text, chunks, model_id

        if last_err is not None:
            raise last_err
        return False, "", [], candidate_model

    def _call_generate_content(
        self,
        gclient: Any,
        *,
        candidate_model: str,
        prompt: str,
        domain_id: str,
        cutoff: datetime,
        now: datetime,
    ) -> tuple[bool, str, list[dict[str, Any]], str]:
        """Fallback generate_content path with whole-second time_range_filter."""
        # Note: exclude_domains in types.GoogleSearch is Vertex/Enterprise-only in google-genai;
        # self.exclude_domains is strictly enforced client-side after redirect resolution.
        primary_tool = types.Tool(
            google_search=types.GoogleSearch(
                time_range_filter=types.Interval(start_time=cutoff, end_time=now),
            )
        )
        plain_tool = types.Tool(google_search=types.GoogleSearch())
        thinking_cfg = _thinking_config_for_model(candidate_model, "LOW")

        response: Any | None = None
        for tool_idx, tool in enumerate((primary_tool, plain_tool)):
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
                break
            except Exception as exc:
                err_str = str(exc)
                if tool_idx == 0 and _is_invalid_argument_error(err_str):
                    logger.info(
                        "Gemini Google Search filter rejected for '%s' on %s (%s); retrying with plain GoogleSearch tool.",
                        domain_id,
                        candidate_model,
                        err_str[:400],
                    )
                    continue
                raise

        if response is None:
            return False, "", [], candidate_model
        chunks, _ = self._extract_grounding_chunks(response, domain_id=domain_id)
        resp_text = getattr(response, "text", None) or ""
        return True, resp_text, chunks, candidate_model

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

        now = datetime.now(timezone.utc).replace(microsecond=0)
        cutoff = now - timedelta(hours=max(1, lookback_hours))
        prompt = self._build_prompt(
            domain=domain,
            query=query,
            lookback_hours=lookback_hours,
            cutoff=cutoff,
            max_articles=max_articles,
        )

        has_interactions = hasattr(gclient, "interactions")
        has_models = hasattr(gclient, "models")

        succeeded = False
        response_text = ""
        chunks: list[dict[str, Any]] = []
        used_model = self.model
        candidates = self._ordered_candidates()

        for cand_idx, candidate_model in enumerate(candidates):
            try:
                if has_interactions:
                    succeeded, response_text, chunks, used_model = self._call_interactions(
                        gclient,
                        candidate_model=candidate_model,
                        prompt=prompt,
                        domain_id=domain.id,
                    )
                    if succeeded:
                        break
                if has_models:
                    succeeded, response_text, chunks, used_model = self._call_generate_content(
                        gclient,
                        candidate_model=candidate_model,
                        prompt=prompt,
                        domain_id=domain.id,
                        cutoff=cutoff,
                        now=now,
                    )
                    if succeeded:
                        break
            except Exception as exc:
                err_str = str(exc)
                if _is_daily_quota_error(err_str) or _is_model_unavailable_error(err_str):
                    self._demoted_models.add(candidate_model)
                    logger.warning(
                        "Gemini Google Search demoting model %s for domain '%s': %s",
                        candidate_model,
                        domain.id,
                        err_str[:240],
                    )
                    continue
                if _is_transient_overload(err_str):
                    logger.warning(
                        "Gemini Google Search transient error on %s for domain '%s': %s",
                        candidate_model,
                        domain.id,
                        err_str[:240],
                    )
                    if cand_idx + 1 < len(candidates) and self.retry_wait_seconds > 0:
                        time.sleep(self.retry_wait_seconds)
                    continue
                logger.warning(
                    "Gemini Google Search failed on %s for domain '%s': %s",
                    candidate_model,
                    domain.id,
                    err_str[:240],
                )
                continue

        if not succeeded:
            return []

        if not chunks:
            logger.info(
                "Gemini Google Search returned 0 verified grounding chunks for domain '%s' (model=%s).",
                domain.id,
                used_model,
            )
            return []

        parsed_items = _parse_story_blocks(response_text)
        if not parsed_items:
            parsed_items = _extract_json_array(response_text)

        articles: list[RawArticle] = []
        used_urls: set[str] = set()

        for item in parsed_items:
            pos = self._match_chunk(item, chunks, used_urls)
            if pos is None:
                break
            chunk = chunks[pos]
            url = str(chunk["url"])
            if url in used_urls:
                continue
            used_urls.add(url)
            title = str(item.get("title") or chunk["title"] or "").strip()
            if not title:
                continue
            summary = str(item.get("summary") or "").strip()
            if not summary and chunk["snippets"]:
                summary = " ".join(chunk["snippets"]).strip()
            published_at = _parse_iso_datetime(item.get("published_at"))
            stale_reason = check_article_staleness(
                url=url,
                text=summary,
                published_at=published_at,
                cutoff=cutoff,
                now=now,
            )
            if stale_reason is not None:
                logger.info(
                    "Gemini Google Search dropped stale result for '%s' (%s): %s",
                    domain.id,
                    url,
                    stale_reason,
                )
                continue
            source_name = _normalize_outlet(
                str(item.get("source_name") or ""),
                str(chunk["domain"] or item.get("domain_hint") or ""),
                url,
            )
            articles.append(
                RawArticle(
                    title=title,
                    description=summary[:400],
                    content=summary,
                    url=url,
                    source_name=source_name,
                    published_at=published_at,
                    domain_id=domain.id,
                    domain_name=domain.name,
                    provider="gemini_search",
                )
            )
            if len(articles) >= max_articles:
                break

        if not articles:
            for chunk in chunks:
                url = str(chunk["url"])
                if url in used_urls:
                    continue
                used_urls.add(url)
                title = str(chunk["title"] or "").strip()
                if not title:
                    continue
                summary = " ".join(chunk["snippets"]).strip()
                stale_reason = check_article_staleness(
                    url=url,
                    text=summary,
                    published_at=None,
                    cutoff=cutoff,
                    now=now,
                )
                if stale_reason is not None:
                    logger.info(
                        "Gemini Google Search dropped stale fallback chunk for '%s' (%s): %s",
                        domain.id,
                        url,
                        stale_reason,
                    )
                    continue
                source_name = _normalize_outlet(
                    "",
                    str(chunk["domain"] or ""),
                    url,
                )
                articles.append(
                    RawArticle(
                        title=title,
                        description=summary[:400],
                        content=summary,
                        url=url,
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
