"""Podcast RSS ingestion adapter with native <podcast:transcript> & Gemini audio understanding."""

from __future__ import annotations

import calendar
import html
import json
import logging
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Sequence

import feedparser
import httpx
from google import genai
from google.genai import types

from pydantic import BaseModel, Field

from news_brief.config import DomainConfig, RSSFeedConfig
from news_brief.models import PodcastStoryDraft, RawArticle

logger = logging.getLogger(__name__)

_USER_AGENT = "DailyStrategicBriefAgent/0.2 (+https://github.com/daily-news-brief-agent)"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_SRT_INDEX_RE = re.compile(r"^\s*\d+\s*$")
_TIMESTAMP_LINE_RE = re.compile(
    r"^\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}.*$"
)
_TRAILER_TITLE_RE = re.compile(r"\btrailer\b", re.IGNORECASE)
_PODCAST_PROMPT_VERSION = 2
_CORROBORATION_PROMPT_VERSION = 1


class BroadcastBulletinItem(BaseModel):
    """Single distinct news item extracted from a short broadcast news bulletin."""

    headline: str = Field(
        description="Concise factual headline for one distinct news item covered in the broadcast."
    )
    summary: str = Field(
        description="1-2 concrete factual sentences naming specific people, organizations, locations, or figures from the broadcast."
    )


class BroadcastBulletinOutput(BaseModel):
    """Structured headline list extracted from a broadcast bulletin (e.g., NPR News Now)."""

    items: list[BroadcastBulletinItem] = Field(default_factory=list, max_length=8)


def _strip_html(text: str) -> str:
    if not text:
        return ""
    unescaped = html.unescape(text)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _parse_duration_seconds(raw: str | None) -> int | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)
    parts = cleaned.split(":")
    if len(parts) in (2, 3) and all(p.strip().isdigit() for p in parts):
        nums = [int(p.strip()) for p in parts]
        if len(nums) == 2:
            return nums[0] * 60 + nums[1]
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return None


def _format_duration(seconds: int | None) -> str:
    if not seconds or seconds <= 0:
        return "Unknown"
    mins = round(seconds / 60)
    if mins < 60:
        return f"{mins} min"
    hours, rem = divmod(mins, 60)
    return f"{hours}h {rem:02d}m"


def _parse_pub_date(raw: str | None) -> datetime | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        pass
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _clean_srt_or_vtt(raw: str) -> str:
    """Clean SRT, WebVTT, or Podcasting 2.0 JSON transcript text into readable prose."""
    text = raw.strip()
    if not text:
        return ""

    if text.startswith("{") or text.startswith("["):
        try:
            payload = json.loads(text)
            segments = payload.get("segments", []) if isinstance(payload, dict) else payload
            if isinstance(segments, list):
                lines: list[str] = []
                for seg in segments:
                    if not isinstance(seg, dict):
                        continue
                    body = str(seg.get("body") or seg.get("text") or "").strip()
                    if not body:
                        continue
                    speaker = str(seg.get("speaker") or "").strip()
                    lines.append(f"{speaker}: {body}" if speaker else body)
                if lines:
                    return _WHITESPACE_RE.sub(" ", " ".join(lines)).strip()
        except ValueError:
            pass

    cleaned_lines: list[str] = []
    skipping_vtt_header = text.lstrip("\ufeff").upper().startswith("WEBVTT")
    for line in text.splitlines():
        stripped = line.strip()
        if skipping_vtt_header:
            if not stripped:
                skipping_vtt_header = False
            continue
        if not stripped:
            continue
        if _SRT_INDEX_RE.match(stripped):
            continue
        if _TIMESTAMP_LINE_RE.match(stripped):
            continue
        if stripped.upper().startswith(("NOTE ", "STYLE", "REGION")):
            continue
        cleaned_lines.append(_strip_html(stripped))

    return _WHITESPACE_RE.sub(" ", " ".join(cleaned_lines)).strip()


def _balanced_excerpt(text: str, max_chars: int = 4800) -> str:
    """Sample beginning, middle, and ending segments when a long transcript lacks Gemini digestion."""
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    slice_len = max(400, (max_chars - 60) // 3)
    mid_start = max(0, (len(cleaned) // 2) - (slice_len // 2))
    return (
        f"{cleaned[:slice_len].strip()} "
        f"[...] {cleaned[mid_start:mid_start + slice_len].strip()} "
        f"[...] {cleaned[-slice_len:].strip()}"
    )


def _close_truncated_rss(xml_bytes: bytes) -> bytes:
    """Safely close partially streamed podcast RSS feeds right after the last complete <item>."""
    text = xml_bytes.decode("utf-8", errors="ignore")
    tail = text[-300:].lower()
    if "</rss>" in tail or "</channel>" in tail or "</feed>" in tail:
        return xml_bytes
    last_item_end = text.rfind("</item>")
    if last_item_end != -1:
        closed = text[: last_item_end + len("</item>")] + "\n</channel>\n</rss>"
        return closed.encode("utf-8")
    return xml_bytes


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _pick_best_transcript(candidates: list[tuple[str, str]]) -> tuple[str, str]:
    """Choose preferred transcript format (SRT/VTT/plain/JSON before HTML)."""
    if not candidates:
        return "", ""
    rank = {
        "application/srt": 0,
        "text/srt": 0,
        "text/vtt": 1,
        "text/plain": 2,
        "application/json": 3,
        "text/html": 9,
    }
    ordered = sorted(candidates, key=lambda pair: rank.get(pair[1].split(";")[0].strip().lower(), 5))
    return ordered[0]


def _extract_podcast_items(xml_bytes: bytes) -> list[dict[str, Any]]:
    """Extract episode metadata, audio enclosures, and <podcast:transcript> URLs from RSS XML."""
    safe_bytes = _close_truncated_rss(xml_bytes)
    items: list[dict[str, Any]] = []

    try:
        root = ET.fromstring(safe_bytes)
        for elem in root.iter():
            if _localname(elem.tag) != "item":
                continue
            title = ""
            link = ""
            guid = ""
            pub_raw = ""
            desc = ""
            encoded = ""
            duration_raw = ""
            enclosure_url = ""
            enclosure_type = ""
            transcript_candidates: list[tuple[str, str]] = []

            for child in elem:
                lname = _localname(child.tag)
                text = (child.text or "").strip()
                if lname == "title" and not title:
                    title = _strip_html(text)
                elif lname == "link" and not link:
                    link = text
                elif lname == "guid" and not guid:
                    guid = text
                elif lname == "pubdate" and not pub_raw:
                    pub_raw = text
                elif lname in ("description", "summary") and not desc:
                    desc = _strip_html(text)
                elif lname == "encoded" and not encoded:
                    encoded = _strip_html(text)
                elif lname == "duration" and not duration_raw:
                    duration_raw = text
                elif lname == "enclosure" and not enclosure_url:
                    enclosure_url = (child.attrib.get("url") or "").strip()
                    enclosure_type = (child.attrib.get("type") or "").strip()
                elif lname == "transcript":
                    t_url = (child.attrib.get("url") or "").strip()
                    t_type = (child.attrib.get("type") or "").strip()
                    if t_url.startswith(("http://", "https://")):
                        transcript_candidates.append((t_url, t_type))

            t_url, t_type = _pick_best_transcript(transcript_candidates)
            resolved_desc = encoded if len(encoded) > len(desc) else desc
            if title:
                items.append(
                    {
                        "title": title,
                        "link": link,
                        "guid": guid,
                        "published_at": _parse_pub_date(pub_raw),
                        "description": resolved_desc[:1200],
                        "duration_sec": _parse_duration_seconds(duration_raw),
                        "enclosure_url": enclosure_url,
                        "enclosure_type": enclosure_type,
                        "transcript_url": t_url,
                        "transcript_type": t_type,
                    }
                )
        if items:
            return items
    except ET.ParseError:
        pass

    # Fallback parser if XML has minor entity issues
    parsed = feedparser.parse(safe_bytes)
    for entry in parsed.entries:
        title = _strip_html(entry.get("title") or "")
        if not title:
            continue
        link = (entry.get("link") or "").strip()
        guid = (entry.get("id") or "").strip()
        struct_time = entry.get("published_parsed") or entry.get("updated_parsed")
        pub_dt = (
            datetime.fromtimestamp(calendar.timegm(struct_time), tz=timezone.utc)
            if struct_time
            else None
        )
        desc = _strip_html(entry.get("summary") or entry.get("description") or "")
        enclosures = entry.get("enclosures") or []
        enc_url = (enclosures[0].get("href") or enclosures[0].get("url") or "").strip() if enclosures else ""
        enc_type = (enclosures[0].get("type") or "").strip() if enclosures else ""

        transcript_candidates = []
        raw_t = entry.get("podcast_transcript")
        if isinstance(raw_t, dict):
            raw_t = [raw_t]
        if isinstance(raw_t, list):
            for t_obj in raw_t:
                if isinstance(t_obj, dict) and str(t_obj.get("url", "")).startswith(("http://", "https://")):
                    transcript_candidates.append(
                        (str(t_obj["url"]).strip(), str(t_obj.get("type") or "").strip())
                    )
        t_url, t_type = _pick_best_transcript(transcript_candidates)

        items.append(
            {
                "title": title,
                "link": link,
                "guid": guid,
                "published_at": pub_dt,
                "description": desc[:1200],
                "duration_sec": _parse_duration_seconds(entry.get("itunes_duration")),
                "enclosure_url": enc_url,
                "enclosure_type": enc_type,
                "transcript_url": t_url,
                "transcript_type": t_type,
            }
        )
    return items


def _is_trailer_item(item: dict[str, Any], min_duration_seconds: int) -> bool:
    """Identify trailers by title keyword or short duration (< min_duration_seconds)."""
    if _TRAILER_TITLE_RE.search(str(item.get("title") or "")):
        return True
    dur = item.get("duration_sec")
    return dur is not None and dur < min_duration_seconds


def _episode_cache_key(show_name: str, ep: dict[str, Any], resolved_url: str) -> str:
    """Build a stable per-episode cache key without relying on generic show links."""
    guid = str(ep.get("guid") or "").strip()
    if guid:
        return f"{show_name}::{guid}"
    enc_url = str(ep.get("enclosure_url") or "").strip()
    if enc_url:
        return f"{show_name}::{enc_url.split('?', 1)[0]}"
    pub = ep.get("published_at")
    pub_iso = pub.isoformat() if isinstance(pub, datetime) else ""
    title = str(ep.get("title") or "").strip()
    return f"{show_name}::{title}::{pub_iso or resolved_url}"


class PodcastRSSSource:
    """Fetches recent podcast episodes and extracts transcripts or Gemini audio digests."""

    name = "Podcast RSS & Transcripts"

    def __init__(
        self,
        *,
        gemini_api_key: str | None = None,
        model: str = "gemini-4-helium",
        fallback_models: Sequence[str] = (),
        timeout_seconds: float = 15.0,
        max_feed_bytes: int = 500_000,
        max_audio_bytes: int = 120_000_000,
        max_episodes_per_feed: int = 1,
        min_duration_seconds: int = 120,
        poll_interval_seconds: float = 1.5,
        retry_wait_seconds: float = 8.0,
        cache_path: Path | str | None = None,
        cache_ttl_days: int = 7,
        demoted_models: set[str] | None = None,
        client: httpx.Client | None = None,
        genai_client: Any | None = None,
    ) -> None:
        self.gemini_api_key = gemini_api_key
        self.model = model
        self.fallback_models = list(fallback_models)
        self._last_used_model = model
        self._demoted_models: set[str] = (
            demoted_models if demoted_models is not None else set()
        )
        self._consecutive_model_failures: dict[str, int] = {}
        self._cache_path = Path(cache_path) if cache_path else None
        self.cache_ttl_days = cache_ttl_days
        self.timeout_seconds = timeout_seconds
        self.max_feed_bytes = max_feed_bytes
        self.max_audio_bytes = max_audio_bytes
        self.max_episodes_per_feed = max_episodes_per_feed
        self.min_duration_seconds = min_duration_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.retry_wait_seconds = retry_wait_seconds
        self._client = client
        self._genai_client = genai_client

    def _get_genai_client(self) -> Any | None:
        if self._genai_client is not None:
            return self._genai_client
        if self.gemini_api_key:
            self._genai_client = genai.Client(
                api_key=self.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=90_000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            return self._genai_client
        return None

    def _fetch_feed_head_bytes(self, url: str) -> bytes | None:
        headers = {
            "User-Agent": _USER_AGENT,
            "Accept": "application/rss+xml, application/xml, text/xml",
        }
        try:
            chunks: list[bytes] = []
            total = 0
            if self._client is not None:
                with self._client.stream(
                    "GET", url, headers=headers, timeout=self.timeout_seconds, follow_redirects=True
                ) as resp:
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes():
                        chunks.append(chunk)
                        total += len(chunk)
                        if total >= self.max_feed_bytes:
                            break
            else:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                    with client.stream("GET", url, headers=headers) as resp:
                        resp.raise_for_status()
                        for chunk in resp.iter_bytes():
                            chunks.append(chunk)
                            total += len(chunk)
                            if total >= self.max_feed_bytes:
                                break
            return b"".join(chunks)
        except httpx.HTTPError as exc:
            logger.warning("Failed to stream podcast RSS %s: %s", url, exc)
            return None

    def _fetch_text(self, url: str) -> str:
        headers = {"User-Agent": _USER_AGENT}
        try:
            if self._client is not None:
                resp = self._client.get(
                    url, headers=headers, timeout=self.timeout_seconds, follow_redirects=True
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                    resp = client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as exc:
            logger.warning("Failed to fetch podcast transcript %s: %s", url, exc)
            return ""

    def _download_audio_to_file(self, url: str, target_path: Path) -> bool:
        headers = {"User-Agent": _USER_AGENT}
        read_timeout = max(self.timeout_seconds, 60.0)
        try:
            written = 0
            if self._client is not None:
                with self._client.stream(
                    "GET", url, headers=headers, timeout=read_timeout, follow_redirects=True
                ) as resp:
                    resp.raise_for_status()
                    content_len = resp.headers.get("content-length")
                    if content_len and content_len.isdigit() and int(content_len) > self.max_audio_bytes:
                        logger.info("Skipping podcast audio %s (size %s > cap).", url, content_len)
                        return False
                    with target_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            written += len(chunk)
                            if written > self.max_audio_bytes:
                                logger.info("Aborted podcast audio download exceeding max_audio_bytes.")
                                return False
                            fh.write(chunk)
            else:
                with httpx.Client(timeout=read_timeout, follow_redirects=True) as client:
                    with client.stream("GET", url, headers=headers) as resp:
                        resp.raise_for_status()
                        content_len = resp.headers.get("content-length")
                        if (
                            content_len
                            and content_len.isdigit()
                            and int(content_len) > self.max_audio_bytes
                        ):
                            logger.info("Skipping podcast audio %s (size %s > cap).", url, content_len)
                            return False
                        with target_path.open("wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=65536):
                                written += len(chunk)
                                if written > self.max_audio_bytes:
                                    logger.info("Aborted podcast audio download exceeding max_audio_bytes.")
                                    return False
                                fh.write(chunk)
            return written > 0
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("Podcast audio download failed for %s: %s", url, exc)
            return False

    def _load_cache(self) -> tuple[dict[str, dict[str, Any]], bool]:
        """Load rolling episode cache and prune entries older than cache_ttl_days."""
        if self._cache_path is None or not self._cache_path.exists():
            return {}, False
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Could not read podcast cache %s: %s", self._cache_path, exc)
            return {}, False
        if not isinstance(raw, dict):
            return {}, False

        cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, self.cache_ttl_days))
        cleaned: dict[str, dict[str, Any]] = {}
        pruned = False
        for key, entry in raw.items():
            if not isinstance(entry, dict):
                pruned = True
                continue
            is_story_entry = (
                isinstance(entry.get("story"), dict)
                and entry.get("prompt_version") == _PODCAST_PROMPT_VERSION
            )
            is_corrob_entry = (
                isinstance(entry.get("items"), list)
                and entry.get("prompt_version") == _CORROBORATION_PROMPT_VERSION
            )
            if not (is_story_entry or is_corrob_entry):
                pruned = True
                continue
            cached_dt = _parse_pub_date(str(entry.get("cached_at") or ""))
            if cached_dt is not None and cached_dt < cutoff:
                pruned = True
                continue
            cleaned[str(key)] = entry
        return cleaned, pruned

    def _save_cache(self, cache: dict[str, dict[str, Any]]) -> None:
        if self._cache_path is None:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps(cache, separators=(",", ":")),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not write podcast cache %s: %s", self._cache_path, exc)

    def _structured_story_prompt(self, *, show_name: str, episode_title: str, show_notes: str) -> str:
        return (
            "You are a senior intelligence analyst preparing a neutral, substance-first brief "
            "directly from the podcast episode below.\n"
            f"Show: {show_name}\n"
            f"Episode Title: {episode_title}\n"
            f"Show Notes: {show_notes}\n\n"
            "Instructions:\n"
            "1. Extract the ACTUAL SUBSTANCE, ARGUMENTS, TRADE-OFFS, EXAMPLES, LIST ITEMS, "
            "AND CONCLUSIONS from every major segment across the full episode from start to finish. "
            "NEVER write high-level 'meta-summaries' that merely describe what was discussed.\n"
            "   - BAD (meta-summary): 'Ryan Grim and Krystal Ball debated the complex trade-offs "
            "between cheap foreign imports and domestic manufacturing.'\n"
            "   - GOOD (substance): 'Ryan Grim argued that banning Chinese EVs locks U.S. consumers "
            "out of ~$10k-$25k vehicles while average new U.S. cars cost ~$51k, whereas Krystal Ball "
            "countered that unchecked subsidized imports would hollow out UAW union plants and "
            "domestic battery supply chains unless paired with industrial investment.'\n"
            "   - For call-in, list, advice, or interview episodes (e.g., reader rituals, tips, "
            "predictions, rankings), enumerate the concrete items themselves rather than writing "
            "'listeners shared various stories' or 'hosts discussed several examples.'\n"
            "2. Skip sponsor/ad reads and promotional housekeeping.\n"
            "3. Strictly attribute opinions, analyses, and disputed claims to the speaking hosts "
            "and guests by accurate name — verify proper-noun spellings against the show notes "
            "and context rather than copying phonetic transcription errors.\n"
            "4. Strip sensationalism, loaded adjectives (e.g., 'Bombshell', 'Rips', 'Slammed', "
            "'Flames', 'Shocking', 'Catastrophic'), and clickbait framing from headlines and prose.\n"
            "5. Output strictly validated JSON matching the required schema:\n"
            "   - `neutral_headline`: Objective headline under 16 words naming the show cleanly.\n"
            "   - `key_facts`: 5-8 concrete, specific takeaway bullets (3-4 for brief 5-minute "
            "news bulletins) with actual numbers, trade-offs, examples, conclusions, and named attributions.\n"
            "   - `detailed_analysis`: 4-6 substantive, fact-dense paragraphs for full-length episodes "
            "(3 for brief news bulletins), 3-5 sentences each, unpacking each segment's actual arguments, "
            "counter-arguments, and concrete examples with zero filler.\n"
            "   - `strategic_implication`: One sharp sentence capturing the episode's actual bottom-line "
            "takeaway (do not force corporate or enterprise jargon onto non-tech, policy, or culture episodes).\n"
            "   - `impact`: 'HIGH', 'MEDIUM', or 'MONITOR'."
        )

    def _generate_story_with_retry(
        self, gclient: Any, contents: Any
    ) -> tuple[PodcastStoryDraft | None, str]:
        base = list(dict.fromkeys([self.model, *self.fallback_models]))
        candidates = [m for m in base if m not in self._demoted_models] + [
            m for m in base if m in self._demoted_models
        ]
        last_exc: Exception | None = None
        for idx, candidate in enumerate(candidates):
            config_kwargs: dict[str, Any] = {
                "temperature": 0.1,
                "response_mime_type": "application/json",
                "response_schema": PodcastStoryDraft,
            }
            lower_candidate = candidate.lower()
            if "flash-lite" not in lower_candidate and lower_candidate.startswith(
                ("gemini-3.", "gemini-4-", "gemini-helium")
            ):
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                )
            max_attempts = 1 if candidate in self._demoted_models else 2
            for attempt in range(max_attempts):
                try:
                    resp = gclient.models.generate_content(
                        model=candidate,
                        contents=contents,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    self._consecutive_model_failures[candidate] = 0
                    self._last_used_model = candidate
                    parsed = getattr(resp, "parsed", None)
                    if parsed is not None and isinstance(parsed, PodcastStoryDraft):
                        return parsed, ""
                    raw_text = (getattr(resp, "text", None) or "").strip()
                    if not raw_text:
                        return None, ""
                    try:
                        return PodcastStoryDraft.model_validate_json(raw_text), ""
                    except Exception:
                        if raw_text.lstrip().startswith("{"):
                            raise
                        return None, raw_text
                except Exception as exc:
                    last_exc = exc
                    err_str = str(exc)
                    lower = err_str.lower()
                    is_daily = ("429" in err_str or "resource_exhausted" in lower) and (
                        "perday" in lower or "per day" in lower or "free_tier_requests" in lower
                    )
                    is_missing = "404" in err_str or "NOT_FOUND" in err_str.upper()
                    is_timeout = any(
                        tok in lower for tok in ("504", "deadline_exceeded", "timed out", "readtimeout")
                    )
                    logger.warning(
                        "Podcast Gemini call (%s) attempt %d/%d failed: %s",
                        candidate,
                        attempt + 1,
                        max_attempts,
                        exc,
                    )
                    if is_daily or is_missing:
                        self._demoted_models.add(candidate)
                        break
                    if is_timeout and idx + 1 < len(candidates):
                        break
                    if attempt + 1 < max_attempts and self.retry_wait_seconds > 0:
                        time.sleep(self.retry_wait_seconds)

            failures = self._consecutive_model_failures.get(candidate, 0) + 1
            self._consecutive_model_failures[candidate] = failures
            if failures >= 2:
                self._demoted_models.add(candidate)
                logger.info(
                    "Podcast model '%s' failed %d consecutive times; demoting for remaining episodes.",
                    candidate,
                    failures,
                )
            if idx + 1 < len(candidates):
                logger.info(
                    "Podcast model '%s' failed; falling back to '%s'.",
                    candidate,
                    candidates[idx + 1],
                )
        if last_exc:
            raise last_exc
        return None, ""

    def _digest_text_with_gemini(
        self,
        transcript_text: str,
        *,
        show_name: str,
        episode_title: str,
        show_notes: str,
    ) -> tuple[PodcastStoryDraft | None, str]:
        gclient = self._get_genai_client()
        if gclient is None:
            return None, ""
        prompt = self._structured_story_prompt(
            show_name=show_name, episode_title=episode_title, show_notes=show_notes
        )
        full_prompt = f"{prompt}\n\nFULL EPISODE TRANSCRIPT:\n{transcript_text[:180_000]}"
        try:
            return self._generate_story_with_retry(gclient, full_prompt)
        except Exception as exc:
            logger.warning("Gemini transcript digest failed for %s (%s): %s", show_name, episode_title, exc)
            return None, ""

    def _digest_audio_with_gemini(
        self,
        audio_url: str,
        audio_mime: str,
        *,
        show_name: str,
        episode_title: str,
        show_notes: str,
    ) -> tuple[PodcastStoryDraft | None, str]:
        gclient = self._get_genai_client()
        if gclient is None or not audio_url:
            return None, ""

        mime = (audio_mime or "audio/mpeg").split(";")[0].strip().lower()
        if not mime.startswith("audio/"):
            mime = "audio/mpeg"
        ext = ".m4a" if "mp4" in mime or "m4a" in mime else ".mp3"

        uploaded_name: str | None = None
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / f"episode{ext}"
                if not self._download_audio_to_file(audio_url, tmp_path):
                    return None, ""

                uploaded = gclient.files.upload(
                    file=str(tmp_path),
                    config=types.UploadFileConfig(mime_type=mime),
                )
                uploaded_name = getattr(uploaded, "name", None)

                deadline = time.monotonic() + 45.0
                while uploaded_name:
                    state = getattr(getattr(uploaded, "state", None), "name", "ACTIVE")
                    if state == "ACTIVE":
                        break
                    if state == "FAILED":
                        raise RuntimeError(f"Gemini File API processing FAILED for {uploaded_name}")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Gemini File API processing timed out for {uploaded_name}")
                    if self.poll_interval_seconds > 0:
                        time.sleep(self.poll_interval_seconds)
                    uploaded = gclient.files.get(name=uploaded_name)

                prompt = self._structured_story_prompt(
                    show_name=show_name, episode_title=episode_title, show_notes=show_notes
                )
                return self._generate_story_with_retry(gclient, [prompt, uploaded])
        except Exception as exc:
            logger.warning(
                "Gemini audio digest failed for %s (%s): %s; falling back to show notes.",
                show_name,
                episode_title,
                exc,
            )
            return None, ""
        finally:
            if uploaded_name:
                try:
                    gclient.files.delete(name=uploaded_name)
                except Exception as exc:
                    logger.debug("Cleanup of Gemini file %s skipped: %s", uploaded_name, exc)

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        if not domain.rss_feeds:
            return []

        cutoff = datetime.now(timezone.utc) - timedelta(hours=max(1, lookback_hours))
        collected: list[RawArticle] = []
        cache, cache_dirty = self._load_cache()

        for feed_cfg in domain.rss_feeds:
            if len(collected) >= max_articles:
                break

            xml_bytes = self._fetch_feed_head_bytes(feed_cfg.url)
            if not xml_bytes:
                continue

            items = _extract_podcast_items(xml_bytes)
            if not items:
                continue

            items.sort(
                key=lambda it: it["published_at"] or datetime.min.replace(tzinfo=timezone.utc),
                reverse=True,
            )
            non_trailers = [
                it for it in items if not _is_trailer_item(it, self.min_duration_seconds)
            ]
            pool = non_trailers or items
            fresh = [
                it for it in pool if it["published_at"] is None or it["published_at"] >= cutoff
            ]
            chosen = (fresh or pool)[: self.max_episodes_per_feed]

            for ep in chosen:
                title = ep["title"]
                link = ep["link"] if ep["link"].startswith(("http://", "https://")) else ""
                enc_url = (
                    ep["enclosure_url"]
                    if ep["enclosure_url"].startswith(("http://", "https://"))
                    else ""
                )
                resolved_url = link or enc_url
                if not resolved_url:
                    continue

                show_notes = ep["description"]
                dur_str = _format_duration(ep["duration_sec"])
                mode_label = "Show Notes"
                body_text = ""
                pre_extracted_story: PodcastStoryDraft | None = None
                cache_hit = False
                cache_key = _episode_cache_key(feed_cfg.name, ep, resolved_url)

                # Tier 0: Rolling episode cache (0 Gemini calls for unchanged episodes)
                cached_entry = cache.get(cache_key)
                if cached_entry is not None:
                    try:
                        pre_extracted_story = PodcastStoryDraft.model_validate(cached_entry["story"])
                        body_text = "\n\n".join(pre_extracted_story.detailed_analysis)
                        base_mode = str(cached_entry.get("mode_label") or "Gemini Structured Brief")
                        mode_label = f"{base_mode} (Cached)"
                        cache_hit = True
                    except Exception:
                        cache.pop(cache_key, None)
                        cache_dirty = True

                # Tier 1: Native <podcast:transcript> tag
                if not cache_hit and ep["transcript_url"]:
                    raw_tr = self._fetch_text(ep["transcript_url"])
                    cleaned_tr = _clean_srt_or_vtt(raw_tr)
                    if len(cleaned_tr) >= 400:
                        if len(cleaned_tr) <= 5000:
                            body_text = cleaned_tr
                            mode_label = "RSS Transcript (Verbatim)"
                        else:
                            draft, fallback_text = self._digest_text_with_gemini(
                                cleaned_tr,
                                show_name=feed_cfg.name,
                                episode_title=title,
                                show_notes=show_notes,
                            )
                            if draft is not None:
                                pre_extracted_story = draft
                                body_text = "\n\n".join(draft.detailed_analysis)
                                mode_label = "RSS Transcript + Gemini Structured Brief"
                                cache[cache_key] = {
                                    "cached_at": datetime.now(timezone.utc).isoformat(),
                                    "prompt_version": _PODCAST_PROMPT_VERSION,
                                    "mode_label": mode_label,
                                    "model": self._last_used_model,
                                    "story": draft.model_dump(),
                                }
                                cache_dirty = True
                            elif fallback_text:
                                body_text = fallback_text
                                mode_label = "RSS Transcript + Gemini Digest"
                            else:
                                body_text = _balanced_excerpt(cleaned_tr, max_chars=4800)
                                mode_label = "RSS Transcript (Excerpt)"

                # Tier 2: Official MP3 audio enclosure -> Gemini Files API
                if not cache_hit and pre_extracted_story is None and not body_text and enc_url:
                    draft, fallback_text = self._digest_audio_with_gemini(
                        enc_url,
                        ep["enclosure_type"],
                        show_name=feed_cfg.name,
                        episode_title=title,
                        show_notes=show_notes,
                    )
                    if draft is not None:
                        pre_extracted_story = draft
                        body_text = "\n\n".join(draft.detailed_analysis)
                        mode_label = "MP3 Audio (Gemini Structured Brief)"
                        cache[cache_key] = {
                            "cached_at": datetime.now(timezone.utc).isoformat(),
                            "prompt_version": _PODCAST_PROMPT_VERSION,
                            "mode_label": mode_label,
                            "model": self._last_used_model,
                            "story": draft.model_dump(),
                        }
                        cache_dirty = True
                    elif fallback_text:
                        body_text = fallback_text
                        mode_label = "MP3 Audio (Gemini Multimodal Digest)"

                # Tier 3: Show notes fallback (never cached)
                if not body_text:
                    body_text = show_notes

                header = (
                    f"Show: {feed_cfg.name}\n"
                    f"Episode: {title}\n"
                    f"Duration: {dur_str}\n"
                    f"Transcript Mode: {mode_label}"
                )
                combined_content = f"{header}\n\n{body_text}".strip()[:6500]
                if cache_hit:
                    logger.info(
                        "Podcast '%s' (%s): %s [cache hit, 0 Gemini calls]",
                        feed_cfg.name,
                        dur_str,
                        mode_label,
                    )
                elif mode_label in (
                    "RSS Transcript + Gemini Structured Brief",
                    "MP3 Audio (Gemini Structured Brief)",
                    "RSS Transcript + Gemini Digest",
                    "MP3 Audio (Gemini Multimodal Digest)",
                ):
                    logger.info(
                        "Podcast '%s' (%s): %s via %s [%d chars]",
                        feed_cfg.name,
                        dur_str,
                        mode_label,
                        self._last_used_model,
                        len(combined_content),
                    )
                else:
                    logger.info(
                        "Podcast '%s' (%s): %s [%d chars]",
                        feed_cfg.name,
                        dur_str,
                        mode_label,
                        len(combined_content),
                    )

                collected.append(
                    RawArticle(
                        title=title,
                        description=show_notes[:1200],
                        content=combined_content,
                        url=resolved_url,
                        source_name=feed_cfg.name,
                        published_at=ep["published_at"],
                        domain_id=domain.id,
                        domain_name=domain.name,
                        provider="podcast",
                        pre_extracted_story=pre_extracted_story,
                    )
                )

                if len(collected) >= max_articles:
                    break

        if cache_dirty:
            self._save_cache(cache)

        return collected[:max_articles]

    def _corroboration_prompt(self, *, show_name: str, episode_title: str) -> str:
        return (
            "You are a factual news desk assistant transcribing distinct headline news items "
            f"from a short broadcast news bulletin ({show_name} — {episode_title}).\n\n"
            "Instructions:\n"
            "1. Extract each distinct news story reported in the broadcast (up to 8 items).\n"
            "2. Skip station IDs, sponsor/underwriting spots, weather tags, and podcast promos.\n"
            "3. For each item, write:\n"
            "   - `headline`: concise neutral factual headline naming the key actors and event.\n"
            "   - `summary`: 1-2 factual sentences with exact people, organizations, locations, and figures mentioned.\n"
            "4. Do not invent facts or details not stated in the broadcast."
        )

    def _generate_corroboration_with_retry(
        self, gclient: Any, contents: Any
    ) -> BroadcastBulletinOutput | None:
        base = list(dict.fromkeys([self.model, *self.fallback_models]))
        candidates = [m for m in base if m not in self._demoted_models] + [
            m for m in base if m in self._demoted_models
        ]
        for idx, candidate in enumerate(candidates):
            config_kwargs: dict[str, Any] = {
                "temperature": 0.1,
                "response_mime_type": "application/json",
                "response_schema": BroadcastBulletinOutput,
            }
            lower_candidate = candidate.lower()
            if "flash-lite" not in lower_candidate and lower_candidate.startswith(
                ("gemini-3.", "gemini-4-", "gemini-helium")
            ):
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                )
            max_attempts = 1 if candidate in self._demoted_models else 2
            for attempt in range(max_attempts):
                try:
                    resp = gclient.models.generate_content(
                        model=candidate,
                        contents=contents,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    self._last_used_model = candidate
                    parsed = getattr(resp, "parsed", None)
                    if parsed is not None and isinstance(parsed, BroadcastBulletinOutput):
                        return parsed
                    raw_text = (getattr(resp, "text", None) or "").strip()
                    if not raw_text:
                        return None
                    return BroadcastBulletinOutput.model_validate_json(raw_text)
                except Exception as exc:
                    err_str = str(exc)
                    lower = err_str.lower()
                    is_daily = ("429" in err_str or "resource_exhausted" in lower) and (
                        "perday" in lower or "per day" in lower or "free_tier_requests" in lower
                    )
                    is_missing = "404" in err_str or "NOT_FOUND" in err_str.upper()
                    is_timeout = any(
                        tok in lower for tok in ("504", "deadline_exceeded", "timed out", "readtimeout")
                    )
                    logger.warning(
                        "Broadcast corroboration Gemini call (%s) attempt %d/%d failed: %s",
                        candidate,
                        attempt + 1,
                        max_attempts,
                        exc,
                    )
                    if is_daily or is_missing:
                        self._demoted_models.add(candidate)
                        break
                    if is_timeout and idx + 1 < len(candidates):
                        break
                    if attempt + 1 < max_attempts and self.retry_wait_seconds > 0:
                        time.sleep(self.retry_wait_seconds)
        return None

    def fetch_corroboration_items(
        self,
        feeds: Sequence[RSSFeedConfig],
        *,
        lookback_hours: int = 24,
    ) -> list[RawArticle]:
        """Extract headline items from short broadcast news bulletins for cross-outlet corroboration."""
        if not feeds:
            return []
        gclient = self._get_genai_client()
        if gclient is None:
            return []

        cutoff = datetime.now(timezone.utc) - timedelta(hours=max(1, lookback_hours))
        cache, cache_dirty = self._load_cache()
        collected: list[RawArticle] = []

        for feed_cfg in feeds:
            xml_bytes = self._fetch_feed_head_bytes(feed_cfg.url)
            if not xml_bytes:
                continue
            episodes = _extract_podcast_items(xml_bytes)
            target_ep: dict[str, Any] | None = None
            for ep in episodes:
                title = (ep.get("title") or "").strip()
                if not title or _TRAILER_TITLE_RE.search(title):
                    continue
                pub_dt = ep.get("published_at")
                if pub_dt is not None and pub_dt < cutoff:
                    continue
                target_ep = ep
                break

            if target_ep is None:
                continue

            ep_title = (target_ep.get("title") or "").strip()
            ep_guid = (target_ep.get("guid") or target_ep.get("link") or ep_title).strip()
            ep_url = (target_ep.get("link") or feed_cfg.url).strip()
            pub_dt = target_ep.get("published_at")
            cache_key = f"{feed_cfg.name} (Corroboration)::{ep_guid}"

            bulletin: BroadcastBulletinOutput | None = None
            cached_entry = cache.get(cache_key)
            if (
                isinstance(cached_entry, dict)
                and cached_entry.get("prompt_version") == _CORROBORATION_PROMPT_VERSION
                and isinstance(cached_entry.get("items"), list)
            ):
                try:
                    bulletin = BroadcastBulletinOutput.model_validate({"items": cached_entry["items"]})
                    logger.info(
                        "Broadcast corroboration '%s': %d headline item(s) [cache hit, 0 Gemini calls]",
                        feed_cfg.name,
                        len(bulletin.items),
                    )
                except Exception:
                    bulletin = None

            if bulletin is None:
                prompt = self._corroboration_prompt(show_name=feed_cfg.name, episode_title=ep_title)
                transcript_url = (target_ep.get("transcript_url") or "").strip()
                if transcript_url:
                    tr_text = self._fetch_transcript(
                        transcript_url, target_ep.get("transcript_type") or ""
                    )
                    if tr_text:
                        cleaned_tr = _clean_srt_or_vtt(tr_text)
                        if len(cleaned_tr) >= 120:
                            bulletin = self._generate_corroboration_with_retry(
                                gclient, f"{prompt}\n\nTRANSCRIPT:\n{cleaned_tr[:40_000]}"
                            )

                enc_url = (target_ep.get("enclosure_url") or "").strip()
                if bulletin is None and enc_url:
                    mime = (target_ep.get("enclosure_type") or "audio/mpeg").split(";")[0].strip().lower()
                    if not mime.startswith("audio/"):
                        mime = "audio/mpeg"
                    ext = ".m4a" if "mp4" in mime or "m4a" in mime else ".mp3"
                    uploaded_name: str | None = None
                    try:
                        with tempfile.TemporaryDirectory() as tmpdir:
                            tmp_path = Path(tmpdir) / f"bulletin{ext}"
                            if self._download_audio_to_file(enc_url, tmp_path):
                                uploaded = gclient.files.upload(
                                    file=str(tmp_path),
                                    config=types.UploadFileConfig(mime_type=mime),
                                )
                                uploaded_name = getattr(uploaded, "name", None)
                                deadline = time.monotonic() + 45.0
                                while uploaded_name:
                                    state = getattr(getattr(uploaded, "state", None), "name", "ACTIVE")
                                    if state == "ACTIVE":
                                        break
                                    if state == "FAILED":
                                        raise RuntimeError(f"Gemini File API processing FAILED for {uploaded_name}")
                                    if time.monotonic() >= deadline:
                                        raise TimeoutError(f"Gemini File API processing timed out for {uploaded_name}")
                                    if self.poll_interval_seconds > 0:
                                        time.sleep(self.poll_interval_seconds)
                                    uploaded = gclient.files.get(name=uploaded_name)
                                bulletin = self._generate_corroboration_with_retry(gclient, [prompt, uploaded])
                    except Exception as exc:
                        logger.warning(
                            "Broadcast corroboration audio extraction failed for '%s': %s",
                            feed_cfg.name,
                            exc,
                        )
                    finally:
                        if uploaded_name:
                            try:
                                gclient.files.delete(name=uploaded_name)
                            except Exception as exc:
                                logger.debug("Cleanup of Gemini file %s skipped: %s", uploaded_name, exc)

                if bulletin is not None and bulletin.items:
                    cache[cache_key] = {
                        "cached_at": datetime.now(timezone.utc).isoformat(),
                        "prompt_version": _CORROBORATION_PROMPT_VERSION,
                        "model": self._last_used_model,
                        "items": [it.model_dump() for it in bulletin.items],
                    }
                    cache_dirty = True
                    logger.info(
                        "Broadcast corroboration '%s': extracted %d headline item(s) via %s.",
                        feed_cfg.name,
                        len(bulletin.items),
                        self._last_used_model,
                    )

            if bulletin is None:
                continue

            for item in bulletin.items:
                headline = item.headline.strip()
                summary = item.summary.strip()
                if not headline:
                    continue
                collected.append(
                    RawArticle(
                        title=headline,
                        description=summary,
                        content=summary,
                        url=ep_url,
                        source_name=feed_cfg.name,
                        published_at=pub_dt,
                        domain_id="__corroboration__",
                        domain_name="Broadcast Corroboration",
                        provider="broadcast_corroboration",
                    )
                )

        if cache_dirty:
            self._save_cache(cache)

        return collected
