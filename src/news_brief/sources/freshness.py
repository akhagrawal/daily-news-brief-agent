"""Deterministic article freshness checks (timestamps, URL date slugs, and leading datelines)."""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlparse

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MONTH_NAME_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))

# URL path patterns
_URL_YMD_RE = re.compile(r"(?<!\d)(20\d{2})[/-](\d{2})[/-](\d{2})(?!\d)")
_URL_Y_MON_D_RE = re.compile(
    rf"/(20\d{{2}})/({_MONTH_NAME_PATTERN})/(\d{{1,2}})(?=/|$|\D)",
    re.IGNORECASE,
)
_URL_YM_RE = re.compile(r"/(20\d{2})/(\d{2})(?=/|$)")

# Leading dateline patterns (checked only in text[:350] so historical body references never trip)
_SLASH_DATELINE_RE = re.compile(
    r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{2,4})\s*(?:\||·|•|-|at)?\s*\d{1,2}:\d{2}\s*(?:am|pm)\b",
    re.IGNORECASE,
)
_LABELED_ISO_RE = re.compile(
    r"(?:published|posted|updated|date)\s*(?:on)?\s*:?\s*(20\d{2})-(\d{2})-(\d{2})\b",
    re.IGNORECASE,
)
_LABELED_MDY_RE = re.compile(
    rf"(?:published|posted|updated|date)\s*(?:on)?\s*:?\s*({_MONTH_NAME_PATTERN})\.?\s+(\d{{1,2}}),?\s+(20\d{{2}})\b",
    re.IGNORECASE,
)
_LABELED_DMY_RE = re.compile(
    rf"(?:published|posted|updated|date)\s*(?:on)?\s*:?\s*(\d{{1,2}})\s+({_MONTH_NAME_PATTERN})\.?,?\s+(20\d{{2}})\b",
    re.IGNORECASE,
)


def _safe_date(year: int, month: int, day: int) -> date | None:
    if not (2000 <= year <= 2099):
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def extract_url_date(url: str) -> date | None:
    """Extract a publication date from a URL path slug, returning month-end for /YYYY/MM/."""
    try:
        path = urlparse(url).path
    except ValueError:
        return None
    if not path:
        return None

    m_ymd = _URL_YMD_RE.search(path)
    if m_ymd:
        parsed = _safe_date(int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3)))
        if parsed is not None:
            return parsed

    m_ymond = _URL_Y_MON_D_RE.search(path)
    if m_ymond:
        month = _MONTH_MAP.get(m_ymond.group(2).lower())
        if month is not None:
            parsed = _safe_date(int(m_ymond.group(1)), month, int(m_ymond.group(3)))
            if parsed is not None:
                return parsed

    m_ym = _URL_YM_RE.search(path)
    if m_ym:
        year = int(m_ym.group(1))
        month = int(m_ym.group(2))
        if 2000 <= year <= 2099 and 1 <= month <= 12:
            last_day = calendar.monthrange(year, month)[1]
            return date(year, month, last_day)

    return None


def extract_leading_dateline_date(text: str, *, reference_cutoff: date | None = None) -> date | None:
    """Extract a dateline date from the opening 350 characters of article text."""
    _ = reference_cutoff  # Reserved for future relative-date disambiguation.
    if not text:
        return None
    lead = text[:350]

    # 1. Numeric slash dateline paired with a clock time (e.g. '29/05/26 | 10:49 am')
    m_slash = _SLASH_DATELINE_RE.search(lead)
    if m_slash:
        a = int(m_slash.group(1))
        b = int(m_slash.group(2))
        year_raw = int(m_slash.group(3))
        year = 2000 + year_raw if year_raw < 100 else year_raw
        candidates: list[date] = []
        if a > 12:
            dmy = _safe_date(year, b, a)
            if dmy is not None:
                candidates.append(dmy)
        elif b > 12:
            mdy = _safe_date(year, a, b)
            if mdy is not None:
                candidates.append(mdy)
        else:
            # Ambiguous numeric date: take newer valid interpretation to avoid false positives.
            dmy = _safe_date(year, b, a)
            mdy = _safe_date(year, a, b)
            if dmy is not None:
                candidates.append(dmy)
            if mdy is not None:
                candidates.append(mdy)
        if candidates:
            return max(candidates)

    # 2. Explicitly labeled ISO date (e.g. 'Published: 2026-05-29')
    m_iso = _LABELED_ISO_RE.search(lead)
    if m_iso:
        parsed = _safe_date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        if parsed is not None:
            return parsed

    # 3. Explicitly labeled 'Month DD, YYYY' (e.g. 'Published on May 29, 2026')
    m_mdy = _LABELED_MDY_RE.search(lead)
    if m_mdy:
        month = _MONTH_MAP.get(m_mdy.group(1).lower())
        if month is not None:
            parsed = _safe_date(int(m_mdy.group(3)), month, int(m_mdy.group(2)))
            if parsed is not None:
                return parsed

    # 4. Explicitly labeled 'DD Month YYYY' (e.g. 'Updated: 29 May 2026')
    m_dmy = _LABELED_DMY_RE.search(lead)
    if m_dmy:
        month = _MONTH_MAP.get(m_dmy.group(2).lower())
        if month is not None:
            parsed = _safe_date(int(m_dmy.group(3)), month, int(m_dmy.group(1)))
            if parsed is not None:
                return parsed

    return None


def check_article_staleness(
    *,
    url: str,
    text: str,
    published_at: datetime | None,
    cutoff: datetime,
    now: datetime | None = None,
    url_dateline_grace_days: int = 2,
) -> str | None:
    """Return a short staleness reason string if the article falls outside the window, else None."""
    resolved_now = now or datetime.now(timezone.utc)
    if resolved_now.tzinfo is None:
        resolved_now = resolved_now.replace(tzinfo=timezone.utc)
    resolved_cutoff = cutoff if cutoff.tzinfo is not None else cutoff.replace(tzinfo=timezone.utc)

    # 1. Explicit metadata timestamp check
    if published_at is not None:
        pub_utc = (
            published_at.astimezone(timezone.utc)
            if published_at.tzinfo is not None
            else published_at.replace(tzinfo=timezone.utc)
        )
        if pub_utc > resolved_now + timedelta(days=2):
            return f"future_published_at={pub_utc.isoformat()}"
        is_midnight_utc = pub_utc.hour == 0 and pub_utc.minute == 0 and pub_utc.second == 0
        if is_midnight_utc:
            if pub_utc.date() < resolved_cutoff.date():
                return f"published_date={pub_utc.date().isoformat()} < {resolved_cutoff.date().isoformat()}"
        elif pub_utc < resolved_cutoff - timedelta(hours=1):
            return f"published_at={pub_utc.isoformat()} < {resolved_cutoff.isoformat()}"

    stale_floor = (resolved_cutoff - timedelta(days=max(0, url_dateline_grace_days))).date()

    # 2. URL path date slug check
    url_date = extract_url_date(url)
    if url_date is not None and url_date < stale_floor:
        return f"url_date={url_date.isoformat()} < {stale_floor.isoformat()}"

    # 3. Opening header/dateline text check
    dateline_date = extract_leading_dateline_date(text, reference_cutoff=stale_floor)
    if dateline_date is not None and dateline_date < stale_floor:
        return f"leading_dateline={dateline_date.isoformat()} < {stale_floor.isoformat()}"

    return None
