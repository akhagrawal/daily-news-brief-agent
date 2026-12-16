"""Date parsing and Jinja filter helpers for rendering story and source timestamps."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from jinja2 import Environment

if TYPE_CHECKING:
    from news_brief.models import EnrichedBriefStory

_MONTH_ABBR = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def story_published_datetimes(story: EnrichedBriefStory) -> list[datetime]:
    """Extract sorted UTC publication datetimes across all sources on a story."""
    dts: list[datetime] = []
    for src in getattr(story, "sources", None) or []:
        parsed = parse_iso_datetime(getattr(src, "published_at", None))
        if parsed is not None:
            dts.append(parsed)
    dts.sort()
    return dts


def _month_name(dt: datetime) -> str:
    return _MONTH_ABBR[dt.month - 1]


def story_date_label(story: EnrichedBriefStory) -> str:
    """Format a compact publication date or date range across story sources."""
    dts = story_published_datetimes(story)
    if not dts:
        return ""
    d1, d2 = dts[0], dts[-1]
    if (d1.year, d1.month, d1.day) == (d2.year, d2.month, d2.day):
        return f"{_month_name(d1)} {d1.day}, {d1.year}"
    if d1.year == d2.year and d1.month == d2.month:
        return f"{_month_name(d1)} {d1.day}\u2013{d2.day}, {d1.year}"
    if d1.year == d2.year:
        return f"{_month_name(d1)} {d1.day} \u2013 {_month_name(d2)} {d2.day}, {d1.year}"
    return f"{_month_name(d1)} {d1.day}, {d1.year} \u2013 {_month_name(d2)} {d2.day}, {d2.year}"


def story_latest_iso(story: EnrichedBriefStory) -> str:
    """Return the latest ISO-8601 UTC timestamp for a story, or empty string."""
    dts = story_published_datetimes(story)
    return dts[-1].isoformat() if dts else ""


def story_iso_list(story: EnrichedBriefStory) -> str:
    """Return comma-separated earliest/latest ISO-8601 timestamps (deduplicated)."""
    dts = story_published_datetimes(story)
    if not dts:
        return ""
    first_iso = dts[0].isoformat()
    last_iso = dts[-1].isoformat()
    return last_iso if first_iso == last_iso else f"{first_iso},{last_iso}"


def source_date_label(published_at: str | None) -> str:
    """Format an individual source's publication timestamp as 'Mon D'."""
    dt = parse_iso_datetime(published_at)
    if dt is None:
        return ""
    return f"{_month_name(dt)} {dt.day}"


def register_date_filters(env: Environment) -> None:
    """Register story and source publication-date filters on a Jinja2 Environment."""
    env.filters["story_date_label"] = story_date_label
    env.filters["story_latest_iso"] = story_latest_iso
    env.filters["story_iso_list"] = story_iso_list
    env.filters["source_date_label"] = source_date_label
