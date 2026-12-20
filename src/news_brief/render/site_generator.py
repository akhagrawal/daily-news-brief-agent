"""Static web app generator for GitHub Pages with persistent multi-day archive."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from news_brief.models import DailyBrief
from news_brief.render.date_utils import register_date_filters

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


@dataclass
class ArchiveEntry:
    """One archived daily brief entry for navigation menus."""

    brief_date: str
    title: str
    stories_count: int
    href: str


@dataclass
class SiteBuildResult:
    """Paths created when building the static GitHub Pages site."""

    site_dir: Path
    index_html: Path
    archive_html: Path
    archive_manifest: Path
    search_index: Path
    total_archived_days: int


def estimate_read_minutes(brief: DailyBrief, *, words_per_minute: int = 230) -> int:
    """Estimate focused reading time in minutes."""
    parts = [
        *brief.executive_snapshot,
        *(c.synthesis for c in brief.cross_domain_connections),
        *(c.strategist_takeaway for c in brief.cross_domain_connections),
    ]
    for sec in brief.domain_sections:
        for story in sec.stories:
            parts.extend(
                [
                    story.neutral_headline,
                    *story.key_facts,
                    *story.detailed_analysis,
                    story.strategic_implication,
                ]
            )
    word_count = sum(len(p.split()) for p in parts)
    return max(1, round(word_count / words_per_minute))


class SiteGenerator:
    """Renders DailyBriefs into a responsive static web site with persistent date archive."""

    def __init__(self, templates_dir: Path | None = None) -> None:
        self._env = Environment(
            loader=FileSystemLoader(str(templates_dir or _TEMPLATES_DIR)),
            autoescape=select_autoescape(["html", "xml"]),
        )
        register_date_filters(self._env)

    def render_web_html(
        self,
        brief: DailyBrief,
        *,
        archive_entries: list[ArchiveEntry],
        home_href: str = "index.html",
        pdf_href: str | None = None,
        search_index_href: str = "data/search_index.json",
        briefs_prefix: str = "briefs/",
    ) -> str:
        """Render a single self-contained responsive HTML page for a DailyBrief."""
        template = self._env.get_template("web_brief.html")
        return template.render(
            brief=brief,
            archive_entries=archive_entries,
            home_href=home_href,
            pdf_href=pdf_href,
            search_index_href=search_index_href,
            briefs_prefix=briefs_prefix,
            read_minutes=estimate_read_minutes(brief),
        )

    def build_site(
        self,
        brief: DailyBrief,
        site_dir: Path | str,
        *,
        pdf_path: Path | None = None,
    ) -> SiteBuildResult:
        """Update the static site directory with today's brief and rebuild archive navigation."""
        root = Path(site_dir)
        briefs_dir = root / "briefs"
        data_dir = root / "data"
        briefs_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)

        # Ensure GitHub Pages serves static HTML cleanly without Jekyll processing
        (root / ".nojekyll").write_text("", encoding="utf-8")

        brief_date = brief.metadata.brief_date

        # Persist today's brief JSON + optional PDF copy in the archive
        today_json = data_dir / f"{brief_date}.json"
        today_json.write_text(brief.model_dump_json(indent=2), encoding="utf-8")

        pdf_filename: str | None = None
        if pdf_path is not None and pdf_path.exists():
            pdf_filename = f"Executive_Daily_Brief_{brief_date}.pdf"
            shutil.copy2(pdf_path, briefs_dir / pdf_filename)

        # Discover all archived briefs stored in site/data/YYYY-MM-DD.json (newest first)
        archived_briefs: list[DailyBrief] = []
        for json_file in sorted(data_dir.glob("*.json"), reverse=True):
            if json_file.name in ("archive.json", "podcast_cache.json", "search_index.json"):
                continue
            try:
                archived_briefs.append(
                    DailyBrief.model_validate_json(json_file.read_text(encoding="utf-8"))
                )
            except Exception:
                continue

        # Sort strictly by brief_date descending and deduplicate by date
        seen_dates: set[str] = set()
        ordered_briefs: list[DailyBrief] = []
        for b in sorted(archived_briefs, key=lambda x: x.metadata.brief_date, reverse=True):
            if b.metadata.brief_date not in seen_dates:
                seen_dates.add(b.metadata.brief_date)
                ordered_briefs.append(b)

        # Build navigation entries relative to root (index.html) and relative to briefs/
        root_entries = [
            ArchiveEntry(
                brief_date=b.metadata.brief_date,
                title=b.title,
                stories_count=b.metadata.total_stories_published,
                href=f"briefs/{b.metadata.brief_date}.html",
            )
            for b in ordered_briefs
        ]
        sub_entries = [
            ArchiveEntry(
                brief_date=b.metadata.brief_date,
                title=b.title,
                stories_count=b.metadata.total_stories_published,
                href=f"{b.metadata.brief_date}.html",
            )
            for b in ordered_briefs
        ]

        # Re-render every archived HTML page so its date switcher includes the newest brief
        for b in ordered_briefs:
            d = b.metadata.brief_date
            has_pdf = (briefs_dir / f"Executive_Daily_Brief_{d}.pdf").exists()
            page_html = self.render_web_html(
                b,
                archive_entries=sub_entries,
                home_href="../index.html",
                pdf_href=f"Executive_Daily_Brief_{d}.pdf" if has_pdf else None,
                search_index_href="../data/search_index.json",
                briefs_prefix="",
            )
            (briefs_dir / f"{d}.html").write_text(page_html, encoding="utf-8")

        # Render root index.html for the latest brief
        latest = ordered_briefs[0]
        latest_date = latest.metadata.brief_date
        latest_has_pdf = (briefs_dir / f"Executive_Daily_Brief_{latest_date}.pdf").exists()
        index_html_content = self.render_web_html(
            latest,
            archive_entries=root_entries,
            home_href="index.html",
            pdf_href=f"briefs/Executive_Daily_Brief_{latest_date}.pdf" if latest_has_pdf else None,
            search_index_href="data/search_index.json",
            briefs_prefix="briefs/",
        )
        index_path = root / "index.html"
        index_path.write_text(index_html_content, encoding="utf-8")

        # Write archive manifest JSON for tooling/inspection
        manifest_path = data_dir / "archive.json"
        manifest_payload = [
            {
                "brief_date": b.metadata.brief_date,
                "title": b.title,
                "stories_published": b.metadata.total_stories_published,
                "url": f"briefs/{b.metadata.brief_date}.html",
                "executive_snapshot": b.executive_snapshot,
            }
            for b in ordered_briefs
        ]
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        # Write compact cross-day search index across all archived stories (newest first)
        search_index_path = data_dir / "search_index.json"
        search_payload = [
            {
                "brief_date": b.metadata.brief_date,
                "cluster_id": story.cluster_id,
                "domain_id": section.domain_id,
                "domain_name": section.domain_name,
                "short_label": section.short_label,
                "section_type": section.section_type,
                "impact": story.impact,
                "headline": story.neutral_headline,
                "key_facts": story.key_facts,
                "implication": story.strategic_implication,
                "sources": [src.name for src in story.sources],
            }
            for b in ordered_briefs
            for section in b.domain_sections
            for story in section.stories
        ]
        search_index_path.write_text(
            json.dumps(search_payload, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )

        return SiteBuildResult(
            site_dir=root,
            index_html=index_path,
            archive_html=briefs_dir / f"{brief_date}.html",
            archive_manifest=manifest_path,
            search_index=search_index_path,
            total_archived_days=len(ordered_briefs),
        )
