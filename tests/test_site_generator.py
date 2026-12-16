"""Tests for static GitHub Pages site generation, multi-day archive persistence, and email CTA link."""

from __future__ import annotations

import json
from pathlib import Path

from news_brief.agent.demo_analyzer import DemoBriefAnalyzer
from news_brief.config import load_brief_config
from news_brief.pipeline.dedup import cluster_articles
from news_brief.render.pdf_renderer import BriefRenderer
from news_brief.render.site_generator import SiteGenerator
from news_brief.sources.base import ingest_articles


def _demo_brief(brief_date: str):
    config = load_brief_config()
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles)
    return DemoBriefAnalyzer().analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date=brief_date,
    )


def test_site_generator_builds_responsive_pages_and_persists_multi_day_archive(tmp_path: Path) -> None:
    site_dir = tmp_path / "site"
    pdf_day1 = tmp_path / "day1.pdf"
    pdf_day2 = tmp_path / "day2.pdf"
    pdf_day1.write_bytes(b"%PDF-1.7\nday1")
    pdf_day2.write_bytes(b"%PDF-1.7\nday2")

    gen = SiteGenerator()

    res1 = gen.build_site(_demo_brief("2026-12-12"), site_dir=site_dir, pdf_path=pdf_day1)
    assert res1.total_archived_days == 1
    assert (site_dir / ".nojekyll").exists()
    assert res1.index_html.exists()
    assert res1.archive_html.exists()

    # Second day builds on top of the same site_dir and preserves day 1 in archive dropdown
    res2 = gen.build_site(_demo_brief("2026-12-13"), site_dir=site_dir, pdf_path=pdf_day2)
    assert res2.total_archived_days == 2

    index_html = res2.index_html.read_text(encoding="utf-8")
    assert 'name="robots" content="noindex, nofollow"' in index_html
    assert "2026-12-13" in index_html
    assert "briefs/2026-12-12.html" in index_html
    assert "briefs/Executive_Daily_Brief_2026-12-13.pdf" in index_html
    assert "Quick Skim" in index_html
    assert "High Impact" in index_html

    # Day 1 page is re-rendered so its archive selector also links forward to Day 2
    day1_html = (site_dir / "briefs" / "2026-12-12.html").read_text(encoding="utf-8")
    assert "2026-12-13.html" in day1_html
    assert "Executive_Daily_Brief_2026-12-12.pdf" in day1_html

    manifest = json.loads(res2.archive_manifest.read_text(encoding="utf-8"))
    assert [m["brief_date"] for m in manifest] == ["2026-12-13", "2026-12-12"]


def test_email_renderer_includes_read_online_button_and_pdf_backup() -> None:
    brief = _demo_brief("2026-12-13")
    renderer = BriefRenderer()
    url = "https://example-user.github.io/daily-news-brief-agent/"

    html = renderer.render_email_html(brief, "Executive_Daily_Brief_2026-12-13.pdf", web_url=url)
    plain = renderer.render_email_plain(brief, "Executive_Daily_Brief_2026-12-13.pdf", web_url=url)

    assert "Read Today's Brief Online" in html
    assert url in html
    assert "Executive_Daily_Brief_2026-12-13.pdf" in html
    assert f"Read Today's Brief Online: {url}" in plain


def test_web_template_nests_persistent_mobile_categories_in_sticky_topbar() -> None:
    brief = _demo_brief("2026-12-13")
    html = SiteGenerator().render_web_html(brief, archive_entries=[])

    topbar_start = html.index('<header class="topbar" id="topbar">')
    topbar_end = html.index("</header>", topbar_start)
    mobile_nav_start = html.index('<nav class="mobile-jump" id="mobileJump"')
    mobile_nav_end = html.index("</nav>", mobile_nav_start)

    assert topbar_start < mobile_nav_start < mobile_nav_end < topbar_end
    assert "scroll-padding-top: calc(var(--topbar-height" in html
    assert ".mobile-jump a.is-active" in html
    assert "--topbar-height" in html
    assert "mobileJump" in html

    assert len(brief.domain_sections) == 11
    mobile_nav_html = html[mobile_nav_start:mobile_nav_end]
    toc_start = html.index('<aside class="toc-rail"')
    toc_end = html.index("</aside>", toc_start)
    toc_html = html[toc_start:toc_end]

    assert 'href="#snapshot"' in mobile_nav_html
    assert 'href="#connections"' in mobile_nav_html
    for section in brief.domain_sections:
        assert f'href="#domain-{section.domain_id}"' in mobile_nav_html
        assert f'href="#domain-{section.domain_id}"' in toc_html
    if brief.watchlist:
        assert 'href="#watchlist"' in mobile_nav_html

    assert "First-Party Lab / Vendor Blogs" in html
    assert "First-Party Post" in html
    assert "Podcast Episode Digests" in html
    assert "Podcast Digest" in html
    assert "overflow-y: auto" in html


def test_web_template_renders_macro_snapshot_conditionally() -> None:
    from news_brief.models import MacroMarketIndicator

    brief = _demo_brief("2026-12-14")
    html_empty = SiteGenerator().render_web_html(brief, archive_entries=[])
    assert '<section class="macro-strip"' not in html_empty

    brief.macro_snapshot = [
        MacroMarketIndicator(
            label="10Y Treasury",
            category="macro",
            value="4.88%",
            change="+5 bps",
            as_of="2026-12-11",
            source="FRED",
        ),
        MacroMarketIndicator(
            label="NVIDIA",
            category="market",
            value="$123.62",
            change="-5.54%",
            as_of="2026-12-14",
            source="Yahoo Finance",
        ),
    ]
    html_with_macro = SiteGenerator().render_web_html(brief, archive_entries=[])
    assert '<section class="macro-strip"' in html_with_macro
    assert "Macro &amp; Market Pulse" in html_with_macro
    assert "10Y Treasury" in html_with_macro
    assert "4.88%" in html_with_macro
    assert "$123.62" in html_with_macro
    assert "is-neg" in html_with_macro


