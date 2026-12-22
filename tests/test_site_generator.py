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

    assert res2.search_index.exists()
    search_entries = json.loads(res2.search_index.read_text(encoding="utf-8"))
    assert {"2026-12-13", "2026-12-12"} <= {e["brief_date"] for e in search_entries}
    sample = search_entries[0]
    for key in (
        "brief_date",
        "cluster_id",
        "domain_id",
        "domain_name",
        "short_label",
        "impact",
        "headline",
        "key_facts",
        "implication",
        "sources",
    ):
        assert key in sample

    assert 'data-search-index="data/search_index.json"' in index_html
    assert 'data-briefs-prefix="briefs/"' in index_html
    assert 'id="filterUnread"' in index_html
    assert 'id="filterSaved"' in index_html
    assert "data-toggle-save=" in index_html
    assert 'id="story-' in index_html
    assert 'id="searchOpenBtn"' in index_html
    assert 'id="searchModal"' in index_html

    assert 'data-search-index="../data/search_index.json"' in day1_html
    assert 'data-briefs-prefix=""' in day1_html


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
    assert "Section Bottom Lines" in html
    assert "SECTION BOTTOM LINES:" in plain
    for section in brief.domain_sections:
        assert section.bottom_line in plain
        assert f"{url}#domain-{section.domain_id}" in html
        assert f"{url}#domain-{section.domain_id}" in plain

    html_no_web = renderer.render_email_html(brief, "Executive_Daily_Brief_2026-12-13.pdf", web_url=None)
    plain_no_web = renderer.render_email_plain(brief, "Executive_Daily_Brief_2026-12-13.pdf", web_url=None)
    assert "Section Bottom Lines" in html_no_web
    assert "#domain-" not in html_no_web
    assert "SECTION BOTTOM LINES:" in plain_no_web
    assert "#domain-" not in plain_no_web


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
    assert "Key Takeaways &amp; Concrete Points" in html
    assert "overflow-y: auto" in html


def test_daily_brief_ignores_legacy_macro_snapshot_and_omits_macro_strip() -> None:
    import json

    from news_brief.models import DailyBrief

    brief = _demo_brief("2026-12-14")
    payload = json.loads(brief.model_dump_json())
    payload["macro_snapshot"] = [
        {
            "label": "10Y Treasury",
            "category": "macro",
            "value": "4.88%",
            "change": "+5 bps",
            "as_of": "2026-12-11",
            "source": "FRED",
        }
    ]

    restored = DailyBrief.model_validate_json(json.dumps(payload))
    html = SiteGenerator().render_web_html(restored, archive_entries=[])
    assert '<section class="macro-strip"' not in html
    assert "Macro &amp; Market Pulse" not in html


def test_date_utils_formatting_and_web_story_dates() -> None:
    from news_brief.models import EnrichedBriefStory, SourceCitation
    from news_brief.render.date_utils import source_date_label, story_date_label, story_iso_list

    def _story_with_dates(dates: list[str | None]) -> EnrichedBriefStory:
        return EnrichedBriefStory(
            cluster_id="c1",
            domain_id="ai_cloud_compute",
            neutral_headline="Sample Story",
            key_facts=["Fact 1.", "Fact 2."],
            detailed_analysis=["Para 1.", "Para 2.", "Para 3."],
            strategic_implication="Implication.",
            impact="MEDIUM",
            verification_status="CORROBORATED" if len(dates) > 1 else "SINGLE_SOURCE",
            sources=[
                SourceCitation(name=f"Source {i}", url=f"https://example.com/{i}", published_at=dt)
                for i, dt in enumerate(dates)
            ],
        )

    assert story_date_label(_story_with_dates(["2026-12-15T14:30:00Z"])) == "Dec 15, 2026"
    assert (
        story_date_label(_story_with_dates(["2026-12-13T10:00:00+00:00", "2026-12-14T18:00:00Z"]))
        == "Dec 13\u201314, 2026"
    )
    assert (
        story_date_label(_story_with_dates(["2026-11-30T22:00:00+00:00", "2026-12-01T08:00:00+00:00"]))
        == "Nov 30 \u2013 Dec 1, 2026"
    )
    assert (
        story_date_label(_story_with_dates(["2026-12-31T20:00:00+00:00", "2027-01-01T09:00:00+00:00"]))
        == "Dec 31, 2026 \u2013 Jan 1, 2027"
    )
    assert story_date_label(_story_with_dates([None, ""])) == ""
    assert story_iso_list(_story_with_dates(["2026-12-14T10:00:00Z", "2026-12-13T08:00:00Z"])) == (
        "2026-12-13T08:00:00+00:00,2026-12-14T10:00:00+00:00"
    )
    assert source_date_label("2026-12-05T12:00:00Z") == "Dec 5"
    assert source_date_label(None) == ""

    brief = _demo_brief("2026-12-15")
    html = SiteGenerator().render_web_html(brief, archive_entries=[])
    assert 'class="story-date"' in html
    assert "data-pub-dates=" in html
    assert 'class="source-date"' in html
    assert "data-pub-date=" in html


def test_site_generator_ignores_podcast_cache_json(tmp_path: Path) -> None:
    site_dir = tmp_path / "site"
    data_dir = site_dir / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "podcast_cache.json").write_text('{"show::guid":{"story":{}}}', encoding="utf-8")

    brief = _demo_brief("2026-12-19")
    result = SiteGenerator().build_site(brief, site_dir=site_dir)
    assert result.total_archived_days == 1
    assert result.index_html.exists()


def test_site_generator_ignores_search_index_json(tmp_path: Path) -> None:
    site_dir = tmp_path / "site"
    data_dir = site_dir / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "search_index.json").write_text('[{"brief_date":"2026-12-01","headline":"Old"}]', encoding="utf-8")

    brief = _demo_brief("2026-12-20")
    result = SiteGenerator().build_site(brief, site_dir=site_dir)
    assert result.total_archived_days == 1
    rebuilt = json.loads(result.search_index.read_text(encoding="utf-8"))
    assert rebuilt and all(entry["brief_date"] == "2026-12-20" for entry in rebuilt)


def test_web_template_includes_private_gist_cloud_sync_controls(tmp_path: Path) -> None:
    site_dir = tmp_path / "site"
    brief = _demo_brief("2026-12-22")
    result = SiteGenerator().build_site(brief, site_dir=site_dir)
    html = result.index_html.read_text(encoding="utf-8")

    assert 'id="syncOpenBtn"' in html
    assert 'id="syncModal"' in html
    assert 'id="syncTokenInput"' in html
    assert "daily_brief_sync.json" in html
    assert "https://api.github.com" in html
    assert "strategic_brief_saved_removed_v1" in html





