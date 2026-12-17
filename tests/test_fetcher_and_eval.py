"""Tests for full-article HTML extraction and automated brief quality evaluation."""

from __future__ import annotations

import httpx

from news_brief.agent.demo_analyzer import DemoBriefAnalyzer
from news_brief.config import load_brief_config
from news_brief.eval.evaluator import evaluate_brief, format_eval_markdown
from news_brief.models import RawArticle, StoryCluster
from news_brief.pipeline.dedup import cluster_articles
from news_brief.pipeline.fetcher import enrich_clusters_with_full_text, extract_readable_text
from news_brief.sources.base import ingest_articles


def test_extract_readable_text_strips_nav_scripts_and_boilerplate() -> None:
    html = """
    <html>
      <head><script>console.log("ignore me");</script><style>p { color: red; }</style></head>
      <body>
        <nav><p>Home Markets Tech Politics Subscribe now for exclusive stories and alerts</p></nav>
        <article>
          <p>Cloud infrastructure capital expenditure rose 31 percent year-over-year across major US providers according to quarterly filings.</p>
          <p>Utility regulators confirmed 1.8 gigawatts of long-term firm power contracts signed at $78 per megawatt-hour through 2041.</p>
          <p>Subscribe to continue reading our premium newsletter and exclusive market alerts today.</p>
          <p>Foundry executives noted advanced packaging lead times reached 34 weeks as utilization hit 98 percent across primary facilities.</p>
        </article>
        <footer><p>All rights reserved 2026 Example News Corporation Privacy Policy and Cookie Policy</p></footer>
      </body>
    </html>
    """
    extracted = extract_readable_text(html)
    assert "Cloud infrastructure capital expenditure rose 31 percent" in extracted
    assert "Utility regulators confirmed 1.8 gigawatts" in extracted
    assert "advanced packaging lead times reached 34 weeks" in extracted
    assert "console.log" not in extracted
    assert "Home Markets Tech" not in extracted
    assert "Subscribe to continue" not in extracted
    assert "All rights reserved" not in extracted


def test_enrich_clusters_with_full_text_populates_content_and_handles_403() -> None:
    article_ok = RawArticle(
        title="Grid Bill Advances",
        description="Short RSS snippet.",
        url="https://news.example.com/grid-bill",
        source_name="Example Wire",
        domain_id="us_international_politics",
        domain_name="US & International Politics",
        provider="rss",
    )
    article_blocked = RawArticle(
        title="Paywalled Story",
        description="Keep this fallback snippet.",
        url="https://paywall.example.com/story",
        source_name="Paywall Daily",
        domain_id="us_international_politics",
        domain_name="US & International Politics",
        provider="rss",
    )
    clusters = [
        StoryCluster(
            cluster_id="pol_01",
            domain_id="us_international_politics",
            domain_name="US & International Politics",
            canonical_title="Grid Bill Advances",
            articles=[article_ok, article_blocked],
        )
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if "paywall" in str(request.url):
            return httpx.Response(403, text="Forbidden")
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=(
                "<article>"
                "<p>The Senate Energy Committee advanced bipartisan permitting legislation by a 17-4 vote on Tuesday afternoon.</p>"
                "<p>The measure caps federal environmental reviews for 345kV interstate transmission lines at 24 months and unlocks $11B in loan guarantees.</p>"
                "<p>Utility operators and cloud infrastructure developers stated the timeline ceiling could accelerate regional interconnection queues.</p>"
                "</article>"
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    enriched = enrich_clusters_with_full_text(clusters, client=client)

    assert enriched == 1
    assert "17-4 vote" in article_ok.content
    assert "$11B in loan guarantees" in article_ok.content
    assert article_blocked.content == ""


def test_enrich_clusters_skips_podcast_articles() -> None:
    podcast_article = RawArticle(
        title="Tech Brew Ride Home: Cloud Inference",
        description="Episode notes",
        content="Show: Tech Brew Ride Home\n\nDetailed transcript digest.",
        url="https://cdn.example.com/ridehome.mp3",
        source_name="Tech Brew Ride Home",
        domain_id="news_podcasts",
        domain_name="News Podcasts",
        provider="podcast",
    )
    cluster = StoryCluster(
        cluster_id="pod_01",
        domain_id="news_podcasts",
        domain_name="News Podcasts",
        canonical_title=podcast_article.title,
        articles=[podcast_article],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Should not scrape podcast URL: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    enriched = enrich_clusters_with_full_text([cluster], client=client)

    assert enriched == 0
    assert podcast_article.content == "Show: Tech Brew Ride Home\n\nDetailed transcript digest."


def test_evaluate_brief_passes_clean_deep_brief_and_flags_biased_terms() -> None:
    config = load_brief_config()
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles)
    brief = DemoBriefAnalyzer().analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date="2026-12-06",
    )

    report = evaluate_brief(brief, config)
    assert report.overall_status == "PASS"
    assert report.avg_paragraphs_per_story == 3.0
    assert report.bias_terms_detected == []
    md = format_eval_markdown(report)
    assert "Daily Brief Quality Scorecard" in md
    assert "PASS" in md

    # Inject a loaded term and verify the evaluator catches it
    brief.domain_sections[0].stories[0].detailed_analysis[0] += " Critics slammed the shocking move."
    flagged = evaluate_brief(brief, config)
    assert flagged.overall_status == "WARN"
    assert set(flagged.bias_terms_detected) == {"shocking", "slammed"}


def test_llm_judge_falls_back_to_secondary_model_on_503() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    from news_brief.eval.evaluator import LLMJudgeScore, _run_llm_judge

    config = load_brief_config()
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles)
    brief = DemoBriefAnalyzer().analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date="2026-12-16",
    )

    attempted_models: list[str] = []
    expected_score = LLMJudgeScore(
        factual_neutrality=5,
        depth_and_specificity=4,
        strategic_synthesis=4,
        actionability=5,
        top_strengths=["Verified multi-source metrics preserved."],
        improvement_suggestions=["Expand full-text fetch depth on utility filings."],
    )

    class _FakeJudgeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
            attempted_models.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("503 UNAVAILABLE. The service is currently unavailable.")
            return SimpleNamespace(parsed=expected_score, text=expected_score.model_dump_json())

    fake_client = SimpleNamespace(models=_FakeJudgeModels())
    with patch("news_brief.eval.evaluator.genai.Client", return_value=fake_client):
        result = _run_llm_judge(
            brief,
            api_key="test-key",
            model="gemini-4-hydrogen",
            fallback_models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        )

    assert result == expected_score
    assert attempted_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]

