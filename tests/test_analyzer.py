"""Tests for Gemini 2-pass analyzer (with mocked SDK client) and offline DemoBriefAnalyzer."""

from __future__ import annotations

from types import SimpleNamespace

from news_brief.agent.analyzer import GeminiBriefAnalyzer
from news_brief.agent.demo_analyzer import DemoBriefAnalyzer
from news_brief.config import load_brief_config
from news_brief.models import (
    CrossDomainConnection,
    DomainTakeaway,
    ExtractedFactStory,
    Pass1ExtractionOutput,
    Pass2SynthesisOutput,
    WatchlistItem,
)
from news_brief.pipeline.dedup import cluster_articles
from news_brief.sources.base import ingest_articles


class _FakeGeminiModels:
    def __init__(self, pass1_out: Pass1ExtractionOutput, pass2_out: Pass2SynthesisOutput) -> None:
        self.calls: list[dict[str, object]] = []
        self._pass1 = pass1_out
        self._pass2 = pass2_out

    def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        schema = getattr(config, "response_schema", None)
        if schema is Pass1ExtractionOutput:
            return SimpleNamespace(parsed=self._pass1, text=self._pass1.model_dump_json())
        if schema is Pass2SynthesisOutput:
            return SimpleNamespace(parsed=self._pass2, text=self._pass2.model_dump_json())
        raise AssertionError(f"Unexpected schema: {schema}")


def test_gemini_analyzer_runs_two_passes_and_preserves_verified_urls() -> None:
    config = load_brief_config()
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles)

    first_cluster = next(c for c in clusters if c.is_corroborated)
    second_cluster = next(c for c in clusters if not c.is_corroborated)

    pass1_out = Pass1ExtractionOutput(
        stories=[
            ExtractedFactStory(
                cluster_id=first_cluster.cluster_id,
                domain_id=first_cluster.domain_id,
                neutral_headline="Verified Story One",
                key_facts=["Fact A with concrete metric.", "Fact B with attribution."],
                detailed_analysis=[
                    "Paragraph 1 details core mechanics and verified metrics.",
                    "Paragraph 2 unpacks operational and financial background context.",
                    "Paragraph 3 assesses competitive and strategic outlook for tech leaders.",
                ],
                strategic_implication="Direct impact on 2027 capex posture.",
                impact="HIGH",
                # Deliberately wrong status from model to verify deterministic override!
                verification_status="SINGLE_SOURCE",
            ),
            ExtractedFactStory(
                cluster_id=second_cluster.cluster_id,
                domain_id=second_cluster.domain_id,
                neutral_headline="Verified Story Two",
                key_facts=["Fact C with concrete metric.", "Fact D with attribution."],
                detailed_analysis=[
                    "Paragraph 1 covers the primary regulatory announcement and scope.",
                    "Paragraph 2 explains compliance timelines and technical thresholds.",
                    "Paragraph 3 evaluates vendor readiness and enterprise GTM effects.",
                ],
                strategic_implication="Direct impact on cloud compliance.",
                impact="MEDIUM",
                verification_status="CORROBORATED",
            ),
        ]
    )
    pass2_out = Pass2SynthesisOutput(
        executive_snapshot=[
            "Bullet one summarizing shift.",
            "Bullet two summarizing shift.",
            "Bullet three summarizing shift.",
        ],
        cross_domain_connections=[
            CrossDomainConnection(
                title="Cross-Domain Linkage",
                connected_domains=[first_cluster.domain_name, second_cluster.domain_name],
                linked_headlines=["Verified Story One", "Verified Story Two"],
                synthesis="These two developments compound capital and compliance requirements.",
                strategist_takeaway="Coordinate infrastructure capex and compliance telemetry.",
                time_horizon="IMMEDIATE (0-3M)",
            )
        ],
        domain_takeaways=[
            DomainTakeaway(domain_id=first_cluster.domain_id, bottom_line="Net takeaway 1."),
            DomainTakeaway(domain_id=second_cluster.domain_id, bottom_line="Net takeaway 2."),
        ],
        watchlist=[
            WatchlistItem(
                catalyst="Rule Effective Date",
                domain=second_cluster.domain_name,
                expected_window="60 days",
                strategic_trigger="Audit reseller onboarding workflow.",
            ),
            WatchlistItem(
                catalyst="Senate Vote",
                domain=first_cluster.domain_name,
                expected_window="Next month",
                strategic_trigger="Re-baseline site interconnection schedule.",
            ),
        ],
    )

    fake_models = _FakeGeminiModels(pass1_out, pass2_out)
    fake_client = SimpleNamespace(models=fake_models)

    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake_client,  # type: ignore[arg-type]
    )

    brief = analyzer.analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date="2026-12-06",
    )

    assert len(fake_models.calls) == 2
    assert fake_models.calls[0]["model"] == "gemini-2.5-flash"
    assert fake_models.calls[1]["model"] == "gemini-2.5-pro"

    all_stories = [s for sec in brief.domain_sections for s in sec.stories]
    story_one = next(s for s in all_stories if s.cluster_id == first_cluster.cluster_id)
    story_two = next(s for s in all_stories if s.cluster_id == second_cluster.cluster_id)

    # Corroboration and exact source URLs are deterministically grounded in clusters
    assert story_one.verification_status == "CORROBORATED"
    assert len(story_one.sources) >= 2
    assert story_two.verification_status == "SINGLE_SOURCE"
    assert len(story_two.sources) == 1


def test_demo_analyzer_produces_complete_six_domain_brief() -> None:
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

    assert len(brief.domain_sections) == 6
    assert len(brief.executive_snapshot) >= 3
    assert len(brief.cross_domain_connections) >= 3
    assert brief.metadata.corroborated_story_count == 3
    assert brief.metadata.total_stories_published == 11
