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


def test_gemini_analyzer_reclassifies_domain_and_includes_rigor_prompts() -> None:
    config = load_brief_config()
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles)

    geo_cluster = next(c for c in clusters if c.domain_id == "geopolitics_trade_regulation")
    ai_cluster = next(c for c in clusters if c.domain_id == "ai_cloud_compute")

    pass1_out = Pass1ExtractionOutput(
        stories=[
            ExtractedFactStory(
                cluster_id=geo_cluster.cluster_id,
                # Reclassified by Pass 1 from geopolitics_trade_regulation -> macro_markets_ma
                domain_id="macro_markets_ma",
                neutral_headline="Reclassified Market Financing Story",
                key_facts=["Fact 1 with attribution.", "Fact 2 with metric."],
                detailed_analysis=[
                    "Paragraph 1 covers financing mechanics and exact figures.",
                    "Paragraph 2 explains debt-market context and credit pricing.",
                    "Paragraph 3 assesses tech capex implications.",
                ],
                strategic_implication="Re-benchmark WACC for leased data centers.",
                impact="HIGH",
                verification_status="SINGLE_SOURCE",
            ),
            ExtractedFactStory(
                cluster_id=ai_cluster.cluster_id,
                # Invalid domain_id -> must fall back safely to ai_cluster.domain_id
                domain_id="nonexistent_domain",
                neutral_headline="Fallback Domain Story",
                key_facts=["Fact 3 with attribution.", "Fact 4 with metric."],
                detailed_analysis=[
                    "Paragraph 1 covers cloud infrastructure commitments.",
                    "Paragraph 2 outlines power procurement mechanics.",
                    "Paragraph 3 discusses competitive cloud positioning.",
                ],
                strategic_implication="Lock in long-term baseload contracts.",
                impact="MEDIUM",
                verification_status="SINGLE_SOURCE",
            ),
        ]
    )
    pass2_out = Pass2SynthesisOutput(
        executive_snapshot=[
            "Fed Chair attributed rate moves to tech pricing.",
            "Cloud providers signed 1.8 GW power agreements.",
            "Financing spreads widened across neo-cloud operators.",
        ],
        cross_domain_connections=[
            CrossDomainConnection(
                title="Credit Tightening Meets Cloud Power Capex",
                connected_domains=[
                    "Macroeconomics, Markets & M&A",
                    "AI, Cloud & Compute Infrastructure",
                ],
                linked_headlines=[
                    "Reclassified Market Financing Story",
                    "Fallback Domain Story",
                ],
                synthesis="Higher debt costs tighten financing for power-intensive cloud builds.",
                strategist_takeaway="Stress-test colocation counterparties before lease signing.",
                time_horizon="NEAR-TERM (3-12M)",
            )
        ],
        domain_takeaways=[
            DomainTakeaway(domain_id="macro_markets_ma", bottom_line="Higher credit scrutiny."),
            DomainTakeaway(domain_id="ai_cloud_compute", bottom_line="Power procurement leads."),
        ],
        watchlist=[
            WatchlistItem(
                catalyst="Oracle Earnings",
                domain="Macroeconomics, Markets & M&A",
                expected_window="Next Monday",
                strategic_trigger="Check AI capex guidance.",
            ),
            WatchlistItem(
                catalyst="FERC Interconnection Order",
                domain="AI, Cloud & Compute Infrastructure",
                expected_window="Q1 2027",
                strategic_trigger="Re-baseline queue timelines.",
            ),
        ],
    )

    fake_models = _FakeGeminiModels(pass1_out, pass2_out)
    fake_client = SimpleNamespace(models=fake_models)
    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-hydrogen",
        synthesis_model="gemini-4-hydrogen",
        client=fake_client,  # type: ignore[arg-type]
    )

    from news_brief.models import MacroMarketIndicator

    sample_macro = [
        MacroMarketIndicator(
            label="10Y Treasury",
            category="macro",
            value="4.88%",
            change="+5 bps",
            as_of="2026-12-11",
            source="FRED",
        ),
        MacroMarketIndicator(
            label="PHLX Semi (SOX)",
            category="market",
            value="8,886.08",
            change="-1.18%",
            as_of="2026-12-14",
            source="Yahoo Finance",
        ),
    ]

    brief = analyzer.analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date="2026-12-14",
        macro_snapshot=sample_macro,
    )

    sections_by_id = {sec.domain_id: sec for sec in brief.domain_sections}
    assert "geopolitics_trade_regulation" not in sections_by_id
    assert sections_by_id["macro_markets_ma"].stories[0].neutral_headline == "Reclassified Market Financing Story"
    assert sections_by_id["macro_markets_ma"].stories[0].domain_id == "macro_markets_ma"
    assert sections_by_id["ai_cloud_compute"].stories[0].neutral_headline == "Fallback Domain Story"
    assert sections_by_id["ai_cloud_compute"].stories[0].domain_id == "ai_cloud_compute"
    assert brief.macro_snapshot == sample_macro

    pass1_call = fake_models.calls[0]
    pass2_call = fake_models.calls[1]
    assert "CONFIGURED DOMAINS:" in str(pass1_call["contents"])
    assert "OVERRIDE FEED DRIFT" in str(pass1_call["config"].system_instruction)
    assert "MACRO & MARKET CONTEXT" in str(pass2_call["contents"])
    assert "4.88%" in str(pass2_call["contents"])
    assert '"domain_name": "Macroeconomics, Markets & M&A"' in str(pass2_call["contents"])
    assert "STRICTLY preserve attribution" in str(pass2_call["config"].system_instruction)
    assert "QUALITY OVER QUOTA" in str(pass2_call["config"].system_instruction)
    assert "EXACT DOMAIN ACCURACY" in str(pass2_call["config"].system_instruction)


