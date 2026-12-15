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
    def __init__(
        self,
        pass1_core_out: Pass1ExtractionOutput,
        pass2_out: Pass2SynthesisOutput,
        pass1_dedicated_out: Pass1ExtractionOutput | None = None,
    ) -> None:
        self.calls: list[dict[str, object]] = []
        self._pass1_core = pass1_core_out
        self._pass1_dedicated = pass1_dedicated_out or Pass1ExtractionOutput(stories=[])
        self._pass2 = pass2_out

    def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        schema = getattr(config, "response_schema", None)
        sys_inst = str(getattr(config, "system_instruction", ""))
        if schema is Pass1ExtractionOutput:
            out = (
                self._pass1_dedicated
                if "NO CROSS-DOMAIN RECLASSIFICATION" in sys_inst
                else self._pass1_core
            )
            return SimpleNamespace(parsed=out, text=out.model_dump_json())
        if schema is Pass2SynthesisOutput:
            return SimpleNamespace(parsed=self._pass2, text=self._pass2.model_dump_json())
        raise AssertionError(f"Unexpected schema: {schema}")


def test_gemini_analyzer_runs_two_passes_and_preserves_verified_urls() -> None:
    config = load_brief_config()
    isolated_ids = {d.id for d in config.domains if d.section_type != "news"}
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles, isolated_domain_ids=isolated_ids)

    first_cluster = next(c for c in clusters if c.is_corroborated and c.domain_id not in isolated_ids)
    second_cluster = next(c for c in clusters if not c.is_corroborated and c.domain_id not in isolated_ids)
    blog_cluster = next(c for c in clusters if c.domain_id == "frontier_labs_tech_blogs")

    pass1_core = Pass1ExtractionOutput(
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
    pass1_dedicated = Pass1ExtractionOutput(
        stories=[
            ExtractedFactStory(
                cluster_id=blog_cluster.cluster_id,
                # Attempted cross-domain drift -> must remain locked to frontier_labs_tech_blogs!
                domain_id="ai_cloud_compute",
                neutral_headline="AWS First-Party Blog Post",
                key_facts=["AWS stated preview availability.", "Pricing listed at $0.08 per 1,000 records."],
                detailed_analysis=[
                    "Paragraph 1 describes the AWS blog product preview announcement.",
                    "Paragraph 2 summarizes AWS pricing and Bedrock Agents mechanics.",
                    "Paragraph 3 evaluates enterprise cloud procurement context.",
                ],
                strategic_implication="Benchmark AWS tooling against multi-cloud FinOps stacks.",
                impact="MEDIUM",
                verification_status="SINGLE_SOURCE",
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
            DomainTakeaway(domain_id="frontier_labs_tech_blogs", bottom_line="Vendor FinOps pitch."),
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

    fake_models = _FakeGeminiModels(pass1_core, pass2_out, pass1_dedicated)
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

    # 2 Pass 1 batches (Core + Dedicated) + 1 Pass 2 synthesis
    assert len(fake_models.calls) == 3
    assert fake_models.calls[0]["model"] == "gemini-2.5-flash"
    assert fake_models.calls[1]["model"] == "gemini-2.5-flash"
    assert fake_models.calls[2]["model"] == "gemini-2.5-pro"

    assert '"ai_cloud_compute"' in str(fake_models.calls[0]["contents"])
    assert '"frontier_labs_tech_blogs"' not in str(fake_models.calls[0]["contents"])
    assert '"frontier_labs_tech_blogs"' in str(fake_models.calls[1]["contents"])
    assert '"ai_cloud_compute"' not in str(fake_models.calls[1]["contents"])

    all_stories = [s for sec in brief.domain_sections for s in sec.stories]
    story_one = next(s for s in all_stories if s.cluster_id == first_cluster.cluster_id)
    story_two = next(s for s in all_stories if s.cluster_id == second_cluster.cluster_id)
    blog_story = next(s for s in all_stories if s.cluster_id == blog_cluster.cluster_id)

    # Corroboration and exact source URLs are deterministically grounded in clusters
    assert story_one.verification_status == "CORROBORATED"
    assert len(story_one.sources) >= 2
    assert story_two.verification_status == "SINGLE_SOURCE"
    assert len(story_two.sources) == 1
    # Isolated domain cannot be reclassified out
    assert blog_story.domain_id == "frontier_labs_tech_blogs"


def test_demo_analyzer_produces_complete_ten_domain_brief() -> None:
    config = load_brief_config()
    isolated_ids = {d.id for d in config.domains if d.section_type != "news"}
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles, isolated_domain_ids=isolated_ids)

    brief = DemoBriefAnalyzer().analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date="2026-12-06",
    )

    assert len(brief.domain_sections) == 10
    section_types = {sec.domain_id: sec.section_type for sec in brief.domain_sections}
    assert section_types["frontier_labs_tech_blogs"] == "first_party_blog"
    assert section_types["nyc_news"] == "dedicated_topic"
    assert section_types["toronto_news"] == "dedicated_topic"
    assert section_types["palo_alto_networks_news"] == "dedicated_topic"
    assert section_types["ai_cloud_compute"] == "news"
    assert len(brief.executive_snapshot) >= 3
    assert len(brief.cross_domain_connections) >= 3
    assert brief.metadata.corroborated_story_count == 4
    assert brief.metadata.total_stories_published == 15


def test_gemini_analyzer_reclassifies_domain_and_includes_rigor_prompts() -> None:
    config = load_brief_config()
    isolated_ids = {d.id for d in config.domains if d.section_type != "news"}
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles, isolated_domain_ids=isolated_ids)

    geo_cluster = next(c for c in clusters if c.domain_id == "geopolitics_trade_regulation")
    ai_cluster = next(c for c in clusters if c.domain_id == "ai_cloud_compute")
    panw_cluster = next(c for c in clusters if c.domain_id == "palo_alto_networks_news")

    pass1_core = Pass1ExtractionOutput(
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
                # Attempting to reclassify news -> isolated domain OR nonexistent must fall back safely
                domain_id="frontier_labs_tech_blogs",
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
    pass1_dedicated = Pass1ExtractionOutput(
        stories=[
            ExtractedFactStory(
                cluster_id=panw_cluster.cluster_id,
                domain_id="palo_alto_networks_news",
                neutral_headline="Palo Alto Networks Deep Dive Story",
                key_facts=["PANW fact 1.", "PANW fact 2."],
                detailed_analysis=[
                    "Paragraph 1 covers PANW Prisma AIRS release details.",
                    "Paragraph 2 explains CyberArk non-human identity integration.",
                    "Paragraph 3 evaluates enterprise security roadmap impact.",
                ],
                strategic_implication="Evaluate PANW AI runtime controls.",
                impact="HIGH",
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
            DomainTakeaway(domain_id="palo_alto_networks_news", bottom_line="AI runtime security focus."),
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

    fake_models = _FakeGeminiModels(pass1_core, pass2_out, pass1_dedicated)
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
    assert sections_by_id["palo_alto_networks_news"].section_type == "dedicated_topic"
    assert brief.macro_snapshot == sample_macro

    pass1_core_call = fake_models.calls[0]
    pass1_ded_call = fake_models.calls[1]
    pass2_call = fake_models.calls[2]
    assert "CONFIGURED DOMAINS:" in str(pass1_core_call["contents"])
    assert "OVERRIDE FEED DRIFT" in str(pass1_core_call["config"].system_instruction)
    assert "NO CROSS-DOMAIN RECLASSIFICATION" in str(pass1_ded_call["config"].system_instruction)
    assert "MACRO & MARKET CONTEXT" in str(pass2_call["contents"])
    assert "4.88%" in str(pass2_call["contents"])
    assert '"domain_name": "Macroeconomics, Markets & M&A"' in str(pass2_call["contents"])
    assert "STRICTLY preserve attribution" in str(pass2_call["config"].system_instruction)
    assert "QUALITY OVER QUOTA" in str(pass2_call["config"].system_instruction)
    assert "EXACT DOMAIN ACCURACY" in str(pass2_call["config"].system_instruction)


