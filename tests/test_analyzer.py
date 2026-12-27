"""Tests for Gemini 2-pass analyzer (with mocked SDK client) and offline DemoBriefAnalyzer."""

from __future__ import annotations

from types import SimpleNamespace

from news_brief.agent.analyzer import GeminiBriefAnalyzer, assemble_daily_brief
from news_brief.agent.demo_analyzer import DemoBriefAnalyzer
from news_brief.config import BriefConfig, DomainConfig, load_brief_config
from news_brief.models import (
    CrossDomainConnection,
    DomainTakeaway,
    ExtractedFactStory,
    Pass1ExtractionOutput,
    Pass2SynthesisOutput,
    RawArticle,
    StoryCluster,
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
            if "NO CROSS-DOMAIN RECLASSIFICATION" in sys_inst:
                out = self._pass1_dedicated
            else:
                out = Pass1ExtractionOutput(
                    stories=[s for s in self._pass1_core.stories if s.cluster_id in contents]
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

    # 3 Pass 1 batches (Core Tech + Core Macro/Policy + Dedicated) + 1 Pass 2 synthesis
    assert len(fake_models.calls) == 4
    assert fake_models.calls[0]["model"] == "gemini-2.5-flash"
    assert fake_models.calls[1]["model"] == "gemini-2.5-flash"
    assert fake_models.calls[2]["model"] == "gemini-2.5-flash"
    assert fake_models.calls[3]["model"] == "gemini-2.5-pro"

    assert '"ai_cloud_compute"' in str(fake_models.calls[0]["contents"])
    assert '"geopolitics_trade_regulation"' not in str(fake_models.calls[0]["contents"])
    assert '"frontier_labs_tech_blogs"' not in str(fake_models.calls[0]["contents"])
    assert '"geopolitics_trade_regulation"' in str(fake_models.calls[1]["contents"])
    assert '"ai_cloud_compute"' not in str(fake_models.calls[1]["contents"])
    assert '"frontier_labs_tech_blogs"' not in str(fake_models.calls[1]["contents"])
    assert '"frontier_labs_tech_blogs"' in str(fake_models.calls[2]["contents"])
    assert '"ai_cloud_compute"' not in str(fake_models.calls[2]["contents"])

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


def test_demo_analyzer_produces_complete_eleven_domain_brief() -> None:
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

    assert len(brief.domain_sections) == 11
    section_types = {sec.domain_id: sec.section_type for sec in brief.domain_sections}
    assert section_types["frontier_labs_tech_blogs"] == "first_party_blog"
    assert section_types["nyc_news"] == "dedicated_topic"
    assert section_types["toronto_news"] == "dedicated_topic"
    assert section_types["palo_alto_networks_news"] == "dedicated_topic"
    assert section_types["news_podcasts"] == "podcast"
    assert section_types["ai_cloud_compute"] == "news"
    assert len(brief.executive_snapshot) >= 3
    assert len(brief.cross_domain_connections) >= 3
    assert brief.metadata.corroborated_story_count == 4
    assert brief.metadata.total_stories_published == 17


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

    brief = analyzer.analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date="2026-12-14",
    )

    sections_by_id = {sec.domain_id: sec for sec in brief.domain_sections}
    assert "geopolitics_trade_regulation" not in sections_by_id
    assert sections_by_id["macro_markets_ma"].stories[0].neutral_headline == "Reclassified Market Financing Story"
    assert sections_by_id["macro_markets_ma"].stories[0].domain_id == "macro_markets_ma"
    assert sections_by_id["ai_cloud_compute"].stories[0].neutral_headline == "Fallback Domain Story"
    assert sections_by_id["ai_cloud_compute"].stories[0].domain_id == "ai_cloud_compute"
    assert sections_by_id["palo_alto_networks_news"].section_type == "dedicated_topic"

    pass1_core_batch1 = fake_models.calls[0]
    pass1_core_batch2 = fake_models.calls[1]
    pass1_ded_call = fake_models.calls[2]
    pass2_call = fake_models.calls[3]
    assert "CONFIGURED DOMAINS:" in str(pass1_core_batch1["contents"])
    assert "Brief Date: 2026-12-14 (UTC)" in str(pass1_core_batch1["contents"])
    assert '"min_stories"' in str(pass1_core_batch1["contents"])
    assert "exact `min_stories` floor and `max_stories` cap" in str(pass1_core_batch1["contents"])
    assert "OVERRIDE FEED DRIFT" in str(pass1_core_batch1["config"].system_instruction)
    assert "STRICT FRESHNESS" in str(pass1_core_batch1["config"].system_instruction)
    assert "CONFIGURED DOMAINS:" in str(pass1_core_batch2["contents"])
    assert "Brief Date: 2026-12-14 (UTC)" in str(pass1_core_batch2["contents"])
    assert "NO CROSS-DOMAIN RECLASSIFICATION" in str(pass1_ded_call["config"].system_instruction)
    assert "STRICT FRESHNESS" in str(pass1_ded_call["config"].system_instruction)
    assert "Brief Date: 2026-12-14 (UTC)" in str(pass1_ded_call["contents"])
    assert '"domain_name":"Macroeconomics, Markets & M&A"' in str(pass2_call["contents"])
    assert '"detailed_analysis"' not in str(pass2_call["contents"])
    assert "STRICTLY preserve attribution" in str(pass2_call["config"].system_instruction)
    assert "QUALITY OVER QUOTA" in str(pass2_call["config"].system_instruction)
    assert "EXACT DOMAIN ACCURACY" in str(pass2_call["config"].system_instruction)


def test_assemble_daily_brief_respects_per_domain_max_stories_override() -> None:
    core_domain = DomainConfig(
        id="ai_cloud_compute",
        name="AI, Cloud & Compute Infrastructure",
        short_label="AI & Cloud",
        section_type="news",
    )
    podcast_domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
    )
    config = BriefConfig(domains=[core_domain, podcast_domain])
    config.brief.max_stories_per_domain_in_brief = 3

    clusters: list[StoryCluster] = []
    stories: list[ExtractedFactStory] = []
    for dom in (core_domain, podcast_domain):
        for idx in range(1, 5):
            cid = f"{dom.id}_{idx}"
            art = RawArticle(
                title=f"{dom.short_label} Episode {idx}",
                url=f"https://example.com/{cid}",
                source_name=f"Source {idx}",
                domain_id=dom.id,
                domain_name=dom.name,
                provider="podcast" if dom.section_type == "podcast" else "rss",
            )
            clusters.append(
                StoryCluster(
                    cluster_id=cid,
                    domain_id=dom.id,
                    domain_name=dom.name,
                    canonical_title=art.title,
                    articles=[art],
                )
            )
            stories.append(
                ExtractedFactStory(
                    cluster_id=cid,
                    domain_id=dom.id,
                    neutral_headline=f"{dom.short_label} Headline {idx}",
                    key_facts=[f"Verified fact {idx}.", f"Second metric {idx}."],
                    detailed_analysis=[f"Paragraph 1 for {cid}.", f"Paragraph 2 for {cid}.", f"Paragraph 3 for {cid}."],
                    strategic_implication=f"Strategic takeaway {idx}.",
                    impact="MEDIUM",
                )
            )

    pass1 = Pass1ExtractionOutput(stories=stories)
    pass2 = Pass2SynthesisOutput(
        executive_snapshot=[
            "Core cap remains 3 while News Podcasts permits 4 episodes.",
            "Podcast section preserves single-source episodes independently.",
            "Story assembly ranks items by impact within per-domain caps.",
        ],
        cross_domain_connections=[
            CrossDomainConnection(
                title="Inference Economics",
                connected_domains=["AI, Cloud & Compute Infrastructure", "News Podcasts"],
                linked_headlines=["AI & Cloud Headline 1", "Podcasts Headline 1"],
                synthesis="Podcast commentary mirrors enterprise AI infrastructure capex reporting.",
                strategist_takeaway="Align quarterly inference pricing assumptions.",
                time_horizon="IMMEDIATE (0-3M)",
            )
        ],
        domain_takeaways=[
            DomainTakeaway(domain_id="ai_cloud_compute", bottom_line="Core infrastructure update."),
            DomainTakeaway(domain_id="news_podcasts", bottom_line="All four podcast episodes included."),
        ],
        watchlist=[
            WatchlistItem(
                catalyst="Quarterly Inference Pricing Review",
                domain="AI, Cloud & Compute Infrastructure",
                expected_window="30 days",
                strategic_trigger="Benchmark unit token cost against episode guidance.",
            ),
            WatchlistItem(
                catalyst="Podcast Episode Coverage Cadence Check",
                domain="News Podcasts",
                expected_window="Weekly",
                strategic_trigger="Verify all four configured shows maintain transcript extraction parity.",
            ),
        ],
    )

    brief = assemble_daily_brief(
        config=config,
        clusters=clusters,
        pass1=pass1,
        pass2=pass2,
        total_articles_ingested=8,
        sources_used=["RSS", "Podcast RSS & Transcripts"],
        models_used=["test-model"],
        mode="demo",
        brief_date="2026-12-16",
    )

    sections = {s.domain_id: s for s in brief.domain_sections}
    assert len(sections["ai_cloud_compute"].stories) == 3
    assert len(sections["news_podcasts"].stories) == 4
    assert sections["news_podcasts"].section_type == "podcast"
    assert brief.metadata.total_stories_published == 7


def _minimal_core_pass_outputs(config: BriefConfig) -> tuple[list[StoryCluster], Pass1ExtractionOutput, Pass2SynthesisOutput]:
    isolated_ids = {d.id for d in config.domains if d.section_type != "news"}
    articles, _ = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles, isolated_domain_ids=isolated_ids)
    core_cluster = next(c for c in clusters if c.domain_id == "ai_cloud_compute")

    pass1_out = Pass1ExtractionOutput(
        stories=[
            ExtractedFactStory(
                cluster_id=core_cluster.cluster_id,
                domain_id=core_cluster.domain_id,
                neutral_headline="Verified Inference Capex Update",
                key_facts=["Metric A rose 18% year-over-year.", "Source confirmed quarterly schedule."],
                detailed_analysis=[
                    "Paragraph 1 covers primary metrics and direct reporting.",
                    "Paragraph 2 adds infrastructure and power capacity background.",
                    "Paragraph 3 outlines operational outlook for technology buyers.",
                ],
                strategic_implication="Review quarterly GPU procurement assumptions.",
                impact="HIGH",
            )
        ]
    )
    pass2_out = Pass2SynthesisOutput(
        executive_snapshot=[
            "Cloud capital expenditure remained focused on inference scaling.",
            "Grid interconnection lead times stayed elevated across key hubs.",
            "Enterprise buyers prioritized unit latency and cost telemetry.",
        ],
        cross_domain_connections=[
            CrossDomainConnection(
                title="Inference Power Coordination",
                connected_domains=[core_cluster.domain_name, "Energy, Utilities & Infrastructure"],
                linked_headlines=[
                    "Verified Inference Capex Update",
                    "Grid Substation Delivery Update",
                ],
                synthesis="Compute rollouts remain closely coupled to substation delivery schedules.",
                strategist_takeaway="Pair cluster sizing with contracted utility timelines.",
                time_horizon="IMMEDIATE (0-3M)",
            )
        ],
        domain_takeaways=[
            DomainTakeaway(domain_id=core_cluster.domain_id, bottom_line="Inference scaling continues."),
        ],
        watchlist=[
            WatchlistItem(
                catalyst="Quarterly Capex Guidance",
                domain=core_cluster.domain_name,
                expected_window="30 days",
                strategic_trigger="Compare server deployment cadence against utility commitments.",
            ),
            WatchlistItem(
                catalyst="Interconnection Queue Update",
                domain=core_cluster.domain_name,
                expected_window="45 days",
                strategic_trigger="Monitor regional transmission approval milestones.",
            ),
        ],
    )
    return [core_cluster], pass1_out, pass2_out


def test_gemini_analyzer_retries_503_with_backoff_and_falls_back_to_38_flash() -> None:
    from unittest.mock import patch

    from google.genai import types

    config = load_brief_config()
    clusters, pass1_out, pass2_out = _minimal_core_pass_outputs(config)
    attempted_models: list[str] = []
    thinking_configs: list[tuple[str, object]] = []

    class _Retrying503Models:
        def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
            attempted_models.append(model)
            thinking_configs.append((model, getattr(config, "thinking_config", None)))
            if model == "gemini-4-hydrogen":
                raise RuntimeError("503 UNAVAILABLE. The service is currently unavailable.")
            schema = getattr(config, "response_schema", None)
            if schema is Pass1ExtractionOutput:
                return SimpleNamespace(parsed=pass1_out, text=pass1_out.model_dump_json())
            if schema is Pass2SynthesisOutput:
                return SimpleNamespace(parsed=pass2_out, text=pass2_out.model_dump_json())
            raise AssertionError(f"Unexpected schema: {schema}")

    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-hydrogen",
        synthesis_model="gemini-4-hydrogen",
        fallback_models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        max_retries=3,
        retry_base_wait_seconds=15.0,
        client=SimpleNamespace(models=_Retrying503Models()),  # type: ignore[arg-type]
    )

    with patch("news_brief.agent.analyzer.time.sleep") as mock_sleep:
        brief = analyzer.analyze(
            config=config,
            clusters=clusters,
            total_articles_ingested=len(clusters[0].articles),
            sources_used=["RSS"],
            brief_date="2026-12-16",
        )

    assert [call.args[0] for call in mock_sleep.call_args_list] == [15.0, 30.0]
    assert attempted_models == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
    ]
    assert len(thinking_configs) == 5
    assert all(
        cfg is not None and cfg.thinking_level == types.ThinkingLevel.LOW
        for _, cfg in thinking_configs[:-1]
    )
    assert thinking_configs[-1][1] is not None
    assert thinking_configs[-1][1].thinking_level == types.ThinkingLevel.MEDIUM
    assert brief.metadata.models_used == ["gemini-3.8-flash"]


def test_gemini_analyzer_fails_over_immediately_on_daily_quota_and_404() -> None:
    from unittest.mock import patch

    config = load_brief_config()
    clusters, pass1_out, pass2_out = _minimal_core_pass_outputs(config)
    attempted_models: list[str] = []
    thinking_configs: list[tuple[str, object]] = []

    class _FastFailoverModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
            attempted_models.append(model)
            thinking_configs.append((model, getattr(config, "thinking_config", None)))
            if model == "gemini-4-hydrogen":
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
                    "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
                    "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                )
            if model == "gemini-3.8-flash":
                raise RuntimeError("404 NOT_FOUND. models/gemini-3.8-flash is not found")
            schema = getattr(config, "response_schema", None)
            if schema is Pass1ExtractionOutput:
                return SimpleNamespace(parsed=pass1_out, text=pass1_out.model_dump_json())
            if schema is Pass2SynthesisOutput:
                return SimpleNamespace(parsed=pass2_out, text=pass2_out.model_dump_json())
            raise AssertionError(f"Unexpected schema: {schema}")

    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-hydrogen",
        synthesis_model="gemini-4-hydrogen",
        fallback_models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        max_retries=3,
        retry_base_wait_seconds=15.0,
        client=SimpleNamespace(models=_FastFailoverModels()),  # type: ignore[arg-type]
    )

    with patch("news_brief.agent.analyzer.time.sleep") as mock_sleep:
        brief = analyzer.analyze(
            config=config,
            clusters=clusters,
            total_articles_ingested=len(clusters[0].articles),
            sources_used=["RSS"],
            brief_date="2026-12-16",
        )

    mock_sleep.assert_not_called()
    assert attempted_models == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert [cfg for model, cfg in thinking_configs if model == "gemini-3.5-flash-lite"] == [
        None,
        None,
    ]
    assert brief.metadata.models_used == ["gemini-3.5-flash-lite"]


def test_gemini_analyzer_fails_over_immediately_on_504_deadline_exceeded() -> None:
    from unittest.mock import patch

    config = load_brief_config()
    clusters, pass1_out, pass2_out = _minimal_core_pass_outputs(config)
    attempted_models: list[str] = []

    class _Timeout504Models:
        def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
            attempted_models.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("504 DEADLINE_EXCEEDED. Deadline expired before operation could complete.")
            schema = getattr(config, "response_schema", None)
            if schema is Pass1ExtractionOutput:
                return SimpleNamespace(parsed=pass1_out, text=pass1_out.model_dump_json())
            if schema is Pass2SynthesisOutput:
                return SimpleNamespace(parsed=pass2_out, text=pass2_out.model_dump_json())
            raise AssertionError(f"Unexpected schema: {schema}")

    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-hydrogen",
        synthesis_model="gemini-4-hydrogen",
        fallback_models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        max_retries=2,
        retry_base_wait_seconds=12.0,
        client=SimpleNamespace(models=_Timeout504Models()),  # type: ignore[arg-type]
    )

    with patch("news_brief.agent.analyzer.time.sleep") as mock_sleep:
        brief = analyzer.analyze(
            config=config,
            clusters=clusters,
            total_articles_ingested=len(clusters[0].articles),
            sources_used=["RSS"],
            brief_date="2026-12-16",
        )

    mock_sleep.assert_not_called()
    assert attempted_models == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
    ]
    assert brief.metadata.models_used == ["gemini-3.8-flash"]


def test_pre_extracted_podcast_skips_pass1_dedicated_and_enters_pass2() -> None:
    from news_brief.models import PodcastStoryDraft

    config = load_brief_config()
    isolated_ids = {d.id for d in config.domains if d.section_type != "news"}
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles, isolated_domain_ids=isolated_ids)

    draft = PodcastStoryDraft(
        neutral_headline="Pre-Extracted Podcast Digest Headline",
        key_facts=["Host cited 12% margin expansion.", "Guest tracked Q1 launch date."],
        detailed_analysis=["Pod Para 1.", "Pod Para 2.", "Pod Para 3."],
        strategic_implication="Pre-extracted podcasts skip duplicate Pass 1 calls.",
        impact="HIGH",
    )
    pod_cluster = next(c for c in clusters if c.domain_id == "news_podcasts")
    pod_cluster.articles = [pod_cluster.articles[0].model_copy(update={"pre_extracted_story": draft})]
    # Keep only 1 core + 1 blog + 1 pre-extracted podcast cluster to verify both paths cleanly
    core_cluster = next(c for c in clusters if c.domain_id == "ai_cloud_compute")
    blog_cluster = next(c for c in clusters if c.domain_id == "frontier_labs_tech_blogs")
    subset = [core_cluster, blog_cluster, pod_cluster]

    pass1_core = Pass1ExtractionOutput(
        stories=[
            ExtractedFactStory(
                cluster_id=core_cluster.cluster_id,
                domain_id=core_cluster.domain_id,
                neutral_headline="Core Infra Headline",
                key_facts=["Core fact 1.", "Core fact 2."],
                detailed_analysis=["C1.", "C2.", "C3."],
                strategic_implication="Core implication.",
                impact="HIGH",
            )
        ]
    )
    pass1_ded = Pass1ExtractionOutput(
        stories=[
            ExtractedFactStory(
                cluster_id=blog_cluster.cluster_id,
                domain_id=blog_cluster.domain_id,
                neutral_headline="Lab Blog Headline",
                key_facts=["Blog fact 1.", "Blog fact 2."],
                detailed_analysis=["B1.", "B2.", "B3."],
                strategic_implication="Blog implication.",
                impact="MEDIUM",
            )
        ]
    )
    pass2_out = Pass2SynthesisOutput(
        executive_snapshot=["Point 1.", "Point 2.", "Point 3."],
        cross_domain_connections=[
            CrossDomainConnection(
                title="AI Infra & Podcast Theme",
                connected_domains=["AI, Cloud & Compute Infrastructure", "News Podcasts"],
                linked_headlines=["Core Infra Headline", "Pre-Extracted Podcast Digest Headline"],
                synthesis="Podcast discussion mirrors core capex reporting.",
                strategist_takeaway="Coordinate capacity assumptions.",
                time_horizon="NEAR-TERM (3-12M)",
            )
        ],
        domain_takeaways=[
            DomainTakeaway(domain_id="ai_cloud_compute", bottom_line="Core bottom line."),
            DomainTakeaway(domain_id="frontier_labs_tech_blogs", bottom_line="Blog bottom line."),
            DomainTakeaway(domain_id="news_podcasts", bottom_line="Podcast bottom line."),
        ],
        watchlist=[
            WatchlistItem(
                catalyst="Capex Review",
                domain="AI, Cloud & Compute Infrastructure",
                expected_window="30 days",
                strategic_trigger="Check guidance.",
            ),
            WatchlistItem(
                catalyst="Podcast Follow-up",
                domain="News Podcasts",
                expected_window="Weekly",
                strategic_trigger="Track analyst consensus.",
            ),
        ],
    )

    fake_models = _FakeGeminiModels(pass1_core, pass2_out, pass1_ded)
    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-hydrogen",
        synthesis_model="gemini-4-hydrogen",
        client=SimpleNamespace(models=fake_models),  # type: ignore[arg-type]
    )
    brief = analyzer.analyze(
        config=config,
        clusters=subset,
        total_articles_ingested=3,
        sources_used=providers,
        brief_date="2026-12-19",
    )

    pass1_ded_contents = str(fake_models.calls[1]["contents"])
    pass2_contents = str(fake_models.calls[2]["contents"])
    assert "news_podcasts" not in pass1_ded_contents
    assert "frontier_labs_tech_blogs" in pass1_ded_contents
    assert "Pre-Extracted Podcast Digest Headline" in pass2_contents
    sections = {s.domain_id: s for s in brief.domain_sections}
    assert sections["news_podcasts"].stories[0].neutral_headline == "Pre-Extracted Podcast Digest Headline"
    assert sections["news_podcasts"].stories[0].detailed_analysis == ["Pod Para 1.", "Pod Para 2.", "Pod Para 3."]


def test_shared_demoted_models_and_compact_serialize_clusters() -> None:
    import json

    from news_brief.agent.analyzer import _serialize_clusters

    # Verify _serialize_clusters caps lead at 8000, secondary at 1400, and outputs compact JSON
    long_articles = [
        RawArticle(
            title=f"Title {i}",
            content="X" * 9500,
            url=f"https://example.com/{i}",
            source_name=f"Outlet {i}",
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="rss",
        )
        for i in range(4)
    ]
    cluster = StoryCluster(
        cluster_id="ai_cloud_compute_01",
        domain_id="ai_cloud_compute",
        domain_name="AI, Cloud & Compute Infrastructure",
        canonical_title="Title 0",
        articles=long_articles,
    )
    serialized = _serialize_clusters([cluster])
    assert "\n" not in serialized
    parsed = json.loads(serialized)
    assert len(parsed[0]["articles"]) == 3
    assert len(parsed[0]["articles"][0]["text"]) == 8000
    assert len(parsed[0]["articles"][1]["text"]) == 1400
    assert len(parsed[0]["articles"][2]["text"]) == 1400

    # Verify shared demoted_models from Stage 1 causes Pass 1 Core to skip demoted models immediately
    config = load_brief_config()
    clusters, pass1_out, pass2_out = _minimal_core_pass_outputs(config)
    attempted_models: list[str] = []

    class _TrackingModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> SimpleNamespace:
            attempted_models.append(model)
            schema = getattr(config, "response_schema", None)
            if schema is Pass1ExtractionOutput:
                return SimpleNamespace(parsed=pass1_out, text=pass1_out.model_dump_json())
            return SimpleNamespace(parsed=pass2_out, text=pass2_out.model_dump_json())

    shared_demoted = {"gemini-4-hydrogen", "gemini-3.8-flash"}
    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-hydrogen",
        synthesis_model="gemini-4-hydrogen",
        fallback_models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        demoted_models=shared_demoted,
        client=SimpleNamespace(models=_TrackingModels()),  # type: ignore[arg-type]
    )
    brief = analyzer.analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=1,
        sources_used=["RSS"],
        brief_date="2026-12-19",
    )
    assert attempted_models == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    assert brief.metadata.models_used == ["gemini-3.5-flash-lite"]


def test_pass1_core_splits_into_two_batches_and_bounds_min_stories_by_clusters() -> None:
    import json

    config = load_brief_config()
    counts = {
        "ai_cloud_compute": 3,
        "semiconductors_supply_chain": 1,
        "cybersecurity_enterprise": 2,
        "geopolitics_trade_regulation": 2,
        "macro_markets_ma": 2,
        "us_international_politics": 2,
    }
    domain_map = {d.id: d for d in config.domains}
    clusters: list[StoryCluster] = []
    pass1_stories: list[ExtractedFactStory] = []
    for dom_id, n in counts.items():
        dom_cfg = domain_map[dom_id]
        for idx in range(1, n + 1):
            cid = f"{dom_id}_{idx:02d}"
            clusters.append(
                StoryCluster(
                    cluster_id=cid,
                    domain_id=dom_id,
                    domain_name=dom_cfg.name,
                    canonical_title=f"{dom_cfg.short_label} Event {idx}",
                    articles=[
                        RawArticle(
                            title=f"{dom_cfg.short_label} Event {idx}",
                            content="Concrete factual report.",
                            url=f"https://example.com/{cid}",
                            source_name="Example Wire",
                            domain_id=dom_id,
                            domain_name=dom_cfg.name,
                            provider="rss",
                        )
                    ],
                )
            )
            pass1_stories.append(
                ExtractedFactStory(
                    cluster_id=cid,
                    domain_id=dom_id,
                    neutral_headline=f"{dom_cfg.short_label} Headline {idx}",
                    key_facts=["Fact 1.", "Fact 2."],
                    detailed_analysis=["P1.", "P2.", "P3."],
                    strategic_implication="Implication.",
                    impact="MEDIUM",
                )
            )

    pass2_out = Pass2SynthesisOutput(
        executive_snapshot=["S1.", "S2.", "S3."],
        cross_domain_connections=[
            CrossDomainConnection(
                title="Tech and Policy Link",
                connected_domains=[
                    domain_map["ai_cloud_compute"].name,
                    domain_map["geopolitics_trade_regulation"].name,
                ],
                linked_headlines=["AI & Cloud Headline 1", "Geopolitics & Reg Headline 1"],
                synthesis="Policy shifts shape AI buildouts.",
                strategist_takeaway="Monitor compliance timelines.",
                time_horizon="NEAR-TERM (3-12M)",
            )
        ],
        domain_takeaways=[
            DomainTakeaway(domain_id=dom_id, bottom_line="Takeaway.")
            for dom_id in counts
        ],
        watchlist=[
            WatchlistItem(
                catalyst="C1",
                domain=domain_map["ai_cloud_compute"].name,
                expected_window="30 days",
                strategic_trigger="Check capacity.",
            ),
            WatchlistItem(
                catalyst="C2",
                domain=domain_map["macro_markets_ma"].name,
                expected_window="45 days",
                strategic_trigger="Check rates.",
            ),
        ],
    )

    fake_models = _FakeGeminiModels(Pass1ExtractionOutput(stories=pass1_stories), pass2_out)
    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-hydrogen",
        synthesis_model="gemini-4-hydrogen",
        client=SimpleNamespace(models=fake_models),  # type: ignore[arg-type]
    )
    brief = analyzer.analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(clusters),
        sources_used=["RSS"],
        brief_date="2026-12-20",
    )

    # 2 Core batches + 1 Pass 2 (no dedicated clusters)
    assert len(fake_models.calls) == 3

    def _extract_domains_json(prompt_text: str) -> list[dict[str, object]]:
        marker = "CONFIGURED DOMAINS:\n"
        start = prompt_text.index(marker) + len(marker)
        end = prompt_text.index("\n\nCLUSTERED INPUT:", start)
        return json.loads(prompt_text[start:end])

    batch1_domains = {
        d["domain_id"]: d["min_stories"]
        for d in _extract_domains_json(str(fake_models.calls[0]["contents"]))
    }
    batch2_domains = {
        d["domain_id"]: d["min_stories"]
        for d in _extract_domains_json(str(fake_models.calls[1]["contents"]))
    }
    assert batch1_domains == {
        "ai_cloud_compute": 2,
        "semiconductors_supply_chain": 1,
        "cybersecurity_enterprise": 2,
    }
    assert batch2_domains == {
        "geopolitics_trade_regulation": 2,
        "macro_markets_ma": 2,
        "us_international_politics": 2,
    }
    assert len(brief.domain_sections) == 6


def test_pass1_prompt_defers_to_per_domain_max_stories() -> None:
    import json

    from news_brief.agent.prompts import build_pass1_user_prompt

    domains_json = json.dumps(
        [
            {"domain_id": "ai_cloud_compute", "min_stories": 2, "max_stories": 6},
            {"domain_id": "semiconductors_supply_chain", "min_stories": 2, "max_stories": 3},
        ],
        separators=(",", ":"),
    )
    prompt = build_pass1_user_prompt(
        clusters_json="[]",
        audience_role="Strategist",
        audience_focus="Focus",
        min_per_domain=2,
        max_per_domain=3,
        domains_json=domains_json,
    )
    assert "between 2 and 3" not in prompt
    assert "exact `min_stories` floor and `max_stories` cap" in prompt
    assert '"max_stories":6' in prompt

    prompt_no_domains = build_pass1_user_prompt(
        clusters_json="[]",
        audience_role="Strategist",
        audience_focus="Focus",
        min_per_domain=2,
        max_per_domain=6,
    )
    assert "Return between 2 and 6 highest-impact stories per domain." in prompt_no_domains


def test_cross_section_dedup_and_pass2_medium_thinking() -> None:
    from unittest.mock import patch

    from news_brief.agent.analyzer import GeminiBriefAnalyzer, _deduplicate_extracted_stories
    from news_brief.models import (
        DomainTakeaway,
        ExtractedFactStory,
        Pass1ExtractionOutput,
        Pass2SynthesisOutput,
        RawArticle,
        StoryCluster,
    )

    config = load_brief_config()
    domain_cfg_map = {d.id: d for d in config.domains}
    shared_news_ids = {d.id for d in config.domains if d.section_type == "news"}

    c_semi = StoryCluster(
        cluster_id="semiconductors_supply_chain_01",
        domain_id="semiconductors_supply_chain",
        domain_name="Semiconductors & Global Supply Chains",
        canonical_title="U.S. House Passes MATCH Act Export Curbs 331-0",
        articles=[
            RawArticle(
                title="U.S. House Passes MATCH Act Export Curbs 331-0",
                url="https://reuters.com/match-act-chip-curbs",
                source_name="Reuters",
                domain_id="semiconductors_supply_chain",
                domain_name="Semiconductors & Global Supply Chains",
                provider="rss",
            )
        ],
    )
    c_geo = StoryCluster(
        cluster_id="geopolitics_trade_regulation_01",
        domain_id="geopolitics_trade_regulation",
        domain_name="Geopolitics, Trade & Tech Regulation",
        canonical_title="U.S. Congress Passes MATCH Act Export Controls 331-0",
        articles=[
            RawArticle(
                title="U.S. Congress Passes MATCH Act Export Controls 331-0",
                url="https://ft.com/match-act-export-controls",
                source_name="Financial Times",
                domain_id="geopolitics_trade_regulation",
                domain_name="Geopolitics, Trade & Tech Regulation",
                provider="rss",
            )
        ],
    )
    c_pod = StoryCluster(
        cluster_id="news_podcasts_01",
        domain_id="news_podcasts",
        domain_name="News Podcasts",
        canonical_title="Pivot Breaks Down MATCH Act Export Curbs 331-0",
        articles=[
            RawArticle(
                title="Pivot Breaks Down MATCH Act Export Curbs 331-0",
                url="https://example.com/pivot-match-act",
                source_name="Pivot",
                domain_id="news_podcasts",
                domain_name="News Podcasts",
                provider="podcast",
            )
        ],
    )

    s_semi = ExtractedFactStory(
        cluster_id=c_semi.cluster_id,
        domain_id=c_semi.domain_id,
        neutral_headline="U.S. House Passes MATCH Act Export Curbs 331-0; ASML Warns",
        key_facts=[
            "House passed MATCH Act 331-0 tightening lithography export controls.",
            "ASML warned of multi-quarter tool shipment delays.",
        ],
        detailed_analysis=["P1.", "P2.", "P3."],
        strategic_implication="Review foundry exposure.",
        impact="HIGH",
    )
    s_geo = ExtractedFactStory(
        cluster_id=c_geo.cluster_id,
        domain_id=c_geo.domain_id,
        neutral_headline="U.S. Congress Passes MATCH Act Export Controls 331-0",
        key_facts=[
            "House passed MATCH Act 331-0 tightening lithography export controls.",
            "EU and ASML objected to extraterritorial export control reach.",
        ],
        detailed_analysis=["P1.", "P2.", "P3."],
        strategic_implication="Assess cross-border licensing compliance.",
        impact="HIGH",
    )
    s_pod = ExtractedFactStory(
        cluster_id=c_pod.cluster_id,
        domain_id=c_pod.domain_id,
        neutral_headline="Pivot Hosts Debate MATCH Act Export Curbs 331-0",
        key_facts=[
            "Kara Swisher and Scott Galloway debated MATCH Act 331-0 vote.",
            "Hosts weighed semiconductor supply-chain risk against national security.",
        ],
        detailed_analysis=["P1.", "P2.", "P3."],
        strategic_implication="Note market sentiment shift.",
        impact="MEDIUM",
    )

    deduped = _deduplicate_extracted_stories(
        [s_semi, s_geo, s_pod],
        cluster_map={c_semi.cluster_id: c_semi, c_geo.cluster_id: c_geo, c_pod.cluster_id: c_pod},
        domain_cfg_map=domain_cfg_map,
        shared_news_ids=shared_news_ids,
    )
    kept_ids = {s.cluster_id for s in deduped}
    assert len(kept_ids) == 2
    assert c_pod.cluster_id in kept_ids  # podcast stays exempt
    assert (c_semi.cluster_id in kept_ids) ^ (c_geo.cluster_id in kept_ids)

    # Verify Pass 1 stays at LOW while Pass 2 runs at MEDIUM thinking
    thinking_calls: list[tuple[str, str]] = []

    def fake_call_structured(self, *, model, system_instruction, user_prompt, schema, thinking_level="LOW"):
        thinking_calls.append((schema.__name__, thinking_level))
        if schema is Pass1ExtractionOutput:
            return Pass1ExtractionOutput(stories=[s_semi, s_geo])
        return Pass2SynthesisOutput(
            executive_snapshot=[
                "House passed MATCH Act export controls 331-0.",
                "Cross-section dedup collapsed duplicate coverage into one card.",
                "Pass 2 synthesis ran at MEDIUM thinking level.",
            ],
            domain_takeaways=[
                DomainTakeaway(domain_id=s_geo.domain_id, bottom_line="Bottom line.")
            ],
            cross_domain_connections=[
                CrossDomainConnection(
                    title="Export Control Spillover",
                    connected_domains=[
                        "Geopolitics, Trade & Tech Regulation",
                        "Semiconductors & Supply Chain",
                    ],
                    linked_headlines=[s_geo.neutral_headline, s_pod.neutral_headline],
                    synthesis="Lithography export rules affect allied equipment suppliers.",
                    strategist_takeaway="Audit export licensing exposure across suppliers.",
                    time_horizon="IMMEDIATE (0-3M)",
                )
            ],
            watchlist=[
                WatchlistItem(
                    catalyst="MATCH Act Senate Vote",
                    domain="Geopolitics, Trade & Tech Regulation",
                    expected_window="30 days",
                    strategic_trigger="Re-baseline tool shipment assumptions.",
                ),
                WatchlistItem(
                    catalyst="ASML Export License Guidance",
                    domain="Semiconductors & Supply Chain",
                    expected_window="Next earnings",
                    strategic_trigger="Check backlog timing disclosures.",
                ),
            ],
        )

    analyzer = GeminiBriefAnalyzer(
        api_key="test-key",
        fact_model="gemini-4-helium",
        synthesis_model="gemini-4-helium",
        client=object(),  # type: ignore[arg-type]
    )
    with patch.object(GeminiBriefAnalyzer, "_call_structured", new=fake_call_structured):
        brief = analyzer.analyze(
            config=config,
            clusters=[c_semi, c_geo],
            total_articles_ingested=2,
            sources_used=["Curated RSS Feeds"],
            mode="live",
        )

    assert ("Pass1ExtractionOutput", "LOW") in thinking_calls
    assert ("Pass2SynthesisOutput", "MEDIUM") in thinking_calls
    assert brief.metadata.total_stories_published == 1








