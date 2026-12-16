"""Deterministic offline analyzer for `--demo` dry runs without a GEMINI_API_KEY.

Demonstrates the exact schema, editorial neutrality, and cross-domain strategic
synthesis produced by the Gemini 2-pass pipeline so users can preview and validate
the full PDF output immediately.
"""

from __future__ import annotations

from news_brief.agent.analyzer import assemble_daily_brief
from news_brief.config import BriefConfig
from news_brief.models import (
    CrossDomainConnection,
    DailyBrief,
    DomainTakeaway,
    ExtractedFactStory,
    Pass1ExtractionOutput,
    Pass2SynthesisOutput,
    StoryCluster,
    WatchlistItem,
)


class DemoBriefAnalyzer:
    """Produces a realistic, schema-validated DailyBrief from the demo cluster fixtures."""

    def analyze(
        self,
        *,
        config: BriefConfig,
        clusters: list[StoryCluster],
        total_articles_ingested: int,
        sources_used: list[str],
        mode: str = "demo-offline",
        brief_date: str | None = None,
    ) -> DailyBrief:
        by_keyword: dict[str, StoryCluster] = {}
        for c in clusters:
            blob = f"{c.canonical_title} {c.articles[0].description}".lower()
            if "1.8 gw" in blob or "84 billion" in blob or "$84b" in blob:
                by_keyword["hyperscaler_capex"] = c
            elif "apache 2.0" in blob or "inference cost" in blob:
                by_keyword["open_moe"] = c
            elif "cowos" in blob or "34 weeks" in blob:
                by_keyword["cowos"] = c
            elif "hbm4" in blob:
                by_keyword["hbm4"] = c
            elif "eu ai act" in blob or "10^25" in blob:
                by_keyword["eu_ai_act"] = c
            elif "bureau of industry" in blob or "5,000" in blob:
                by_keyword["bis_export"] = c
            elif "federal reserve" in blob or "3.75%" in blob:
                by_keyword["fed_hold"] = c
            elif "2.4 billion" in blob or "$2.4b" in blob:
                by_keyword["identity_ma"] = c
            elif "cve-2026-48120" in blob:
                by_keyword["vpn_kev"] = c
            elif "17-4" in blob or "grid permitting" in blob:
                by_keyword["senate_grid"] = c
            elif "g7" in blob or "gallium" in blob:
                by_keyword["g7_minerals"] = c
            elif "ops agent" in blob or "finops" in blob:
                by_keyword["aws_finops"] = c
            elif "mta" in blob or "1.2b" in blob or "$1.2b" in blob:
                by_keyword["nyc_mta"] = c
            elif "toronto council" in blob or "six-storey" in blob:
                by_keyword["toronto_zoning"] = c
            elif "prisma airs" in blob or "palo alto networks" in blob:
                by_keyword["panw_airs"] = c
            elif "breaking points" in blob or "tariff pass-through" in blob:
                by_keyword["podcast_bp"] = c
            elif "a16z show" in blob or "sovereign cloud" in blob:
                by_keyword["podcast_a16z"] = c

        extracted: list[ExtractedFactStory] = []

        def _add(key: str, **kwargs: object) -> None:
            cluster = by_keyword.get(key)
            if not cluster:
                return
            if "detailed_analysis" not in kwargs:
                facts: list[str] = kwargs["key_facts"]  # type: ignore[assignment]
                implication: str = kwargs["strategic_implication"]  # type: ignore[assignment]
                sources_str = ", ".join(cluster.source_names)
                kwargs["detailed_analysis"] = [
                    (
                        f"{facts[0]} {facts[1] if len(facts) > 1 else ''} "
                        f"Reporting across {sources_str} confirms these terms as verified baseline facts "
                        f"within the {cluster.domain_name} sector, separating documented filings and telemetry "
                        "from market commentary."
                    ).strip(),
                    (
                        f"{facts[2] if len(facts) > 2 else facts[-1]} Operational timelines and unit economics "
                        "indicate measurable spillover across capital budgeting, vendor capacity allocation, "
                        "and enterprise procurement cycles over the next four to eight quarters."
                    ),
                    (
                        f"For a leading technology enterprise, the structural takeaway centers on execution timing: "
                        f"{implication} Strategy teams should monitor follow-on disclosures, regulatory effective "
                        "dates, and counterparty pricing revisions to calibrate 2027-2028 commitments."
                    ),
                ]
            extracted.append(
                ExtractedFactStory(
                    cluster_id=cluster.cluster_id,
                    domain_id=cluster.domain_id,
                    verification_status="CORROBORATED" if cluster.is_corroborated else "SINGLE_SOURCE",
                    **kwargs,  # type: ignore[arg-type]
                )
            )

        _add(
            "hyperscaler_capex",
            neutral_headline="US Hyperscalers Guide $84B Q4 Capex and Contract 1.8 GW Firm Baseload Power",
            key_facts=[
                "Three major US cloud providers disclosed $84B in combined Q4 infrastructure capex guidance (+31% YoY) per SEC 8-K filings.",
                "Utility filings with PJM and ERCOT confirm 15-year nuclear and geothermal power purchase agreements totaling 1.8 GW at an average $78/MWh.",
                "Contracted capacity spans Virginia, Texas, and Oregon with commissioning scheduled between Q3 2027 and Q2 2029.",
            ],
            strategic_implication=(
                "Long-term firm power procurement is now a primary competitive moat; securing "
                "multi-year energy pricing directly governs 2027-2029 cloud gross margins."
            ),
            impact="HIGH",
        )
        _add(
            "open_moe",
            neutral_headline="Apache 2.0 Sparse MoE Model Reduces Enterprise Inference Cost by 42%",
            key_facts=[
                "A newly released 70B-parameter open-weight Mixture-of-Experts model activates 12B parameters per token under an Apache 2.0 license.",
                "Independent Artificial Analysis benchmarks recorded 88.4% accuracy on enterprise SQL and document extraction, matching proprietary frontier peers.",
                "Single 8-GPU node deployment achieves $0.29 per million output tokens, a 42% serving cost reduction.",
            ],
            strategic_implication=(
                "Accelerates commoditization of mid-tier enterprise inference, pressuring "
                "proprietary API pricing and strengthening the case for hybrid model routing."
            ),
            impact="MEDIUM",
        )
        _add(
            "cowos",
            neutral_headline="Advanced AI Chip Packaging Lead Times Reach 34 Weeks Alongside 12% Price Increase",
            key_facts=[
                "TSMC CoWoS-L advanced packaging utilization reached 98% through Q3 2027, stretching delivery lead times from 24 to 34 weeks.",
                "Two fabless chipmakers confirmed 12% unit pricing increases on 2027 CoWoS-L packaging rate cards.",
                "Outsourced assembly and test (OSAT) spillover capacity in Malaysia and Arizona is ramping 18% ahead of prior schedules.",
            ],
            strategic_implication=(
                "Extends hardware provisioning cycles by ~10 weeks and raises accelerator BOM costs; "
                "capacity commitments for 2027 deployments require earlier lock-in or multi-vendor qualification."
            ),
            impact="HIGH",
        )
        _add(
            "hbm4",
            neutral_headline="SK Hynix and Micron Begin HBM4 Qualification With 35% Energy Efficiency Gain",
            key_facts=[
                "12-high HBM4 engineering samples featuring a 2048-bit interface are under qualification with major GPU designers.",
                "Per-stack bandwidth reaches 1.6 TB/s while lowering energy consumption per bit transferred by 35%.",
                "Volume manufacturing is targeted for late 2027.",
            ],
            strategic_implication=(
                "Materially improves inference performance-per-watt in next-generation clusters, "
                "partially offsetting tighter data-center power ceilings."
            ),
            impact="MEDIUM",
        )
        _add(
            "bis_export",
            neutral_headline="US Commerce Adds Hybrid Bonding Tools to Export List and Mandates Cloud KYC",
            key_facts=[
                "BIS issued an interim final rule adding sub-micron hybrid bonding equipment to the Commerce Control List.",
                "US cloud providers and resellers must collect beneficial-ownership KYC attestations for foreign entities leasing >5,000 accelerators.",
                "Compliance enforcement begins in 60 days.",
            ],
            strategic_implication=(
                "Introduces near-term compliance engineering overhead for cloud sales/reseller "
                "channels and tightens global access to advanced packaging equipment."
            ),
            impact="HIGH",
        )
        _add(
            "eu_ai_act",
            neutral_headline="EU Publishes Final AI Act Reporting Mandates for Frontier Compute Models",
            key_facts=[
                "European Commission guidance requires models trained above 10^25 FLOPs to submit safety evaluations, energy disclosures, and training-data summaries.",
                "Filings are due within 90 days of EU market placement, accompanied by standardized red-teaming logs.",
                "Non-compliance penalties reach up to 3% of global annual turnover beginning August 2027.",
            ],
            strategic_implication=(
                "Product and legal teams must embed automated training-energy telemetry and "
                "red-team audit trails into model release pipelines well ahead of August 2027."
            ),
            impact="HIGH",
        )
        _add(
            "fed_hold",
            neutral_headline="FOMC Minutes Signal Rate Hold at 3.75%-4.00% as Core Services Inflation Persists",
            key_facts=[
                "FOMC minutes indicate a majority of policymakers expect to keep rates at 3.75%-4.00% through Q1.",
                "Core services inflation remains at 2.9% YoY alongside 3.9% unemployment; officials seek clearer convergence toward 2.2% core PCE.",
                "US 10-year Treasury yields rose 7 bps to 4.38% following publication.",
            ],
            strategic_implication=(
                "Higher-for-longer discount rates sustain ROI scrutiny on multi-year AI capex "
                "and raise debt-financing costs for leveraged enterprise buyers."
            ),
            impact="MEDIUM",
        )
        _add(
            "identity_ma",
            neutral_headline="Non-Human Identity Startup Acquired for $2.4B Cash at 18x ARR",
            key_facts=[
                "A Fortune 100 cloud vendor agreed to acquire an autonomous non-human identity governance provider for $2.4B in cash.",
                "The transaction values $133M ARR at 18x, marking the third >$1.5B AI-security acquisition in 90 days.",
                "Closing is targeted for Q2 2027 pending Hart-Scott-Rodino antitrust review.",
            ],
            strategic_implication=(
                "Confirms rapid valuation expansion in AI-agent identity governance; build-vs-buy "
                "windows for machine-identity capabilities are narrowing rapidly."
            ),
            impact="HIGH",
        )
        _add(
            "vpn_kev",
            neutral_headline="CISA Mandates 72-Hour Patch for Exploited Enterprise VPN Flaw (CVE-2026-48120)",
            key_facts=[
                "CISA added CVSS 9.8 pre-authentication RCE vulnerability CVE-2026-48120 to its Known Exploited Vulnerabilities catalog with a 72-hour federal deadline.",
                "Incident responders confirmed state-linked exploitation across 40+ enterprise networks, chaining the flaw with stolen OAuth tokens to pivot into cloud tenants.",
                "Shadowserver telemetry shows >18,000 internet-facing appliances remain unpatched despite vendor fixes released yesterday.",
            ],
            strategic_implication=(
                "Demonstrates that perimeter VPN breaches now directly compromise cloud OAuth "
                "service accounts, accelerating enterprise migration toward Zero Trust and short-lived credentials."
            ),
            impact="HIGH",
        )
        _add(
            "senate_grid",
            neutral_headline="US Senate Committee Advances Bipartisan Grid Permitting Reform Bill 17-4",
            key_facts=[
                "The Senate Energy Committee voted 17-4 to advance legislation capping federal environmental reviews for 345kV+ interstate transmission lines at 24 months.",
                "The bill creates federal backstop siting authority for critical transmission corridors and unlocks $11B in DOE loan guarantees for grid-enhancing technologies.",
                "A full Senate floor vote is scheduled for next month.",
            ],
            strategic_implication=(
                "Potential structural tailwind for US data-center interconnection timelines, "
                "partially relieving multi-year grid bottlenecks if enacted."
            ),
            impact="HIGH",
        )
        _add(
            "g7_minerals",
            neutral_headline="G7 Trade Ministers Commit $6.5B for Non-China Critical Minerals and Digital Trade Moratorium",
            key_facts=[
                "G7 ministers announced $6.5B in coordinated export-credit financing for non-Chinese gallium, germanium, and rare-earth refining.",
                "Members reaffirmed a moratorium on customs duties for cross-border electronic transmissions through 2028.",
                "Ministers also pledged mutual recognition of baseline cloud-security certifications.",
            ],
            strategic_implication=(
                "Protects cross-border SaaS/cloud revenue from digital tariffs through 2028 "
                "and diversifies upstream compound-semiconductor inputs."
            ),
            impact="MEDIUM",
        )
        _add(
            "aws_finops",
            neutral_headline="AWS Announces Ops Agent FinOps Public Preview for Automated Organization Cost Controls",
            key_facts=[
                "AWS stated on its official blog that the Ops Agent FinOps preview automates tagging remediation and GPU cluster right-sizing across AWS Organizations.",
                "Amazon disclosed pricing at $0.08 per 1,000 analyzed resource records utilizing Bedrock Agents.",
                "General availability is targeted for Q2 2027 according to AWS product guidance.",
            ],
            strategic_implication=(
                "Illustrates AWS's shift from raw capacity pitches to first-party FinOps automation; "
                "cloud procurement teams should benchmark AWS tooling against multi-cloud FinOps stacks."
            ),
            impact="MEDIUM",
        )
        _add(
            "nyc_mta",
            neutral_headline="MTA Approves $1.2B Subway Signal Modernization Across A, C, and F Lines",
            key_facts=[
                "New York's MTA finalized $1.2B in communications-based train control contracts across 18 Manhattan and Brooklyn stations.",
                "Funding relies on central business district congestion tolling bonds with completion scheduled for Q4 2029.",
                "Weekend service diversions along affected corridors begin in February 2027, raising peak-hour throughput 16% upon completion.",
            ],
            strategic_implication=(
                "Significant multi-year infrastructure upgrade for NYC commuters and Manhattan employers, "
                "accompanied by near-term weekend transit disruptions starting early 2027."
            ),
            impact="HIGH",
        )
        _add(
            "toronto_zoning",
            neutral_headline="Toronto Planning Committee Endorses Six-Storey Multiplex Zoning Along TTC Corridors",
            key_facts=[
                "Toronto City Council's Planning and Housing Committee endorsed by-law amendments permitting six-storey residential buildings as-of-right.",
                "City staff estimated the change spans 410 km of streetcar corridors across downtown, East York, and Etobicoke.",
                "The measure unlocks capacity for 38,000 mid-rise homes ahead of next week's full council vote.",
            ],
            strategic_implication=(
                "Meaningful supply-side housing policy shift for Greater Toronto employers and residents if enacted by full City Council next week."
            ),
            impact="MEDIUM",
        )
        _add(
            "panw_airs",
            neutral_headline="Palo Alto Networks Integrates CyberArk Privilege Controls Into Prisma AIRS Guardrails",
            key_facts=[
                "Palo Alto Networks shipped non-human identity privilege enforcement inside Prisma AIRS alongside PAN-OS 11.2 advisories.",
                "Joint CyberArk token telemetry feeds automated firewall policy enforcement across autonomous AI agent workflows.",
                "Analysts noted sustained NGS ARR momentum while monitoring ongoing CyberArk integration amortization expenses.",
            ],
            strategic_implication=(
                "Signals rapid technical convergence between enterprise AI runtime firewalls and machine-identity governance within Palo Alto Networks' platform roadmap."
            ),
            impact="HIGH",
        )
        _add(
            "podcast_bp",
            neutral_headline="Breaking Points Hosts Examine Budget Offsets, Transformer Tariffs, and Grid Cost Rules",
            key_facts=[
                "Hosts Krystal Ball and Saagar Enjeti reviewed Senate Appropriations Committee funding timelines and defense-versus-energy offset disputes.",
                "Program panelists cited Producer Price Index figures showing a 1.8% quarterly cost uptick for imported electrical transformers and switchgear.",
                "Closing discussion focused on state utility regulator objections to regional cost-sharing formulas for interstate transmission.",
            ],
            strategic_implication=(
                "Highlights political friction over equipment import tariffs and transmission cost allocation that directly affects data-center interconnection schedules."
            ),
            impact="MEDIUM",
        )
        _add(
            "podcast_a16z",
            neutral_headline="The a16z Show Hosts Detail Enterprise Shift to 62% Inference Budgets and Hybrid VPCs",
            key_facts=[
                "Hosts Sarah Wang and Martin Casado reported portfolio benchmarks indicating inference workloads now represent 62% of enterprise AI cloud spend versus 38% for fine-tuning.",
                "Guest enterprise CIOs detailed strict data-residency controls driving hybrid virtual private cloud architectures.",
                "Discussion emphasized unit-cost optimization via quantized open-weight models in regulated financial and healthcare deployments.",
            ],
            strategic_implication=(
                "Confirms buyer demand is shifting from experimental training clusters toward cost-predictable, sovereign enterprise inference capacity."
            ),
            impact="MEDIUM",
        )

        pass1 = Pass1ExtractionOutput(stories=extracted)

        pass2 = Pass2SynthesisOutput(
            executive_snapshot=[
                "AI infrastructure economics face a dual squeeze: CoWoS-L packaging lead times hit 34 weeks (+12% pricing) just as hyperscalers guide $84B in Q4 capex and lock in 1.8 GW of $78/MWh baseload power.",
                "Compliance velocity is accelerating on both sides of the Atlantic: BIS imposed a 60-day cloud KYC rule for >5,000-accelerator foreign clusters while the EU finalized AI Act frontier reporting rules carrying 3% global revenue penalties.",
                "Enterprise security spending is pivoting decisively toward non-human identity governance: active exploitation of VPN flaw CVE-2026-48120 targeting OAuth tokens coincides with a $2.4B (18x ARR) acquisition in machine-identity security.",
                "Policy tailwinds offer selective relief: a 17-4 bipartisan US Senate grid-permitting vote and G7's digital-tariff moratorium through 2028 reduce long-term interconnection and cross-border cloud friction.",
            ],
            cross_domain_connections=[
                CrossDomainConnection(
                    title="Compute Unit Economics: Packaging Inflation Meets Power & Rate Constraints",
                    connected_domains=[
                        "AI, Cloud & Compute Infrastructure",
                        "Semiconductors & Global Supply Chains",
                        "Macroeconomics, Markets & M&A",
                        "US & International Politics",
                    ],
                    linked_headlines=[
                        "US Hyperscalers Guide $84B Q4 Capex and Contract 1.8 GW Firm Baseload Power",
                        "Advanced AI Chip Packaging Lead Times Reach 34 Weeks Alongside 12% Price Increase",
                        "FOMC Minutes Signal Rate Hold at 3.75%-4.00% as Core Services Inflation Persists",
                        "US Senate Committee Advances Bipartisan Grid Permitting Reform Bill 17-4",
                    ],
                    synthesis=(
                        "Hardware lead-time inflation (34-week CoWoS-L queues and 12% price hikes) is colliding "
                        "with sustained 3.75%-4.00% interest rates, increasing capital carrying costs across the "
                        "$84B quarterly hyperscaler buildout. While the Senate's 17-4 grid-permitting bill and "
                        "late-2027 HBM4 efficiency gains ease physical ceilings medium-term, near-term margin "
                        "pressure will be borne by inference pricing—especially as Apache 2.0 MoE models cut "
                        "serving costs 42%."
                    ),
                    strategist_takeaway=(
                        "Stress-test 2027-2028 AI infrastructure ROI models against +12% packaging costs and "
                        "4.4% discount rates; prioritize model-routing architectures (frontier + open-weight MoE) "
                        "to protect gross margins without over-provisioning scarce 2027 accelerator allocations."
                    ),
                    time_horizon="NEAR-TERM (3-12M)",
                ),
                CrossDomainConnection(
                    title="Non-Human Identity Emerges as the Primary Enterprise Cloud Control Plane",
                    connected_domains=[
                        "Cybersecurity & Enterprise Software",
                        "Macroeconomics, Markets & M&A",
                    ],
                    linked_headlines=[
                        "CISA Mandates 72-Hour Patch for Exploited Enterprise VPN Flaw (CVE-2026-48120)",
                        "Non-Human Identity Startup Acquired for $2.4B Cash at 18x ARR",
                    ],
                    synthesis=(
                        "State-backed attackers exploiting CVE-2026-48120 specifically harvested automated OAuth "
                        "service tokens to pivot from legacy VPN appliances into cloud tenants—validating the "
                        "exact threat vector driving 18x ARR M&A multiples ($2.4B) for autonomous machine-identity "
                        "governance platforms."
                    ),
                    strategist_takeaway=(
                        "Evaluate internal product roadmap for AI-agent and service-account credential lifecycle "
                        "controls immediately; either accelerate native capability delivery or screen remaining "
                        "independent Series B/C identity vendors before platform consolidation closes the window."
                    ),
                    time_horizon="IMMEDIATE (0-3M)",
                ),
                CrossDomainConnection(
                    title="Transatlantic AI Compliance Architecture Converges on Compute Telemetry",
                    connected_domains=[
                        "Geopolitics, Trade & Tech Regulation",
                        "US & International Politics",
                    ],
                    linked_headlines=[
                        "US Commerce Adds Hybrid Bonding Tools to Export List and Mandates Cloud KYC",
                        "EU Publishes Final AI Act Reporting Mandates for Frontier Compute Models",
                        "G7 Trade Ministers Commit $6.5B for Non-China Critical Minerals and Digital Trade Moratorium",
                    ],
                    synthesis=(
                        "Regulatory oversight is shifting from abstract principles to auditable infrastructure "
                        "telemetry: BIS mandates beneficial-ownership KYC on >5,000-accelerator foreign clusters "
                        "within 60 days, while the EU requires energy and safety disclosures for >10^25 FLOP "
                        "training runs. Simultaneously, G7 mutual cloud-certification commitments create an "
                        "opportunity to standardize compliance once across allied jurisdictions."
                    ),
                    strategist_takeaway=(
                        "Sponsor a unified 'Compliance-by-Design' telemetry initiative covering cluster KYC, "
                        "training-energy metering, and red-team audit logs to satisfy BIS (60-day) and EU AI Act "
                        "(Aug 2027) requirements without fragmenting regional product SKUs."
                    ),
                    time_horizon="IMMEDIATE (0-3M)",
                ),
            ],
            domain_takeaways=[
                DomainTakeaway(
                    domain_id="ai_cloud_compute",
                    bottom_line="Firm energy contracts and hybrid open/frontier model routing are overtaking raw GPU count as the key levers of cloud margin durability.",
                ),
                DomainTakeaway(
                    domain_id="semiconductors_supply_chain",
                    bottom_line="CoWoS-L packaging remains the binding physical bottleneck through Q3 2027, pushing BOM costs up 12% until OSAT spillover and HBM4 arrive.",
                ),
                DomainTakeaway(
                    domain_id="geopolitics_trade_regulation",
                    bottom_line="Both US export rules and EU AI Act guidance now require enforceable cluster-level KYC and compute-energy telemetry.",
                ),
                DomainTakeaway(
                    domain_id="macro_markets_ma",
                    bottom_line="Higher-for-longer rates are disciplining broad valuations, yet strategic acquirers continue paying 18x ARR premiums for AI-security control planes.",
                ),
                DomainTakeaway(
                    domain_id="cybersecurity_enterprise",
                    bottom_line="Perimeter appliance exploits targeting cloud OAuth tokens underscore urgent enterprise demand for Zero Trust and non-human identity controls.",
                ),
                DomainTakeaway(
                    domain_id="us_international_politics",
                    bottom_line="Bipartisan US grid-permitting momentum and G7 digital-trade commitments provide constructive structural support for long-term infrastructure expansion.",
                ),
                DomainTakeaway(
                    domain_id="frontier_labs_tech_blogs",
                    bottom_line="First-party cloud blogs emphasize automated FinOps governance and cost attribution as hyperscalers seek measurable ROI on enterprise AI clusters.",
                ),
                DomainTakeaway(
                    domain_id="nyc_news",
                    bottom_line="Congestion tolling revenue is underwriting long-term MTA subway signal modernization despite near-term weekend service disruptions.",
                ),
                DomainTakeaway(
                    domain_id="toronto_news",
                    bottom_line="City transit-corridor zoning reforms signal accelerated mid-rise housing policy across Toronto's arterial network.",
                ),
                DomainTakeaway(
                    domain_id="palo_alto_networks_news",
                    bottom_line="Palo Alto Networks is converging CyberArk machine-identity telemetry with Prisma AIRS runtime controls to defend enterprise AI agents.",
                ),
                DomainTakeaway(
                    domain_id="news_podcasts",
                    bottom_line="Commentary highlights Washington grid-permitting and equipment-tariff tradeoffs alongside rapid enterprise budget migration toward inference efficiency and hybrid VPC sovereignty.",
                ),
            ],
            watchlist=[
                WatchlistItem(
                    catalyst="BIS Cloud KYC & Hybrid Bonding Rule Effective Date",
                    domain="Geopolitics, Trade & Tech Regulation",
                    expected_window="60 days",
                    strategic_trigger="Requires verified beneficial-ownership onboarding gates for all foreign resellers leasing >5,000 accelerators.",
                ),
                WatchlistItem(
                    catalyst="US Senate Floor Vote on Grid Permitting Reform",
                    domain="US & International Politics",
                    expected_window="Next 30 days",
                    strategic_trigger="Passage unlocks 24-month federal review caps and $11B DOE grid financing, accelerating 2028+ US data-center site planning.",
                ),
                WatchlistItem(
                    catalyst="CISA KEV 72-Hour Patch Deadline (CVE-2026-48120)",
                    domain="Cybersecurity & Enterprise Software",
                    expected_window="Next 72 hours",
                    strategic_trigger="Monitor enterprise customer incident volume and potential surge in emergency cloud identity/Zero Trust migration inquiries.",
                ),
                WatchlistItem(
                    catalyst="EU AI Act Frontier Model Penalty Enforcement",
                    domain="Geopolitics, Trade & Tech Regulation",
                    expected_window="August 2027",
                    strategic_trigger="Confirm automated energy-disclosure and red-teaming audit pipelines are production-ready at least 2 quarters prior.",
                ),
            ],
        )

        return assemble_daily_brief(
            config=config,
            clusters=clusters,
            pass1=pass1,
            pass2=pass2,
            total_articles_ingested=total_articles_ingested,
            sources_used=sources_used,
            models_used=["demo-offline-synthesizer (set GEMINI_API_KEY for live Gemini 2.5)"],
            mode=mode,
            brief_date=brief_date,
        )
