"""Realistic multi-domain demo dataset for offline testing and sample PDF generation.

Includes deliberately sensationalized / filler-heavy articles and multi-outlet
corroboration across all 6 strategic domains so users can evaluate opinion-stripping
and cross-domain strategic synthesis without needing live API keys first.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from news_brief.config import DomainConfig
from news_brief.models import RawArticle


def _build_demo_articles() -> list[RawArticle]:
    now = datetime.now(timezone.utc)

    return [
        # --- 1. AI, Cloud & Compute Infrastructure ---
        RawArticle(
            title="Hyperscalers Are Burning Billions in a Reckless AI Power Grab — Here's What the New Grid Numbers Show",
            description=(
                "Three major US cloud providers disclosed combined Q4 infrastructure capital expenditure "
                "guidance of $84 billion, driven by 1.8 GW of newly contracted nuclear and geothermal "
                "baseload capacity across Virginia, Texas, and Oregon."
            ),
            content=(
                "Critics are outraged at the eye-watering spending spree, calling it a speculative mania. "
                "According to SEC 8-K filings and utility filings with PJM Interconnection published Tuesday, "
                "the three hyperscalers committed $84 billion in Q4 capex—up 31% year-over-year—and signed "
                "15-year power purchase agreements totaling 1.8 GW at an average price of $78/MWh, targeting "
                "commissioning between Q3 2027 and Q2 2029."
            ),
            url="https://example.com/news/hyperscaler-capex-power-agreements",
            source_name="Reuters Wire",
            published_at=now - timedelta(hours=3),
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="demo",
        ),
        RawArticle(
            title="Cloud Giants Lock In 1.8 GW of Clean Baseload Power Amid $84B Q4 Capex Surge",
            description=(
                "Utility filings confirm 15-year power contracts covering 1.8 GW of firm generation "
                "as leading cloud providers expand AI training and inference campuses."
            ),
            content=(
                "PJM Interconnection and ERCOT queue disclosures verify 1.8 GW of firm nuclear and "
                "geothermal contracts tied to hyperscaler AI data centers, alongside $84B in combined Q4 capex."
            ),
            url="https://example.com/news/cloud-baseload-power-filings",
            source_name="Bloomberg Technology",
            published_at=now - timedelta(hours=2),
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="demo",
        ),
        RawArticle(
            title="Open-Weight Enterprise Reasoning Model Cuts Inference Cost by 42% in Independent Benchmarks",
            description=(
                "An open-weight 70B-parameter sparse Mixture-of-Experts model released under Apache 2.0 "
                "matched proprietary frontier models on enterprise SQL and document-extraction tasks "
                "while reducing per-million-token serving cost by 42%."
            ),
            content=(
                "The new Apache 2.0 model activates 12B parameters per token and achieved 88.4% on "
                "enterprise retrieval benchmarks in Artificial Analysis testing, running on a single "
                "8-GPU node at $0.29 per million output tokens."
            ),
            url="https://example.com/news/open-weight-moe-inference-cost",
            source_name="Ars Technica",
            published_at=now - timedelta(hours=5),
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="demo",
        ),
        # --- 2. Semiconductors & Global Supply Chains ---
        RawArticle(
            title="Shocking New Bottleneck: Advanced Packaging Lead Times Stretch to 34 Weeks as CoWoS Demand Spikes",
            description=(
                "TSMC and outsourced assembly partners report CoWoS-L advanced packaging utilization at 98%, "
                "extending lead times from 24 to 34 weeks and prompting a 12% wafer-packaging price increase for 2027 allocations."
            ),
            content=(
                "Industry insiders are panicking about yet another chip shortage nightmare. "
                "Supply chain disclosures from TSMC's quarterly supplier briefing show CoWoS-L packaging "
                "capacity is 98% booked through Q3 2027, with lead times rising to 34 weeks and unit "
                "pricing increasing 12%. Secondary OSAT capacity in Malaysia and Arizona is ramping 18% "
                "faster than planned to absorb spillover."
            ),
            url="https://example.com/news/cowos-packaging-lead-times-34-weeks",
            source_name="Nikkei Asia",
            published_at=now - timedelta(hours=4),
            domain_id="semiconductors_supply_chain",
            domain_name="Semiconductors & Global Supply Chains",
            provider="demo",
        ),
        RawArticle(
            title="TSMC Raises Advanced Packaging Pricing 12% Amid 98% Utilization",
            description=(
                "Foundry partners confirmed 12% price hikes on CoWoS-L interposer packaging for 2027 "
                "AI accelerator allocations as lead times hit 34 weeks."
            ),
            content=(
                "Two fabless chipmakers confirmed receipt of updated 2027 packaging rate cards showing "
                "12% increases on CoWoS-L packaging and 34-week delivery commitments."
            ),
            url="https://example.com/news/tsmc-packaging-price-increase",
            source_name="Semiconductor Engineering",
            published_at=now - timedelta(hours=3),
            domain_id="semiconductors_supply_chain",
            domain_name="Semiconductors & Global Supply Chains",
            provider="demo",
        ),
        RawArticle(
            title="High-Bandwidth Memory (HBM4) Qualification Begins With 35% Higher Power Efficiency",
            description=(
                "SK Hynix and Micron delivered HBM4 engineering samples featuring a 2048-bit interface "
                "and 35% lower energy per bit transferred, targeting volume production in late 2027."
            ),
            content=(
                "Engineering samples of 12-high HBM4 stacks are now under qualification at major GPU "
                "designers, delivering 1.6 TB/s bandwidth per stack with 35% improved pJ/bit efficiency."
            ),
            url="https://example.com/news/hbm4-qualification-efficiency",
            source_name="EE Times",
            published_at=now - timedelta(hours=7),
            domain_id="semiconductors_supply_chain",
            domain_name="Semiconductors & Global Supply Chains",
            provider="demo",
        ),
        # --- 3. Geopolitics, Trade & Tech Regulation ---
        RawArticle(
            title="Brussels Strikes Again! EU Finalizes Strict AI Compute Reporting and Model Transparency Rules",
            description=(
                "The European Commission published final implementing guidance under the EU AI Act, "
                "requiring providers of models trained above 10^25 FLOPs to file safety evaluations, "
                "energy usage disclosures, and training-data summaries within 90 days of EU market placement."
            ),
            content=(
                "Tech lobbyists slammed the overzealous bureaucrats in Brussels for stifling innovation, "
                "while consumer groups cheered the crackdown. Strip away the rhetoric: the implementing "
                "regulation sets a hard 90-day filing window, mandates standardized red-teaming logs, "
                "and sets non-compliance fines at up to 3% of global annual turnover starting August 2027."
            ),
            url="https://example.com/news/eu-ai-act-compute-reporting-rules",
            source_name="Financial Times",
            published_at=now - timedelta(hours=4),
            domain_id="geopolitics_trade_regulation",
            domain_name="Geopolitics, Trade & Tech Regulation",
            provider="demo",
        ),
        RawArticle(
            title="US Commerce Department Tightens Export Licensing for Advanced Packaging Tools and Cloud Compute Resale",
            description=(
                "The Bureau of Industry and Security issued an interim final rule adding sub-micron "
                "hybrid bonding equipment to the Commerce Control List and requiring Know-Your-Customer "
                "(KYC) attestations for foreign cloud resellers leasing clusters above 5,000 accelerators."
            ),
            content=(
                "Effective in 60 days, US cloud providers and resellers must collect beneficial-ownership "
                "KYC attestations for foreign entities renting high-density training clusters exceeding "
                "5,000 top-tier accelerators, alongside new export licenses for advanced packaging tools."
            ),
            url="https://example.com/news/bis-export-rule-packaging-cloud-kyc",
            source_name="Reuters Wire",
            published_at=now - timedelta(hours=2),
            domain_id="geopolitics_trade_regulation",
            domain_name="Geopolitics, Trade & Tech Regulation",
            provider="demo",
        ),
        # --- 4. Macroeconomics, Markets & M&A ---
        RawArticle(
            title="Federal Reserve Signals Data-Dependent Hold as Core Services Inflation Sticks at 2.9%",
            description=(
                "Federal Reserve minutes showed policymakers favor holding the federal funds target "
                "range at 3.75%-4.00% through Q1, citing persistent 2.9% YoY core services inflation "
                "and resilient 3.9% unemployment."
            ),
            content=(
                "Market pundits wildly speculated about a surprise pivot, but the official FOMC minutes "
                "state a majority of participants expect rates to remain at 3.75%-4.00% until core PCE "
                "approaches 2.2%. Ten-year Treasury yields rose 7 bps to 4.38% following the release."
            ),
            url="https://example.com/news/fed-minutes-hold-core-services",
            source_name="Wall Street Journal",
            published_at=now - timedelta(hours=6),
            domain_id="macro_markets_ma",
            domain_name="Macroeconomics, Markets & M&A",
            provider="demo",
        ),
        RawArticle(
            title="Enterprise Data-Security M&A Accelerates as Cloud Vendor Acquires Identity Startup for $2.4B",
            description=(
                "A Fortune 100 cloud software company agreed to acquire an autonomous non-human identity "
                "governance startup for $2.4 billion in cash—18x ARR—marking the third >$1.5B AI-security "
                "deal in 90 days."
            ),
            content=(
                "The all-cash $2.4B acquisition values the target's $133M ARR at 18x, driven by surging "
                "enterprise demand to manage API keys, service accounts, and autonomous AI agent credentials. "
                "Closing is expected in Q2 2027 pending HSR antitrust review."
            ),
            url="https://example.com/news/cloud-vendor-acquires-identity-startup",
            source_name="CNBC Finance",
            published_at=now - timedelta(hours=5),
            domain_id="macro_markets_ma",
            domain_name="Macroeconomics, Markets & M&A",
            provider="demo",
        ),
        # --- 5. Cybersecurity & Enterprise Software ---
        RawArticle(
            title="CISA Adds Actively Exploited Enterprise VPN Zero-Day (CVE-2026-48120) to KEV Catalog",
            description=(
                "CISA mandated federal civilian agencies to patch a CVSS 9.8 pre-authentication remote "
                "code execution flaw in widely deployed SSL-VPN appliances within 72 hours after "
                "confirmed state-linked exploitation across 40+ enterprise networks."
            ),
            content=(
                "Security researchers observed threat actors chaining CVE-2026-48120 with stolen OAuth "
                "tokens to pivot directly into cloud identity tenants. Vendor patches were released "
                "yesterday; over 18,000 internet-facing appliances remain unpatched according to Shadowserver."
            ),
            url="https://example.com/news/cisa-kev-vpn-zero-day",
            source_name="The Hacker News",
            published_at=now - timedelta(hours=3),
            domain_id="cybersecurity_enterprise",
            domain_name="Cybersecurity & Enterprise Software",
            provider="demo",
        ),
        RawArticle(
            title="State-Backed Actors Exploit Critical VPN Flaw to Pivot Into Enterprise Cloud Tenants",
            description=(
                "Incident response telemetry confirms threat actors using CVE-2026-48120 to harvest "
                "non-human OAuth credentials and move laterally from on-premise gateways into SaaS workloads."
            ),
            content=(
                "Multiple incident response firms corroborated active exploitation of CVE-2026-48120 "
                "targeting finance, telecom, and software firms, focusing on automated service-account tokens."
            ),
            url="https://example.com/news/vpn-flaw-cloud-oauth-pivot",
            source_name="BleepingComputer",
            published_at=now - timedelta(hours=2),
            domain_id="cybersecurity_enterprise",
            domain_name="Cybersecurity & Enterprise Software",
            provider="demo",
        ),
        # --- 6. US & International Politics ---
        RawArticle(
            title="Bipartisan US Senate Committee Advances Grid Permitting & Clean-Energy Fast-Track Bill (17-4)",
            description=(
                "The Senate Energy Committee voted 17-4 to advance legislation capping federal environmental "
                "reviews for high-voltage interstate transmission lines at 24 months and establishing "
                "federal backstop siting authority for critical grid corridors."
            ),
            content=(
                "Despite fiery speeches from both partisan flanks on cable news, the committee markup "
                "passed 17-4 with bipartisan backing. The bill sets a 24-month NEPA review ceiling for "
                "345kV+ transmission projects and unlocks $11B in DOE loan guarantees for grid-enhancing "
                "technologies. A full Senate floor vote is slated for next month."
            ),
            url="https://example.com/news/senate-grid-permitting-bill-17-4",
            source_name="NPR Politics",
            published_at=now - timedelta(hours=5),
            domain_id="us_international_politics",
            domain_name="US & International Politics",
            provider="demo",
        ),
        RawArticle(
            title="G7 Trade Ministers Agree on Joint Critical-Minerals Stockpile & Digital Trade Framework",
            description=(
                "G7 trade ministers signed a non-binding framework coordinating strategic reserves for "
                "gallium, germanium, and rare-earth processing while reaffirming a moratorium on customs "
                "duties for cross-border electronic transmissions through 2028."
            ),
            content=(
                "At the close of the two-day summit, G7 ministers committed $6.5 billion in coordinated "
                "export-credit financing for non-Chinese gallium and rare-earth refining facilities and "
                "pledged mutual recognition of baseline cloud-security certifications."
            ),
            url="https://example.com/news/g7-critical-minerals-digital-trade",
            source_name="BBC World",
            published_at=now - timedelta(hours=6),
            domain_id="us_international_politics",
            domain_name="US & International Politics",
            provider="demo",
        ),
        # --- 7. Frontier Labs Tech Blogs (Non-Objective First-Party) ---
        RawArticle(
            title="Introducing AWS Ops Agent FinOps Preview for Multi-Account Cost Attribution",
            description=(
                "AWS announced public preview availability for automated natural-language FinOps cost "
                "allocation across AWS Organizations using Bedrock Agents."
            ),
            content=(
                "AWS stated on its official blog that the preview automates tagging remediation and "
                "idle GPU cluster right-sizing recommendations across linked accounts, charging $0.08 per "
                "1,000 analyzed resource records with GA targeted for Q2 2027."
            ),
            url="https://example.com/blogs/aws-ops-agent-finops",
            source_name="AWS News Blog",
            published_at=now - timedelta(hours=8),
            domain_id="frontier_labs_tech_blogs",
            domain_name="Frontier Labs Tech Blogs",
            provider="demo",
        ),
        # --- 8. New York City News ---
        RawArticle(
            title="MTA Begins $1.2B Signal Modernization Across Manhattan and Brooklyn Lettered Subway Lines",
            description=(
                "New York's Metropolitan Transportation Authority awarded communications-based train control "
                "contracts covering 18 stations along the A, C, and F corridors."
            ),
            content=(
                "MTA board documents approved Monday allocate $1.2 billion funded via central business "
                "district tolling bonds to replace 1930s fixed-block relay interlocking by Q4 2029, "
                "with weekend service diversions beginning in February 2027."
            ),
            url="https://example.com/news/nyc-mta-cbtc-signal-modernization",
            source_name="THE CITY",
            published_at=now - timedelta(hours=4),
            domain_id="nyc_news",
            domain_name="New York City News",
            provider="demo",
        ),
        RawArticle(
            title="MTA Approves $1.2B Subway Signal Overhaul Funded by Congestion Toll Bonds",
            description=(
                "Transit officials finalized signal upgrade contracts covering A/C/F subway segments "
                "expected to raise peak-hour train throughput by 16% upon completion."
            ),
            content=(
                "Gothamist confirmed the MTA board vote directs $1.2B toward automated CBTC signaling across "
                "18 Manhattan and Brooklyn stations with phased overnight work starting early 2027."
            ),
            url="https://example.com/news/gothamist-mta-signal-overhaul",
            source_name="Gothamist",
            published_at=now - timedelta(hours=3),
            domain_id="nyc_news",
            domain_name="New York City News",
            provider="demo",
        ),
        # --- 9. Toronto News ---
        RawArticle(
            title="Toronto Council Advances Transit-Corridor Zoning Update Permitting Six-Storey Multiplexes",
            description=(
                "Toronto City Council Planning and Housing Committee endorsed by-law amendments allowing "
                "up to six-storey residential buildings as-of-right along major TTC streetcar corridors."
            ),
            content=(
                "City staff reports estimate the zoning update covers 410 kilometers of arterial roads "
                "across downtown, East York, and Etobicoke and unlocks capacity for 38,000 mid-rise units "
                "ahead of next week's full council vote."
            ),
            url="https://example.com/news/toronto-corridor-zoning-six-storey",
            source_name="CityNews Toronto",
            published_at=now - timedelta(hours=5),
            domain_id="toronto_news",
            domain_name="Toronto News",
            provider="demo",
        ),
        # --- 10. Palo Alto Networks News ---
        RawArticle(
            title="Palo Alto Networks Expands Prisma AIRS AI Runtime Guardrails Following CyberArk Integration",
            description=(
                "Palo Alto Networks shipped integrated non-human identity privilege enforcement inside "
                "Prisma AIRS alongside PAN-OS 11.2 security advisories for enterprise customers."
            ),
            content=(
                "Company product briefings confirmed joint CyberArk privileged-token telemetry now feeds "
                "automated agentic firewall rules inside Prisma AIRS, while analysts noted strong NGS ARR "
                "retention despite near-term integration amortization costs."
            ),
            url="https://example.com/news/panw-prisma-airs-cyberark",
            source_name="SiliconANGLE (PANW)",
            published_at=now - timedelta(hours=4),
            domain_id="palo_alto_networks_news",
            domain_name="Palo Alto Networks News",
            provider="demo",
        ),
        # --- 11. News Podcasts ---
        RawArticle(
            title="Breaking Points: Congressional Budget Standoff, Tariff Pass-Through, and Transmission Cost Rules",
            description=(
                "Hosts Krystal Ball and Saagar Enjeti examined Senate appropriations negotiations, "
                "US import-tariff cost pass-through on electrical equipment, and interstate transmission allocation."
            ),
            content=(
                "Transcript digest covering three episode segments: (1) hosts Krystal Ball and Saagar Enjeti "
                "reviewed Senate Appropriations Committee timelines and spending-offset disputes ahead of the funding "
                "deadline; (2) panelists discussed Producer Price Index data showing a 1.8% quarterly increase in "
                "imported transformer and switchgear costs; (3) the closing segment examined state utility commission "
                "debates over cost allocation for high-voltage interstate transmission projects."
            ),
            url="https://example.com/podcasts/breaking-points-budget-tariffs-grid",
            source_name="Breaking Points",
            published_at=now - timedelta(hours=3),
            domain_id="news_podcasts",
            domain_name="News Podcasts",
            provider="demo",
        ),
        RawArticle(
            title="The a16z Show: Enterprise AI Inference Unit Economics and Sovereign Cloud Demand",
            description=(
                "Hosts Sarah Wang and Martin Casado analyzed shifting enterprise AI inference budgets, "
                "open-weight model deployment inside regulated sectors, and regional sovereign-compute procurement."
            ),
            content=(
                "Audio transcript digest covering two episode segments: (1) hosts Sarah Wang and Martin Casado cited "
                "enterprise portfolio survey data showing production inference workloads now represent 62% of corporate "
                "AI cloud spend versus 38% for model fine-tuning; (2) guest CIO discussions emphasized strict data-residency "
                "mandates accelerating hybrid VPC deployments across European financial and healthcare enterprises."
            ),
            url="https://example.com/podcasts/a16z-show-inference-sovereign-cloud",
            source_name="The a16z Show",
            published_at=now - timedelta(hours=2),
            domain_id="news_podcasts",
            domain_name="News Podcasts",
            provider="demo",
        ),
    ]


class DemoNewsSource:
    """Offline fixture provider covering all configured strategic and dedicated domains."""

    name = "Demo Fixture Dataset"

    def __init__(self) -> None:
        self._articles = _build_demo_articles()

    def fetch_domain(
        self,
        domain: DomainConfig,
        *,
        lookback_hours: int,
        max_articles: int,
    ) -> list[RawArticle]:
        matched = [a for a in self._articles if a.domain_id == domain.id]
        return matched[:max_articles]
