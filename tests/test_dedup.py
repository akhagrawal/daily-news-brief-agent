"""Tests for URL normalization, deduplication, and multi-outlet clustering."""

from news_brief.models import RawArticle
from news_brief.pipeline.dedup import cluster_articles, normalize_url


def test_normalize_url_strips_tracking_and_www() -> None:
    url = "https://www.Example.com/news/story/?utm_source=twitter&id=42&fbclid=abc#section"
    assert normalize_url(url) == "https://example.com/news/story?id=42"


def test_cluster_articles_deduplicates_exact_urls_and_corroborates_same_event() -> None:
    articles = [
        RawArticle(
            title="Hyperscalers Contract 1.8 GW Baseload Nuclear Power Amid $84B Q4 Capex",
            description="Cloud providers sign 15-year nuclear and geothermal power agreements.",
            url="https://outlet-a.com/power-deal?utm_source=feed",
            source_name="Reuters",
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="newsapi",
        ),
        # Exact same URL with different tracking params -> deduplicated
        RawArticle(
            title="Hyperscalers Contract 1.8 GW Baseload Nuclear Power Amid $84B Q4 Capex",
            description="Short snippet",
            url="https://www.outlet-a.com/power-deal/?ref=home",
            source_name="Reuters",
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="newsapi",
        ),
        # Different outlet reporting the same underlying event -> clustered together
        RawArticle(
            title="Cloud Giants Lock In 1.8 GW Baseload Nuclear Power as Q4 Capex Hits $84B",
            description="Utility filings confirm 15-year nuclear and geothermal contracts for AI data centers.",
            url="https://outlet-b.com/cloud-nuclear-power",
            source_name="Bloomberg",
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="rss",
        ),
        # Distinct story in the same domain -> separate cluster
        RawArticle(
            title="Open-Weight Apache 2.0 Model Cuts Inference Serving Cost by 42%",
            description="New 70B sparse MoE architecture lowers GPU serving cost on enterprise SQL.",
            url="https://outlet-c.com/open-moe-model",
            source_name="Ars Technica",
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="rss",
        ),
    ]

    clusters = cluster_articles(articles)
    assert len(clusters) == 2

    # Corroborated multi-source cluster should be prioritized first
    corroborated = clusters[0]
    assert corroborated.is_corroborated is True
    assert set(corroborated.source_names) == {"Reuters", "Bloomberg"}
    assert len(corroborated.articles) == 2

    single = clusters[1]
    assert single.is_corroborated is False
    assert single.source_names == ["Ars Technica"]


def test_cluster_articles_corroborates_across_domains_and_dedups_outlet_families() -> None:
    articles = [
        # Cross-domain pair: ingested under different domains, independent outlets -> corroborated
        RawArticle(
            title="Fed Raises Benchmark Target Range to 4.25% Amid Persistent Services Inflation",
            description="FOMC policymakers cited 2.9% core services inflation and tightened monetary policy.",
            url="https://reuters.example.com/fed-hike",
            source_name="Reuters",
            domain_id="macro_markets_ma",
            domain_name="Macroeconomics, Markets & M&A",
            provider="rss",
        ),
        RawArticle(
            title="Federal Reserve Lifts Benchmark Target Range to 4.25% on Services Inflation",
            description="Monetary policymakers voted to raise rates amid sticky core services prices.",
            url="https://bloomberg.example.com/fed-hike",
            source_name="Bloomberg Markets",
            domain_id="geopolitics_trade_regulation",
            domain_name="Geopolitics, Trade & Tech Regulation",
            provider="rss",
        ),
        # Same-parent publisher pair (CNBC Economy + CNBC Finance) -> merged, NOT self-corroborated
        RawArticle(
            title="Oracle Data Center Backlog Reaches $98 Billion in Fiscal Q3",
            description="Cloud GPU infrastructure demand expanded remaining performance obligations.",
            url="https://cnbc.example.com/economy/oracle-backlog",
            source_name="CNBC Economy",
            domain_id="macro_markets_ma",
            domain_name="Macroeconomics, Markets & M&A",
            provider="rss",
        ),
        RawArticle(
            title="Oracle Reports $98 Billion Cloud Data Center Backlog for Fiscal Q3",
            description="Infrastructure GPU demand drove remaining performance obligations higher.",
            url="https://cnbc.example.com/finance/oracle-backlog",
            source_name="CNBC Finance",
            domain_id="macro_markets_ma",
            domain_name="Macroeconomics, Markets & M&A",
            provider="rss",
        ),
        # Unrelated stories sharing only 'AI' and '2027' -> must stay separate
        RawArticle(
            title="Brussels Finalizes AI Compliance Rules for 2027 Enforcement",
            description="European regulators published model evaluation filing timelines.",
            url="https://example.com/brussels-ai",
            source_name="The Hill Technology",
            domain_id="geopolitics_trade_regulation",
            domain_name="Geopolitics, Trade & Tech Regulation",
            provider="rss",
        ),
        RawArticle(
            title="Tokyo Auto Makers Test AI Robotics Sensors Ahead of 2027 Rollout",
            description="Automotive assembly lines evaluate vision actuators in Kyushu plants.",
            url="https://example.com/tokyo-robotics",
            source_name="BBC Business",
            domain_id="semiconductors_supply_chain",
            domain_name="Semiconductors & Global Supply Chains",
            provider="rss",
        ),
    ]

    clusters = cluster_articles(articles)
    assert len(clusters) == 4

    fed_cluster = next(c for c in clusters if "4.25%" in c.canonical_title)
    assert fed_cluster.is_corroborated is True
    assert fed_cluster.independent_outlet_count == 2
    assert set(fed_cluster.source_names) == {"Reuters", "Bloomberg Markets"}

    oracle_cluster = next(c for c in clusters if "Oracle" in c.canonical_title)
    assert len(oracle_cluster.articles) == 2
    assert oracle_cluster.independent_outlet_count == 1
    assert oracle_cluster.is_corroborated is False


def test_cluster_articles_isolates_dedicated_and_first_party_domains() -> None:
    from news_brief.models import canonical_outlet_name

    assert canonical_outlet_name("Unit 42 Threat Research") == "palo alto networks"

    articles = [
        # Same underlying URL + similar text in core news vs. first-party blog -> must stay isolated
        RawArticle(
            title="AWS Rolls Out Ops Agent FinOps Preview for Cost Attribution",
            description="Amazon Web Services launched automated FinOps cost controls across AWS Organizations.",
            url="https://aws.amazon.com/blogs/aws/ops-agent-finops/?utm_source=rss",
            source_name="AWS News Blog",
            domain_id="frontier_labs_tech_blogs",
            domain_name="Frontier Labs Tech Blogs",
            provider="rss",
        ),
        RawArticle(
            title="AWS Rolls Out Ops Agent FinOps Preview for Enterprise Cost Attribution",
            description="Independent analysis of AWS automated FinOps cost controls across cloud accounts.",
            url="https://techcrunch.com/aws-ops-agent-finops",
            source_name="TechCrunch",
            domain_id="ai_cloud_compute",
            domain_name="AI, Cloud & Compute Infrastructure",
            provider="rss",
        ),
        RawArticle(
            title="Palo Alto Networks Publishes PAN-OS 11.2 Security Advisory and Unit 42 Brief",
            description="Advisory addresses PAN-OS signature validation vulnerability with patched maintenance release.",
            url="https://security.paloaltonetworks.com/CVE-2026-0342",
            source_name="Palo Alto Networks Security Advisories",
            domain_id="palo_alto_networks_news",
            domain_name="Palo Alto Networks News",
            provider="rss",
        ),
        RawArticle(
            title="Unit 42 Reports PAN-OS 11.2 Security Advisory Remediation Steps",
            description="Unit 42 threat researchers detailed PAN-OS signature validation mitigation guidance.",
            url="https://unit42.paloaltonetworks.com/pan-os-11-2-advisory",
            source_name="Unit 42 Threat Research",
            domain_id="palo_alto_networks_news",
            domain_name="Palo Alto Networks News",
            provider="rss",
        ),
    ]

    clusters = cluster_articles(
        articles,
        isolated_domain_ids={"frontier_labs_tech_blogs", "palo_alto_networks_news"},
    )
    by_domain = {}
    for c in clusters:
        by_domain.setdefault(c.domain_id, []).append(c)

    assert len(by_domain["frontier_labs_tech_blogs"]) == 1
    assert len(by_domain["ai_cloud_compute"]) == 1
    assert by_domain["frontier_labs_tech_blogs"][0].source_names == ["AWS News Blog"]
    assert by_domain["ai_cloud_compute"][0].source_names == ["TechCrunch"]
    # Unit 42 + PANW Security Advisories share canonical parent -> NOT falsely corroborated
    panw_cluster = by_domain["palo_alto_networks_news"][0]
    assert panw_cluster.independent_outlet_count == 1
    assert panw_cluster.is_corroborated is False


def test_cluster_articles_preferred_domains_and_broadcast_corroboration() -> None:
    articles = [
        # Same real-world story appears in core cyber AND dedicated PANW -> merges into PANW
        RawArticle(
            title="Palo Alto Networks Patches Critical PAN-OS 11.2 Auth Bypass CVE-2026-9910",
            description="CISA ordered federal agencies to patch PAN-OS firewalls within 72 hours.",
            url="https://www.bleepingcomputer.com/news/security/pan-os-cve-2026-9910/",
            source_name="BleepingComputer",
            domain_id="cybersecurity_enterprise",
            domain_name="Cybersecurity & Enterprise Software",
            provider="rss",
        ),
        RawArticle(
            title="PAN-OS 11.2 Auth Bypass CVE-2026-9910 Fixed by Palo Alto Networks",
            description="Palo Alto Networks issued emergency updates for PAN-OS CVE-2026-9910.",
            url="https://security.paloaltonetworks.com/CVE-2026-9910",
            source_name="Palo Alto Networks Security Advisories",
            domain_id="palo_alto_networks_news",
            domain_name="Palo Alto Networks News",
            provider="rss",
        ),
        # Single-source AP story that should get corroborated by NPR News Now bulletin
        RawArticle(
            title="Senate Approves $890 Billion Defense Authorization Bill 74-22",
            description="Lawmakers cleared the annual defense package with funding for missile defenses.",
            url="https://apnews.com/article/senate-defense-890b",
            source_name="Associated Press",
            domain_id="us_international_politics",
            domain_name="US & International Politics",
            provider="exa",
        ),
        # Single-source NPR print article must NOT self-corroborate with NPR News Now
        RawArticle(
            title="Federal Reserve Holds Benchmark Rate Steady at 4.00 Percent",
            description="Chair warned inflation progress slowed in Q4 services readings.",
            url="https://www.npr.org/2026/12/22/fed-rate-hold",
            source_name="NPR Business",
            domain_id="macro_markets_ma",
            domain_name="Macroeconomics, Markets & M&A",
            provider="rss",
        ),
        # Broadcast corroboration items
        RawArticle(
            title="Senate Passes $890 Billion Defense Authorization Bill 74-22",
            description="The defense authorization package clears the Senate with missile defense funds.",
            url="https://www.npr.org/podcasts/500005/npr-news-now",
            source_name="NPR News Now",
            domain_id="__corroboration__",
            domain_name="Broadcast Corroboration",
            provider="broadcast_corroboration",
        ),
        RawArticle(
            title="Federal Reserve Holds Benchmark Rate Steady at 4.00 Percent",
            description="NPR News Now reports Chair warned inflation slowed in Q4 services.",
            url="https://www.npr.org/podcasts/500005/npr-news-now",
            source_name="NPR News Now",
            domain_id="__corroboration__",
            domain_name="Broadcast Corroboration",
            provider="broadcast_corroboration",
        ),
        RawArticle(
            title="Unmatched Local Weather Update in Midwest",
            description="Heavy snow expected across Minneapolis overnight.",
            url="https://www.npr.org/podcasts/500005/npr-news-now",
            source_name="NPR News Now",
            domain_id="__corroboration__",
            domain_name="Broadcast Corroboration",
            provider="broadcast_corroboration",
        ),
    ]

    clusters = cluster_articles(
        articles,
        isolated_domain_ids={"frontier_labs_tech_blogs", "news_podcasts"},
        preferred_domain_ids={"palo_alto_networks_news"},
    )

    # Unmatched broadcast item must NOT create a standalone cluster
    assert all(c.domain_id != "__corroboration__" for c in clusters)
    assert len(clusters) == 3

    # Preferred dedicated topic wins merged PANW cluster (no repeat in cybersecurity_enterprise)
    assert all(c.domain_id != "cybersecurity_enterprise" for c in clusters)
    panw = next(c for c in clusters if c.domain_id == "palo_alto_networks_news")
    assert panw.is_corroborated is True
    assert len(panw.articles) == 2

    # Defense bill gets corroborated by NPR News Now
    defense = next(c for c in clusters if c.domain_id == "us_international_politics")
    assert defense.is_corroborated is True
    assert "NPR News Now" in defense.source_names

    # NPR print story does NOT self-corroborate with NPR News Now
    fed = next(c for c in clusters if c.domain_id == "macro_markets_ma")
    assert fed.is_corroborated is False
    assert fed.independent_outlet_count == 1


