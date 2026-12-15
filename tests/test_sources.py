"""Tests for NewsAPI adapter, RSS adapter, fallback orchestration, and Demo source."""

from __future__ import annotations

import httpx
import pytest

from news_brief.config import BriefConfig, DomainConfig, RSSFeedConfig, load_brief_config
from news_brief.sources.base import SourceFetchError, ingest_articles
from news_brief.sources.demo import DemoNewsSource
from news_brief.sources.newsapi import NewsAPISource
from news_brief.sources.rss import RSSNewsSource


def _sample_domain() -> DomainConfig:
    return DomainConfig(
        id="ai_cloud_compute",
        name="AI, Cloud & Compute Infrastructure",
        short_label="AI & Cloud",
        newsapi_query="artificial intelligence",
        rss_feeds=[RSSFeedConfig(name="Test Wire", url="https://feeds.example.com/tech.xml")],
    )


def test_newsapi_source_parses_articles_and_skips_removed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Api-Key"] == "secret-key"
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "articles": [
                    {
                        "title": "[Removed]",
                        "url": "https://removed.com",
                        "source": {"name": "[Removed]"},
                    },
                    {
                        "title": "Hyperscaler Announces 500MW Geothermal Data Center",
                        "description": "Construction begins in Q2 2027.",
                        "content": "Full filing details [+800 chars]",
                        "url": "https://wire.example.com/geothermal-dc",
                        "source": {"name": "Wire Service"},
                        "publishedAt": "2026-12-06T10:00:00Z",
                    },
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = NewsAPISource(api_key="secret-key", client=client)
    articles = source.fetch_domain(_sample_domain(), lookback_hours=24, max_articles=5)

    assert len(articles) == 1
    assert articles[0].source_name == "Wire Service"
    assert articles[0].provider == "newsapi"
    assert "[+800 chars]" not in articles[0].combined_text


def test_newsapi_source_raises_on_rate_limit() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"status": "error", "message": "Rate limit exceeded"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = NewsAPISource(api_key="secret-key", client=client)
    with pytest.raises(SourceFetchError, match="HTTP 429"):
        source.fetch_domain(_sample_domain(), lookback_hours=24, max_articles=5)


def test_rss_source_parses_xml_and_strips_html() -> None:
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Test Tech Feed</title>
        <item>
          <title>TSMC Expands Arizona Packaging Line</title>
          <link>https://feeds.example.com/article-1</link>
          <description>&lt;p&gt;Capex rises by &lt;b&gt;$4.2B&lt;/b&gt; for 2027 output.&lt;/p&gt;</description>
          <pubDate>Sun, 06 Dec 2026 12:00:00 GMT</pubDate>
        </item>
      </channel>
    </rss>"""

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=rss_xml)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = RSSNewsSource(client=client)
    articles = source.fetch_domain(_sample_domain(), lookback_hours=48, max_articles=5)

    assert len(articles) == 1
    assert articles[0].title == "TSMC Expands Arizona Packaging Line"
    assert articles[0].description == "Capex rises by $4.2B for 2027 output."
    assert articles[0].provider == "rss"


def test_demo_source_covers_all_configured_domains_and_isolates_first_party_blogs() -> None:
    config: BriefConfig = load_brief_config()
    assert len(config.domains) == 10

    first_party_names = {
        "OpenAI News",
        "Google DeepMind",
        "Google AI Blog",
        "AWS News Blog",
        "Microsoft Azure Blog",
        "NVIDIA Newsroom",
        "Microsoft Official Blog",
        "Cloudflare Blog",
    }
    blogs_domain = next(d for d in config.domains if d.id == "frontier_labs_tech_blogs")
    assert blogs_domain.section_type == "first_party_blog"
    assert {f.name for f in blogs_domain.rss_feeds} == first_party_names

    for domain in config.domains:
        if domain.section_type == "news":
            assert first_party_names.isdisjoint({f.name for f in domain.rss_feeds})

    articles, providers = ingest_articles(config, demo=True)
    assert providers == [DemoNewsSource.name]
    domain_ids = {a.domain_id for a in articles}
    assert domain_ids == {d.id for d in config.domains}


def test_rss_source_interleaves_feeds_round_robin() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    now = datetime.now(timezone.utc)

    def _make_rss(prefix: str, count: int, age_hours: int) -> bytes:
        pub = format_datetime(now - timedelta(hours=age_hours))
        items = "".join(
            f"<item><title>{prefix} Story {i}</title>"
            f"<link>https://feeds.example.com/{prefix.lower()}-{i}</link>"
            f"<description>Details {i}</description>"
            f"<pubDate>{pub}</pubDate></item>"
            for i in range(1, count + 1)
        )
        return f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>{prefix}</title>{items}</channel></rss>'.encode()

    fast_xml = _make_rss("Fast", 5, age_hours=1)
    slow_xml = _make_rss("Slow", 3, age_hours=10)

    domain = DomainConfig(
        id="macro_markets_ma",
        name="Macroeconomics, Markets & M&A",
        short_label="Macro & M&A",
        newsapi_query="macro",
        rss_feeds=[
            RSSFeedConfig(name="Fast Wire", url="https://feeds.example.com/fast.xml"),
            RSSFeedConfig(name="Slow Regulatory", url="https://feeds.example.com/slow.xml"),
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "fast.xml" in str(request.url):
            return httpx.Response(200, content=fast_xml)
        return httpx.Response(200, content=slow_xml)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = RSSNewsSource(client=client)
    articles = source.fetch_domain(domain, lookback_hours=24, max_articles=4)

    assert len(articles) == 4
    source_counts = {name: sum(1 for a in articles if a.source_name == name) for name in ("Fast Wire", "Slow Regulatory")}
    assert source_counts == {"Fast Wire": 2, "Slow Regulatory": 2}


def test_gdelt_source_parses_articles_normalizes_domains_and_handles_429() -> None:
    from news_brief.sources.gdelt import GDELTNewsSource

    domain = DomainConfig(
        id="semiconductors_supply_chain",
        name="Semiconductors & Global Supply Chains",
        short_label="Semis & Supply",
        newsapi_query="semiconductor",
        gdelt_query="(semiconductor OR TSMC) sourcelang:english",
    )

    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        assert "api.gdeltproject.org" in str(request.url)
        if attempts["count"] == 1:
            return httpx.Response(429, text="Please limit requests")
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "url": "https://www.reuters.com/technology/tsmc-arizona-2026",
                        "title": "TSMC Expands Arizona Advanced Packaging Output",
                        "seendate": "20261214T183000Z",
                        "domain": "reuters.com",
                        "language": "English",
                    },
                    {
                        "url": "https://www.dailymail.co.uk/tabloid-story",
                        "title": "Excluded Tabloid Story",
                        "seendate": "20261214T180000Z",
                        "domain": "dailymail.co.uk",
                        "language": "English",
                    },
                    {
                        "url": "https://example.es/noticia",
                        "title": "Non-English Article",
                        "seendate": "20261214T170000Z",
                        "domain": "example.es",
                        "language": "Spanish",
                    },
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = GDELTNewsSource(
        exclude_domains=["dailymail.co.uk"],
        min_interval_seconds=0.0,
        retry_wait_seconds=0.0,
        max_retries=1,
        client=client,
    )
    articles = source.fetch_domain(domain, lookback_hours=24, max_articles=6)

    assert attempts["count"] == 2
    assert len(articles) == 1
    assert articles[0].source_name == "Reuters"
    assert articles[0].provider == "gdelt"
    assert articles[0].published_at is not None
    assert articles[0].published_at.year == 2026

    # Persistent HTTP failure returns [] gracefully without raising
    err_client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503, text="down")))
    err_source = GDELTNewsSource(min_interval_seconds=0.0, retry_wait_seconds=0.0, client=err_client)
    assert err_source.fetch_domain(domain, lookback_hours=24, max_articles=6) == []


def test_guardian_api_source_returns_full_body_text_and_skips_guardian_rss() -> None:
    from unittest.mock import patch

    from news_brief.models import RawArticle
    from news_brief.sources.guardian import GuardianAPISource

    domain = DomainConfig(
        id="ai_cloud_compute",
        name="AI, Cloud & Compute Infrastructure",
        short_label="AI & Cloud",
        newsapi_query="ai",
        guardian_sections=["technology"],
        rss_feeds=[
            RSSFeedConfig(name="The Guardian Technology", url="https://www.theguardian.com/technology/rss"),
            RSSFeedConfig(name="TechCrunch", url="https://techcrunch.com/feed/"),
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["section"] == "technology"
        assert request.url.params["show-fields"] == "trailText,bodyText"
        assert request.url.params["api-key"] == "guard-key"
        return httpx.Response(
            200,
            json={
                "response": {
                    "results": [
                        {
                            "webTitle": "UK Regulators Review Cloud AI Competition",
                            "webUrl": "https://www.theguardian.com/technology/2026/dec/14/cloud-ai-review",
                            "webPublicationDate": "2026-12-14T15:00:00Z",
                            "fields": {
                                "trailText": "<p>Watchdog probes <strong>cloud</strong> lock-in.</p>",
                                "bodyText": "Full clean body text from Guardian Open Platform API.",
                            },
                        }
                    ]
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    guardian = GuardianAPISource(api_key="guard-key", client=client)
    items = guardian.fetch_domain(domain, lookback_hours=24, max_articles=5)

    assert len(items) == 1
    assert items[0].source_name == "The Guardian"
    assert items[0].provider == "guardian_api"
    assert items[0].description == "Watchdog probes cloud lock-in."
    assert items[0].content == "Full clean body text from Guardian Open Platform API."

    cfg = BriefConfig(domains=[domain])
    cfg.sources.enable_gdelt = False

    with (
        patch("news_brief.sources.guardian.GuardianAPISource.fetch_domain", return_value=items),
        patch("news_brief.sources.rss.RSSNewsSource.fetch_domain", return_value=[]) as mock_rss_fetch,
    ):
        articles, providers = ingest_articles(cfg, guardian_api_key="guard-key")
        assert len(articles) == 1
        assert GuardianAPISource.name in providers
        assert mock_rss_fetch.call_args.kwargs["exclude_url_substrings"] == ("theguardian.com",)

    # Without guardian_api_key, Guardian RSS is NOT excluded
    fallback_art = RawArticle(
        title="Fallback RSS Item",
        url="https://www.theguardian.com/technology/fallback",
        source_name="The Guardian Technology",
        domain_id="ai_cloud_compute",
        domain_name="AI, Cloud & Compute Infrastructure",
        provider="rss",
    )
    with patch("news_brief.sources.rss.RSSNewsSource.fetch_domain", return_value=[fallback_art]) as mock_rss_fetch:
        articles_no_key, _ = ingest_articles(cfg, guardian_api_key=None)
        assert len(articles_no_key) == 1
        assert mock_rss_fetch.call_args.kwargs["exclude_url_substrings"] == ()


def test_macro_market_fetcher_parses_fred_csv_and_yahoo_closes() -> None:
    from news_brief.sources.macro_market import MacroMarketFetcher

    csv_payloads = {
        "DFF": "observation_date,DFF\n2026-12-09,.\n2026-12-10,4.14\n2026-12-11,4.14\n",
        "DGS10": "observation_date,DGS10\n2026-12-10,4.83\n2026-12-11,4.88\n",
        "DGS2": "observation_date,DGS2\n2026-12-10,4.78\n2026-12-11,4.74\n",
        "CPIAUCSL": (
            "observation_date,CPIAUCSL\n"
            "2025-11-01,325.0\n"
            "2026-10-01,334.0\n"
            "2026-11-01,334.75\n"
        ),
        "PCEPILFE": (
            "observation_date,PCEPILFE\n"
            "2025-10-01,125.0\n"
            "2026-09-01,128.5\n"
            "2026-10-01,129.0\n"
        ),
    }
    yahoo_payloads = {
        "^GSPC": (6900.0, 7000.0),
        "^IXIC": (23500.0, 23300.0),
        "^SOX": (8800.0, 8888.0),
        "NVDA": (120.0, 126.0),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "fredgraph.csv" in url:
            sid = request.url.params["id"]
            return httpx.Response(200, text=csv_payloads[sid])
        if "api.stlouisfed.org" in url:
            sid = request.url.params["series_id"]
            rows = [ln.split(",") for ln in csv_payloads[sid].strip().splitlines()[1:]]
            return httpx.Response(200, json={"observations": [{"date": d, "value": v} for d, v in rows]})
        for sym, (c1, c2) in yahoo_payloads.items():
            if sym in url:
                return httpx.Response(
                    200,
                    json={
                        "chart": {
                            "result": [
                                {
                                    "timestamp": [1797033600, 1797120000],
                                    "indicators": {"quote": [{"close": [c1, c2]}]},
                                }
                            ]
                        }
                    },
                )
        # Simulate partial failure on TSM
        return httpx.Response(500, text="unavailable")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    indicators = MacroMarketFetcher(client=client).fetch()

    by_label = {ind.label: ind for ind in indicators}
    assert by_label["Fed Funds"].value == "4.14%"
    assert by_label["Fed Funds"].change == "unch"
    assert by_label["10Y Treasury"].value == "4.88%"
    assert by_label["10Y Treasury"].change == "+5 bps"
    assert by_label["2Y Treasury"].change == "-4 bps"
    assert by_label["US CPI (YoY)"].value == "3.0%"
    assert "+0.22% MoM" in by_label["US CPI (YoY)"].change
    assert by_label["Core PCE (YoY)"].value == "3.2%"
    assert by_label["S&P 500"].value == "7,000.00"
    assert by_label["S&P 500"].change == "+1.45%"
    assert by_label["NVIDIA"].value == "$126.00"
    assert by_label["NVIDIA"].change == "+5.00%"
    assert "TSMC" not in by_label  # partial failure skipped cleanly

    # Also verify optional fred_api_key JSON API path
    api_indicators = MacroMarketFetcher(fred_api_key="fred-key", client=client).fetch()
    assert any(ind.label == "Fed Funds" and ind.value == "4.14%" for ind in api_indicators)


def test_rss_source_extracts_google_news_publisher_and_strips_suffix() -> None:
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Google News - Palo Alto Networks</title>
        <item>
          <title>Cortex XDR Launches Virtual Patching - SiliconANGLE</title>
          <link>https://news.google.com/rss/articles/example-1</link>
          <description>Virtual patching blocks NemesIIS exploitation.</description>
          <pubDate>Mon, 14 Dec 2026 12:00:00 GMT</pubDate>
          <source url="https://siliconangle.com">SiliconANGLE</source>
        </item>
      </channel>
    </rss>"""

    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=rss_xml)))
    domain = DomainConfig(
        id="palo_alto_networks_news",
        name="Palo Alto Networks News",
        short_label="Palo Alto Networks",
        section_type="dedicated_topic",
        rss_feeds=[
            RSSFeedConfig(
                name="Google News — Palo Alto Networks",
                url="https://news.google.com/rss/search?q=PANW",
            )
        ],
    )
    articles = RSSNewsSource(client=client).fetch_domain(domain, lookback_hours=72, max_articles=5)
    assert len(articles) == 1
    assert articles[0].source_name == "SiliconANGLE"
    assert articles[0].title == "Cortex XDR Launches Virtual Patching"


def test_ingest_articles_respects_per_domain_lookback_and_required_keywords() -> None:
    from unittest.mock import patch

    from news_brief.models import RawArticle

    domain = DomainConfig(
        id="palo_alto_networks_news",
        name="Palo Alto Networks News",
        short_label="Palo Alto Networks",
        section_type="dedicated_topic",
        lookback_hours=72,
        required_keywords=["palo alto", "panw", "unit 42"],
        rss_feeds=[RSSFeedConfig(name="Yahoo Finance (PANW)", url="https://feeds.example.com/panw.xml")],
    )
    cfg = BriefConfig(domains=[domain])
    cfg.sources.enable_gdelt = False

    kept = RawArticle(
        title="Palo Alto Networks Raises FY27 Guidance After CyberArk Close",
        url="https://example.com/panw-guidance",
        source_name="Yahoo Finance (PANW)",
        domain_id=domain.id,
        domain_name=domain.name,
        provider="rss",
    )
    dropped = RawArticle(
        title="Snowflake Named Top Enterprise Software Pick for 2027",
        description="BTIG issued bullish software sector call.",
        url="https://example.com/snowflake-top-pick",
        source_name="Seeking Alpha (PANW)",
        domain_id=domain.id,
        domain_name=domain.name,
        provider="rss",
    )

    with patch("news_brief.sources.rss.RSSNewsSource.fetch_domain", return_value=[kept, dropped]) as mock_rss:
        articles, _ = ingest_articles(cfg)

    assert mock_rss.call_args.kwargs["lookback_hours"] == 72
    assert len(articles) == 1
    assert articles[0].url == kept.url


