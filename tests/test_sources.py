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


def test_demo_source_covers_all_six_configured_domains() -> None:
    config: BriefConfig = load_brief_config()
    assert len(config.domains) == 6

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

