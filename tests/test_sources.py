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
    assert len(config.domains) == 11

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

    podcasts_domain = next(d for d in config.domains if d.id == "news_podcasts")
    assert podcasts_domain.section_type == "podcast"
    assert podcasts_domain.max_stories == 7
    assert {f.name for f in podcasts_domain.rss_feeds} == {
        "Breaking Points",
        "Tech Brew Ride Home",
        "The a16z Show",
        "The Daily (NYT)",
        "Mehdi Unfiltered",
        "Pivot",
        "Andrew Yang Podcast",
    }
    assert {f.name for f in config.sources.corroboration_podcasts} == {"NPR News Now"}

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


def test_podcast_source_parses_truncated_xml_uses_srt_transcript_and_skips_trailer() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    from news_brief.sources.podcast import PodcastRSSSource

    now = datetime.now(timezone.utc)
    pub_trailer = format_datetime(now - timedelta(hours=1))
    pub_full = format_datetime(now - timedelta(hours=2))

    # Intentionally omit closing </channel></rss> and append a partial <item> to mimic streamed truncation.
    truncated_rss = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" '
        'xmlns:podcast="https://podcastindex.org/namespace/1.0">'
        "<channel><title>Breaking Points</title>"
        f"<item><title>Show Trailer Teaser</title>"
        f"<link>https://feeds.example.com/bp-trailer</link>"
        f"<pubDate>{pub_trailer}</pubDate>"
        "<itunes:duration>1:30</itunes:duration>"
        "<description>Short promo clip.</description>"
        '<enclosure url="https://cdn.example.com/trailer.mp3" type="audio/mpeg" length="5000" />'
        "</item>"
        f"<item><title>Full Episode: Tariffs and Permitting Debate</title>"
        f"<link>https://feeds.example.com/bp-ep1</link>"
        f"<pubDate>{pub_full}</pubDate>"
        "<itunes:duration>48:15</itunes:duration>"
        "<description>Show notes summary of full episode.</description>"
        '<enclosure url="https://cdn.example.com/ep1.mp3" type="audio/mpeg" length="45000000" />'
        '<podcast:transcript url="https://feeds.example.com/ep1.srt" type="application/srt" />'
        "</item>"
        "<item><title>Truncated Older Item"
    ).encode("utf-8")

    srt_body = (
        "1\n00:00:01,000 --> 00:00:06,000\n"
        "Welcome to Breaking Points. Today we examine Senate budget negotiations and appropriations timelines.\n\n"
        "2\n00:00:07,000 --> 00:00:14,000\n"
        "In the second segment, panelists track manufacturing input prices and electric grid transformer costs.\n\n"
        "3\n00:00:15,000 --> 00:00:22,000\n"
        "In the third segment, state utility commissioners discuss high-voltage transmission cost-sharing rules.\n\n"
        "4\n00:00:23,000 --> 00:00:30,000\n"
        "Congressional aides noted formal markup begins Thursday afternoon with bi-partisan sponsors aligned.\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("feed.xml"):
            return httpx.Response(200, content=truncated_rss)
        if url.endswith("ep1.srt"):
            return httpx.Response(200, text=srt_body)
        raise AssertionError(f"Unexpected HTTP request: {url}")

    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        rss_feeds=[RSSFeedConfig(name="Breaking Points", url="https://feeds.example.com/feed.xml")],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = PodcastRSSSource(client=client, min_duration_seconds=180)
    articles = source.fetch_domain(domain, lookback_hours=72, max_articles=4)

    assert len(articles) == 1
    assert articles[0].provider == "podcast"
    assert articles[0].source_name == "Breaking Points"
    assert articles[0].title == "Full Episode: Tariffs and Permitting Debate"
    assert articles[0].url == "https://feeds.example.com/bp-ep1"
    assert "Transcript Mode: RSS Transcript (Verbatim)" in articles[0].content
    assert "00:00:01,000 -->" not in articles[0].content
    assert "Senate budget negotiations" in articles[0].content


def test_podcast_source_enclosure_fallback_and_gemini_audio_upload() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    from types import SimpleNamespace

    from news_brief.sources.podcast import PodcastRSSSource

    now = datetime.now(timezone.utc)
    pub = format_datetime(now - timedelta(hours=3))
    # Tech Brew Ride Home style: empty <link> tag, audio in <enclosure>, no <podcast:transcript>.
    rss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
        "<channel><title>Tech Brew Ride Home</title>"
        "<item><title>AI Inference Costs and Cloud Capex</title>"
        "<link></link>"
        f"<pubDate>{pub}</pubDate>"
        "<itunes:duration>18:40</itunes:duration>"
        "<description>Daily roundup of enterprise AI infrastructure news.</description>"
        '<enclosure url="https://cdn.example.com/ridehome.mp3" type="audio/mpeg" length="12345" />'
        "</item></channel></rss>"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("ridehome.xml"):
            return httpx.Response(200, content=rss_xml)
        if url.endswith("ridehome.mp3"):
            return httpx.Response(200, content=b"ID3-fake-mp3-audio-payload", headers={"content-length": "25"})
        raise AssertionError(f"Unexpected HTTP request: {url}")

    deleted_names: list[str] = []
    polled_names: list[str] = []
    uploaded_calls: list[dict[str, object]] = []

    class _FakeFiles:
        def upload(self, *, file: str, config: object) -> SimpleNamespace:
            uploaded_calls.append({"file": file, "config": config})
            return SimpleNamespace(name="files/audio-123", state=SimpleNamespace(name="PROCESSING"))

        def get(self, *, name: str) -> SimpleNamespace:
            polled_names.append(name)
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def delete(self, *, name: str) -> None:
            deleted_names.append(name)

    from news_brief.models import PodcastStoryDraft

    draft = PodcastStoryDraft(
        neutral_headline="Tech Brew Ride Home Covers Enterprise Inference Costs",
        key_facts=[
            "Host noted enterprise inference costs dropped 28% year-over-year.",
            "Cloud providers expanded custom silicon deployments across regional clusters.",
        ],
        detailed_analysis=[
            "Paragraph 1 summarizes inference pricing shifts and enterprise adoption.",
            "Paragraph 2 unpacks cloud capital expenditure and accelerator capacity trends.",
            "Paragraph 3 assesses competitive positioning for enterprise AI buyers.",
        ],
        strategic_implication="Benchmark inference unit costs quarterly against hybrid routing options.",
        impact="MEDIUM",
    )

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> SimpleNamespace:
            return SimpleNamespace(parsed=draft, text=draft.model_dump_json())

    fake_genai = SimpleNamespace(files=_FakeFiles(), models=_FakeModels())
    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        rss_feeds=[RSSFeedConfig(name="Tech Brew Ride Home", url="https://feeds.example.com/ridehome.xml")],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = PodcastRSSSource(
        gemini_api_key="test-key",
        poll_interval_seconds=0.0,
        client=client,
        genai_client=fake_genai,
    )
    articles = source.fetch_domain(domain, lookback_hours=72, max_articles=4)

    assert len(articles) == 1
    assert articles[0].url == "https://cdn.example.com/ridehome.mp3"
    assert articles[0].provider == "podcast"
    assert articles[0].pre_extracted_story == draft
    assert "MP3 Audio (Gemini Structured Brief)" in articles[0].content
    assert "inference pricing shifts and enterprise adoption" in articles[0].content
    assert "enterprise inference costs dropped 28%" in articles[0].pre_extracted_story.key_facts[0]
    assert len(uploaded_calls) == 1
    assert polled_names == ["files/audio-123"]
    assert deleted_names == ["files/audio-123"]


def test_podcast_source_falls_back_to_show_notes_when_no_key_or_download_fails() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    from news_brief.sources.podcast import PodcastRSSSource

    now = datetime.now(timezone.utc)
    pub = format_datetime(now - timedelta(hours=4))
    rss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
        "<channel><title>The Daily</title>"
        "<item><title>Municipal Transit Funding Explained</title>"
        "<link>https://www.nytimes.com/the-daily</link>"
        f"<pubDate>{pub}</pubDate>"
        "<itunes:duration>29:10</itunes:duration>"
        "<description>Host Michael Barbaro examines regional subway financing and rider fare impacts.</description>"
        '<enclosure url="https://cdn.example.com/daily.mp3" type="audio/mpeg" length="22000" />'
        "</item></channel></rss>"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("daily.xml"):
            return httpx.Response(200, content=rss_xml)
        return httpx.Response(404, text="Not Found")

    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        rss_feeds=[RSSFeedConfig(name="The Daily", url="https://feeds.example.com/daily.xml")],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))

    # Case 1: no API key -> immediate Show Notes fallback without audio download
    articles_no_key = PodcastRSSSource(gemini_api_key=None, client=client).fetch_domain(
        domain, lookback_hours=72, max_articles=4
    )
    assert len(articles_no_key) == 1
    assert "Transcript Mode: Show Notes" in articles_no_key[0].content
    assert "regional subway financing" in articles_no_key[0].content

    # Case 2: API key provided, audio download returns 404 -> graceful Show Notes fallback
    from types import SimpleNamespace

    articles_404 = PodcastRSSSource(
        gemini_api_key="test-key",
        client=client,
        genai_client=SimpleNamespace(),
    ).fetch_domain(domain, lookback_hours=72, max_articles=4)
    assert len(articles_404) == 1
    assert "Transcript Mode: Show Notes" in articles_404[0].content
    assert "regional subway financing" in articles_404[0].content


def test_ingest_articles_routes_podcast_domain_to_podcast_source() -> None:
    from unittest.mock import patch

    from news_brief.models import RawArticle

    podcast_domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        lookback_hours=72,
        rss_feeds=[RSSFeedConfig(name="Breaking Points", url="https://feeds.example.com/bp.xml")],
    )
    cfg = BriefConfig(domains=[podcast_domain])
    cfg.sources.enable_gdelt = False

    ep_article = RawArticle(
        title="Breaking Points Episode",
        url="https://feeds.example.com/bp-ep1",
        source_name="Breaking Points",
        domain_id="news_podcasts",
        domain_name="News Podcasts",
        provider="podcast",
    )

    with (
        patch("news_brief.sources.podcast.PodcastRSSSource.fetch_domain", return_value=[ep_article]) as mock_pod,
        patch("news_brief.sources.rss.RSSNewsSource.fetch_domain") as mock_rss,
    ):
        articles, providers = ingest_articles(cfg, gemini_api_key="test-key", podcast_model="gemini-4-hydrogen")

    mock_pod.assert_called_once()
    mock_rss.assert_not_called()
    assert len(articles) == 1
    assert articles[0].provider == "podcast"
    assert "Podcast RSS & Transcripts" in providers


def test_podcast_source_skips_titled_trailers_and_allows_short_bulletins() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    from news_brief.sources.podcast import PodcastRSSSource

    now = datetime.now(timezone.utc)
    pub_trailer = format_datetime(now - timedelta(hours=1))
    pub_bulletin = format_datetime(now - timedelta(hours=2))
    pub_short = format_datetime(now - timedelta(hours=1))

    npr_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
        "<channel><title>NPR News Now</title>"
        f"<item><title>NPR News: Trailer</title>"
        f"<pubDate>{pub_trailer}</pubDate>"
        "<itunes:duration>300</itunes:duration>"
        "<description>Support public media trailer.</description>"
        '<enclosure url="https://cdn.example.com/npr-trailer.mp3" type="audio/mpeg" length="5000" />'
        "</item>"
        f"<item><title>10pm ET, December 15 | The latest headlines from NPR</title>"
        f"<pubDate>{pub_bulletin}</pubDate>"
        "<itunes:duration>280</itunes:duration>"
        "<description>The latest headlines from NPR.</description>"
        '<enclosure url="https://cdn.example.com/npr-10pm.mp3" type="audio/mpeg" length="4500000" />'
        "</item></channel></rss>"
    ).encode("utf-8")

    short_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
        "<channel><title>Brief Bulletin</title>"
        f"<item><title>Midday News Brief</title>"
        f"<pubDate>{pub_short}</pubDate>"
        "<itunes:duration>150</itunes:duration>"
        "<description>Two-and-a-half minute news roundup.</description>"
        '<enclosure url="https://cdn.example.com/midday.mp3" type="audio/mpeg" length="2400000" />'
        "</item></channel></rss>"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if "npr" in str(request.url):
            return httpx.Response(200, content=npr_xml)
        return httpx.Response(200, content=short_xml)

    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=6,
        rss_feeds=[
            RSSFeedConfig(name="NPR News Now", url="https://feeds.example.com/npr.xml"),
            RSSFeedConfig(name="Brief Bulletin", url="https://feeds.example.com/short.xml"),
        ],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = PodcastRSSSource(gemini_api_key=None, client=client)
    articles = source.fetch_domain(domain, lookback_hours=72, max_articles=6)

    assert len(articles) == 2
    assert articles[0].title == "10pm ET, December 15 | The latest headlines from NPR"
    assert articles[0].url == "https://cdn.example.com/npr-10pm.mp3"
    assert articles[1].title == "Midday News Brief"
    assert "Duration: 2 min" in articles[1].content


def test_podcast_genai_client_sets_bounded_http_options_and_gdelt_circuit_breaker() -> None:
    from unittest.mock import patch

    from news_brief.sources.gdelt import GDELTNewsSource
    from news_brief.sources.podcast import PodcastRSSSource

    captured_kwargs: dict[str, object] = {}

    def _fake_client(**kwargs: object) -> object:
        captured_kwargs.update(kwargs)
        return object()

    with patch("news_brief.sources.podcast.genai.Client", side_effect=_fake_client):
        PodcastRSSSource(gemini_api_key="test-key")._get_genai_client()

    opts = captured_kwargs["http_options"]
    assert opts.timeout == 90_000  # type: ignore[attr-defined]
    assert opts.retry_options.attempts == 1  # type: ignore[attr-defined]

    calls = 0

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectTimeout("TLS handshake timed out", request=request)

    gdelt_client = httpx.Client(transport=httpx.MockTransport(timeout_handler))
    gdelt = GDELTNewsSource(min_interval_seconds=0.0, client=gdelt_client)

    for idx in range(1, 5):
        dom = DomainConfig(
            id=f"dom_{idx}",
            name=f"Domain {idx}",
            short_label=f"Dom {idx}",
            gdelt_query="artificial intelligence",
        )
        assert gdelt.fetch_domain(dom, lookback_hours=24, max_articles=5) == []

    # Trips after 2 consecutive network timeouts -> 3rd & 4th domains make 0 HTTP requests
    assert calls == 2


def test_load_brief_config_sets_podcast_and_fallback_models() -> None:
    config = load_brief_config()
    assert config.llm.fact_extraction_model == "gemini-4-helium"
    assert config.llm.synthesis_model == "gemini-4-helium"
    assert config.llm.podcast_model == "gemini-4-helium"
    assert config.llm.fallback_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_load_brief_config_sets_selective_max_stories_overrides() -> None:
    config = load_brief_config()
    by_id = {d.id: d.max_stories for d in config.domains}
    assert config.brief.max_stories_per_domain_in_brief == 3
    for domain_id in (
        "ai_cloud_compute",
        "geopolitics_trade_regulation",
        "us_international_politics",
        "cybersecurity_enterprise",
        "macro_markets_ma",
        "nyc_news",
    ):
        assert by_id[domain_id] == 6, domain_id
    assert by_id["news_podcasts"] == 7
    for domain_id in (
        "semiconductors_supply_chain",
        "frontier_labs_tech_blogs",
        "toronto_news",
        "palo_alto_networks_news",
    ):
        assert by_id[domain_id] is None, domain_id


def test_podcast_source_falls_back_across_models_and_reuses_uploaded_file() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    from types import SimpleNamespace

    from news_brief.models import PodcastStoryDraft
    from news_brief.sources.podcast import PodcastRSSSource

    now = datetime.now(timezone.utc)
    pub = format_datetime(now - timedelta(hours=2))
    rss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
        "<channel><title>Tech Brew Ride Home</title>"
        "<item><title>AI Inference Costs and Cloud Capex</title>"
        "<link></link>"
        f"<pubDate>{pub}</pubDate>"
        "<itunes:duration>18:40</itunes:duration>"
        "<description>Daily roundup of enterprise AI infrastructure news.</description>"
        '<enclosure url="https://cdn.example.com/ridehome.mp3" type="audio/mpeg" length="12345" />'
        "</item></channel></rss>"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("ridehome.xml"):
            return httpx.Response(200, content=rss_xml)
        if url.endswith("ridehome.mp3"):
            return httpx.Response(200, content=b"ID3-fake-mp3-audio-payload", headers={"content-length": "25"})
        raise AssertionError(f"Unexpected HTTP request: {url}")

    uploaded_calls: list[dict[str, object]] = []
    deleted_names: list[str] = []
    called_models: list[str] = []
    fallback_draft = PodcastStoryDraft(
        neutral_headline="Fallback Model Transcribed Tech Brew Episode",
        key_facts=["Fallback model transcribed the show.", "Enterprise AI spending stayed elevated."],
        detailed_analysis=["Para 1.", "Para 2.", "Para 3."],
        strategic_implication="Maintain multi-model podcast failover.",
        impact="MEDIUM",
    )

    class _FakeFiles:
        def upload(self, *, file: str, config: object) -> SimpleNamespace:
            uploaded_calls.append({"file": file, "config": config})
            return SimpleNamespace(name="files/audio-fallback", state=SimpleNamespace(name="ACTIVE"))

        def get(self, *, name: str) -> SimpleNamespace:
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def delete(self, *, name: str) -> None:
            deleted_names.append(name)

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> SimpleNamespace:
            called_models.append(model)
            if model == "gemini-3.8-flash":
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED. GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded"
                )
            return SimpleNamespace(parsed=fallback_draft, text=fallback_draft.model_dump_json())

    fake_genai = SimpleNamespace(files=_FakeFiles(), models=_FakeModels())
    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        rss_feeds=[RSSFeedConfig(name="Tech Brew Ride Home", url="https://feeds.example.com/ridehome.xml")],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = PodcastRSSSource(
        gemini_api_key="test-key",
        model="gemini-3.8-flash",
        fallback_models=["gemini-3.5-flash-lite"],
        poll_interval_seconds=0.0,
        retry_wait_seconds=0.0,
        client=client,
        genai_client=fake_genai,
    )
    articles = source.fetch_domain(domain, lookback_hours=72, max_articles=4)

    assert len(articles) == 1
    assert called_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert len(uploaded_calls) == 1
    assert deleted_names == ["files/audio-fallback"]
    assert source._last_used_model == "gemini-3.5-flash-lite"
    assert articles[0].pre_extracted_story == fallback_draft
    assert "MP3 Audio (Gemini Structured Brief)" in articles[0].content


def test_podcast_source_fast_failover_on_504_and_low_thinking_config() -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    from types import SimpleNamespace

    from google.genai import types

    from news_brief.models import PodcastStoryDraft
    from news_brief.sources.podcast import PodcastRSSSource

    now = datetime.now(timezone.utc)
    pub = format_datetime(now - timedelta(hours=1))

    def _rss_bytes(title: str, slug: str) -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
            f"<channel><title>{title}</title>"
            f"<item><title>{title} Episode</title>"
            "<link></link>"
            f"<pubDate>{pub}</pubDate>"
            "<itunes:duration>15:00</itunes:duration>"
            f"<description>{title} summary.</description>"
            f'<enclosure url="https://cdn.example.com/{slug}.mp3" type="audio/mpeg" length="12345" />'
            "</item></channel></rss>"
        ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith(".xml"):
            slug = url.rsplit("/", 1)[-1].replace(".xml", "")
            return httpx.Response(200, content=_rss_bytes(slug.upper(), slug))
        if url.endswith(".mp3"):
            return httpx.Response(200, content=b"ID3-fake-mp3", headers={"content-length": "12"})
        raise AssertionError(f"Unexpected HTTP request: {url}")

    calls: list[tuple[str, object]] = []
    ok_draft = PodcastStoryDraft(
        neutral_headline="Fallback Digest Succeeded Quickly",
        key_facts=["Digest succeeded on fallback.", "Show notes captured cleanly."],
        detailed_analysis=["Para 1.", "Para 2.", "Para 3."],
        strategic_implication="Fast failover keeps daily run times bounded.",
        impact="MEDIUM",
    )

    class _FakeFiles:
        def upload(self, *, file: str, config: object) -> SimpleNamespace:
            return SimpleNamespace(name="files/audio-504", state=SimpleNamespace(name="ACTIVE"))

        def get(self, *, name: str) -> SimpleNamespace:
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def delete(self, *, name: str) -> None:
            pass

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> SimpleNamespace:
            calls.append((model, getattr(config, "thinking_config", None)))
            if model == "gemini-3.8-flash":
                raise RuntimeError("504 DEADLINE_EXCEEDED. Deadline expired before operation could complete.")
            return SimpleNamespace(parsed=ok_draft, text=ok_draft.model_dump_json())

    fake_genai = SimpleNamespace(files=_FakeFiles(), models=_FakeModels())
    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        rss_feeds=[
            RSSFeedConfig(name="Show One", url="https://feeds.example.com/show1.xml"),
            RSSFeedConfig(name="Show Two", url="https://feeds.example.com/show2.xml"),
            RSSFeedConfig(name="Show Three", url="https://feeds.example.com/show3.xml"),
        ],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = PodcastRSSSource(
        gemini_api_key="test-key",
        model="gemini-3.8-flash",
        fallback_models=["gemini-3.5-flash-lite"],
        poll_interval_seconds=0.0,
        retry_wait_seconds=0.0,
        client=client,
        genai_client=fake_genai,
    )
    articles = source.fetch_domain(domain, lookback_hours=72, max_articles=4)

    assert len(articles) == 3
    assert [m for m, _ in calls] == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert all(
        cfg is not None and cfg.thinking_level == types.ThinkingLevel.LOW
        for m, cfg in calls
        if m == "gemini-3.8-flash"
    )
    assert all(cfg is None for m, cfg in calls if m == "gemini-3.5-flash-lite")


def test_podcast_source_caches_episodes_by_guid_and_skips_reupload(tmp_path: object) -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    from pathlib import Path
    from types import SimpleNamespace

    from news_brief.models import PodcastStoryDraft
    from news_brief.sources.podcast import PodcastRSSSource

    now = datetime.now(timezone.utc)
    pub = format_datetime(now - timedelta(hours=2))
    current_guid = {"val": "ep-guid-101", "title": "Daily Episode One", "mp3": "ep101.mp3"}

    def _xml() -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
            "<channel><title>The Daily (NYT)</title>"
            f"<item><title>{current_guid['title']}</title>"
            "<link>https://www.nytimes.com/the-daily</link>"
            f"<guid>{current_guid['val']}</guid>"
            f"<pubDate>{pub}</pubDate>"
            "<itunes:duration>30:00</itunes:duration>"
            "<description>Generic show notes.</description>"
            f'<enclosure url="https://cdn.example.com/{current_guid["mp3"]}" type="audio/mpeg" length="12345" />'
            "</item></channel></rss>"
        ).encode("utf-8")

    mp3_downloads = 0
    uploads = 0
    gen_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal mp3_downloads
        if str(request.url).endswith("daily.xml"):
            return httpx.Response(200, content=_xml())
        if str(request.url).endswith(".mp3"):
            mp3_downloads += 1
            return httpx.Response(200, content=b"ID3-fake-mp3", headers={"content-length": "12"})
        raise AssertionError(f"Unexpected HTTP request: {request.url}")

    draft = PodcastStoryDraft(
        neutral_headline="The Daily Examines Regional Policy Shift",
        key_facts=["Host outlined timeline for reform.", "Vote expected next Tuesday."],
        detailed_analysis=["Para 1.", "Para 2.", "Para 3."],
        strategic_implication="Monitor municipal implementation schedule.",
        impact="MEDIUM",
    )

    class _FakeFiles:
        def upload(self, *, file: str, config: object) -> SimpleNamespace:
            nonlocal uploads
            uploads += 1
            return SimpleNamespace(name=f"files/audio-{uploads}", state=SimpleNamespace(name="ACTIVE"))

        def get(self, *, name: str) -> SimpleNamespace:
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def delete(self, *, name: str) -> None:
            pass

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> SimpleNamespace:
            nonlocal gen_calls
            gen_calls += 1
            return SimpleNamespace(parsed=draft, text=draft.model_dump_json())

    cache_file = Path(str(tmp_path)) / "podcast_cache.json"
    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        rss_feeds=[RSSFeedConfig(name="The Daily (NYT)", url="https://feeds.example.com/daily.xml")],
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = PodcastRSSSource(
        gemini_api_key="test-key",
        cache_path=cache_file,
        poll_interval_seconds=0.0,
        retry_wait_seconds=0.0,
        client=client,
        genai_client=SimpleNamespace(files=_FakeFiles(), models=_FakeModels()),
    )

    # First run: cache miss -> downloads MP3, uploads, calls Gemini, writes cache
    first = source.fetch_domain(domain, lookback_hours=72, max_articles=4)
    assert len(first) == 1
    assert first[0].pre_extracted_story == draft
    assert (mp3_downloads, uploads, gen_calls) == (1, 1, 1)
    assert cache_file.exists()

    # Second run with same GUID -> cache hit, 0 downloads / uploads / Gemini calls
    second = source.fetch_domain(domain, lookback_hours=72, max_articles=4)
    assert len(second) == 1
    assert second[0].pre_extracted_story == draft
    assert "(Cached)" in second[0].content
    assert (mp3_downloads, uploads, gen_calls) == (1, 1, 1)

    # Third run with new GUID sharing the SAME generic NYT link -> cache miss!
    current_guid.update({"val": "ep-guid-102", "title": "Daily Episode Two", "mp3": "ep102.mp3"})
    third = source.fetch_domain(domain, lookback_hours=72, max_articles=4)
    assert len(third) == 1
    assert third[0].pre_extracted_story == draft
    assert (mp3_downloads, uploads, gen_calls) == (2, 2, 2)


def test_podcast_prompt_v2_cache_versioning_helium_thinking_cap_and_expanded_schema(
    tmp_path: object,
) -> None:
    import json
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    from pathlib import Path
    from types import SimpleNamespace

    from google.genai import types

    from news_brief.agent.analyzer import _thinking_config_for_model
    from news_brief.models import ExtractedFactStory, PodcastStoryDraft
    from news_brief.sources.podcast import PodcastRSSSource, _PODCAST_PROMPT_VERSION

    # 1. Both gemini-4-helium and gemini-helium get ThinkingLevel.LOW
    for model_id in ("gemini-4-helium", "gemini-helium"):
        cfg = _thinking_config_for_model(model_id, "LOW")
        assert cfg is not None and cfg.thinking_level == types.ThinkingLevel.LOW

    # 2. Expanded 8-bullet / 6-paragraph PodcastStoryDraft converts cleanly into ExtractedFactStory
    expanded_draft = PodcastStoryDraft(
        neutral_headline="Breaking Points Deep Dive Across Eight Key Takeaways",
        key_facts=[f"Concrete takeaway {i}." for i in range(1, 9)],
        detailed_analysis=[f"Substantive paragraph {i}." for i in range(1, 7)],
        strategic_implication="Clear episode bottom line without forced jargon.",
        impact="HIGH",
    )
    extracted = ExtractedFactStory(
        cluster_id="pod_1",
        domain_id="news_podcasts",
        neutral_headline=expanded_draft.neutral_headline,
        key_facts=expanded_draft.key_facts,
        detailed_analysis=expanded_draft.detailed_analysis,
        strategic_implication=expanded_draft.strategic_implication,
        impact=expanded_draft.impact,
    )
    assert len(extracted.key_facts) == 8
    assert len(extracted.detailed_analysis) == 6

    # 3. Legacy unversioned / v1 cache entry is invalidated, regenerated with v2 & >60k transcript
    now = datetime.now(timezone.utc)
    pub = format_datetime(now - timedelta(hours=1))
    cache_file = Path(str(tmp_path)) / "podcast_cache.json"
    stale_cache = {
        "Breaking Points::ep-guid-v1": {
            "cached_at": now.isoformat(),
            "prompt_version": 1,
            "mode_label": "RSS Transcript + Gemini Structured Brief",
            "model": "gemini-3.5-flash-lite",
            "story": {
                "neutral_headline": "Stale v1 meta-summary",
                "key_facts": ["Fact 1.", "Fact 2."],
                "detailed_analysis": ["P1.", "P2.", "P3."],
                "strategic_implication": "Old.",
                "impact": "MEDIUM",
            },
        }
    }
    cache_file.write_text(json.dumps(stale_cache), encoding="utf-8")

    tail_marker = "UNIQUE_TAIL_MARKER_AT_110K"
    long_transcript = ("A" * 110_000) + f" {tail_marker} " + ("B" * 2_000)
    rss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0" xmlns:podcast="https://podcastindex.org/namespace/1.0">'
        "<channel><title>Breaking Points</title>"
        "<item><title>Full Episode</title>"
        "<link>https://example.com/bp</link>"
        "<guid>ep-guid-v1</guid>"
        f"<pubDate>{pub}</pubDate>"
        "<description>Krystal Ball and Ryan Grim discuss trade policy.</description>"
        '<podcast:transcript url="https://cdn.example.com/bp.txt" type="text/plain" />'
        "</item></channel></rss>"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("bp.xml"):
            return httpx.Response(200, content=rss_xml)
        if str(request.url).endswith("bp.txt"):
            return httpx.Response(200, text=long_transcript)
        raise AssertionError(f"Unexpected HTTP request: {request.url}")

    seen_prompts: list[str] = []
    seen_models: list[str] = []
    seen_thinking: list[object] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> SimpleNamespace:
            seen_models.append(model)
            seen_prompts.append(str(contents))
            seen_thinking.append(getattr(config, "thinking_config", None))
            return SimpleNamespace(parsed=expanded_draft, text=expanded_draft.model_dump_json())

    domain = DomainConfig(
        id="news_podcasts",
        name="News Podcasts",
        short_label="Podcasts",
        section_type="podcast",
        max_stories=4,
        rss_feeds=[RSSFeedConfig(name="Breaking Points", url="https://feeds.example.com/bp.xml")],
    )
    source = PodcastRSSSource(
        gemini_api_key="test-key",
        model="gemini-4-helium",
        cache_path=cache_file,
        retry_wait_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        genai_client=SimpleNamespace(models=_FakeModels()),
    )

    first = source.fetch_domain(domain, lookback_hours=72, max_articles=4)
    assert len(first) == 1
    assert first[0].pre_extracted_story == expanded_draft
    assert seen_models == ["gemini-4-helium"]
    assert seen_thinking[0] is not None and seen_thinking[0].thinking_level == types.ThinkingLevel.LOW  # type: ignore[union-attr]
    assert tail_marker in seen_prompts[0]
    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    assert saved["Breaking Points::ep-guid-v1"]["prompt_version"] == _PODCAST_PROMPT_VERSION

    # Subsequent run hits the v2 cache with 0 extra Gemini calls
    second = source.fetch_domain(domain, lookback_hours=72, max_articles=4)
    assert len(second) == 1
    assert "(Cached)" in second[0].content
    assert len(seen_models) == 1


def test_exa_news_source_fetches_full_text_and_trips_auth_circuit_breaker() -> None:
    import json

    from news_brief.sources.exa import EXA_SEARCH_URL, ExaNewsSource

    domain = DomainConfig(
        id="us_international_politics",
        name="US & International Politics",
        short_label="Politics",
        search_query="global politics protests Middle East Europe Asia news",
    )

    calls: list[dict[str, object]] = []
    long_body = ("Full reporting paragraph on diplomatic talks and demonstrations. " * 40).strip()

    from datetime import datetime, timedelta, timezone

    now_utc = datetime.now(timezone.utc)
    pub_recent = (now_utc - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pub_excluded = (now_utc - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == EXA_SEARCH_URL
        assert request.method == "POST"
        assert request.headers["x-api-key"] == "exa-test-key"
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Demonstrations Expand Across Tel Aviv Over Judicial Proposal",
                        "url": "https://www.reuters.com/world/middle-east/protests-tel-aviv-2026",
                        "publishedDate": pub_recent,
                        "text": long_body,
                    },
                    {
                        "title": "Excluded Tabloid Coverage",
                        "url": "https://www.dailymail.co.uk/tabloid-politics",
                        "publishedDate": pub_excluded,
                        "text": "Should be filtered out.",
                    },
                ],
                "costDollars": {"total": 0.007},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = ExaNewsSource(
        api_key="exa-test-key",
        exclude_domains=["dailymail.co.uk"],
        client=client,
    )
    articles = source.fetch_domain(domain, lookback_hours=24, max_articles=12)

    assert len(calls) == 1
    req_body = calls[0]
    assert req_body["type"] == "auto"
    assert req_body["category"] == "news"
    assert req_body["numResults"] == 10  # capped to stay inside $7/1k tier
    assert "startPublishedDate" in req_body
    assert "endPublishedDate" in req_body
    assert req_body["contents"] == {"text": {"maxCharacters": 8000}}
    assert req_body["excludeDomains"] == ["dailymail.co.uk"]

    assert len(articles) == 1
    assert articles[0].source_name == "Reuters"
    assert articles[0].provider == "exa"
    assert articles[0].published_at is not None and articles[0].published_at.year == now_utc.year
    assert len(articles[0].content) >= 1200
    assert len(articles[0].description) <= 400

    # HTTP 401/402 trips circuit breaker so subsequent domains skip without HTTP calls
    auth_attempts = {"count": 0}

    def auth_handler(_: httpx.Request) -> httpx.Response:
        auth_attempts["count"] += 1
        return httpx.Response(402, json={"error": "Insufficient credits"})

    auth_source = ExaNewsSource(
        api_key="exa-empty",
        client=httpx.Client(transport=httpx.MockTransport(auth_handler)),
    )
    assert auth_source.fetch_domain(domain, lookback_hours=24, max_articles=6) == []
    assert auth_source.fetch_domain(domain, lookback_hours=24, max_articles=6) == []
    assert auth_attempts["count"] == 1


def test_gemini_search_source_grounds_urls_resolves_redirects_and_fails_over() -> None:
    import json
    from types import SimpleNamespace

    from google.genai import types

    from news_brief.sources.gemini_search import GeminiSearchSource

    domain = DomainConfig(
        id="us_international_politics",
        name="US & International Politics",
        short_label="Politics",
        search_query="major US and international politics protests Middle East news",
    )

    redirect_url = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQ_reuters_1"
    excluded_redirect = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQ_mail_2"
    canonical_url = "https://www.reuters.com/world/middle-east/story-1"

    def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == redirect_url:
            return httpx.Response(302, headers={"location": canonical_url})
        if str(request.url) == excluded_redirect:
            return httpx.Response(302, headers={"location": "https://www.dailymail.co.uk/story-2"})
        raise AssertionError(f"Unexpected HTTP call: {request.url}")

    http_client = httpx.Client(transport=httpx.MockTransport(http_handler))

    seen_calls: list[dict[str, object]] = []

    def make_response(text: str, chunks: list[object], supports: list[object] | None = None) -> SimpleNamespace:
        metadata = SimpleNamespace(
            grounding_chunks=chunks,
            grounding_supports=supports or [],
            web_search_queries=["israel protests december 2026"],
        )
        return SimpleNamespace(
            text=text,
            candidates=[SimpleNamespace(grounding_metadata=metadata)],
        )

    good_chunks = [
        SimpleNamespace(web=SimpleNamespace(uri=excluded_redirect, title="Daily Mail", domain="dailymail.co.uk")),
        SimpleNamespace(web=SimpleNamespace(uri=redirect_url, title="reuters.com", domain="reuters.com")),
    ]
    from datetime import datetime, timedelta, timezone

    now_utc = datetime.now(timezone.utc)
    recent_iso = (now_utc - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    good_story_text = (
        "### STORY\n"
        "Headline: Mass Protests Held Across Major Cities Over Judicial Overhaul\n"
        "Source: Reuters (reuters.com)\n"
        f"Published: {recent_iso}\n"
        "Summary: Tens of thousands marched in Tel Aviv and Jerusalem on Sunday urging lawmakers to halt the bill.\n"
    )

    class _FakeModels:
        def __init__(self, script: list[object]) -> None:
            self._script = list(script)

        def generate_content(self, *, model: str, contents: object, config: object) -> object:
            seen_calls.append({"model": model, "contents": contents, "config": config})
            outcome = self._script.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    # 1. Verify daily quota failover, 400 filter fallback, whole-second time_range_filter,
    #    LOW thinking, no response_mime_type, strict grounding URL enforcement, redirect resolution,
    #    and excluded domain filtering.
    demoted: set[str] = set()
    fake_models = _FakeModels(
        [
            RuntimeError("429 RESOURCE_EXHAUSTED: free_tier_requests per day exceeded"),
            RuntimeError("400 INVALID_ARGUMENT: time_range_filter unsupported"),
            make_response(good_story_text, good_chunks),
        ]
    )
    source = GeminiSearchSource(
        api_key="gem-key",
        model="gemini-4-helium",
        fallback_models=["gemini-3.8-flash"],
        exclude_domains=["dailymail.co.uk"],
        retry_wait_seconds=0.0,
        demoted_models=demoted,
        client=http_client,
        genai_client=SimpleNamespace(models=fake_models),
    )
    articles = source.fetch_domain(domain, lookback_hours=24, max_articles=6)

    assert "gemini-4-helium" in demoted
    assert len(seen_calls) == 3
    first_cfg = seen_calls[0]["config"]
    assert isinstance(first_cfg, types.GenerateContentConfig)
    assert first_cfg.response_mime_type is None
    assert first_cfg.thinking_config is not None
    assert first_cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert first_cfg.tools is not None
    gs_tool = first_cfg.tools[0].google_search
    assert gs_tool is not None
    assert gs_tool.time_range_filter is not None
    assert gs_tool.time_range_filter.start_time is not None
    assert gs_tool.time_range_filter.start_time.microsecond == 0
    assert gs_tool.time_range_filter.end_time is not None
    assert gs_tool.time_range_filter.end_time.microsecond == 0
    assert gs_tool.exclude_domains is None

    # Third call retried on fallback model with plain GoogleSearch()
    third_cfg = seen_calls[2]["config"]
    assert seen_calls[2]["model"] == "gemini-3.8-flash"
    assert third_cfg.tools[0].google_search.time_range_filter is None  # type: ignore[union-attr]

    assert len(articles) == 1
    assert articles[0].url == canonical_url
    assert articles[0].source_name == "Reuters"
    assert articles[0].provider == "gemini_search"
    assert articles[0].published_at is not None and articles[0].published_at.year == 2026

    # 2. Fallback to grounding_chunks + grounding_supports when model text has no ### STORY blocks
    fallback_models = _FakeModels(
        [
            make_response(
                "Sorry, here is plain prose instead of structured blocks.",
                [SimpleNamespace(web=SimpleNamespace(uri=redirect_url, title="Reuters World Report", domain="reuters.com"))],
                supports=[
                    SimpleNamespace(
                        segment=SimpleNamespace(text="Grounded snippet from Reuters coverage."),
                        grounding_chunk_indices=[0],
                    )
                ],
            )
        ]
    )
    fallback_source = GeminiSearchSource(
        api_key="gem-key",
        model="gemini-4-helium",
        client=http_client,
        genai_client=SimpleNamespace(models=fallback_models),
    )
    fb_articles = fallback_source.fetch_domain(domain, lookback_hours=24, max_articles=4)
    assert len(fb_articles) == 1
    assert fb_articles[0].url == canonical_url
    assert fb_articles[0].title == "Reuters World Report"
    assert "Grounded snippet from Reuters coverage." in fb_articles[0].content


def test_gemini_search_source_interactions_api_extracts_url_citations_by_span() -> None:
    from types import SimpleNamespace

    from news_brief.sources.gemini_search import GeminiSearchSource

    domain = DomainConfig(
        id="geopolitics_trade_regulation",
        name="Geopolitics, Trade & Tech Regulation",
        short_label="Geopolitics & Reg",
        search_query="global geopolitics trade tariffs antitrust export controls news",
    )

    redirect_url = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQ_ft_1"
    canonical_ft = "https://www.ft.com/content/eu-tariff-talks-2026"
    direct_reuters = "https://www.reuters.com/world/europe/chip-export-rule-2026"
    excluded_url = "https://www.dailymail.co.uk/tabloid-tariff-piece"

    def http_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == redirect_url:
            return httpx.Response(302, headers={"location": canonical_ft})
        raise AssertionError(f"Unexpected HTTP call: {request.url}")

    http_client = httpx.Client(transport=httpx.MockTransport(http_handler))

    from datetime import datetime, timedelta, timezone

    now_utc = datetime.now(timezone.utc)
    recent_date = now_utc.strftime("%Y-%m-%d")
    recent_iso = (now_utc - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    story_1 = (
        "### STORY\n"
        "Headline: EU and US Open Fresh Talks on Steel and Tech Tariffs\n"
        "Source: Financial Times (ft.com)\n"
        f"Published: {recent_date}\n"
        "Summary: Negotiators met in Brussels to avert 15% retaliatory duties scheduled for Q1 2027.\n\n"
    )
    story_2 = (
        "### STORY\n"
        "Headline: Commerce Department Tightens Advanced Packaging Export Rules\n"
        "Source: Reuters (reuters.com)\n"
        f"Published: {recent_iso}\n"
        "Summary: New licensing thresholds apply to HBM4-class memory assemblies starting February 2027.\n"
    )
    full_text = story_1 + story_2
    s1_start = full_text.index("Negotiators met")
    s1_end = s1_start + len("Negotiators met in Brussels to avert 15% retaliatory duties scheduled for Q1 2027.")
    s2_start = full_text.index("New licensing thresholds")
    s2_end = s2_start + len("New licensing thresholds apply to HBM4-class memory assemblies starting February 2027.")

    interaction = SimpleNamespace(
        steps=[
            SimpleNamespace(
                type="google_search_call",
                arguments=SimpleNamespace(queries=["EU US tariffs December 2026"]),
            ),
            SimpleNamespace(
                type="model_output",
                content=[
                    SimpleNamespace(
                        type="text",
                        text=full_text,
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                url=excluded_url,
                                title="Daily Mail",
                                start_index=0,
                                end_index=20,
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                url=redirect_url,
                                title="ft.com",
                                start_index=s1_start,
                                end_index=s1_end,
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                url=direct_reuters,
                                title="reuters.com",
                                start_index=s2_start,
                                end_index=s2_end,
                            ),
                        ],
                    )
                ],
            ),
        ]
    )

    seen_calls: list[dict[str, object]] = []

    class _FakeInteractions:
        def create(self, **kwargs: object) -> object:
            seen_calls.append(kwargs)
            if len(seen_calls) == 1:
                raise RuntimeError("404 NOT_FOUND: model gemini-4-helium not found")
            return interaction

    source = GeminiSearchSource(
        api_key="gem-key",
        model="gemini-4-helium",
        fallback_models=["gemini-3.8-flash"],
        exclude_domains=["dailymail.co.uk"],
        retry_wait_seconds=0.0,
        client=http_client,
        genai_client=SimpleNamespace(interactions=_FakeInteractions()),
    )
    articles = source.fetch_domain(domain, lookback_hours=24, max_articles=6)

    # Verify alias retry gemini-4-helium -> gemini-helium and exact request kwargs
    assert len(seen_calls) == 2
    assert seen_calls[0]["model"] == "gemini-4-helium"
    assert seen_calls[1]["model"] == "gemini-helium"
    call_kw = seen_calls[1]
    assert call_kw["tools"] == [{"type": "google_search"}]
    assert call_kw["store"] is False
    assert call_kw["generation_config"] == {"temperature": 0.1, "thinking_level": "low"}

    # Verify span-anchored citation matching, redirect resolution, and excluded domain drop
    assert len(articles) == 2
    assert articles[0].url == canonical_ft
    assert articles[0].source_name == "Financial Times"
    assert articles[0].provider == "gemini_search"
    assert articles[0].published_at is not None and articles[0].published_at.strftime("%Y-%m-%d") == recent_date
    assert articles[1].url == direct_reuters
    assert articles[1].source_name == "Reuters"
    assert articles[1].provider == "gemini_search"
    assert all("dailymail" not in a.url for a in articles)


def test_config_and_ingest_wire_gemini_search_and_exa_replacing_gdelt() -> None:
    from unittest.mock import patch

    from news_brief.models import RawArticle

    cfg = load_brief_config()
    assert cfg.sources.enable_gdelt is False
    assert cfg.sources.enable_gemini_search is True
    assert cfg.sources.enable_exa is True

    expected_search_domains = {
        "ai_cloud_compute",
        "semiconductors_supply_chain",
        "geopolitics_trade_regulation",
        "macro_markets_ma",
        "cybersecurity_enterprise",
        "us_international_politics",
        "nyc_news",
        "toronto_news",
        "palo_alto_networks_news",
    }
    for d in cfg.domains:
        if d.id in expected_search_domains:
            assert d.search_query.strip(), f"Missing search_query on domain {d.id}"
        else:
            assert d.id in {"frontier_labs_tech_blogs", "news_podcasts"}
            assert not d.search_query.strip()

    mini_cfg = BriefConfig(
        domains=[
            DomainConfig(
                id="ai_cloud_compute",
                name="AI, Cloud & Compute Infrastructure",
                short_label="AI & Cloud",
                search_query="AI cloud data center news",
            ),
            DomainConfig(
                id="frontier_labs_tech_blogs",
                name="Frontier Labs Tech Blogs",
                short_label="Frontier Labs",
                section_type="first_party_blog",
            ),
        ]
    )
    gs_art = RawArticle(
        title="Grounded AI Story",
        description="Summary",
        content="Summary",
        url="https://reuters.com/ai-1",
        source_name="Reuters",
        domain_id="ai_cloud_compute",
        domain_name="AI, Cloud & Compute Infrastructure",
        provider="gemini_search",
    )
    exa_art = RawArticle(
        title="Exa AI Story",
        description="Summary",
        content="Full clean text " * 100,
        url="https://bloomberg.com/ai-2",
        source_name="Bloomberg",
        domain_id="ai_cloud_compute",
        domain_name="AI, Cloud & Compute Infrastructure",
        provider="exa",
    )

    with (
        patch("news_brief.sources.rss.RSSNewsSource.fetch_domain", return_value=[]),
        patch("news_brief.sources.gdelt.GDELTNewsSource.fetch_domain") as mock_gdelt,
        patch("news_brief.sources.gemini_search.GeminiSearchSource.fetch_domain", return_value=[gs_art]) as mock_gs,
        patch("news_brief.sources.exa.ExaNewsSource.fetch_domain", return_value=[exa_art]) as mock_exa,
    ):
        arts_both, prov_both = ingest_articles(
            mini_cfg,
            gemini_api_key="gem-key",
            exa_api_key="exa-key",
        )
        assert mock_gdelt.call_count == 0
        assert mock_gs.call_count == 1
        assert mock_exa.call_count == 1
        assert "Gemini Google Search" in prov_both
        assert "Exa News Search" in prov_both
        assert {a.provider for a in arts_both} == {"gemini_search", "exa"}

        mock_gs.reset_mock()
        mock_exa.reset_mock()
        arts_no_exa, prov_no_exa = ingest_articles(
            mini_cfg,
            gemini_api_key="gem-key",
            exa_api_key=None,
        )
        assert mock_gs.call_count == 1
        assert mock_exa.call_count == 0
        assert prov_no_exa == ["Gemini Google Search"]
        assert [a.provider for a in arts_no_exa] == ["gemini_search"]


def test_podcast_corroboration_items_extracts_and_caches_bulletin(tmp_path: object) -> None:
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    from pathlib import Path
    from types import SimpleNamespace

    from news_brief.sources.podcast import (
        BroadcastBulletinItem,
        BroadcastBulletinOutput,
        PodcastRSSSource,
    )

    now = datetime.now(timezone.utc)
    pub = format_datetime(now - timedelta(hours=1))
    rss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0"><channel>'
        "<title>NPR News Now</title>"
        "<link>https://www.npr.org/podcasts/500005/npr-news-now</link>"
        "<item><title>2pm ET, December 22 | The latest headlines from NPR</title>"
        "<guid>npr-guid-2pm</guid>"
        f"<pubDate>{pub}</pubDate>"
        "<description>Latest headlines from NPR.</description>"
        '<enclosure url="https://cdn.example.com/npr-2pm.mp3" type="audio/mpeg" length="12" />'
        "</item></channel></rss>"
    ).encode("utf-8")

    downloads = 0
    uploads = 0
    gen_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal downloads
        if str(request.url).endswith("podcast.xml"):
            return httpx.Response(200, content=rss_xml)
        if str(request.url).endswith("npr-2pm.mp3"):
            downloads += 1
            return httpx.Response(200, content=b"ID3-fake-mp3", headers={"content-length": "12"})
        raise AssertionError(f"Unexpected HTTP call: {request.url}")

    bulletin = BroadcastBulletinOutput(
        items=[
            BroadcastBulletinItem(
                headline="Senate Approves $890B Defense Authorization Bill",
                summary="Lawmakers passed the annual defense authorization package 74-22 with missile defense funds.",
            ),
            BroadcastBulletinItem(
                headline="Federal Reserve Signals Slower Rate-Cut Path",
                summary="Policymakers cited persistent services inflation in latest remarks.",
            ),
        ]
    )

    class _FakeFiles:
        def upload(self, *, file: str, config: object) -> SimpleNamespace:
            nonlocal uploads
            uploads += 1
            return SimpleNamespace(name=f"files/npr-{uploads}", state=SimpleNamespace(name="ACTIVE"))

        def get(self, *, name: str) -> SimpleNamespace:
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def delete(self, *, name: str) -> None:
            pass

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> SimpleNamespace:
            nonlocal gen_calls
            gen_calls += 1
            return SimpleNamespace(parsed=bulletin, text=bulletin.model_dump_json())

    cache_file = Path(str(tmp_path)) / "podcast_cache.json"
    feeds = [RSSFeedConfig(name="NPR News Now", url="https://feeds.example.com/podcast.xml")]
    source = PodcastRSSSource(
        gemini_api_key="test-key",
        model="gemini-4-helium",
        cache_path=cache_file,
        poll_interval_seconds=0.0,
        retry_wait_seconds=0.0,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        genai_client=SimpleNamespace(files=_FakeFiles(), models=_FakeModels()),
    )

    first = source.fetch_corroboration_items(feeds, lookback_hours=24)
    assert len(first) == 2
    assert all(a.provider == "broadcast_corroboration" for a in first)
    assert all(a.source_name == "NPR News Now" for a in first)
    assert all(a.domain_id == "__corroboration__" for a in first)
    assert (downloads, uploads, gen_calls) == (1, 1, 1)

    # Second call hits cache with 0 downloads/uploads/Gemini calls
    second = source.fetch_corroboration_items(feeds, lookback_hours=24)
    assert len(second) == 2
    assert (downloads, uploads, gen_calls) == (1, 1, 1)

    # Without API key returns [] gracefully
    no_key_source = PodcastRSSSource(gemini_api_key=None, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert no_key_source.fetch_corroboration_items(feeds, lookback_hours=24) == []


def test_freshness_guardrails_drop_stale_dates_url_slugs_and_ddnews_datelines() -> None:
    import json
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from news_brief.sources.exa import EXA_SEARCH_URL, ExaNewsSource
    from news_brief.sources.freshness import check_article_staleness
    from news_brief.sources.gemini_search import GeminiSearchSource

    # 1. Config explicitly excludes ddnews.gov.in
    cfg = load_brief_config()
    assert "ddnews.gov.in" in cfg.sources.exclude_domains

    now = datetime(2026, 12, 27, 17, 25, tzinfo=timezone.utc)
    cutoff = now - timedelta(hours=24)
    midnight_today = datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc)

    # 2. Direct helper checks — stale items dropped
    assert check_article_staleness(
        url="https://example.com/en/anthropic-nears-1-trillion/",
        text="Home Top Stories Anthropic 29/05/26 | 10:49 am | Anthropic | funding round",
        published_at=midnight_today,
        cutoff=cutoff,
        now=now,
    ) is not None
    assert check_article_staleness(
        url="https://example.com/en/tech-giants-ramp-up-ai-investments/",
        text="Tech giants 31/10/25 | 10:52 am | Amazon | Meta | Microsoft",
        published_at=midnight_today,
        cutoff=cutoff,
        now=now,
    ) is not None
    assert check_article_staleness(
        url="https://example.com/2025/10/31/old-capex-story",
        text="Fresh-looking lead text with no dateline.",
        published_at=midnight_today,
        cutoff=cutoff,
        now=now,
    ) is not None
    assert check_article_staleness(
        url="https://example.com/2026/05/old-round",
        text="Fresh-looking lead text with no dateline.",
        published_at=midnight_today,
        cutoff=cutoff,
        now=now,
    ) is not None
    assert check_article_staleness(
        url="https://example.com/recent-looking-slug",
        text="Fresh text.",
        published_at=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
        cutoff=cutoff,
        now=now,
    ) is not None

    # 3. Direct helper checks — valid fresh articles kept
    body_referencing_past = (
        ("Fresh analysis published today covering December 2026 cloud spending trends and updated enterprise guidance across hyperscalers. " * 6)
        + "In May 2026, Anthropic raised $65 billion and Microsoft renegotiated its cloud pact in April 2026."
    )
    assert check_article_staleness(
        url="https://example.com/2026/12/cloud-capex-outlook",
        text=body_referencing_past,
        published_at=datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc),
        cutoff=cutoff,
        now=now,
    ) is None
    assert check_article_staleness(
        url="https://example.com/news/ambiguous-date-story",
        text="Story header 05/04/26 | 09:00 am | Update",
        published_at=midnight_today,
        cutoff=cutoff,
        now=now,
    ) is not None
    assert check_article_staleness(
        url="https://example.com/2026/12/26/fresh-story",
        text="Breaking news update from Saturday.",
        published_at=midnight_today,
        cutoff=cutoff,
        now=now,
    ) is None

    # 4. ExaNewsSource filters stale publishedDate, URL slug, and leading dateline while keeping fresh
    domain = DomainConfig(
        id="ai_cloud_compute",
        name="AI, Cloud & Compute Infrastructure",
        short_label="AI & Cloud",
        search_query="AI cloud infrastructure news",
    )
    real_now = datetime.now(timezone.utc)
    recent_iso = (real_now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    today_midnight = real_now.strftime("%Y-%m-%dT00:00:00Z")
    old_iso = (real_now - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def exa_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == EXA_SEARCH_URL
        body = json.loads(request.content.decode("utf-8"))
        assert "endPublishedDate" in body
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Stale Published Date Story",
                        "url": "https://reuters.com/tech/old-published",
                        "publishedDate": old_iso,
                        "text": "Old article content.",
                    },
                    {
                        "title": "Stale URL Slug Story",
                        "url": "https://example.com/2025/10/31/old-slug-story",
                        "publishedDate": today_midnight,
                        "text": "Crawler spoofed today's date.",
                    },
                    {
                        "title": "Spoofed DD-Style Leading Dateline Story",
                        "url": "https://mirror.example.com/en/anthropic-reprint",
                        "publishedDate": today_midnight,
                        "text": "Home News 29/05/26 | 10:49 am | Anthropic funding round reprint.",
                    },
                    {
                        "title": "Legitimate Fresh AI Story",
                        "url": "https://techcrunch.com/fresh-ai-infrastructure",
                        "publishedDate": recent_iso,
                        "text": "Fresh reporting published today on new hyperscaler compute expansion.",
                    },
                ]
            },
        )

    exa = ExaNewsSource(api_key="exa-test", client=httpx.Client(transport=httpx.MockTransport(exa_handler)))
    exa_results = exa.fetch_domain(domain, lookback_hours=24, max_articles=6)
    assert [a.url for a in exa_results] == ["https://techcrunch.com/fresh-ai-infrastructure"]

    # 5. GeminiSearchSource drops stale Published date and stale URL slug while keeping fresh story
    stale_url = "https://example.com/2026/05/29/old-anthropic-story"
    stale_pub_url = "https://example.com/old-pub-story"
    fresh_url = "https://www.reuters.com/technology/fresh-cloud-deal"
    recent_date = real_now.strftime("%Y-%m-%d")

    text_blocks = (
        "### STORY\n"
        "Headline: Old Published Date Story\n"
        "Source: Example (example.com)\n"
        "Published: 2026-05-29\n"
        "Summary: Stale funding story from May 2026.\n\n"
        "### STORY\n"
        "Headline: Old URL Slug Story\n"
        "Source: Example (example.com)\n"
        f"Published: {recent_date}\n"
        "Summary: Stale URL slug with spoofed date.\n\n"
        "### STORY\n"
        "Headline: Fresh Hyperscaler Cloud Expansion\n"
        "Source: Reuters (reuters.com)\n"
        f"Published: {recent_date}\n"
        "Summary: New data center expansion announced today.\n"
    )
    s1_start = text_blocks.index("Stale funding")
    s2_start = text_blocks.index("Stale URL slug")
    s3_start = text_blocks.index("New data center")
    interaction = SimpleNamespace(
        steps=[
            SimpleNamespace(
                type="model_output",
                content=[
                    SimpleNamespace(
                        type="text",
                        text=text_blocks,
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                url=stale_pub_url,
                                title="example.com",
                                start_index=s1_start,
                                end_index=s1_start + 30,
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                url=stale_url,
                                title="example.com",
                                start_index=s2_start,
                                end_index=s2_start + 30,
                            ),
                            SimpleNamespace(
                                type="url_citation",
                                url=fresh_url,
                                title="reuters.com",
                                start_index=s3_start,
                                end_index=s3_start + 30,
                            ),
                        ],
                    )
                ],
            )
        ]
    )

    gs = GeminiSearchSource(
        api_key="gem-key",
        model="gemini-4-helium",
        resolve_redirects=False,
        genai_client=SimpleNamespace(interactions=SimpleNamespace(create=lambda **_: interaction)),
    )
    gs_results = gs.fetch_domain(domain, lookback_hours=24, max_articles=6)
    assert [a.url for a in gs_results] == [fresh_url]












