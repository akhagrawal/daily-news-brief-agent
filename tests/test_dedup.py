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
