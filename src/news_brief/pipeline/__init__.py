"""Pre-LLM pipeline utilities: URL normalization, deduplication, and event clustering."""

from news_brief.pipeline.dedup import cluster_articles, normalize_url

__all__ = ["cluster_articles", "normalize_url"]
