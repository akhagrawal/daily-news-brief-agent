"""Pluggable news ingestion adapters (NewsAPI, RSS feeds, and Demo mode)."""

from news_brief.sources.base import NewsSource, SourceFetchError, ingest_articles
from news_brief.sources.demo import DemoNewsSource
from news_brief.sources.newsapi import NewsAPISource
from news_brief.sources.rss import RSSNewsSource

__all__ = [
    "NewsSource",
    "SourceFetchError",
    "NewsAPISource",
    "RSSNewsSource",
    "DemoNewsSource",
    "ingest_articles",
]
