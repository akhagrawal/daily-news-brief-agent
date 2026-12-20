"""Pydantic schemas for ingestion, fact extraction, strategic synthesis, and rendering."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ImpactLevel(str, Enum):
    """Materiality rating for a technology strategist."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    MONITOR = "MONITOR"


class SourceCitation(BaseModel):
    """Attribution for a news report."""

    name: str = Field(description="Publishing outlet or wire service name.")
    url: str = Field(description="Canonical article URL.")
    published_at: str | None = Field(
        default=None, description="ISO-8601 publication timestamp if available."
    )


class PodcastStoryDraft(BaseModel):
    """Structured story extracted directly from podcast audio or transcript in Stage 1."""

    neutral_headline: str = Field(
        description=(
            "Objective, matter-of-fact headline under 16 words naming the show cleanly. "
            "No clickbait, loaded adjectives, or editorializing."
        )
    )
    key_facts: list[str] = Field(
        min_length=2,
        max_length=8,
        description=(
            "5-8 concrete, specific takeaway bullets (or 3-4 for brief 5-minute news bulletins) "
            "capturing actual arguments, trade-offs, conclusions, specific items/examples shared, "
            "numbers, dates, and explicit named host/guest attributions. Never write vague "
            "meta-summaries describing only what topics were discussed."
        ),
    )
    detailed_analysis: list[str] = Field(
        min_length=3,
        max_length=6,
        description=(
            "4 to 6 substantive, fact-dense paragraphs for full-length episodes (3 for brief "
            "news bulletins), each ~3-5 crisp sentences, unpacking every major segment's actual "
            "arguments, counter-arguments, trade-offs, and concrete examples from start to finish. "
            "Skip sponsor/ad reads and strictly attribute opinions to named hosts and guests."
        ),
    )
    strategic_implication: str = Field(
        description=(
            "One sharp sentence capturing the episode's actual bottom-line takeaway. "
            "Do not force corporate or enterprise jargon onto non-tech, policy, or culture episodes."
        )
    )
    impact: Literal["HIGH", "MEDIUM", "MONITOR"] = Field(
        description="Materiality to a large technology enterprise's strategy."
    )


class RawArticle(BaseModel):
    """Normalized article ingested from any news API or RSS feed."""

    title: str
    description: str = ""
    content: str = ""
    url: str
    source_name: str
    published_at: datetime | None = None
    domain_id: str
    domain_name: str
    provider: str = Field(description="Ingestion backend: newsapi, rss, podcast, guardian_api, gdelt, or demo.")
    pre_extracted_story: PodcastStoryDraft | None = None

    @property
    def combined_text(self) -> str:
        """Return deduplicated title + description + content snippet for analysis."""
        parts = [self.title.strip()]
        skip_description = self.provider == "podcast" and len(self.content.strip()) > 200
        if not skip_description and self.description and self.description.strip() not in parts[0]:
            parts.append(self.description.strip())
        if self.content and self.content.strip():
            # NewsAPI truncates content with '[+1234 chars]'; strip that noise
            cleaned = self.content.split("[+")[0].strip()
            if cleaned and cleaned not in " ".join(parts):
                parts.append(cleaned)
        return "\n".join(parts)


_OUTLET_FAMILIES = (
    "cnbc",
    "bloomberg",
    "bbc",
    "npr news now",
    "npr",
    "the guardian",
    "financial times",
    "the register",
    "ars technica",
    "the hill",
    "reuters",
    "associated press",
    "federal reserve",
    "sec",
    "european commission",
    "google",
    "microsoft",
    "nvidia",
    "openai",
    "aws",
    "cloudflare",
    "palo alto networks",
    "new york times",
    "cbs new york",
    "global news",
    "citynews",
    "ctv news",
    "cp24",
    "breaking points",
    "tech brew ride home",
    "the a16z show",
    "the daily",
    "mehdi unfiltered",
)

_OUTLET_ALIASES = (
    ("unit 42", "palo alto networks"),
)


def canonical_outlet_name(source_name: str) -> str:
    """Normalize multi-feed publisher labels (e.g., 'CNBC Economy' -> 'cnbc') for corroboration."""
    cleaned = source_name.split(" - ", 1)[0].strip().lower()
    for prefix, canonical in _OUTLET_ALIASES:
        if cleaned == prefix or cleaned.startswith(f"{prefix} "):
            return canonical
    for family in _OUTLET_FAMILIES:
        if cleaned == family or cleaned.startswith(f"{family} "):
            return family
    return cleaned


class StoryCluster(BaseModel):
    """One distinct real-world event corroborated by one or more articles."""

    cluster_id: str
    domain_id: str
    domain_name: str
    canonical_title: str
    articles: list[RawArticle]

    @property
    def source_names(self) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for article in self.articles:
            if article.source_name not in seen:
                seen.add(article.source_name)
                ordered.append(article.source_name)
        return ordered

    @property
    def independent_outlet_count(self) -> int:
        return len({canonical_outlet_name(s) for s in self.source_names})

    @property
    def is_corroborated(self) -> bool:
        return self.independent_outlet_count >= 2


# ---------------------------------------------------------------------------
# Pass 1: Fact Extraction & Neutralization (Gemini Structured Output)
# ---------------------------------------------------------------------------


class ExtractedFactStory(BaseModel):
    """A single de-biased, filler-free factual summary of a clustered event."""

    cluster_id: str = Field(description="Matching cluster_id from the input payload.")
    domain_id: str = Field(description="Strategic domain identifier.")
    neutral_headline: str = Field(
        description=(
            "Objective, matter-of-fact headline under 16 words. "
            "No clickbait, loaded adjectives, or editorializing."
        )
    )
    key_facts: list[str] = Field(
        min_length=2,
        max_length=8,
        description=(
            "2-5 concise, verifiable headline-level factual bullets for fast executive skimming. "
            "Include concrete numbers, entities, dates, and explicit attribution for claims."
        ),
    )
    detailed_analysis: list[str] = Field(
        min_length=3,
        max_length=6,
        description=(
            "3 to 4 substantive, fact-dense paragraphs (each ~3-4 crisp sentences) providing "
            "comprehensive coverage of the topic in neutral, filler-free business language: "
            "(1) core event mechanics & concrete terms/metrics; "
            "(2) technical, operational, financial, or regulatory context grounded in the sources; "
            "(3) stakeholder positions, competitive dynamics, and ecosystem ripple effects; "
            "(4) execution risks, dependencies, and forward strategic outlook for a leading technology company."
        ),
    )
    strategic_implication: str = Field(
        description=(
            "One sharp, outcome-oriented sentence explaining why this matters for "
            "a strategist at a leading technology company."
        )
    )
    impact: Literal["HIGH", "MEDIUM", "MONITOR"] = Field(
        description="Materiality to a large technology enterprise's strategy."
    )


class Pass1ExtractionOutput(BaseModel):
    """Structured output returned by Pass 1 fact extraction."""

    stories: list[ExtractedFactStory]


# ---------------------------------------------------------------------------
# Pass 2: Cross-Article Synthesis & Tech Strategy Takeaways
# ---------------------------------------------------------------------------


class CrossDomainConnection(BaseModel):
    """Synthesizes non-obvious links across 2+ distinct news stories."""

    title: str = Field(
        description="Executive theme title (max 12 words) naming the strategic pattern."
    )
    connected_domains: list[str] = Field(
        min_length=1,
        description="Names of the domains connected by this insight.",
    )
    linked_headlines: list[str] = Field(
        min_length=2,
        description="Exact neutral headlines of the 2+ stories being connected.",
    )
    synthesis: str = Field(
        description=(
            "2-3 crisp sentences explaining the causal or structural connection "
            "between these developments and the second-order market effect."
        )
    )
    strategist_takeaway: str = Field(
        description=(
            "Concrete, outcome-oriented recommendation or strategic question for "
            "leadership (e.g., capex, pricing, supply resilience, M&A, policy positioning)."
        )
    )
    time_horizon: Literal["IMMEDIATE (0-3M)", "NEAR-TERM (3-12M)", "STRUCTURAL (12M+)"] = (
        Field(description="Decision horizon for the strategic takeaway.")
    )


class WatchlistItem(BaseModel):
    """Upcoming catalyst, regulatory milestone, or macro trigger to monitor."""

    catalyst: str = Field(description="Specific upcoming event, decision, or indicator.")
    domain: str = Field(description="Relevant strategic domain name.")
    expected_window: str = Field(
        description="Expected date or timeframe (e.g., 'Next 2 weeks', 'Q1 2027', 'Ongoing')."
    )
    strategic_trigger: str = Field(
        description="What concrete outcome would require a strategic response."
    )


class DomainTakeaway(BaseModel):
    """Bottom-line strategic synthesis for one domain section."""

    domain_id: str
    bottom_line: str = Field(
        description="One concise executive sentence summarizing the day's net takeaway for this domain."
    )


class Pass2SynthesisOutput(BaseModel):
    """Structured output returned by Pass 2 strategic synthesis."""

    executive_snapshot: list[str] = Field(
        min_length=3,
        max_length=5,
        description=(
            "3-5 bottom-line-up-front (BLUF) executive bullets summarizing the most "
            "consequential verified shifts globally today."
        ),
    )
    cross_domain_connections: list[CrossDomainConnection] = Field(
        min_length=1,
        max_length=4,
        description="2-4 cross-article strategic syntheses connecting the dots across stories.",
    )
    domain_takeaways: list[DomainTakeaway] = Field(
        description="One concise bottom-line takeaway per active domain."
    )
    watchlist: list[WatchlistItem] = Field(
        min_length=2,
        max_length=5,
        description="Key upcoming catalysts, deadlines, and risk indicators to monitor.",
    )


# ---------------------------------------------------------------------------
# Final Assembled Brief (Rendered to PDF & Email)
# ---------------------------------------------------------------------------


class EnrichedBriefStory(BaseModel):
    """Verified factual story enriched with source citation links for rendering."""

    cluster_id: str
    domain_id: str
    neutral_headline: str
    key_facts: list[str]
    detailed_analysis: list[str] = Field(default_factory=list)
    strategic_implication: str
    impact: Literal["HIGH", "MEDIUM", "MONITOR"]
    verification_status: Literal["CORROBORATED", "SINGLE_SOURCE"]
    sources: list[SourceCitation]


class DomainBriefSection(BaseModel):
    """A single strategic domain section in the final executive PDF."""

    domain_id: str
    domain_name: str
    short_label: str
    section_type: Literal["news", "first_party_blog", "dedicated_topic", "podcast"] = "news"
    bottom_line: str
    stories: list[EnrichedBriefStory]


class BriefMetadata(BaseModel):
    """Run telemetry and editorial provenance metadata."""

    brief_date: str
    generated_at_utc: str
    total_articles_ingested: int
    total_clusters_analyzed: int
    total_stories_published: int
    corroborated_story_count: int
    full_text_articles_enriched: int = 0
    sources_used: list[str]
    models_used: list[str]
    mode: str = "live"


class DailyBrief(BaseModel):
    """Complete, validated daily strategic brief ready for PDF and email output."""

    title: str
    subtitle: str
    audience_role: str
    metadata: BriefMetadata
    executive_snapshot: list[str]
    cross_domain_connections: list[CrossDomainConnection]
    domain_sections: list[DomainBriefSection]
    watchlist: list[WatchlistItem]
