"""Configuration loading from YAML and environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RSSFeedConfig(BaseModel):
    """A single curated RSS/Atom feed."""

    name: str
    url: str


class DomainConfig(BaseModel):
    """Strategic topic domain with NewsAPI query, GDELT/Guardian filters, and RSS feeds."""

    id: str
    name: str
    short_label: str
    section_type: Literal["news", "first_party_blog", "dedicated_topic", "podcast"] = "news"
    newsapi_query: str = ""
    gdelt_query: str = ""
    search_query: str = ""
    guardian_sections: list[str] = Field(default_factory=list)
    lookback_hours: int | None = None
    max_stories: int | None = None
    required_keywords: list[str] = Field(default_factory=list)
    rss_feeds: list[RSSFeedConfig] = Field(default_factory=list)


class BriefSettingsConfig(BaseModel):
    """Editorial scope and output volume controls."""

    title: str = "Global Strategic Intelligence Brief"
    subtitle: str = "Fact-First Executive Summary & Cross-Domain Implications"
    audience_role: str = "Corporate & Technology Strategist at a Leading Technology Company"
    audience_focus: str = (
        "Translate verified global developments into concrete implications for product roadmap, "
        "AI/cloud capex, supply-chain resilience, regulatory compliance, competitive positioning, "
        "and M&A strategy."
    )
    lookback_hours: int = 24
    max_articles_per_domain: int = 8
    max_stories_per_domain_in_brief: int = 3
    max_cross_domain_connections: int = 4
    paragraphs_per_story: int = 3
    fetch_full_articles: bool = True
    run_llm_eval: bool = False


class LLMConfig(BaseModel):
    """Google Gemini model configuration."""

    fact_extraction_model: str = "gemini-3.5-flash-lite"
    synthesis_model: str = "gemini-3.5-flash-lite"
    podcast_model: str | None = None
    fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    )
    temperature: float = 0.1


class SourcesConfig(BaseModel):
    """News ingestion backend selection."""

    mode: Literal[
        "newsapi_with_rss_fallback",
        "newsapi_and_rss",
        "newsapi_only",
        "rss_only",
    ] = "rss_only"
    language: str = "en"
    exclude_domains: list[str] = Field(default_factory=list)
    enable_gdelt: bool = False
    gdelt_max_articles_per_domain: int = 6
    enable_gemini_search: bool = True
    gemini_search_max_articles_per_domain: int = 6
    enable_exa: bool = True
    exa_max_articles_per_domain: int = 6
    enable_guardian_api: bool = True
    corroboration_podcasts: list[RSSFeedConfig] = Field(default_factory=list)


class BriefConfig(BaseModel):
    """Top-level YAML configuration schema."""

    brief: BriefSettingsConfig = Field(default_factory=BriefSettingsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    domains: list[DomainConfig] = Field(default_factory=list)


class RuntimeEnv(BaseSettings):
    """Secrets and deployment parameters loaded from environment or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Gemini
    gemini_api_key: str | None = None
    gemini_fact_model: str | None = None
    gemini_synthesis_model: str | None = None

    # NewsAPI.org / Optional Free Enrichment APIs
    newsapi_key: str | None = None
    guardian_api_key: str | None = None
    exa_api_key: str | None = None

    # SMTP Email Delivery
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_use_ssl: bool = False
    smtp_user: str | None = None
    smtp_password: str | None = None
    email_from: str | None = None
    email_to: str | None = None

    # Optional public web URL (e.g., https://<user>.github.io/daily-news-brief-agent/)
    site_url: str | None = None

    @field_validator("smtp_host", mode="before")
    @classmethod
    def _default_smtp_host(cls, value: object) -> object:
        return "smtp.gmail.com" if value in (None, "") else value

    @field_validator("smtp_port", mode="before")
    @classmethod
    def _default_smtp_port(cls, value: object) -> object:
        return 587 if value in (None, "") else value

    @field_validator("smtp_use_ssl", mode="before")
    @classmethod
    def _default_smtp_use_ssl(cls, value: object) -> object:
        return False if value in (None, "") else value

    @property
    def recipients(self) -> list[str]:
        if not self.email_to:
            return []
        return [addr.strip() for addr in self.email_to.split(",") if addr.strip()]

    @property
    def has_smtp_credentials(self) -> bool:
        return bool(self.smtp_host and self.smtp_user and self.smtp_password and self.recipients)


def default_config_path() -> Path:
    """Locate config/brief_config.yaml relative to project root or CWD."""
    cwd_candidate = Path.cwd() / "config" / "brief_config.yaml"
    if cwd_candidate.exists():
        return cwd_candidate
    package_root = Path(__file__).resolve().parents[2]
    repo_candidate = package_root / "config" / "brief_config.yaml"
    if repo_candidate.exists():
        return repo_candidate
    return cwd_candidate


def load_brief_config(path: Path | str | None = None) -> BriefConfig:
    """Load and validate YAML configuration."""
    config_path = Path(path) if path else default_config_path()
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return BriefConfig.model_validate(raw)


def load_runtime_env(env_file: Path | str | None = None) -> RuntimeEnv:
    """Load runtime environment variables (optionally from a custom .env path)."""
    if env_file:
        return RuntimeEnv(_env_file=str(env_file))
    return RuntimeEnv()
