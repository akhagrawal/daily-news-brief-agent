"""End-to-end daily brief pipeline orchestrator."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from news_brief.agent.analyzer import GeminiBriefAnalyzer
from news_brief.agent.demo_analyzer import DemoBriefAnalyzer
from news_brief.config import BriefConfig, RuntimeEnv, load_brief_config, load_runtime_env
from news_brief.delivery.email_sender import SMTPEmailSender
from news_brief.models import DailyBrief
from news_brief.pipeline.dedup import cluster_articles
from news_brief.render.pdf_renderer import BriefRenderer
from news_brief.sources.base import ingest_articles

logger = logging.getLogger(__name__)


@dataclass
class BriefRunResult:
    """Outputs produced by a single daily brief run."""

    brief: DailyBrief
    pdf_path: Path
    json_path: Path
    email_sent: bool


def run_daily_brief(
    *,
    config_path: Path | str | None = None,
    env_file: Path | str | None = None,
    output_dir: Path | str = "output",
    demo: bool = False,
    use_gemini_in_demo: bool = False,
    send_email: bool = True,
    brief_date: str | None = None,
) -> BriefRunResult:
    """Execute the full agent pipeline: ingest -> deduplicate/cluster -> Gemini 2-pass -> PDF -> SMTP."""
    config: BriefConfig = load_brief_config(config_path)
    env: RuntimeEnv = load_runtime_env(env_file)

    resolved_date = brief_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingest news across all configured strategic domains
    logger.info("Stage 1/5: Ingesting news articles (demo=%s)...", demo)
    raw_articles, providers_used = ingest_articles(
        config,
        newsapi_key=env.newsapi_key,
        demo=demo,
    )
    if not raw_articles:
        raise RuntimeError(
            "No news articles were ingested. Check NEWSAPI_KEY, RSS connectivity, or run with --demo."
        )

    # 2. Deduplicate URLs & cluster overlapping coverage across outlets
    logger.info(
        "Stage 2/5: Deduplicating and clustering %d raw articles...",
        len(raw_articles),
    )
    clusters = cluster_articles(raw_articles)
    logger.info(
        "Formed %d distinct story clusters (%d corroborated by 2+ outlets).",
        len(clusters),
        sum(1 for c in clusters if c.is_corroborated),
    )

    # 3. Analyze with Gemini 2-pass agent (or offline DemoBriefAnalyzer in demo mode without key)
    should_use_gemini = (not demo) or (use_gemini_in_demo and bool(env.gemini_api_key))
    if should_use_gemini:
        if not env.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is required for live analysis. Set it in .env or run with --demo."
            )
        fact_model = env.gemini_fact_model or config.llm.fact_extraction_model
        synthesis_model = env.gemini_synthesis_model or config.llm.synthesis_model
        logger.info(
            "Stage 3/5: Running Gemini 2-pass agent (Pass 1: %s -> Pass 2: %s)...",
            fact_model,
            synthesis_model,
        )
        analyzer = GeminiBriefAnalyzer(
            api_key=env.gemini_api_key,
            fact_model=fact_model,
            synthesis_model=synthesis_model,
            temperature=config.llm.temperature,
        )
        mode = "demo-gemini" if demo else "live"
        brief = analyzer.analyze(
            config=config,
            clusters=clusters,
            total_articles_ingested=len(raw_articles),
            sources_used=providers_used,
            mode=mode,
            brief_date=resolved_date,
        )
    else:
        logger.info(
            "Stage 3/5: Running offline DemoBriefAnalyzer (pass --use-gemini with GEMINI_API_KEY to test live Gemini on demo data)..."
        )
        demo_analyzer = DemoBriefAnalyzer()
        brief = demo_analyzer.analyze(
            config=config,
            clusters=clusters,
            total_articles_ingested=len(raw_articles),
            sources_used=providers_used,
            mode="demo-offline",
            brief_date=resolved_date,
        )

    # 4. Render structured JSON archive + publication-grade PDF
    pdf_filename = f"Executive_Daily_Brief_{resolved_date}.pdf"
    pdf_path = out_dir / pdf_filename
    json_path = out_dir / f"Executive_Daily_Brief_{resolved_date}.json"

    logger.info("Stage 4/5: Rendering executive PDF to %s...", pdf_path)
    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")

    renderer = BriefRenderer()
    renderer.render_pdf(brief, pdf_path)

    # 5. Send email via SMTP (unless --no-email is specified)
    email_sent = False
    if send_email:
        if not env.has_smtp_credentials:
            raise RuntimeError(
                "Email delivery requested but SMTP credentials/recipients are incomplete. "
                "Set SMTP_HOST, SMTP_USER, SMTP_PASSWORD, and EMAIL_TO in .env, or pass --no-email."
            )
        logger.info(
            "Stage 5/5: Delivering PDF via SMTP (%s:%d) to %d recipient(s)...",
            env.smtp_host,
            env.smtp_port,
            len(env.recipients),
        )
        sender_addr = env.email_from or env.smtp_user or ""
        subject = f"{brief.title} — {resolved_date}"
        plain_body = renderer.render_email_plain(brief, pdf_filename=pdf_filename)
        html_body = renderer.render_email_html(brief, pdf_filename=pdf_filename)

        mailer = SMTPEmailSender(
            host=env.smtp_host,
            port=env.smtp_port,
            username=env.smtp_user or "",
            password=env.smtp_password or "",
            use_ssl=env.smtp_use_ssl,
        )
        mailer.send_brief(
            sender=sender_addr,
            recipients=env.recipients,
            subject=subject,
            plain_body=plain_body,
            html_body=html_body,
            pdf_path=pdf_path,
        )
        email_sent = True
    else:
        logger.info("Stage 5/5: Email delivery skipped (--no-email).")

    return BriefRunResult(
        brief=brief,
        pdf_path=pdf_path,
        json_path=json_path,
        email_sent=email_sent,
    )
