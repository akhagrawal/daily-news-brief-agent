"""End-to-end daily brief pipeline orchestrator."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from news_brief.agent.analyzer import GeminiBriefAnalyzer
from news_brief.agent.demo_analyzer import DemoBriefAnalyzer
from news_brief.config import BriefConfig, RuntimeEnv, load_brief_config, load_runtime_env
from news_brief.delivery.email_sender import SMTPEmailSender
from news_brief.eval.evaluator import BriefEvalReport, evaluate_brief, format_eval_markdown
from news_brief.models import DailyBrief
from news_brief.pipeline.dedup import cluster_articles
from news_brief.pipeline.fetcher import enrich_clusters_with_full_text
from news_brief.render.pdf_renderer import BriefRenderer
from news_brief.render.site_generator import SiteBuildResult, SiteGenerator
from news_brief.sources.base import ingest_articles

logger = logging.getLogger(__name__)


@dataclass
class BriefRunResult:
    """Outputs produced by a single daily brief run."""

    brief: DailyBrief
    pdf_path: Path
    json_path: Path
    eval_path: Path
    eval_report: BriefEvalReport
    site_result: SiteBuildResult | None
    email_sent: bool


def run_daily_brief(
    *,
    config_path: Path | str | None = None,
    env_file: Path | str | None = None,
    output_dir: Path | str = "output",
    site_dir: Path | str | None = "site",
    site_url: str | None = None,
    demo: bool = False,
    use_gemini_in_demo: bool = False,
    send_email: bool = True,
    fetch_full_articles: bool | None = None,
    run_llm_eval: bool | None = None,
    brief_date: str | None = None,
) -> BriefRunResult:
    """Execute the full agent pipeline: ingest -> cluster -> enrich -> Gemini 2-pass -> PDF + Web -> eval -> SMTP."""
    config: BriefConfig = load_brief_config(config_path)
    env: RuntimeEnv = load_runtime_env(env_file)

    resolved_date = brief_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fact_model = env.gemini_fact_model or config.llm.fact_extraction_model
    synthesis_model = env.gemini_synthesis_model or config.llm.synthesis_model
    podcast_model = config.llm.podcast_model or fact_model
    fallback_models = list(config.llm.fallback_models)
    demoted_models: set[str] = set()
    podcast_cache_path = (
        (Path(site_dir) / "data" / "podcast_cache.json")
        if (site_dir is not None and not demo)
        else None
    )

    # 1. Ingest news across all configured strategic domains
    logger.info("Stage 1/6: Ingesting news articles (demo=%s)...", demo)
    raw_articles, providers_used = ingest_articles(
        config,
        newsapi_key=env.newsapi_key,
        guardian_api_key=env.guardian_api_key,
        gemini_api_key=env.gemini_api_key,
        exa_api_key=env.exa_api_key,
        podcast_model=podcast_model,
        podcast_fallback_models=fallback_models,
        podcast_cache_path=podcast_cache_path,
        search_model=fact_model,
        search_fallback_models=fallback_models,
        demoted_models=demoted_models,
        demo=demo,
    )
    if not raw_articles:
        raise RuntimeError(
            "No news articles were ingested. Check NEWSAPI_KEY, RSS connectivity, or run with --demo."
        )

    # 2. Deduplicate URLs, cluster overlapping coverage, and enrich with full article body text
    logger.info(
        "Stage 2/6: Deduplicating and clustering %d raw articles...",
        len(raw_articles),
    )
    isolated_ids = {
        d.id for d in config.domains if d.section_type in ("first_party_blog", "podcast")
    }
    preferred_ids = {d.id for d in config.domains if d.section_type == "dedicated_topic"}
    domain_cfg_map = {d.id: d for d in config.domains}
    clusters = cluster_articles(
        raw_articles,
        isolated_domain_ids=isolated_ids,
        preferred_domain_ids=preferred_ids,
    )
    default_cluster_cap = max(6, config.brief.max_stories_per_domain_in_brief * 2)
    capped_clusters = []
    domain_counts: dict[str, int] = {}
    for cluster in clusters:
        d_cfg = domain_cfg_map.get(cluster.domain_id)
        domain_cap = (
            max(default_cluster_cap, min(10, d_cfg.max_stories * 2))
            if (d_cfg is not None and d_cfg.max_stories is not None)
            else default_cluster_cap
        )
        cnt = domain_counts.get(cluster.domain_id, 0)
        if cnt < domain_cap:
            capped_clusters.append(cluster)
            domain_counts[cluster.domain_id] = cnt + 1
    clusters = capped_clusters
    logger.info(
        "Formed %d candidate story clusters (%d corroborated by 2+ independent outlets).",
        len(clusters),
        sum(1 for c in clusters if c.is_corroborated),
    )

    should_fetch_full = (
        config.brief.fetch_full_articles if fetch_full_articles is None else fetch_full_articles
    )
    enriched_count = 0
    if should_fetch_full and not demo:
        logger.info("Enriching top clustered articles with full body text for multi-paragraph depth...")
        enriched_count = enrich_clusters_with_full_text(clusters)
        logger.info("Fetched full article body text for %d articles.", enriched_count)

    # 3. Analyze with Gemini 2-pass agent (or offline DemoBriefAnalyzer in demo mode without key)
    should_use_gemini = (not demo) or (use_gemini_in_demo and bool(env.gemini_api_key))

    if should_use_gemini:
        if not env.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is required for live analysis. Set it in .env or run with --demo."
            )
        logger.info(
            "Stage 3/6: Running Gemini 2-pass agent (Pass 1: %s -> Pass 2: %s | Fallbacks: %s)...",
            fact_model,
            synthesis_model,
            ", ".join(fallback_models) if fallback_models else "none",
        )
        analyzer = GeminiBriefAnalyzer(
            api_key=env.gemini_api_key,
            fact_model=fact_model,
            synthesis_model=synthesis_model,
            fallback_models=fallback_models,
            demoted_models=demoted_models,
            temperature=config.llm.temperature,
        )
        mode = "demo-gemini" if demo else "live"
        brief = analyzer.analyze(
            config=config,
            clusters=clusters,
            total_articles_ingested=len(raw_articles),
            sources_used=providers_used,
            mode=mode,
            full_text_articles_enriched=enriched_count,
            brief_date=resolved_date,
        )
    else:
        logger.info(
            "Stage 3/6: Running offline DemoBriefAnalyzer (pass --use-gemini with GEMINI_API_KEY to test live Gemini on demo data)..."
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

    # 4. Render structured JSON archive, executive PDF, and responsive static web edition
    pdf_filename = f"Executive_Daily_Brief_{resolved_date}.pdf"
    pdf_path = out_dir / pdf_filename
    json_path = out_dir / f"Executive_Daily_Brief_{resolved_date}.json"

    logger.info("Stage 4/6: Rendering executive PDF and web edition...")
    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")

    renderer = BriefRenderer()
    renderer.render_pdf(brief, pdf_path)

    site_result: SiteBuildResult | None = None
    if site_dir is not None:
        site_gen = SiteGenerator()
        site_result = site_gen.build_site(brief, site_dir=site_dir, pdf_path=pdf_path)
        logger.info(
            "Built responsive web site at %s (%d archived day(s)).",
            site_result.index_html,
            site_result.total_archived_days,
        )

    # 5. Automated quality evaluation (deterministic scorecard + optional LLM-as-a-Judge)
    do_llm_eval = config.brief.run_llm_eval if run_llm_eval is None else run_llm_eval
    logger.info("Stage 5/6: Evaluating brief quality (llm_judge=%s)...", do_llm_eval)
    healthy_stage3 = [m for m in brief.metadata.models_used if m.startswith("gemini-")]
    base_judge = list(
        dict.fromkeys([*healthy_stage3, synthesis_model, *fallback_models])
    )
    judge_candidates = [m for m in base_judge if m not in demoted_models] + [
        m for m in base_judge if m in demoted_models
    ]
    eval_report = evaluate_brief(
        brief,
        config,
        gemini_api_key=env.gemini_api_key,
        run_llm_judge=do_llm_eval and bool(env.gemini_api_key),
        judge_model=judge_candidates[0],
        fallback_models=judge_candidates[1:],
    )
    eval_path = out_dir / f"eval_report_{resolved_date}.json"
    eval_md_path = out_dir / f"eval_report_{resolved_date}.md"
    eval_path.write_text(eval_report.model_dump_json(indent=2), encoding="utf-8")
    eval_markdown = format_eval_markdown(eval_report)
    eval_md_path.write_text(eval_markdown, encoding="utf-8")

    # Publish scorecard directly to GitHub Actions Job Summary when running in CI
    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        try:
            with Path(gh_summary).open("a", encoding="utf-8") as fh:
                fh.write("\n" + eval_markdown)
        except OSError as exc:
            logger.debug("Could not write GITHUB_STEP_SUMMARY: %s", exc)

    # 6. Send email via SMTP (unless --no-email is specified)
    resolved_web_url = (site_url or env.site_url or "").strip() or None
    email_sent = False
    if send_email:
        if not env.has_smtp_credentials:
            raise RuntimeError(
                "Email delivery requested but SMTP credentials/recipients are incomplete. "
                "Set SMTP_HOST, SMTP_USER, SMTP_PASSWORD, and EMAIL_TO in .env, or pass --no-email."
            )
        logger.info(
            "Stage 6/6: Delivering brief via SMTP (%s:%d) to %d recipient(s)...",
            env.smtp_host,
            env.smtp_port,
            len(env.recipients),
        )
        sender_addr = env.email_from or env.smtp_user or ""
        subject = f"{brief.title} — {resolved_date}"
        plain_body = renderer.render_email_plain(
            brief,
            pdf_filename=pdf_filename,
            web_url=resolved_web_url,
        )
        html_body = renderer.render_email_html(
            brief,
            pdf_filename=pdf_filename,
            web_url=resolved_web_url,
        )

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
        logger.info("Stage 6/6: Email delivery skipped (--no-email).")

    return BriefRunResult(
        brief=brief,
        pdf_path=pdf_path,
        json_path=json_path,
        eval_path=eval_path,
        eval_report=eval_report,
        site_result=site_result,
        email_sent=email_sent,
    )
