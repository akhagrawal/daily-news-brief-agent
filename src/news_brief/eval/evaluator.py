"""Deterministic quality evaluation and optional LLM-as-a-Judge scoring for daily briefs."""

from __future__ import annotations

import logging
import re
from typing import Literal, Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from news_brief.config import BriefConfig
from news_brief.models import DailyBrief

logger = logging.getLogger(__name__)

# Loaded, sensational, or partisan terms that should not appear in unbiased business reporting
_BIASED_LEXICON = (
    "shocking",
    "stunning",
    "reckless",
    "slammed",
    "blasted",
    "ripped",
    "cheered",
    "outraged",
    "nightmare",
    "catastrophic",
    "overzealous",
    "bomhshell",
    "bombshell",
    "skyrocketed",
    "plummeted",
    "crushed",
    "destroyed",
    "unhinged",
    "disastrous",
    "explosive",
    "miraculous",
)

_WORD_BOUNDARY_PATTERNS = {
    term: re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE) for term in _BIASED_LEXICON
}


class LLMJudgeScore(BaseModel):
    """Structured rubric score returned by an optional Gemini-as-a-Judge pass."""

    factual_neutrality: int = Field(ge=1, le=5, description="1-5 score for objectivity & absence of bias.")
    depth_and_specificity: int = Field(
        ge=1, le=5, description="1-5 score for multi-paragraph detail, concrete metrics, and zero filler."
    )
    strategic_synthesis: int = Field(
        ge=1, le=5, description="1-5 score for connecting dots across articles for a tech strategist."
    )
    actionability: int = Field(
        ge=1, le=5, description="1-5 score for outcome-oriented business takeaways."
    )
    top_strengths: list[str] = Field(min_length=1, max_length=3)
    improvement_suggestions: list[str] = Field(
        min_length=1,
        max_length=3,
        description="Concrete prompt, config, or source adjustments to improve the next brief.",
    )


class BriefEvalReport(BaseModel):
    """Automated quality scorecard produced for every brief run."""

    brief_date: str
    overall_status: Literal["PASS", "WARN"]
    domains_covered: int
    domains_configured: int
    total_stories: int
    target_paragraphs_per_story: int
    avg_paragraphs_per_story: float
    min_paragraphs_in_story: int
    avg_words_per_story: float
    corroborated_story_ratio: float
    cross_domain_connections_count: int
    bias_terms_detected: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    llm_judge: LLMJudgeScore | None = None


def _run_llm_judge(
    brief: DailyBrief,
    *,
    api_key: str,
    model: str,
    fallback_models: Sequence[str] = (),
) -> LLMJudgeScore | None:
    """Optionally evaluate the brief with Gemini-as-a-Judge for qualitative improvement ideas."""
    system_prompt = (
        "You are an exacting Chief of Staff auditing a daily strategic intelligence brief "
        "prepared for a corporate strategist at a leading technology company. Grade it strictly "
        "on factual neutrality, multi-paragraph depth/specificity (without filler), cross-domain "
        "synthesis quality, and business actionability. Note that `Frontier Labs Tech Blogs` intentionally "
        "isolates non-objective first-party vendor/lab announcements (do not penalize single-source "
        "provenance there; instead judge whether marketing spin was stripped and vendor claims are "
        "strictly attributed alongside concrete specs), dedicated topic/city sections (`New York City News`, "
        "`Toronto News`, `Palo Alto Networks News`) should be evaluated on deep-dive thoroughness, "
        "neutrality, and specificity on their namesake topics, and `News Podcasts` (`section_type == 'podcast'`) "
        "intentionally summarizes commentary and analysis podcasts (do not penalize single-source episode status; "
        "instead grade on neutralizing sensational episode titles, strictly attributing opinions to named "
        "hosts and guests, and multi-segment episode thoroughness). Provide specific, actionable prompt or "
        "source tuning suggestions."
    )
    candidates = list(dict.fromkeys([model, *fallback_models]))
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=120_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    except Exception as exc:
        logger.warning("Optional LLM-as-a-Judge evaluation skipped due to client init error: %s", exc)
        return None

    for idx, candidate in enumerate(candidates):
        try:
            gen_kwargs: dict[str, object] = {
                "system_instruction": system_prompt,
                "temperature": 0.1,
                "response_mime_type": "application/json",
                "response_schema": LLMJudgeScore,
            }
            lower_candidate = candidate.lower()
            if "flash-lite" not in lower_candidate and lower_candidate.startswith(("gemini-3.", "gemini-4-")):
                gen_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                )
            response = client.models.generate_content(
                model=candidate,
                contents=f"Audit this daily brief JSON:\n{brief.model_dump_json(indent=2)}",
                config=types.GenerateContentConfig(**gen_kwargs),
            )
            if getattr(response, "parsed", None) is not None and isinstance(
                response.parsed, LLMJudgeScore
            ):
                return response.parsed
            return LLMJudgeScore.model_validate_json(response.text or "")
        except Exception as exc:
            if idx + 1 < len(candidates):
                logger.warning(
                    "LLM-as-a-Judge model '%s' failed (%s); falling back to '%s'.",
                    candidate,
                    exc,
                    candidates[idx + 1],
                )
            else:
                logger.warning("Optional LLM-as-a-Judge evaluation skipped due to error: %s", exc)
    return None


def evaluate_brief(
    brief: DailyBrief,
    config: BriefConfig,
    *,
    gemini_api_key: str | None = None,
    run_llm_judge: bool = False,
    judge_model: str = "gemini-3.5-flash-lite",
    fallback_models: Sequence[str] = (),
) -> BriefEvalReport:
    """Run deterministic quality checks (depth, neutrality, coverage, citations) plus optional LLM judge."""
    stories = [s for sec in brief.domain_sections for s in sec.stories]
    target_paras = config.brief.paragraphs_per_story

    para_counts = [len(s.detailed_analysis) for s in stories] or [0]
    word_counts = [
        len(
            " ".join(
                [s.neutral_headline, *s.key_facts, *s.detailed_analysis, s.strategic_implication]
            ).split()
        )
        for s in stories
    ] or [0]

    avg_paras = round(sum(para_counts) / len(para_counts), 2)
    min_paras = min(para_counts)
    avg_words = round(sum(word_counts) / len(word_counts), 1)
    corroborated_ratio = round(
        (brief.metadata.corroborated_story_count / len(stories)) if stories else 0.0,
        2,
    )

    # Scan generated prose for loaded/sensationalized language
    full_prose = "\n".join(
        [
            *brief.executive_snapshot,
            *(c.synthesis for c in brief.cross_domain_connections),
            *(c.strategist_takeaway for c in brief.cross_domain_connections),
            *(s.neutral_headline for s in stories),
            *(fact for s in stories for fact in s.key_facts),
            *(para for s in stories for para in s.detailed_analysis),
            *(s.strategic_implication for s in stories),
        ]
    )
    bias_hits = sorted(
        term for term, pattern in _WORD_BOUNDARY_PATTERNS.items() if pattern.search(full_prose)
    )

    warnings: list[str] = []
    if len(brief.domain_sections) < len(config.domains):
        warnings.append(
            f"Only {len(brief.domain_sections)}/{len(config.domains)} configured domains had published stories."
        )
    if avg_paras < max(1, target_paras - 0.5):
        warnings.append(
            f"Average depth ({avg_paras} paragraphs/story) is below target ({target_paras}). "
            "Consider enabling fetch_full_articles or strengthening prompt detail guidance."
        )
    if avg_words < 160:
        warnings.append(
            f"Average story length ({avg_words} words) is brief; check RSS snippet enrichment."
        )
    if bias_hits:
        warnings.append(f"Loaded/sensational terms detected: {', '.join(bias_hits)}.")
    if len(brief.cross_domain_connections) < 2:
        warnings.append("Fewer than 2 cross-domain strategic connections were synthesized.")

    llm_judge = None
    if run_llm_judge and gemini_api_key:
        llm_judge = _run_llm_judge(
            brief,
            api_key=gemini_api_key,
            model=judge_model,
            fallback_models=fallback_models,
        )

    return BriefEvalReport(
        brief_date=brief.metadata.brief_date,
        overall_status="WARN" if warnings else "PASS",
        domains_covered=len(brief.domain_sections),
        domains_configured=len(config.domains),
        total_stories=len(stories),
        target_paragraphs_per_story=target_paras,
        avg_paragraphs_per_story=avg_paras,
        min_paragraphs_in_story=min_paras,
        avg_words_per_story=avg_words,
        corroborated_story_ratio=corroborated_ratio,
        cross_domain_connections_count=len(brief.cross_domain_connections),
        bias_terms_detected=bias_hits,
        warnings=warnings,
        llm_judge=llm_judge,
    )


def format_eval_markdown(report: BriefEvalReport) -> str:
    """Format the evaluation report as Markdown (ideal for GitHub Actions Job Summary)."""
    badge = "✅ PASS" if report.overall_status == "PASS" else "⚠️ WARN"
    lines = [
        f"## Daily Brief Quality Scorecard — {report.brief_date} ({badge})",
        "",
        "| Metric | Value | Target / Notes |",
        "|---|---|---|",
        f"| Domains Covered | {report.domains_covered} / {report.domains_configured} | All configured domains |",
        f"| Stories Published | {report.total_stories} | Balanced across domains |",
        f"| Avg Paragraphs / Story | **{report.avg_paragraphs_per_story}** (min: {report.min_paragraphs_in_story}) | Target: {report.target_paragraphs_per_story} paragraphs |",
        f"| Avg Words / Story | **{report.avg_words_per_story}** | Rich multi-paragraph depth |",
        f"| Multi-Source Corroboration | {int(report.corroborated_story_ratio * 100)}% | Higher = stronger verification |",
        f"| Cross-Domain Connections | {report.cross_domain_connections_count} | Connecting the dots |",
        f"| Loaded / Biased Terms | {', '.join(report.bias_terms_detected) if report.bias_terms_detected else 'None detected'} | Strictly 0 |",
    ]

    if report.warnings:
        lines.extend(["", "### Warnings"])
        for w in report.warnings:
            lines.append(f"- {w}")

    if report.llm_judge:
        j = report.llm_judge
        lines.extend(
            [
                "",
                "### LLM-as-a-Judge Audit (1–5 Scale)",
                f"- **Factual Neutrality:** {j.factual_neutrality}/5",
                f"- **Depth & Specificity:** {j.depth_and_specificity}/5",
                f"- **Strategic Synthesis:** {j.strategic_synthesis}/5",
                f"- **Actionability:** {j.actionability}/5",
                "",
                "**Top Strengths:**",
                *(f"- {s}" for s in j.top_strengths),
                "",
                "**Suggested Improvements for Next Iteration:**",
                *(f"- {s}" for s in j.improvement_suggestions),
            ]
        )

    return "\n".join(lines) + "\n"
