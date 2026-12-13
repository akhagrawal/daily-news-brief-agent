"""Command-line interface for the Daily Strategic News Brief Agent."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from news_brief.runner import run_daily_brief


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="news-brief",
        description=(
            "Generate an unbiased, fact-first daily strategic news brief PDF "
            "and deliver it via SMTP email."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to brief_config.yaml (defaults to config/brief_config.yaml).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a .env file with API keys and SMTP settings.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory to write the generated PDF and JSON brief (default: ./output).",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=Path("site"),
        help="Directory to write the static responsive web edition & archive (default: ./site).",
    )
    parser.add_argument(
        "--site-url",
        type=str,
        default=None,
        help="Public web URL included as a 'Read Online' button in the morning email.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run using the built-in multi-domain demo dataset (no NEWSAPI_KEY required).",
    )
    parser.add_argument(
        "--use-gemini",
        action="store_true",
        help="When combined with --demo, run live Gemini 2-pass analysis on the demo articles.",
    )
    parser.add_argument(
        "--no-email",
        action="store_true",
        help="Generate the PDF and web edition locally without sending an email.",
    )
    parser.add_argument(
        "--no-full-text",
        action="store_true",
        help="Skip fetching full article HTML bodies (use RSS/API snippets only).",
    )
    parser.add_argument(
        "--eval-llm",
        action="store_true",
        help="Run an optional Gemini-as-a-Judge quality audit and save improvement suggestions.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Override brief date label (YYYY-MM-DD, defaults to today UTC).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not args.verbose:
        logging.getLogger("fontTools").setLevel(logging.WARNING)
        logging.getLogger("weasyprint").setLevel(logging.ERROR)

    try:
        result = run_daily_brief(
            config_path=args.config,
            env_file=args.env_file,
            output_dir=args.output_dir,
            site_dir=args.site_dir,
            site_url=args.site_url,
            demo=args.demo,
            use_gemini_in_demo=args.use_gemini,
            send_email=not args.no_email,
            fetch_full_articles=False if args.no_full_text else None,
            run_llm_eval=True if args.eval_llm else None,
            brief_date=args.date,
        )
    except Exception as exc:
        logging.getLogger(__name__).error("Brief generation failed: %s", exc)
        return 1

    ev = result.eval_report
    print("\nDaily Brief Generated Successfully")
    if result.site_result:
        print(f"  Web:     {result.site_result.index_html.resolve()} "
              f"({result.site_result.total_archived_days} archived day(s))")
    print(f"  PDF:     {result.pdf_path.resolve()}")
    print(f"  JSON:    {result.json_path.resolve()}")
    print(f"  Eval:    {result.eval_path.resolve()} ({ev.overall_status}: "
          f"{ev.avg_paragraphs_per_story} paras/story, {ev.avg_words_per_story} words/story)")
    print(f"  Stories: {result.brief.metadata.total_stories_published} published "
          f"({result.brief.metadata.corroborated_story_count} corroborated)")
    print(f"  Email:   {'Sent' if result.email_sent else 'Skipped (--no-email)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
