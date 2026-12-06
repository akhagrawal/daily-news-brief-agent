"""Automated brief quality evaluation and continuous-improvement scorecards."""

from news_brief.eval.evaluator import BriefEvalReport, evaluate_brief, format_eval_markdown

__all__ = ["BriefEvalReport", "evaluate_brief", "format_eval_markdown"]
