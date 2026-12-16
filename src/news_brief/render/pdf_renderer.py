"""Jinja2 + WeasyPrint renderer for executive PDF and HTML email summaries."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from weasyprint import HTML

from news_brief.models import DailyBrief
from news_brief.render.date_utils import register_date_filters

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class BriefRenderer:
    """Renders a validated DailyBrief into an executive PDF and an email body."""

    def __init__(self, templates_dir: Path | None = None) -> None:
        self._env = Environment(
            loader=FileSystemLoader(str(templates_dir or _TEMPLATES_DIR)),
            autoescape=select_autoescape(["html", "xml"]),
        )
        register_date_filters(self._env)

    def render_brief_html(self, brief: DailyBrief) -> str:
        """Render the print-ready HTML document for the PDF brief."""
        template = self._env.get_template("brief.html")
        return template.render(brief=brief)

    def render_pdf(self, brief: DailyBrief, output_path: Path | str) -> Path:
        """Render the DailyBrief directly to a PDF file using WeasyPrint."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        html_content = self.render_brief_html(brief)
        HTML(string=html_content).write_pdf(str(target))
        return target

    def render_email_html(
        self,
        brief: DailyBrief,
        pdf_filename: str,
        *,
        web_url: str | None = None,
    ) -> str:
        """Render a concise executive HTML email summary with web link and PDF reference."""
        template = self._env.get_template("email.html")
        return template.render(brief=brief, pdf_filename=pdf_filename, web_url=web_url)

    def render_email_plain(
        self,
        brief: DailyBrief,
        pdf_filename: str,
        *,
        web_url: str | None = None,
    ) -> str:
        """Render a plain-text fallback email body."""
        lines = [
            f"{brief.title} — {brief.metadata.brief_date}",
            "=" * 64,
        ]
        if web_url:
            lines.extend(["", f"Read Today's Brief Online: {web_url}"])
        if brief.macro_snapshot:
            lines.extend(["", "MACRO & MARKET PULSE:"])
            for ind in brief.macro_snapshot:
                chg = f" ({ind.change})" if ind.change else ""
                lines.append(f"  - {ind.label}: {ind.value}{chg} [{ind.source}, {ind.as_of}]")
        lines.extend(["", "EXECUTIVE SNAPSHOT (BLUF):"])
        for bullet in brief.executive_snapshot:
            lines.append(f"  * {bullet}")

        lines.extend(["", "CONNECTING THE DOTS — TOP STRATEGIC TAKEAWAYS:"])
        for idx, conn in enumerate(brief.cross_domain_connections, start=1):
            lines.append(f"  {idx}. {conn.title} [{conn.time_horizon}]")
            lines.append(f"     Takeaway: {conn.strategist_takeaway}")

        lines.extend(
            [
                "",
                f"A formatted PDF copy is also attached as backup: {pdf_filename}",
            ]
        )
        return "\n".join(lines)
