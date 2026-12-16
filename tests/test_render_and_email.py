"""Tests for PDF rendering, HTML/plain email rendering, and SMTP message delivery."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from news_brief.agent.demo_analyzer import DemoBriefAnalyzer
from news_brief.config import load_brief_config
from news_brief.delivery.email_sender import SMTPEmailSender
from news_brief.pipeline.dedup import cluster_articles
from news_brief.render.pdf_renderer import BriefRenderer
from news_brief.sources.base import ingest_articles


def _build_demo_brief():
    config = load_brief_config()
    articles, providers = ingest_articles(config, demo=True)
    clusters = cluster_articles(articles)
    return DemoBriefAnalyzer().analyze(
        config=config,
        clusters=clusters,
        total_articles_ingested=len(articles),
        sources_used=providers,
        brief_date="2026-12-06",
    )


def test_pdf_and_email_rendering(tmp_path: Path) -> None:
    brief = _build_demo_brief()
    renderer = BriefRenderer()

    pdf_path = tmp_path / "Executive_Daily_Brief_2026-12-06.pdf"
    rendered = renderer.render_pdf(brief, pdf_path)

    assert rendered.exists()
    pdf_bytes = rendered.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 15_000  # Multi-page styled executive PDF

    html_body = renderer.render_email_html(brief, pdf_filename=pdf_path.name)
    plain_body = renderer.render_email_plain(brief, pdf_filename=pdf_path.name)

    assert "Executive Snapshot" in html_body
    assert pdf_path.name in html_body
    assert "CONNECTING THE DOTS" in plain_body

    from news_brief.models import MacroMarketIndicator

    brief.macro_snapshot = [
        MacroMarketIndicator(
            label="Fed Funds",
            category="macro",
            value="4.14%",
            change="unch",
            as_of="2026-12-11",
            source="FRED",
        ),
        MacroMarketIndicator(
            label="S&P 500",
            category="market",
            value="6,984.58",
            change="-3.29%",
            as_of="2026-12-14",
            source="Yahoo Finance",
        ),
    ]
    brief_html = renderer.render_brief_html(brief)
    email_html = renderer.render_email_html(brief, pdf_filename=pdf_path.name)
    email_plain = renderer.render_email_plain(brief, pdf_filename=pdf_path.name)

    assert "Macro &amp; Market Pulse" in brief_html
    assert "First-Party Lab / Vendor Announcements" in brief_html
    assert "First-Party" in brief_html
    assert "Podcast Episode Digests" in brief_html
    assert "badge-podcast" in brief_html
    assert 'class="story-date-meta"' in brief_html
    assert 'class="source-date"' in brief_html
    assert "6,984.58" in brief_html
    assert "Macro &amp; Market Pulse" in email_html
    assert "4.14%" in email_html
    assert "MACRO & MARKET PULSE:" in email_plain
    assert "S&P 500: 6,984.58 (-3.29%)" in email_plain

    macro_pdf_path = tmp_path / "Executive_Daily_Brief_macro.pdf"
    renderer.render_pdf(brief, macro_pdf_path)
    assert macro_pdf_path.exists() and macro_pdf_path.read_bytes().startswith(b"%PDF-")



def test_smtp_sender_builds_pdf_attachment_and_uses_starttls(tmp_path: Path) -> None:
    pdf_path = tmp_path / "brief.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\n%mock-pdf-content\n")

    sender = SMTPEmailSender(
        host="smtp.example.com",
        port=587,
        username="bot@example.com",
        password="app-password",
        use_ssl=False,
    )

    msg = sender.build_message(
        sender="bot@example.com",
        recipients=["strategist@example.com"],
        subject="Global Strategic Intelligence Brief — 2026-12-06",
        plain_body="Plain summary",
        html_body="<p>HTML summary</p>",
        pdf_path=pdf_path,
    )

    attachments = list(msg.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename() == "brief.pdf"
    assert attachments[0].get_content_type() == "application/pdf"

    with patch("smtplib.SMTP") as mock_smtp_cls:
        mock_server = MagicMock()
        mock_smtp_cls.return_value.__enter__.return_value = mock_server

        sender.send_brief(
            sender="bot@example.com",
            recipients=["strategist@example.com"],
            subject="Daily Brief",
            plain_body="Plain summary",
            html_body="<p>HTML summary</p>",
            pdf_path=pdf_path,
        )

        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with("bot@example.com", "app-password")
        mock_server.send_message.assert_called_once()
