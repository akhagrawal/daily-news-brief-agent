"""SMTP email sender supporting STARTTLS (port 587) and SSL (port 465) with PDF attachments."""

from __future__ import annotations

import logging
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

logger = logging.getLogger(__name__)


class SMTPEmailSender:
    """Sends multipart plain+HTML executive brief emails with the PDF attached."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 587,
        username: str,
        password: str,
        use_ssl: bool = False,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.use_ssl = use_ssl
        self.timeout_seconds = timeout_seconds

    def build_message(
        self,
        *,
        sender: str,
        recipients: list[str],
        subject: str,
        plain_body: str,
        html_body: str,
        pdf_path: Path,
    ) -> EmailMessage:
        if not recipients:
            raise ValueError("At least one recipient email address is required.")
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF attachment not found: {pdf_path}")

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = ", ".join(recipients)
        msg.set_content(plain_body)
        msg.add_alternative(html_body, subtype="html")

        pdf_bytes = pdf_path.read_bytes()
        msg.add_attachment(
            pdf_bytes,
            maintype="application",
            subtype="pdf",
            filename=pdf_path.name,
        )
        return msg

    def send_brief(
        self,
        *,
        sender: str,
        recipients: list[str],
        subject: str,
        plain_body: str,
        html_body: str,
        pdf_path: Path | str,
    ) -> None:
        resolved_pdf = Path(pdf_path)
        msg = self.build_message(
            sender=sender,
            recipients=recipients,
            subject=subject,
            plain_body=plain_body,
            html_body=html_body,
            pdf_path=resolved_pdf,
        )

        context = ssl.create_default_context()
        if self.use_ssl or self.port == 465:
            with smtplib.SMTP_SSL(
                self.host,
                self.port,
                timeout=self.timeout_seconds,
                context=context,
            ) as server:
                server.login(self.username, self.password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(
                self.host,
                self.port,
                timeout=self.timeout_seconds,
            ) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                server.login(self.username, self.password)
                server.send_message(msg)

        logger.info(
            "Delivered brief PDF '%s' via %s:%d to %s",
            resolved_pdf.name,
            self.host,
            self.port,
            ", ".join(recipients),
        )
