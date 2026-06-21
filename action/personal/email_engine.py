"""
FRIDAY Email Engine — IMAP read + SMTP send (Personal OS)
==========================================================
Zero external dependencies — uses Python's built-in imaplib, smtplib, email.
"""

import logging
import os
import imaplib
import smtplib
import email
import re
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import decode_header
from typing import Optional, List, Dict, Any
from datetime import datetime

logger = logging.getLogger("FRIDAY.Personal.Email")

DEFAULT_IMAP_HOST = "imap.gmail.com"
DEFAULT_IMAP_PORT = 993
DEFAULT_SMTP_HOST = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 587


class EmailEngine:
    def __init__(self):
        self.imap_host = os.getenv("EMAIL_IMAP_HOST", DEFAULT_IMAP_HOST)
        self.imap_port = int(os.getenv("EMAIL_IMAP_PORT", str(DEFAULT_IMAP_PORT)))
        self.smtp_host = os.getenv("EMAIL_SMTP_HOST", DEFAULT_SMTP_HOST)
        self.smtp_port = int(os.getenv("EMAIL_SMTP_PORT", str(DEFAULT_SMTP_PORT)))
        self.user = os.getenv("EMAIL_USER", "")
        self.password = os.getenv("EMAIL_PASSWORD", "")
        self.from_addr = os.getenv("EMAIL_FROM", self.user)
        self._configured = bool(self.user and self.password)

    @property
    def is_configured(self) -> bool:
        return self._configured

    def _check_config(self):
        if not self._configured:
            raise RuntimeError(
                "Email not configured. Set EMAIL_USER and EMAIL_PASSWORD in .env"
            )

    def _decode_mime_header(self, header_value: str) -> str:
        parts = decode_header(header_value)
        result = []
        for part, charset in parts:
            if isinstance(part, bytes):
                try:
                    result.append(part.decode(charset or "utf-8", errors="replace"))
                except (LookupError, UnicodeDecodeError):
                    result.append(part.decode("utf-8", errors="replace"))
            else:
                result.append(part)
        return " ".join(result)

    def _decode_email_body(self, msg) -> str:
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                cdisp = str(part.get("Content-Disposition", ""))
                if ctype == "text/plain" and "attachment" not in cdisp:
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset() or "utf-8"
                        try:
                            return payload.decode(charset, errors="replace")
                        except (LookupError, UnicodeDecodeError):
                            return payload.decode("utf-8", errors="replace")
            return ""
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            try:
                return payload.decode(charset, errors="replace")
            except (LookupError, UnicodeDecodeError):
                return payload.decode("utf-8", errors="replace")
        return ""

    def _parse_email(self, raw_email: bytes) -> Dict[str, Any]:
        msg = email.message_from_bytes(raw_email)
        subject = self._decode_mime_header(msg.get("Subject", ""))
        sender = self._decode_mime_header(msg.get("From", ""))
        date_str = msg.get("Date", "")
        body = self._decode_email_body(msg)
        msg_id = msg.get("Message-ID", "")
        return {
            "subject": subject,
            "from": sender,
            "date": date_str,
            "body_preview": body[:500],
            "message_id": msg_id,
        }

    def send_email(
        self,
        to: str,
        subject: str,
        body: str,
        cc: str = "",
    ) -> bool:
        self._check_config()
        msg = MIMEMultipart()
        msg["From"] = self.from_addr
        msg["To"] = to
        msg["Subject"] = subject
        if cc:
            msg["Cc"] = cc
        msg.attach(MIMEText(body, "plain", "utf-8"))

        recipients = [to]
        if cc:
            recipients.extend([a.strip() for a in cc.split(",") if a.strip()])

        try:
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=15) as server:
                server.starttls()
                server.login(self.user, self.password)
                server.sendmail(self.from_addr, recipients, msg.as_string())
            logger.info("Email sent to %s: %s", to, subject[:50])
            return True
        except smtplib.SMTPAuthenticationError:
            logger.error("SMTP auth failed for %s", self.user)
            raise
        except smtplib.SMTPException as e:
            logger.error("SMTP error: %s", e)
            raise
        except OSError as e:
            logger.error("SMTP connection error: %s", e)
            raise

    def read_inbox(
        self,
        limit: int = 10,
        folder: str = "INBOX",
        mark_seen: bool = False,
    ) -> List[Dict[str, Any]]:
        self._check_config()
        try:
            with imaplib.IMAP4_SSL(self.imap_host, self.imap_port, timeout=15) as conn:
                conn.login(self.user, self.password)
                conn.select(folder)

                _, data = conn.search(None, "ALL")
                msg_ids = data[0].split() if data[0] else []
                msg_ids = msg_ids[-limit:] if len(msg_ids) > limit else msg_ids[::-1]

                emails = []
                for mid in reversed(msg_ids):
                    _, data = conn.fetch(mid, "(RFC822)")
                    if data and data[0]:
                        raw = data[0][1]
                        parsed = self._parse_email(raw)
                        parsed["uid"] = int(mid)
                        parsed["folder"] = folder
                        emails.append(parsed)
                    if len(emails) >= limit:
                        break
            logger.info("Read %d emails from %s", len(emails), folder)
            return emails
        except imaplib.IMAP4.error as e:
            logger.error("IMAP error: %s", e)
            raise
        except OSError as e:
            logger.error("IMAP connection error: %s", e)
            raise

    def search_emails(
        self,
        query: str,
        folder: str = "INBOX",
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        if not self._configured:
            logger.warning("EmailEngine: search_emails called but not configured")
            return []
        try:
            with imaplib.IMAP4_SSL(self.imap_host, self.imap_port, timeout=15) as conn:
                conn.login(self.user, self.password)
                conn.select(folder)

                search_criteria = f'SUBJECT "{query}"'
                _, data = conn.search(None, search_criteria)
                msg_ids = data[0].split() if data[0] else []
                msg_ids = msg_ids[-limit:] if len(msg_ids) > limit else msg_ids[::-1]

                emails = []
                for mid in reversed(msg_ids):
                    _, data = conn.fetch(mid, "(RFC822)")
                    if data and data[0]:
                        raw = data[0][1]
                        parsed = self._parse_email(raw)
                        parsed["uid"] = int(mid)
                        parsed["folder"] = folder
                        emails.append(parsed)
                    if len(emails) >= limit:
                        break
            logger.info("Found %d emails matching '%s'", len(emails), query[:30])
            return emails
        except imaplib.IMAP4.error as e:
            logger.error("IMAP search error: %s", e)
            return []
        except OSError as e:
            logger.error("IMAP connection error: %s", e)
            return []

    def get_unread_count(self, folder: str = "INBOX") -> int:
        if not self._configured:
            return 0
        try:
            with imaplib.IMAP4_SSL(self.imap_host, self.imap_port, timeout=15) as conn:
                conn.login(self.user, self.password)
                conn.select(folder)
                _, data = conn.search(None, "UNSEEN")
                count = len(data[0].split()) if data[0] else 0
            return count
        except Exception as e:
            logger.error("Unread count error: %s", e)
            return 0


_email_engine: Optional[EmailEngine] = None


def get_email_engine() -> EmailEngine:
    global _email_engine
    if _email_engine is None:
        _email_engine = EmailEngine()
    return _email_engine
