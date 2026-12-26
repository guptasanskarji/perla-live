"""Zero-OAuth Pure-Stdlib Gmail IMAP/SMTP Client for Perla.

Uses Gmail App Passwords stored strictly in environment variables or
``~/.perla/secrets.env`` (``GMAIL_ADDRESS`` and ``GMAIL_APP_PASSWORD``) —
never in ``config.yaml``, never logged, and never leaked in exceptions.

Safety invariants:
- Inbox reads always open ``INBOX`` with ``readonly=True`` and fetch via
  ``BODY.PEEK[]`` so reading never silently marks emails as read.
- Sending requires an explicit two-step confirmation flow
  (``create_draft()`` -> ``confirm_and_send(draft_id)``) with single-use
  draft IDs and a strict TTL.
- Strict CRLF/NUL header validation prevents SMTP header injection.
- Outgoing drafts containing passwords, OTPs, API keys, or sensitive secrets
  are refused via ``contains_sensitive_secret()``.
"""

from __future__ import annotations

import email
import email.header
import email.message
import email.utils
import html
import imaplib
import logging
import os
import re
import secrets
import smtplib
import ssl
import threading
import time
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from perla.brain.providers import load_secrets_env
from perla.memory.store import contains_sensitive_secret
from perla.utils.logging_manager import SECRET_PATTERNS, redact_secrets

logger = logging.getLogger(__name__)

GMAIL_IMAP_HOST = "imap.gmail.com"
GMAIL_IMAP_PORT = 993
GMAIL_SMTP_HOST = "smtp.gmail.com"
GMAIL_SMTP_PORT = 465
DEFAULT_DRAFT_TTL_SECONDS = 120.0
DEFAULT_TIMEOUT_SECONDS = 12.0

_EMAIL_RE = re.compile(r"^[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+$")
_SCRIPT_RE = re.compile(r"<script\b[^>]*>.*?</script\s*>", re.IGNORECASE | re.DOTALL)
_STYLE_RE = re.compile(r"<style\b[^>]*>.*?</style\s*>", re.IGNORECASE | re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_FLAGS_RE = re.compile(r"FLAGS\s*\(([^)]*)\)", re.IGNORECASE)

_GMAIL_SEND_EXCLUSION_RE = re.compile(
    r"\b(?:send|compose|draft|write|reply|forward|bhejo|bhej\s+do|likho|likh\s+do)\b",
    re.IGNORECASE,
)

_GMAIL_INBOX_QUERY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:show|list|read|check|get|fetch|summarize|summarise)\s+"
        r"(?:(?:my|all|recent|latest|new|important|unread)\s+)*(?:e-?mails?|gmail|inbox)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:unread|important|recent|latest|new|naye?)\s+e-?mails?\s+"
        r"(?:batao|bata\s+do|dikhao|dikha\s+do|check|padho|sunao|dekho|aaye?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:gmail|inbox)\s+(?:check|batao|bata\s+do|dikhao|dikha\s+do|padho|dekho|summary|summarize|summarise)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mere|mera|meri)\s+(?:(?:unread|important|recent|latest|new|naye?)\s+)*(?:e-?mails?|gmail|inbox)\s+"
        r"(?:batao|bata\s+do|check|dikhao|dikha\s+do|padho|dekho|sunao)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:any|koi)\s+(?:new|unread|important|naya|naye)\s+e-?mails?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:gmail|inbox)\s+me(?:in)?\s+kya\s+(?:hai|aaya|aya)\b",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class GmailMessage:
    """Normalized summary of a fetched Gmail message."""

    uid: str
    sender: str
    subject: str
    date: str
    snippet: str
    unread: bool = True


@dataclass
class DraftEmail:
    """Pending single-use outgoing email draft awaiting explicit user confirmation."""

    draft_id: str
    to: str
    subject: str
    body: str
    created_at: float
    expires_at: float


def resolve_gmail_credentials(
    *,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> tuple[str, str]:
    """Resolve ``(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)`` from env vars or ``~/.perla/secrets.env``."""
    env_map = environ if environ is not None else os.environ
    address = (env_map.get("GMAIL_ADDRESS") or "").strip()
    app_password = (env_map.get("GMAIL_APP_PASSWORD") or "").strip()

    if not address or not app_password:
        file_secrets = load_secrets_env(secrets_path)
        if not address:
            address = (file_secrets.get("GMAIL_ADDRESS") or "").strip()
        if not app_password:
            app_password = (file_secrets.get("GMAIL_APP_PASSWORD") or "").strip()

    return address, app_password


def _validate_email_address(addr: str) -> str:
    """Validate an email address and strictly reject CR/LF/NUL, spaces, or invalid formats."""
    if not isinstance(addr, str) or not addr:
        raise ValueError("Email address is required.")
    if any(ch in addr for ch in ("\r", "\n", "\x00")):
        raise ValueError("Email address contains forbidden control characters (CR/LF/NUL).")
    if any(ch.isspace() for ch in addr):
        raise ValueError("Email address cannot contain whitespace.")
    if len(addr) > 254 or not _EMAIL_RE.fullmatch(addr):
        raise ValueError("Invalid email address format.")
    return addr


def _validate_header_value(val: str) -> str:
    """Validate an email header value and strictly reject CR/LF/NUL header injection."""
    if not isinstance(val, str):
        raise ValueError("Header value must be a string.")
    if any(ch in val for ch in ("\r", "\n", "\x00")):
        raise ValueError("Header value contains forbidden control characters (CR/LF/NUL).")
    return val.strip()


def _scrub_secret_text(text: str, extra_secret: str = "") -> str:
    """Scrub known secret patterns and any explicit credential string from text."""
    out = str(text or "")
    if extra_secret:
        out = out.replace(extra_secret, "[REDACTED]")
    return redact_secrets(out)


def _decode_mime_header(raw: Optional[str], *, extra_secret: str = "") -> str:
    """Decode an RFC 2047 encoded email header into clean single-line UTF-8 text."""
    if not raw:
        return ""
    parts: list[str] = []
    for chunk, charset in email.header.decode_header(str(raw)):
        if isinstance(chunk, bytes):
            enc = charset or "utf-8"
            try:
                parts.append(chunk.decode(enc, errors="replace"))
            except LookupError:
                parts.append(chunk.decode("utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    collapsed = _WHITESPACE_RE.sub(" ", "".join(parts)).strip()
    return _scrub_secret_text(collapsed, extra_secret=extra_secret)


def _html_to_plain_text(raw_html: str) -> str:
    """Convert HTML content into clean plain text, stripping scripts, styles, and tags."""
    if not raw_html:
        return ""
    cleaned = _SCRIPT_RE.sub(" ", raw_html)
    cleaned = _STYLE_RE.sub(" ", cleaned)
    cleaned = _HTML_COMMENT_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _sanitize_snippet(
    raw_text: str,
    *,
    is_html: bool = False,
    max_chars: int = 240,
    extra_secret: str = "",
) -> str:
    """Extract, redact, and length-cap a safe plain-text email snippet."""
    text = _html_to_plain_text(raw_text) if is_html else _WHITESPACE_RE.sub(" ", raw_text or "").strip()
    if not text:
        return ""
    text = _scrub_secret_text(text, extra_secret=extra_secret)
    limit = max(1, int(max_chars))
    if len(text) > limit:
        if limit >= 4:
            text = text[: limit - 3].rstrip() + "..."
        else:
            text = text[:limit]
    return text


def _decode_part_payload(part: email.message.Message) -> str:
    payload = part.get_payload(decode=True)
    if isinstance(payload, bytes):
        charset = part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            return payload.decode("utf-8", errors="replace")
    raw_payload = part.get_payload()
    return str(raw_payload) if isinstance(raw_payload, str) else ""


def _extract_message_snippet(
    msg: email.message.Message,
    *,
    max_chars: int = 240,
    extra_secret: str = "",
) -> str:
    """Extract a redacted plain-text snippet (preferring text/plain over text/html)."""
    plain_chunks: list[str] = []
    html_chunks: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                continue
            disp = (part.get("Content-Disposition") or "").lower()
            if "attachment" in disp:
                continue
            ctype = (part.get_content_type() or "").lower()
            if ctype == "text/plain":
                chunk = _decode_part_payload(part)
                if chunk.strip():
                    plain_chunks.append(chunk)
            elif ctype == "text/html":
                chunk = _decode_part_payload(part)
                if chunk.strip():
                    html_chunks.append(chunk)
    else:
        ctype = (msg.get_content_type() or "text/plain").lower()
        body_text = _decode_part_payload(msg)
        if ctype == "text/html":
            html_chunks.append(body_text)
        else:
            plain_chunks.append(body_text)

    if plain_chunks:
        return _sanitize_snippet(
            " ".join(plain_chunks),
            is_html=False,
            max_chars=max_chars,
            extra_secret=extra_secret,
        )
    if html_chunks:
        return _sanitize_snippet(
            " ".join(html_chunks),
            is_html=True,
            max_chars=max_chars,
            extra_secret=extra_secret,
        )
    return ""


def _format_sender_short(sender: str) -> str:
    """Return a concise spoken-friendly sender label from a decoded From header."""
    name, addr = email.utils.parseaddr(sender or "")
    clean_name = _WHITESPACE_RE.sub(" ", name).strip(" \"'")
    if clean_name:
        return clean_name
    if addr:
        return addr
    return (sender or "Unknown sender").strip()


def _sanitize_imap_search_term(query: str) -> str:
    no_ctrl = _CONTROL_CHARS_RE.sub(" ", query or "")
    cleaned = _WHITESPACE_RE.sub(" ", no_ctrl.replace('"', " ").replace("\\", " ")).strip()
    return cleaned


def _contains_forbidden_email_content(text: str, *, app_password: str = "") -> bool:
    """Return True if outgoing email content contains secrets, app password, cards, or PII."""
    if not text:
        return False
    if app_password and app_password in text:
        return True
    if contains_sensitive_secret(text) or any(pat.search(text) for pat in SECRET_PATTERNS):
        return True
    try:
        from perla.brain.safety_guards import TaintLabel, detect_taint_labels

        labels = detect_taint_labels(text)
        if TaintLabel.SECRET.value in labels or TaintLabel.PII.value in labels:
            return True
    except Exception:
        pass
    return False


def is_gmail_inbox_query(text: str) -> bool:
    """Return True if a Hinglish/English utterance asks to check or read Gmail inbox."""
    clean = (text or "").strip()
    if not clean:
        return False
    if _GMAIL_SEND_EXCLUSION_RE.search(clean):
        return False
    return any(pat.search(clean) for pat in _GMAIL_INBOX_QUERY_PATTERNS)


class GmailIMAPClient:
    """Pure-stdlib Gmail IMAP (read-only) + SMTP (two-step draft/confirm) client."""

    def __init__(
        self,
        *,
        address: Optional[str] = None,
        app_password: Optional[str] = None,
        secrets_path: Optional[str | Path] = None,
        environ: Optional[Mapping[str, str]] = None,
        imap_host: str = GMAIL_IMAP_HOST,
        imap_port: int = GMAIL_IMAP_PORT,
        smtp_host: str = GMAIL_SMTP_HOST,
        smtp_port: int = GMAIL_SMTP_PORT,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        draft_ttl_seconds: float = DEFAULT_DRAFT_TTL_SECONDS,
        imap_factory: Optional[Callable[..., Any]] = None,
        smtp_factory: Optional[Callable[..., Any]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self._secrets_path = secrets_path
        self._environ = environ
        self._explicit_address: Optional[str] = address.strip() if address is not None else None
        self._explicit_password: Optional[str] = app_password.strip() if app_password is not None else None
        self._address: str = ""
        self._app_password: str = ""
        self._resolve_live_creds()

        self.imap_host = str(imap_host)
        self.imap_port = int(imap_port)
        self.smtp_host = str(smtp_host)
        self.smtp_port = int(smtp_port)
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.draft_ttl_seconds = max(1.0, float(draft_ttl_seconds))
        self._imap_factory = imap_factory
        self._smtp_factory = smtp_factory
        self._clock: Callable[[], float] = clock_fn or time.time
        self._lock = threading.Lock()
        self._drafts: dict[str, DraftEmail] = {}

    def _resolve_live_creds(self) -> tuple[str, str]:
        """Resolve `(address, app_password)` dynamically unless explicit credentials were supplied."""
        if self._explicit_address is not None and self._explicit_password is not None:
            addr, pw = self._explicit_address, self._explicit_password
        else:
            resolved_addr, resolved_pw = resolve_gmail_credentials(
                secrets_path=self._secrets_path,
                environ=self._environ,
            )
            addr = self._explicit_address if self._explicit_address is not None else resolved_addr
            pw = self._explicit_password if self._explicit_password is not None else resolved_pw
        self._address = addr
        self._app_password = pw
        return addr, pw

    def __repr__(self) -> str:
        addr, _ = self._resolve_live_creds()
        return (
            f"GmailIMAPClient(address={addr!r}, "
            f"configured={self.is_configured}, "
            f"imap={self.imap_host}:{self.imap_port}, "
            f"smtp={self.smtp_host}:{self.smtp_port})"
        )

    @property
    def address(self) -> str:
        """Configured Gmail address (empty string if unset)."""
        addr, _ = self._resolve_live_creds()
        return addr

    @property
    def is_configured(self) -> bool:
        """Return True iff both address (valid email) and app_password are present."""
        addr, pw = self._resolve_live_creds()
        if not addr or not pw:
            return False
        try:
            _validate_email_address(addr)
            return True
        except ValueError:
            return False

    def _scrub(self, text: str) -> str:
        return _scrub_secret_text(text, extra_secret=self._app_password)

    def _open_imap(self) -> Any:
        ctx = ssl.create_default_context()
        if self._imap_factory is not None:
            return self._imap_factory(
                self.imap_host,
                self.imap_port,
                ssl_context=ctx,
                timeout=self.timeout_seconds,
            )
        return imaplib.IMAP4_SSL(
            self.imap_host,
            self.imap_port,
            ssl_context=ctx,
            timeout=self.timeout_seconds,
        )

    def _open_smtp(self) -> Any:
        ctx = ssl.create_default_context()
        if self._smtp_factory is not None:
            return self._smtp_factory(
                self.smtp_host,
                self.smtp_port,
                context=ctx,
                timeout=self.timeout_seconds,
            )
        return smtplib.SMTP_SSL(
            self.smtp_host,
            self.smtp_port,
            context=ctx,
            timeout=self.timeout_seconds,
        )

    def fetch_recent(
        self,
        *,
        limit: int = 8,
        unread_only: bool = True,
        query: str = "",
    ) -> list[GmailMessage]:
        """Fetch recent Gmail messages from INBOX strictly read-only (newest-first)."""
        addr, pw = self._resolve_live_creds()
        if not addr or not pw:
            raise RuntimeError(
                "Gmail is not configured. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in ~/.perla/secrets.env."
            )
        try:
            _validate_email_address(addr)
        except ValueError:
            raise RuntimeError(
                "Gmail is not configured. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in ~/.perla/secrets.env."
            ) from None

        max_items = max(1, min(int(limit), 50))
        clean_query = _sanitize_imap_search_term(query)

        conn: Any = None
        selected = False
        messages: list[GmailMessage] = []
        try:
            conn = self._open_imap()
            login_status, _ = conn.login(addr, pw)
            if str(login_status).upper() != "OK":
                raise RuntimeError("Gmail IMAP login rejected.")

            sel_status, _ = conn.select("INBOX", readonly=True)
            if str(sel_status).upper() != "OK":
                raise RuntimeError("Failed to open INBOX in read-only mode.")
            selected = True

            search_criteria: list[str] = ["UNSEEN" if unread_only else "ALL"]
            if clean_query:
                search_criteria.extend(["TEXT", f'"{clean_query}"'])

            if clean_query and not clean_query.isascii():
                search_status, search_data = conn.uid(
                    "search", "CHARSET", "UTF-8", *search_criteria
                )
            else:
                search_status, search_data = conn.uid("search", None, *search_criteria)
            if str(search_status).upper() != "OK" or not search_data:
                return []

            raw_uids = search_data[0]
            if isinstance(raw_uids, bytes):
                uid_tokens = [tok.decode("ascii", errors="replace") for tok in raw_uids.split() if tok]
            elif isinstance(raw_uids, str):
                uid_tokens = [tok for tok in raw_uids.split() if tok]
            else:
                uid_tokens = []

            if not uid_tokens:
                return []

            # IMAP UIDs are strictly ascending; reverse for newest-first.
            target_uids = list(reversed(uid_tokens))[:max_items]

            for uid_str in target_uids:
                fetch_status, fetch_data = conn.uid("fetch", uid_str, "(BODY.PEEK[] FLAGS)")
                if str(fetch_status).upper() != "OK" or not fetch_data:
                    continue

                raw_bytes: Optional[bytes] = None
                meta_text = ""
                for item in fetch_data:
                    if isinstance(item, tuple) and len(item) >= 2:
                        if isinstance(item[0], bytes):
                            meta_text += " " + item[0].decode("utf-8", errors="replace")
                        elif isinstance(item[0], str):
                            meta_text += " " + item[0]
                        if isinstance(item[1], bytes) and raw_bytes is None:
                            raw_bytes = item[1]
                    elif isinstance(item, bytes):
                        meta_text += " " + item.decode("utf-8", errors="replace")

                if raw_bytes is None:
                    continue

                parsed = email.message_from_bytes(raw_bytes)
                sender = _decode_mime_header(parsed.get("From"), extra_secret=pw)
                subject = _decode_mime_header(parsed.get("Subject"), extra_secret=pw) or "(No subject)"
                date_str = _decode_mime_header(parsed.get("Date"), extra_secret=pw)
                snippet = _extract_message_snippet(
                    parsed,
                    max_chars=240,
                    extra_secret=pw,
                )

                flags_match = _FLAGS_RE.search(meta_text)
                if flags_match:
                    unread = "\\seen" not in flags_match.group(1).lower()
                else:
                    unread = bool(unread_only)

                messages.append(
                    GmailMessage(
                        uid=uid_str,
                        sender=sender,
                        subject=subject,
                        date=date_str,
                        snippet=snippet,
                        unread=unread,
                    )
                )

            return messages
        except (imaplib.IMAP4.error, ssl.SSLError, OSError, TimeoutError) as exc:
            safe_err = _scrub_secret_text(str(exc), extra_secret=pw)
            logger.warning("Gmail IMAP fetch_recent failed: %s", safe_err)
            raise RuntimeError(f"Gmail IMAP error: {safe_err}") from None
        finally:
            if conn is not None:
                if selected:
                    try:
                        conn.close()
                    except Exception:
                        pass
                try:
                    conn.logout()
                except Exception:
                    pass

    def summarize_inbox(self, *, limit: int = 5, unread_only: bool = True) -> str:
        """Return a crisp Roman-Hinglish inbox digest suitable for voice / briefings / Telegram."""
        if not self.is_configured:
            return (
                "Gmail abhi configured nahi hai. ~/.perla/secrets.env mein "
                "GMAIL_ADDRESS aur GMAIL_APP_PASSWORD add karo."
            )

        try:
            messages = self.fetch_recent(limit=limit, unread_only=unread_only)
        except RuntimeError as exc:
            return f"Gmail check nahi ho paya: {self._scrub(str(exc))}"

        if not messages:
            if unread_only:
                return "Inbox clean hai — koi unread email nahi hai."
            return "Inbox mein koi recent email nahi mila."

        count = len(messages)
        if unread_only:
            header = (
                f"Aapke inbox mein {count} unread email hai:"
                if count == 1
                else f"Aapke inbox mein {count} unread emails hain:"
            )
        else:
            header = (
                f"Aapke inbox mein {count} recent email hai:"
                if count == 1
                else f"Aapke inbox mein {count} recent emails hain:"
            )

        items: list[str] = []
        for idx, msg in enumerate(messages, start=1):
            who = _format_sender_short(msg.sender)
            subj = msg.subject or "(No subject)"
            items.append(f"{idx}) {who} — {subj}")

        return f"{header} {'; '.join(items)}."

    def _prune_expired_drafts_locked(self, now: float) -> None:
        expired_ids = [did for did, d in self._drafts.items() if now >= d.expires_at]
        for did in expired_ids:
            self._drafts.pop(did, None)

    def create_draft(self, *, to: str, subject: str, body: str) -> DraftEmail:
        """Validate and store a single-use, TTL-bounded outgoing email draft."""
        clean_to = _validate_email_address(to)
        clean_subject = _validate_header_value(subject)
        if not clean_subject:
            raise ValueError("Email subject cannot be empty.")
        if not isinstance(body, str) or not body.strip():
            raise ValueError("Email body cannot be empty.")
        if "\x00" in body:
            raise ValueError("Email body contains forbidden NUL byte.")
        _, live_pw = self._resolve_live_creds()
        if _contains_forbidden_email_content(
            clean_subject, app_password=live_pw
        ) or _contains_forbidden_email_content(body, app_password=live_pw):
            raise ValueError("Refused to draft email containing sensitive secret/credential.")

        with self._lock:
            now = float(self._clock())
            self._prune_expired_drafts_locked(now)
            draft_id = secrets.token_hex(4)
            while draft_id in self._drafts:
                draft_id = secrets.token_hex(4)
            draft = DraftEmail(
                draft_id=draft_id,
                to=clean_to,
                subject=clean_subject,
                body=body,
                created_at=now,
                expires_at=now + self.draft_ttl_seconds,
            )
            self._drafts[draft_id] = draft
            return draft

    def get_draft(self, draft_id: str) -> Optional[DraftEmail]:
        """Return a pending non-expired draft by ID, or None."""
        did = (draft_id or "").strip()
        if not did:
            return None
        with self._lock:
            now = float(self._clock())
            self._prune_expired_drafts_locked(now)
            return self._drafts.get(did)

    def cancel_draft(self, draft_id: str) -> bool:
        """Cancel and remove a pending draft. Returns True if removed."""
        did = (draft_id or "").strip()
        if not did:
            return False
        with self._lock:
            now = float(self._clock())
            self._prune_expired_drafts_locked(now)
            return self._drafts.pop(did, None) is not None

    def confirm_and_send(self, draft_id: str) -> tuple[bool, str]:
        """Atomically consume a single-use draft and send it over Gmail SMTP SSL."""
        did = (draft_id or "").strip()
        if not did:
            return False, "Invalid draft ID."

        with self._lock:
            now = float(self._clock())
            draft = self._drafts.pop(did, None)
            self._prune_expired_drafts_locked(now)

        if draft is None:
            return False, f"Draft '{did}' not found, already sent, or cancelled."
        if now >= draft.expires_at:
            return False, f"Draft '{did}' has expired. Please create a new draft."

        # Defense-in-depth re-validation before transmitting
        live_addr, live_pw = self._resolve_live_creds()
        try:
            clean_to = _validate_email_address(draft.to)
            clean_subject = _validate_header_value(draft.subject)
        except ValueError as exc:
            return False, f"Invalid draft headers: {_scrub_secret_text(str(exc), extra_secret=live_pw)}"

        if not clean_subject or not isinstance(draft.body, str) or not draft.body.strip():
            return False, "Draft subject and body cannot be empty."
        if (
            "\x00" in draft.body
            or _contains_forbidden_email_content(clean_subject, app_password=live_pw)
            or _contains_forbidden_email_content(draft.body, app_password=live_pw)
        ):
            return False, "Refused to send email containing sensitive secret/credential."
        if not live_addr or not live_pw:
            return (
                False,
                "Gmail is not configured. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in ~/.perla/secrets.env.",
            )
        try:
            _validate_email_address(live_addr)
        except ValueError:
            return (
                False,
                "Gmail is not configured. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in ~/.perla/secrets.env.",
            )

        msg = EmailMessage()
        msg["From"] = live_addr
        msg["To"] = clean_to
        msg["Subject"] = clean_subject
        msg.set_content(draft.body)

        smtp_conn: Any = None
        try:
            smtp_conn = self._open_smtp()
            smtp_conn.login(live_addr, live_pw)
            smtp_conn.send_message(msg)
            return True, f"Email sent to {clean_to} ({clean_subject})."
        except (smtplib.SMTPException, ssl.SSLError, OSError, TimeoutError) as exc:
            safe_err = _scrub_secret_text(str(exc), extra_secret=live_pw)
            logger.warning("Gmail SMTP confirm_and_send failed: %s", safe_err)
            return False, f"Email send failed: {safe_err}"
        finally:
            if smtp_conn is not None:
                try:
                    smtp_conn.quit()
                except Exception:
                    try:
                        smtp_conn.close()
                    except Exception:
                        pass
