"""Comprehensive tests for Zero-OAuth pure-stdlib Gmail IMAP/SMTP client."""

from __future__ import annotations

import email.header
import imaplib
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import pytest

from perla.actions.gmail_imap import (
    DEFAULT_DRAFT_TTL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    GMAIL_IMAP_HOST,
    GMAIL_IMAP_PORT,
    GMAIL_SMTP_HOST,
    GMAIL_SMTP_PORT,
    DraftEmail,
    GmailIMAPClient,
    GmailMessage,
    _sanitize_imap_search_term,
    _validate_email_address,
    _validate_header_value,
    is_gmail_inbox_query,
    resolve_gmail_credentials,
)


def _build_raw_email(
    *,
    sender: str,
    subject: str,
    date: str = "Mon, 23 Dec 2026 09:30:00 +0530",
    plain_body: str | None = None,
    html_body: str | None = None,
    utf8_encode_subject: bool = False,
) -> bytes:
    msg = EmailMessage()
    msg["From"] = sender
    if utf8_encode_subject:
        msg["Subject"] = str(email.header.Header(subject, "utf-8"))
    else:
        msg["Subject"] = subject
    msg["Date"] = date

    if plain_body is not None and html_body is not None:
        msg.set_content(plain_body)
        msg.add_alternative(html_body, subtype="html")
    elif html_body is not None:
        msg.add_alternative(html_body, subtype="html")
    else:
        msg.set_content(plain_body or "")
    return msg.as_bytes()


class FakeIMAPConnection:
    """Realistic fake IMAP4_SSL connection for deterministic unit tests."""

    def __init__(
        self,
        *,
        messages: dict[str, tuple[bytes, str]] | None = None,
        login_error: Exception | None = None,
        fetch_error: Exception | None = None,
    ) -> None:
        self.messages: dict[str, tuple[bytes, str]] = messages or {}
        self.login_error = login_error
        self.fetch_error = fetch_error
        self.login_calls: list[tuple[str, str]] = []
        self.select_calls: list[tuple[str, bool]] = []
        self.uid_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.closed = False
        self.logged_out = False
        self.connect_kwargs: dict[str, Any] = {}

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        self.login_calls.append((user, password))
        if self.login_error is not None:
            raise self.login_error
        return "OK", [b"Logged in"]

    def select(self, mailbox: str = "INBOX", readonly: bool = False) -> tuple[str, list[bytes]]:
        self.select_calls.append((mailbox, readonly))
        return "OK", [str(len(self.messages)).encode("ascii")]

    def uid(self, command: str, *args: Any) -> tuple[str, list[Any]]:
        cmd = command.lower()
        self.uid_calls.append((cmd, args))
        if cmd == "search":
            criteria_str = " ".join(str(a) for a in args if a is not None)
            unread_only = "UNSEEN" in criteria_str.upper()
            matched_uids: list[str] = []
            for uid_key, (_raw, flags) in self.messages.items():
                if unread_only and "\\seen" in flags.lower():
                    continue
                matched_uids.append(uid_key)
            return "OK", [" ".join(matched_uids).encode("ascii")]
        if cmd == "fetch":
            if self.fetch_error is not None:
                raise self.fetch_error
            uid_key = str(args[0])
            entry = self.messages.get(uid_key)
            if entry is None:
                return "NO", []
            raw_bytes, flags = entry
            header = f"1 (UID {uid_key} FLAGS ({flags}) BODY[] {{{len(raw_bytes)}}})".encode("utf-8")
            return "OK", [(header, raw_bytes), b")"]
        return "BAD", []

    def close(self) -> tuple[str, list[bytes]]:
        self.closed = True
        return "OK", [b"Closed"]

    def logout(self) -> tuple[str, list[bytes]]:
        self.logged_out = True
        return "BYE", [b"Logged out"]


class FakeSMTPConnection:
    """Realistic fake SMTP_SSL connection for deterministic unit tests."""

    def __init__(
        self,
        *,
        login_error: Exception | None = None,
        send_error: Exception | None = None,
    ) -> None:
        self.login_error = login_error
        self.send_error = send_error
        self.login_calls: list[tuple[str, str]] = []
        self.sent_messages: list[EmailMessage] = []
        self.quit_called = False
        self.connect_kwargs: dict[str, Any] = {}

    def login(self, user: str, password: str) -> tuple[int, bytes]:
        self.login_calls.append((user, password))
        if self.login_error is not None:
            raise self.login_error
        return 235, b"Accepted"

    def send_message(self, msg: EmailMessage) -> dict[str, Any]:
        if self.send_error is not None:
            raise self.send_error
        self.sent_messages.append(msg)
        return {}

    def quit(self) -> tuple[int, bytes]:
        self.quit_called = True
        return 221, b"Bye"


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# 1. Credential resolution & configuration tests
# ---------------------------------------------------------------------------


def test_constants_have_expected_values() -> None:
    assert GMAIL_IMAP_HOST == "imap.gmail.com"
    assert GMAIL_IMAP_PORT == 993
    assert GMAIL_SMTP_HOST == "smtp.gmail.com"
    assert GMAIL_SMTP_PORT == 465
    assert DEFAULT_DRAFT_TTL_SECONDS == 120.0
    assert DEFAULT_TIMEOUT_SECONDS == 12.0


def test_resolve_gmail_credentials_from_secrets_env(tmp_path: Path) -> None:
    secrets_file = tmp_path / "secrets.env"
    secrets_file.write_text(
        "# Perla Gmail credentials\n"
        "GMAIL_ADDRESS=rahul.dev@gmail.com\n"
        'GMAIL_APP_PASSWORD="abcd efgh ijkl mnop"\n',
        encoding="utf-8",
    )

    addr, pw = resolve_gmail_credentials(secrets_path=secrets_file, environ={})
    assert addr == "rahul.dev@gmail.com"
    assert pw == "abcd efgh ijkl mnop"

    client = GmailIMAPClient(secrets_path=secrets_file, environ={})
    assert client.is_configured is True
    assert client.address == "rahul.dev@gmail.com"
    assert "abcd efgh ijkl mnop" not in repr(client)


def test_resolve_gmail_credentials_env_overrides_file(tmp_path: Path) -> None:
    secrets_file = tmp_path / "secrets.env"
    secrets_file.write_text(
        "GMAIL_ADDRESS=file@gmail.com\nGMAIL_APP_PASSWORD=file-secret-pw\n",
        encoding="utf-8",
    )
    addr, pw = resolve_gmail_credentials(
        secrets_path=secrets_file,
        environ={"GMAIL_ADDRESS": "env@gmail.com", "GMAIL_APP_PASSWORD": "env-secret-pw"},
    )
    assert addr == "env@gmail.com"
    assert pw == "env-secret-pw"


def test_missing_credentials_behavior(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.env"
    addr, pw = resolve_gmail_credentials(secrets_path=missing_file, environ={})
    assert (addr, pw) == ("", "")

    client = GmailIMAPClient(secrets_path=missing_file, environ={})
    assert client.is_configured is False

    with pytest.raises(RuntimeError, match="not configured"):
        client.fetch_recent()

    digest = client.summarize_inbox()
    assert "GMAIL_ADDRESS" in digest
    assert "GMAIL_APP_PASSWORD" in digest


# ---------------------------------------------------------------------------
# 2. IMAP fetch_recent & snippet sanitization tests
# ---------------------------------------------------------------------------


def test_fetch_recent_readonly_utf8_html_script_strip_and_secret_redaction() -> None:
    raw_plain = _build_raw_email(
        sender="Alice Sharma <alice@example.com>",
        subject="नमस्ते Project Update 🚀",
        utf8_encode_subject=True,
        plain_body="Hi team, deploy ready! Key gsk_supersecret1234567890 shouldn't leak.",
    )
    long_html_body = (
        "<html><head><style>.x{color:red;}</style>"
        "<script>alert('evil_xss_payload_should_not_appear');</script></head>"
        "<body><p>Hello &amp; welcome!</p>"
        "<p>Token sk-liveSecret9876543210abcdef here. "
        + ("Extra details about invoice verification. " * 12)
        + "</p></body></html>"
    )
    raw_html = _build_raw_email(
        sender="billing@vendor.io",
        subject="Invoice #42 & Receipt",
        html_body=long_html_body,
    )
    raw_seen = _build_raw_email(
        sender="older@example.com",
        subject="Already read mail",
        plain_body="Old body",
    )

    fake_imap = FakeIMAPConnection(
        messages={
            "100": (raw_seen, "\\Seen"),
            "101": (raw_plain, ""),
            "102": (raw_html, ""),
        }
    )
    captured_conn_args: list[tuple[Any, ...]] = []

    def imap_factory(host: str, port: int, *, ssl_context: Any, timeout: float) -> FakeIMAPConnection:
        captured_conn_args.append((host, port, ssl_context, timeout))
        return fake_imap

    client = GmailIMAPClient(
        address="me@gmail.com",
        app_password="my-ultra-secret-app-pw",
        imap_factory=imap_factory,
    )

    msgs = client.fetch_recent(limit=5, unread_only=True)

    # Connection & strict read-only verification
    assert len(captured_conn_args) == 1
    host, port, ssl_ctx, timeout = captured_conn_args[0]
    assert host == GMAIL_IMAP_HOST
    assert port == GMAIL_IMAP_PORT
    assert isinstance(ssl_ctx, ssl.SSLContext)
    assert timeout == DEFAULT_TIMEOUT_SECONDS
    assert fake_imap.select_calls == [("INBOX", True)]
    assert fake_imap.closed is True
    assert fake_imap.logged_out is True

    # Uses BODY.PEEK[] so fetching never flips \Seen
    fetch_calls = [args for cmd, args in fake_imap.uid_calls if cmd == "fetch"]
    assert fetch_calls and all("BODY.PEEK[]" in str(a) for a in fetch_calls)

    # Newest-first order (102 before 101; 100 skipped as \Seen)
    assert [m.uid for m in msgs] == ["102", "101"]
    assert all(isinstance(m, GmailMessage) for m in msgs)

    # HTML message assertions
    m_html = msgs[0]
    assert m_html.subject == "Invoice #42 & Receipt"
    assert m_html.unread is True
    assert "evil_xss_payload_should_not_appear" not in m_html.snippet
    assert "color:red" not in m_html.snippet
    assert "Hello & welcome!" in m_html.snippet
    assert "sk-liveSecret9876543210abcdef" not in m_html.snippet
    assert "sk-[REDACTED]" in m_html.snippet
    assert len(m_html.snippet) <= 240

    # RFC 2047 UTF-8 plain message assertions
    m_plain = msgs[1]
    assert m_plain.subject == "नमस्ते Project Update 🚀"
    assert "Alice Sharma" in m_plain.sender
    assert "gsk_supersecret1234567890" not in m_plain.snippet
    assert "gsk_[REDACTED]" in m_plain.snippet


def test_fetch_recent_closes_connection_in_finally_on_error() -> None:
    raw = _build_raw_email(sender="a@b.com", subject="Hi", plain_body="Body")
    fake_imap = FakeIMAPConnection(
        messages={"1": (raw, "")},
        fetch_error=imaplib.IMAP4.error("Server exploded during fetch"),
    )

    client = GmailIMAPClient(
        address="me@gmail.com",
        app_password="top-secret-password-999",
        imap_factory=lambda *a, **kw: fake_imap,
    )

    with pytest.raises(RuntimeError, match="Gmail IMAP error"):
        client.fetch_recent()

    assert fake_imap.closed is True
    assert fake_imap.logged_out is True


def test_summarize_inbox_hinglish_unread_and_empty() -> None:
    raw1 = _build_raw_email(sender="Neha Verma <neha@company.com>", subject="Sprint Demo", plain_body="See you at 4")
    raw2 = _build_raw_email(sender="alerts@github.com", subject="PR #88 Merged", plain_body="All green")

    fake_with_mails = FakeIMAPConnection(messages={"10": (raw1, ""), "11": (raw2, "")})
    client = GmailIMAPClient(
        address="me@gmail.com",
        app_password="pw-1",
        imap_factory=lambda *a, **kw: fake_with_mails,
    )
    digest = client.summarize_inbox(limit=5, unread_only=True)
    assert "2 unread emails hain" in digest
    assert "1) alerts@github.com — PR #88 Merged" in digest
    assert "2) Neha Verma — Sprint Demo" in digest

    fake_empty = FakeIMAPConnection(messages={})
    client_empty = GmailIMAPClient(
        address="me@gmail.com",
        app_password="pw-1",
        imap_factory=lambda *a, **kw: fake_empty,
    )
    empty_digest = client_empty.summarize_inbox(limit=5, unread_only=True)
    assert empty_digest == "Inbox clean hai — koi unread email nahi hai."


# ---------------------------------------------------------------------------
# 3. Security validations & create_draft tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_addr",
    [
        "",
        "not-an-email",
        "missing-tld@localhost",
        "user name@example.com",
        " user@example.com",
        "user@example.com\r\nBcc: evil@attacker.com",
        "user@example.com\nX-Injected: 1",
        "user@example.com\x00",
        "<user@example.com>",
    ],
)
def test_validate_email_address_rejects_invalid_and_crlf(bad_addr: str) -> None:
    with pytest.raises(ValueError):
        _validate_email_address(bad_addr)


@pytest.mark.parametrize(
    "bad_header",
    [
        "Hello\r\nBcc: attacker@evil.com",
        "Line1\nLine2",
        "Subject\rInjected",
        "Null\x00Byte",
    ],
)
def test_validate_header_value_rejects_crlf_and_nul(bad_header: str) -> None:
    with pytest.raises(ValueError):
        _validate_header_value(bad_header)


def test_create_draft_blocks_header_injection_invalid_email_and_secrets() -> None:
    client = GmailIMAPClient(address="me@gmail.com", app_password="pw-1")

    with pytest.raises(ValueError):
        client.create_draft(
            to="alice@example.com\r\nBcc: evil@evil.com",
            subject="Hello",
            body="Body text",
        )

    with pytest.raises(ValueError):
        client.create_draft(
            to="not_an_email",
            subject="Hello",
            body="Body text",
        )

    with pytest.raises(ValueError):
        client.create_draft(
            to="alice@example.com",
            subject="Invoice\r\nBcc: spy@evil.com",
            body="Body text",
        )

    with pytest.raises(ValueError, match="Refused to draft email containing sensitive secret/credential."):
        client.create_draft(
            to="alice@example.com",
            subject="Credentials",
            body="Here is my key gsk_1234567890abcdef",
        )

    with pytest.raises(ValueError, match="Refused to draft email containing sensitive secret/credential."):
        client.create_draft(
            to="alice@example.com",
            subject="Login info",
            body="My password is supersecret",
        )


# ---------------------------------------------------------------------------
# 4. Two-step confirm_and_send, single-use replay, TTL expiry & cancel tests
# ---------------------------------------------------------------------------


def test_confirm_and_send_once_rejects_replay_and_verifies_smtp_message() -> None:
    clock = FakeClock(1000.0)
    fake_smtp = FakeSMTPConnection()
    captured_smtp_args: list[tuple[Any, ...]] = []

    def smtp_factory(host: str, port: int, *, context: Any, timeout: float) -> FakeSMTPConnection:
        captured_smtp_args.append((host, port, context, timeout))
        return fake_smtp

    client = GmailIMAPClient(
        address="sender@gmail.com",
        app_password="app-pw-value",
        draft_ttl_seconds=120.0,
        smtp_factory=smtp_factory,
        clock_fn=clock,
    )

    draft = client.create_draft(
        to="bob@example.com",
        subject="Weekly Sync",
        body="Hi Bob, let's meet at 5 PM.",
    )
    assert isinstance(draft, DraftEmail)
    assert len(draft.draft_id) == 8
    assert draft.created_at == 1000.0
    assert draft.expires_at == 1120.0

    ok, msg = client.confirm_and_send(draft.draft_id)
    assert ok is True
    assert "bob@example.com" in msg

    # Verify SMTP transport & exact sent EmailMessage
    assert len(captured_smtp_args) == 1
    host, port, ctx, timeout = captured_smtp_args[0]
    assert host == GMAIL_SMTP_HOST
    assert port == GMAIL_SMTP_PORT
    assert isinstance(ctx, ssl.SSLContext)
    assert timeout == DEFAULT_TIMEOUT_SECONDS
    assert fake_smtp.login_calls == [("sender@gmail.com", "app-pw-value")]
    assert fake_smtp.quit_called is True
    assert len(fake_smtp.sent_messages) == 1
    sent = fake_smtp.sent_messages[0]
    assert sent["From"] == "sender@gmail.com"
    assert sent["To"] == "bob@example.com"
    assert sent["Subject"] == "Weekly Sync"
    assert "Hi Bob, let's meet at 5 PM." in sent.get_content()

    # Single-use: replay MUST fail and not send a second email
    ok_replay, replay_msg = client.confirm_and_send(draft.draft_id)
    assert ok_replay is False
    assert "not found" in replay_msg.lower()
    assert len(fake_smtp.sent_messages) == 1


def test_confirm_and_send_rejects_expired_draft() -> None:
    clock = FakeClock(5000.0)
    fake_smtp = FakeSMTPConnection()

    client = GmailIMAPClient(
        address="sender@gmail.com",
        app_password="app-pw-value",
        draft_ttl_seconds=60.0,
        smtp_factory=lambda *a, **kw: fake_smtp,
        clock_fn=clock,
    )

    draft = client.create_draft(
        to="bob@example.com",
        subject="Time-sensitive",
        body="Hello Bob",
    )
    clock.advance(61.0)

    ok, err = client.confirm_and_send(draft.draft_id)
    assert ok is False
    assert "expired" in err.lower()
    assert len(fake_smtp.sent_messages) == 0


def test_cancel_draft_removes_pending_draft() -> None:
    clock = FakeClock(2000.0)
    fake_smtp = FakeSMTPConnection()

    client = GmailIMAPClient(
        address="sender@gmail.com",
        app_password="app-pw-value",
        smtp_factory=lambda *a, **kw: fake_smtp,
        clock_fn=clock,
    )

    draft = client.create_draft(
        to="carol@example.com",
        subject="Cancel Me",
        body="Never send this",
    )
    assert client.cancel_draft(draft.draft_id) is True
    assert client.cancel_draft(draft.draft_id) is False

    ok, msg = client.confirm_and_send(draft.draft_id)
    assert ok is False
    assert "not found" in msg.lower()
    assert len(fake_smtp.sent_messages) == 0


def test_fetch_recent_all_messages_and_query_criteria() -> None:
    raw_seen = _build_raw_email(sender="a@example.com", subject="Old", plain_body="Read body")
    raw_unseen = _build_raw_email(sender="b@example.com", subject="New", plain_body="Unread body")
    fake_imap = FakeIMAPConnection(
        messages={"1": (raw_seen, "\\Seen"), "2": (raw_unseen, "")}
    )
    client = GmailIMAPClient(
        address="me@gmail.com",
        app_password="pw-1",
        imap_factory=lambda *a, **kw: fake_imap,
    )

    msgs = client.fetch_recent(limit=5, unread_only=False, query="invoice")
    assert [(m.uid, m.unread) for m in msgs] == [("2", True), ("1", False)]
    search_calls = [args for cmd, args in fake_imap.uid_calls if cmd == "search"]
    assert search_calls == [(None, "ALL", "TEXT", '"invoice"')]


def test_confirm_and_send_thread_safe_single_use() -> None:
    import threading

    fake_smtp = FakeSMTPConnection()
    client = GmailIMAPClient(
        address="sender@gmail.com",
        app_password="app-pw-value",
        smtp_factory=lambda *a, **kw: fake_smtp,
    )
    draft = client.create_draft(
        to="team@example.com",
        subject="Atomic Check",
        body="Only one thread should send this.",
    )

    barrier = threading.Barrier(4)
    results: list[tuple[bool, str]] = []
    res_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        r = client.confirm_and_send(draft.draft_id)
        with res_lock:
            results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(1 for ok, _ in results if ok) == 1
    assert sum(1 for ok, _ in results if not ok) == 3
    assert len(fake_smtp.sent_messages) == 1


# ---------------------------------------------------------------------------
# 5. Password non-leakage on IMAP & SMTP login failures
# ---------------------------------------------------------------------------


def test_password_never_leaked_on_imap_or_smtp_login_failure() -> None:
    secret_pw = "zxqv-9988-super-secret-app-pw"

    failing_imap = FakeIMAPConnection(
        login_error=imaplib.IMAP4.error(f"AUTHENTICATIONFAILED for password={secret_pw}")
    )
    failing_smtp = FakeSMTPConnection(
        login_error=smtplib.SMTPAuthenticationError(
            535, f"Username and Password not accepted ({secret_pw})".encode("utf-8")
        )
    )

    client = GmailIMAPClient(
        address="user@gmail.com",
        app_password=secret_pw,
        imap_factory=lambda *a, **kw: failing_imap,
        smtp_factory=lambda *a, **kw: failing_smtp,
    )

    with pytest.raises(RuntimeError) as exc_info:
        client.fetch_recent()
    assert secret_pw not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    summary_err = client.summarize_inbox()
    assert secret_pw not in summary_err

    draft = client.create_draft(to="dest@example.com", subject="Hi", body="Test message")
    ok, smtp_err = client.confirm_and_send(draft.draft_id)
    assert ok is False
    assert secret_pw not in smtp_err
    assert "[REDACTED]" in smtp_err


# ---------------------------------------------------------------------------
# 6. Natural Hinglish + English inbox query trigger tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "mere unread emails batao",
        "unread emails check karo",
        "gmail check karo",
        "inbox check karo",
        "important emails batao",
        "check my gmail",
        "check my inbox",
        "read my unread emails",
        "Mera Gmail check karo",
        "koi naya email aaya hai kya",
    ],
)
def test_is_gmail_inbox_query_positives(utterance: str) -> None:
    assert is_gmail_inbox_query(utterance) is True


@pytest.mark.parametrize(
    "utterance",
    [
        "",
        "   ",
        "aaj mausam kaisa hai",
        "send an email to bob@example.com",
        "bob ko email bhejo",
        "draft an email to my manager",
        "my email address is rahul@gmail.com",
        "what is imap protocol",
        "aaj ki meetings batao",
        "open youtube",
    ],
)
def test_is_gmail_inbox_query_negatives(utterance: str) -> None:
    assert is_gmail_inbox_query(utterance) is False


# ---------------------------------------------------------------------------
# 7. QA Regression Tests: live credential reload, non-ASCII search, ctrl strip,
#    and subject/app-password/card draft refusal
# ---------------------------------------------------------------------------


def test_live_credential_reload_after_secrets_env_written_post_init(tmp_path: Path) -> None:
    secrets_file = tmp_path / "secrets.env"
    raw_msg = _build_raw_email(
        sender="friend@example.com",
        subject="Welcome Live",
        plain_body="Hot reload works!",
    )
    fake_imap = FakeIMAPConnection(messages={"55": (raw_msg, "")})
    fake_smtp = FakeSMTPConnection()

    client = GmailIMAPClient(
        secrets_path=secrets_file,
        environ={},
        imap_factory=lambda *a, **kw: fake_imap,
        smtp_factory=lambda *a, **kw: fake_smtp,
    )
    assert client.is_configured is False
    assert client.address == ""

    # Write secrets.env AFTER client initialization (simulating Dashboard save without restart)
    secrets_file.write_text(
        "GMAIL_ADDRESS=live.user@gmail.com\n"
        "GMAIL_APP_PASSWORD=live-app-pw-1234\n",
        encoding="utf-8",
    )

    assert client.is_configured is True
    assert client.address == "live.user@gmail.com"

    msgs = client.fetch_recent(limit=5, unread_only=True)
    assert len(msgs) == 1
    assert msgs[0].subject == "Welcome Live"
    assert fake_imap.login_calls == [("live.user@gmail.com", "live-app-pw-1234")]

    draft = client.create_draft(to="peer@example.com", subject="Ping", body="Hello live!")
    ok, msg = client.confirm_and_send(draft.draft_id)
    assert ok is True
    assert "peer@example.com" in msg
    assert fake_smtp.login_calls == [("live.user@gmail.com", "live-app-pw-1234")]
    assert fake_smtp.sent_messages[0]["From"] == "live.user@gmail.com"


def test_non_ascii_uid_search_sends_charset_utf8_and_strips_control_chars() -> None:
    raw = _build_raw_email(sender="a@example.com", subject="नमस्ते", plain_body="नमस्ते दोस्तों")
    fake_imap = FakeIMAPConnection(messages={"7": (raw, "")})
    client = GmailIMAPClient(
        address="me@gmail.com",
        app_password="pw-1",
        imap_factory=lambda *a, **kw: fake_imap,
    )

    # Control chars (CR/LF/NUL/ESC/DEL) are stripped cleanly
    assert _sanitize_imap_search_term('hello\r\n\x00\x1b"world"\x7f') == "hello world"

    msgs = client.fetch_recent(limit=5, unread_only=True, query="नमस्ते\r\n\x00\x1f")
    assert len(msgs) == 1
    search_calls = [args for cmd, args in fake_imap.uid_calls if cmd == "search"]
    assert search_calls == [("CHARSET", "UTF-8", "UNSEEN", "TEXT", '"नमस्ते"')]


def test_create_draft_refuses_subject_secret_app_password_and_luhn_card() -> None:
    app_pw = "zxqv-unique-app-pass-42"
    client = GmailIMAPClient(address="me@gmail.com", app_password=app_pw)

    # Subject containing sensitive secret phrase/token is refused
    with pytest.raises(ValueError, match="Refused to draft email containing sensitive secret/credential."):
        client.create_draft(
            to="alice@example.com",
            subject="My password is supersecret",
            body="See subject",
        )

    # Body containing the client's own Gmail app password is refused
    with pytest.raises(ValueError, match="Refused to draft email containing sensitive secret/credential."):
        client.create_draft(
            to="alice@example.com",
            subject="Backup note",
            body=f"Keep {app_pw} safe",
        )

    # Subject containing the client's own Gmail app password is refused
    with pytest.raises(ValueError, match="Refused to draft email containing sensitive secret/credential."):
        client.create_draft(
            to="alice@example.com",
            subject=f"Code {app_pw}",
            body="Normal body text",
        )

    # Luhn-valid payment card in body is refused
    with pytest.raises(ValueError, match="Refused to draft email containing sensitive secret/credential."):
        client.create_draft(
            to="alice@example.com",
            subject="Payment info",
            body="Charge card 4532-0151-1283-0366",
        )

    # Luhn-valid payment card in subject is refused
    with pytest.raises(ValueError, match="Refused to draft email containing sensitive secret/credential."):
        client.create_draft(
            to="alice@example.com",
            subject="Card 4532-0151-1283-0366",
            body="Please process",
        )
