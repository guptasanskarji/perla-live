"""Human-in-the-Loop (HITL) Remote Approval Broker & Opaque Callback Store for Telegram.

Security Design (Fail-Closed):
- Strictly refuses remote approval for shell destructive commands (`rm -rf`, `mkfs`, `dd`),
  system power/lock/sleep (`shutdown`, `reboot`, `sleep`, `lock screen`), raw password/keychain/
  secret reads (`security find-generic-password`, `.env`, `~/.ssh`, `keychain`), and arbitrary
  shell/bash execution (`bash -c`, `sh -c`, `powershell`, `cmd.exe`, piped shell scripts).
- Single-use cryptographically random `secrets.token_urlsafe(12)` nonces (`ap:<nonce>:y` /
  `ap:<nonce>:n`, 21 bytes << Telegram's 64-byte `callback_data` limit).
- General-purpose opaque callback token store (`cb:<nonce>`) keeps raw commands, filesystem
  paths, and secrets completely out of Telegram `callback_data`.
- Bounded memory via automatic lazy pruning of expired entries (default cap: 500 entries).
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from perla.utils.logging_manager import log_event, redact_secrets

DEFAULT_MAX_BROKER_ENTRIES = 500
DEFAULT_APPROVAL_TTL_SECONDS = 120.0
DEFAULT_ACTION_TTL_SECONDS = 600.0
TELEGRAM_CALLBACK_DATA_MAX_BYTES = 64

_APPROVAL_CALLBACK_RE = re.compile(r"^ap:([A-Za-z0-9_-]{8,32}):([yn])$")
_ACTION_CALLBACK_RE = re.compile(r"^cb:([A-Za-z0-9_-]{8,32})$")

# Fail-closed patterns that can NEVER be remotely approved from a phone tap.
REMOTE_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "shell_destructive",
        re.compile(
            r"\b(?:rm\s+-[a-zA-Z]*[rf][a-zA-Z]*|rm\s+-rf|rm\s+-r|"
            r"rm\b(?:\\\r?\n|[^\n])*?--(?:force|recursive)|"
            r"rmdir\s+/s|del\s+/f|"
            r"mkfs(?:\.[a-z0-9]+)?|dd\s+if=|shred\b|wipefs\b|diskutil\s+erase|"
            r"format\s+(?:drive|disk)|erase\s+disk|wipe\s+|empty\s+trash|"
            r"delete\s+(?:all\s+|my\s+)?files?|drop\s+(?:table|database)|truncate\s+table|"
            r"sudo\b|chmod\s+[0-7]{3,4}|chown\b|uninstall\b|killall\b|pkill\b|kill\s+-9)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_power_or_lock",
        re.compile(
            r"\b(?:shutdown|shut\s+down|poweroff|halt\b|reboot|pmset\s+sleepnow|"
            r"systemctl\s+(?:poweroff|reboot|suspend|hibernate)|"
            r"restart\s+(?:my\s+|the\s+)?(?:mac|pc|computer|laptop|system)|"
            r"sleep\s+(?:my\s+|the\s+)?(?:mac|pc|computer|laptop|system)|"
            r"lock[_\s]+(?:my\s+|the\s+)?screen|screen[_\s]+lock|log\s*out|logout)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_or_keychain_read",
        re.compile(
            r"(?:"
            r"\bsecurity\s+(?:find-(?:generic|internet)-password|dump-keychain|export)\b|"
            r"\b(?:keychain|dump[_-]?keychain|credential[_-]?manager|secret[_-]?store)\b|"
            r"\b(?:read|dump|print|show|cat|get|export|steal)\s+(?:raw\s+)?"
            r"(?:passwords?|passwd|passphrases?|secrets?|keychain|api[_-]?keys?|private[_-]?keys?|tokens?)\b|"
            r"\b(?:secrets\.env|id_rsa|id_ed25519|\.git-credentials|\.netrc|/etc/shadow)\b|"
            r"(?:^|[\s/\\'\"])(?:\.env(?:\.[A-Za-z0-9_-]+)?|\.ssh|\.aws|\.gnupg|\.kube)(?:$|[\s/\\'\"])|"
            r"\bprintenv\b|\benv\s*[|>]|"
            r"\b(?:raw_password|read_keychain|read_secret|read_password)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "arbitrary_shell_execution",
        re.compile(
            r"(?:"
            r"\b(?:bash|sh|zsh|dash|ksh|fish)\b(?:\\\r?\n|[^\n])*\s-[a-zA-Z]*c\b|"
            r"\b(?:python3?|node|perl|ruby|osascript)\s+-[a-zA-Z]*[ce]\b|"
            r"\b(?:powershell(?:\.exe)?|pwsh|cmd\.exe|wscript|cscript)\b|"
            r"\b(?:run[_\s]+shell|exec(?:ute)?[_\s]+(?:shell|bash|command)|shell[_\s]+exec|"
            r"arbitrary[_\s]+(?:bash|shell)|run[_\s]+bash|terminal[_\s]+command)\b|"
            r"\b(?:curl|wget)\b[\s\S]*?\|\s*(?:/\S+/)?(?:sh|bash|zsh|python3?)\b|"
            r"\b(?:os\.system|subprocess\.(?:run|Popen|call)|eval\s*\(|exec\s*\()"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "remote_gui_hijack",
        re.compile(
            r"\b(?:click\s+at|double\s+click|type\s+this|press\s+shortcut|hotkey)\b",
            re.IGNORECASE,
        ),
    ),
)

_BLOCKED_EXACT_ACTION_NAMES: frozenset[str] = frozenset(
    {
        "bash",
        "sh",
        "zsh",
        "shell",
        "shell_exec",
        "exec_shell",
        "run_shell",
        "run_bash",
        "terminal",
        "cmd",
        "powershell",
        "shutdown",
        "reboot",
        "sleep",
        "lock_screen",
        "logout",
        "rm_rf",
        "delete_files",
        "read_keychain",
        "read_secret",
        "read_password",
        "dump_secrets",
    }
)


def is_remotely_approvable(
    action_name: str,
    command_text: str = "",
    details: str = "",
) -> tuple[bool, str]:
    """Fail-closed check deciding whether an action may be remotely approved via Telegram.

    Returns ``(True, "")`` only when none of ``action_name``, ``command_text``, or ``details``
    matches any ``REMOTE_BLOCKED_PATTERNS`` or blocked action name.
    """
    clean_action = (action_name or "").strip()
    clean_cmd = (command_text or "").strip()
    clean_details = (details or "").strip()
    if not clean_action and not clean_cmd and not clean_details:
        return (False, "Remote approval refused: empty action/command is not allowed.")

    if "\x00" in clean_action or "\x00" in clean_cmd or "\x00" in clean_details:
        return (False, "Remote approval refused: invalid control byte in action.")

    norm_action = re.sub(r"[\s\-]+", "_", clean_action.lower())
    if norm_action in _BLOCKED_EXACT_ACTION_NAMES:
        return (
            False,
            f"Remote approval refused: action '{clean_action}' is permanently blocked remotely.",
        )

    combined = "\n".join(part for part in (clean_action, clean_cmd, clean_details) if part)
    for category, pattern in REMOTE_BLOCKED_PATTERNS:
        if pattern.search(combined):
            return (
                False,
                f"Remote approval refused ('{category}'): destructive, power/lock, "
                "keychain/secret-read, and arbitrary shell actions cannot be approved remotely.",
            )

    return (True, "")


@dataclass
class ApprovalTicket:
    """Single-use remote HITL approval request with Telegram inline keyboard markup."""

    nonce: str
    action_label: str
    details: str
    source: str
    command_text: str
    created_at: float
    expires_at: float
    reply_markup: dict[str, Any]
    status: str = "pending"  # "pending" | "approved" | "denied" | "expired"
    resolved_by: str = ""
    resolved_at: Optional[float] = None
    _event: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)

    @property
    def approve_callback_data(self) -> str:
        return f"ap:{self.nonce}:y"

    @property
    def deny_callback_data(self) -> str:
        return f"ap:{self.nonce}:n"

    def is_expired(self, now: Optional[float] = None) -> bool:
        ref = time.monotonic() if now is None else float(now)
        return ref >= self.expires_at


@dataclass
class _OpaqueActionEntry:
    nonce: str
    kind: str
    payload: dict[str, Any]
    created_at: float
    expires_at: float
    single_use: bool
    used: bool = False

    def is_expired(self, now: Optional[float] = None) -> bool:
        ref = time.monotonic() if now is None else float(now)
        return ref >= self.expires_at


class RemoteApprovalBroker:
    """Thread-safe HITL approval broker + opaque inline-button callback store.

    - ``create_approval`` / ``wait_for_decision`` / ``resolve_approval`` handle single-use
      Approve/Deny flows backed by `threading.Event`.
    - ``register_action`` / ``consume_action`` map opaque `cb:<nonce>` callback strings to
      in-memory typed action payloads so Telegram buttons never expose paths or secrets.
    """

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_BROKER_ENTRIES,
        default_approval_ttl: float = DEFAULT_APPROVAL_TTL_SECONDS,
        default_action_ttl: float = DEFAULT_ACTION_TTL_SECONDS,
    ) -> None:
        self.max_entries = max(16, int(max_entries))
        self.default_approval_ttl = max(0.05, float(default_approval_ttl))
        self.default_action_ttl = max(0.05, float(default_action_ttl))
        self._lock = threading.RLock()
        self._tickets: dict[str, ApprovalTicket] = {}
        self._actions: dict[str, _OpaqueActionEntry] = {}

    @staticmethod
    def is_remotely_approvable(
        action_name: str,
        command_text: str = "",
        details: str = "",
    ) -> tuple[bool, str]:
        return is_remotely_approvable(action_name, command_text, details)

    @staticmethod
    def parse_approval_callback(callback_data: str) -> Optional[tuple[str, bool]]:
        """Parse `ap:<nonce>:y` or `ap:<nonce>:n` into `(nonce, approved)` or `None`."""
        m = _APPROVAL_CALLBACK_RE.match((callback_data or "").strip())
        if not m:
            return None
        return (m.group(1), m.group(2) == "y")

    @staticmethod
    def _generate_unique_nonce(existing: dict[str, Any]) -> str:
        for _ in range(16):
            nonce = secrets.token_urlsafe(12)
            if nonce not in existing:
                return nonce
        return secrets.token_urlsafe(16)

    def _prune_locked(self, now: Optional[float] = None) -> int:
        ref = time.monotonic() if now is None else float(now)
        removed = 0

        # Prune expired tickets
        expired_nonces = [
            nonce for nonce, ticket in self._tickets.items() if ticket.is_expired(ref)
        ]
        for nonce in expired_nonces:
            ticket = self._tickets.pop(nonce, None)
            if ticket is not None:
                if ticket.status == "pending":
                    ticket.status = "expired"
                ticket._event.set()
                removed += 1

        # Enforce max_entries cap on tickets (evict resolved first, then oldest)
        if len(self._tickets) > self.max_entries:
            excess = len(self._tickets) - self.max_entries
            ordered = sorted(
                self._tickets.items(),
                key=lambda kv: (0 if kv[1].status != "pending" else 1, kv[1].created_at),
            )
            for nonce, ticket in ordered[:excess]:
                self._tickets.pop(nonce, None)
                if ticket.status == "pending":
                    ticket.status = "expired"
                ticket._event.set()
                removed += 1

        # Prune expired or used action tokens
        expired_actions = [
            nonce
            for nonce, entry in self._actions.items()
            if entry.is_expired(ref) or (entry.single_use and entry.used)
        ]
        for nonce in expired_actions:
            self._actions.pop(nonce, None)
            removed += 1

        # Enforce max_entries cap on action tokens (evict oldest)
        if len(self._actions) > self.max_entries:
            excess = len(self._actions) - self.max_entries
            ordered_actions = sorted(self._actions.items(), key=lambda kv: kv[1].created_at)
            for nonce, _entry in ordered_actions[:excess]:
                self._actions.pop(nonce, None)
                removed += 1

        return removed

    def prune_expired(self) -> int:
        """Manually prune expired tickets and opaque action tokens."""
        with self._lock:
            return self._prune_locked()

    def create_approval(
        self,
        action_label: str,
        details: str = "",
        *,
        source: str = "safety_gate",
        command_text: str = "",
        ttl_seconds: Optional[float] = None,
    ) -> ApprovalTicket:
        """Create a single-use approval ticket with Telegram inline keyboard markup.

        Raises ``PermissionError`` if ``is_remotely_approvable`` refuses the action.
        """
        ok, reason = self.is_remotely_approvable(action_label, command_text, details)
        if not ok:
            log_event(
                "remote_approval_refused",
                level="WARNING",
                source=str(source or "safety_gate"),
                action=redact_secrets((action_label or "")[:120]),
                reason=redact_secrets(reason),
            )
            raise PermissionError(reason)

        eff_ttl = (
            max(0.01, float(ttl_seconds))
            if ttl_seconds is not None
            else self.default_approval_ttl
        )
        now = time.monotonic()

        with self._lock:
            self._prune_locked(now)
            nonce = self._generate_unique_nonce(self._tickets)
            approve_cb = f"ap:{nonce}:y"
            deny_cb = f"ap:{nonce}:n"
            assert len(approve_cb.encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES
            assert len(deny_cb.encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES

            reply_markup = {
                "inline_keyboard": [
                    [
                        {"text": "Approve ✅", "callback_data": approve_cb},
                        {"text": "Deny ❌", "callback_data": deny_cb},
                    ]
                ]
            }
            ticket = ApprovalTicket(
                nonce=nonce,
                action_label=redact_secrets((action_label or "").strip())[:160],
                details=redact_secrets((details or "").strip())[:800],
                source=str(source or "safety_gate").strip()[:64],
                command_text=redact_secrets((command_text or "").strip())[:400],
                created_at=now,
                expires_at=now + eff_ttl,
                reply_markup=reply_markup,
            )
            self._tickets[nonce] = ticket
            if len(self._tickets) > self.max_entries:
                self._prune_locked(now)

        log_event(
            "remote_approval_created",
            source=ticket.source,
            ttl_seconds=round(eff_ttl, 2),
        )
        return ticket

    def get_ticket(self, nonce: str) -> Optional[ApprovalTicket]:
        with self._lock:
            return self._tickets.get((nonce or "").strip())

    def expire_ticket(self, nonce: str) -> bool:
        """Atomically expire a pending approval ticket (e.g., on send failure or wait timeout)."""
        clean_nonce = (nonce or "").strip()
        with self._lock:
            ticket = self._tickets.get(clean_nonce)
            if ticket is None or ticket.status != "pending":
                return False
            ticket.status = "expired"
            ticket._event.set()
            return True

    def wait_for_decision(
        self,
        nonce: str,
        timeout_s: Optional[float] = None,
    ) -> Optional[bool]:
        """Block until the ticket is approved (`True`), denied (`False`), or expired/timed out (`None`)."""
        clean_nonce = (nonce or "").strip()
        with self._lock:
            ticket = self._tickets.get(clean_nonce)
            if ticket is None:
                return None
            if ticket.status == "approved":
                return True
            if ticket.status == "denied":
                return False
            if ticket.status == "expired":
                return None
            now = time.monotonic()
            remaining = ticket.expires_at - now
            if remaining <= 0.0:
                ticket.status = "expired"
                ticket._event.set()
                return None
            wait_sec = remaining if timeout_s is None else max(0.0, min(remaining, float(timeout_s)))
            event = ticket._event

        event.wait(timeout=wait_sec)

        with self._lock:
            ticket = self._tickets.get(clean_nonce)
            if ticket is None:
                return None
            if ticket.status == "approved":
                return True
            if ticket.status == "denied":
                return False
            if ticket.status == "pending":
                ticket.status = "expired"
                ticket._event.set()
            return None

    def resolve_approval(
        self,
        nonce: str,
        approved: bool,
        *,
        actor_id: str = "",
    ) -> tuple[bool, str]:
        """Atomically resolve a single-use approval ticket, rejecting replays and expired nonces."""
        clean_nonce = (nonce or "").strip()
        now = time.monotonic()
        with self._lock:
            ticket = self._tickets.get(clean_nonce)
            if ticket is None:
                self._prune_locked(now)
                return (False, "Approval request not found or already expired.")

            if ticket.status != "pending":
                return (False, f"Approval request already {ticket.status}.")

            if ticket.is_expired(now):
                ticket.status = "expired"
                ticket._event.set()
                return (False, "Approval request expired.")

            ticket.status = "approved" if approved else "denied"
            ticket.resolved_by = str(actor_id or "").strip()
            ticket.resolved_at = now
            ticket._event.set()
            label = ticket.action_label
            source = ticket.source

        log_event(
            "remote_approval_resolved",
            source=source,
            approved=bool(approved),
        )
        if approved:
            return (True, f"Approved ✅: {label}")
        return (True, f"Denied ❌: {label}")

    def register_action(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        ttl_seconds: Optional[float] = None,
        single_use: bool = False,
    ) -> str:
        """Register an opaque `cb:<nonce>` action token (never embeds raw paths/secrets)."""
        clean_kind = re.sub(r"[^A-Za-z0-9_.-]+", "_", (kind or "").strip())[:48]
        if not clean_kind:
            raise ValueError("Action kind must be non-empty.")

        eff_ttl = (
            max(0.01, float(ttl_seconds))
            if ttl_seconds is not None
            else self.default_action_ttl
        )
        now = time.monotonic()

        with self._lock:
            self._prune_locked(now)
            nonce = self._generate_unique_nonce(self._actions)
            token = f"cb:{nonce}"
            assert len(token.encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES
            self._actions[nonce] = _OpaqueActionEntry(
                nonce=nonce,
                kind=clean_kind,
                payload=dict(payload or {}),
                created_at=now,
                expires_at=now + eff_ttl,
                single_use=bool(single_use),
            )
            if len(self._actions) > self.max_entries:
                self._prune_locked(now)
        return token

    def consume_action(self, callback_data: str) -> Optional[tuple[str, dict[str, Any]]]:
        """Look up (and atomically consume if `single_use`) an opaque `cb:<nonce>` token."""
        m = _ACTION_CALLBACK_RE.match((callback_data or "").strip())
        if not m:
            return None
        nonce = m.group(1)
        now = time.monotonic()

        with self._lock:
            entry = self._actions.get(nonce)
            if entry is None:
                self._prune_locked(now)
                return None
            if entry.is_expired(now) or (entry.single_use and entry.used):
                self._actions.pop(nonce, None)
                return None
            if entry.single_use:
                entry.used = True
                self._actions.pop(nonce, None)
            return (entry.kind, dict(entry.payload))

    @property
    def pending_approval_count(self) -> int:
        with self._lock:
            self._prune_locked()
            return sum(1 for t in self._tickets.values() if t.status == "pending")

    @property
    def active_action_count(self) -> int:
        with self._lock:
            self._prune_locked()
            return len(self._actions)
