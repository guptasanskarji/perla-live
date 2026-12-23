"""Passive Real-Work Friction Bridge (V4-4 Shell Hook -> Senior SWE Mentor Synergy).

Deterministically classifies redacted failed ``ShellEvent``s (ignoring interactive
Ctrl-C/broken-pipe/SIGTERM exit codes 130/141/143) into the 8-pillar Senior SWE skill DAG.
When a concept crosses ``>= 3`` failures within 7 days, emits ONE consent-first
``FrictionSuggestion`` with opaque Telegram inline buttons:
``[✅ Add Revision Card]`` / ``[❌ Ignore]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from perla.actions.shell_hook import ShellEvent
from perla.bridge.hitl_bridge import RemoteApprovalBroker
from perla.mentor.store import (
    MentorStore,
    contains_mentor_secret,
    redact_mentor_text,
    sanitize_untrusted_snippet,
)

IGNORED_INTERRUPT_EXIT_CODES: frozenset[int] = frozenset({130, 141, 143})


@dataclass(frozen=True)
class FrictionRule:
    rule_tag: str
    concept_id: str
    label: str
    pattern: re.Pattern[str]


# Ordered high-signal rules mapping real terminal/test/runtime failures to 8-pillar DAG concepts.
FRICTION_RULES: tuple[FrictionRule, ...] = (
    FrictionRule(
        rule_tag="async_cancellation",
        concept_id="async.cancellation",
        label="Async cancellation / closed event loop",
        pattern=re.compile(
            r"\b(?:CancelledError|Event\s+loop\s+is\s+closed|Task\s+was\s+destroyed|"
            r"coroutine\s+was\s+never\s+awaited)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="event_loop_blocking",
        concept_id="async.event_loop",
        label="Event loop misuse / running loop conflict",
        pattern=re.compile(
            r"\b(?:no\s+running\s+event\s+loop|cannot\s+be\s+called\s+from\s+a\s+running\s+event\s+loop|"
            r"event\s+loop\s+blocked)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="mvcc_deadlock",
        concept_id="db.mvcc_isolation",
        label="DB deadlock / serialization conflict",
        pattern=re.compile(
            r"\b(?:deadlock|could\s+not\s+serialize|serialization\s+failure|"
            r"write\s+skew|lock\s+wait\s+timeout)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="authn_oauth_cors",
        concept_id="sec.authn_oauth_pkce",
        label="AuthN / JWT / CORS / OAuth failure",
        pattern=re.compile(
            r"(?:(?:HTTP(?:/[12.]+)?\s+|status(?:_code)?[=:\s]+)401\b|\b401\s+Unauthorized\b|"
            r"\b(?:Unauthorized|JWT|InvalidSignatureError|ExpiredSignatureError|"
            r"CORS|OAuth|PKCE|invalid_grant)\b)",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="flaky_timeout",
        concept_id="test.flaky_async",
        label="TimeoutError / flaky async test",
        pattern=re.compile(
            r"\b(?:TimeoutError|asyncio\.TimeoutError|flaky|timed\s+out|ReadTimeout|ConnectTimeout)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="db_pool_exhaustion",
        concept_id="db.connection_pooling",
        label="Connection refused / DB pool exhaustion",
        pattern=re.compile(
            r"\b(?:ConnectionRefused|ConnectionRefusedError|pool\s+exhausted|QueuePool|"
            r"too\s+many\s+connections|remaining\s+connection\s+slots|connection\s+pool)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="memory_oom",
        concept_id="ops.profiling_memory",
        label="MemoryError / OOM / heap exhaustion",
        pattern=re.compile(
            r"\b(?:MemoryError|OOM|OutOfMemory|Out\s+of\s+memory|Killed:\s*9|"
            r"heap\s+out\s+of\s+memory|Allocation\s+failed)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="rate_limit_429",
        concept_id="sys.rate_limiting",
        label="HTTP 429 / rate limiting",
        pattern=re.compile(
            r"(?:(?:HTTP(?:/[12.]+)?\s+|status(?:_code)?[=:\s]+)429\b|\b429\s+Too\s+Many\s+Requests\b|"
            r"\b(?:Too\s+Many\s+Requests|rate\s*limit(?:ed|ing)?|throttl(?:ed|ing))\b)",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="circuit_breaker_5xx",
        concept_id="ops.circuit_breakers",
        label="Upstream 502/503/504 / circuit breaker",
        pattern=re.compile(
            r"\b(?:502\s+Bad\s+Gateway|503\s+Service\s+Unavailable|504\s+Gateway\s+Timeout|"
            r"circuit\s+breaker\s+open)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="idempotency_duplicate",
        concept_id="dist.idempotency",
        label="Duplicate key / idempotency conflict",
        pattern=re.compile(
            r"\b(?:duplicate\s+key|UNIQUE\s+constraint\s+failed|idempotency)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="backpressure_queue_full",
        concept_id="conc.backpressure",
        label="Queue full / backpressure overflow",
        pattern=re.compile(
            r"\b(?:QueueFull|queue\s+full|backpressure|BufferOverflow)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="schema_migration",
        concept_id="arch.migrations",
        label="Schema migration / missing column or relation",
        pattern=re.compile(
            r"\b(?:alembic|migration\s+failed|column\s+[^\n]{1,120}\s+does\s+not\s+exist|"
            r"relation\s+[^\n]{1,120}\s+does\s+not\s+exist)\b",
            re.IGNORECASE,
        ),
    ),
    FrictionRule(
        rule_tag="ssrf_injection",
        concept_id="sec.ssrf_injection",
        label="SQL injection / SSRF / path traversal security check",
        pattern=re.compile(
            r"\b(?:sql\s+injection|ssrf|path\s+traversal)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class FrictionSuggestion:
    """Consent-first revision card suggestion emitted after >=3 friction hits in 7 days."""

    suggestion_id: int
    fingerprint: str
    concept_id: str
    concept_title: str
    pillar: str
    summary: str
    hit_count: int


def _scrub_line_text(text: str) -> str:
    """Redact PEM/secrets, strip [MENTOR_EVAL] & control chars, and drop lines still containing secrets."""
    if not text:
        return ""
    pre_redacted = redact_mentor_text(str(text))
    safe_parts: list[str] = []
    for line in pre_redacted.splitlines():
        redacted = sanitize_untrusted_snippet(line, max_chars=200)
        if not redacted:
            continue
        if contains_mentor_secret(redacted):
            safe_parts.append("[REDACTED]")
        else:
            safe_parts.append(redacted)
    return " ".join(safe_parts)


def _extract_safe_snippet(event: ShellEvent, rule: FrictionRule) -> str:
    """Build a short, secret-scrubbed, prompt-injection-safe failure summary for ``event``."""
    safe_cmd = _scrub_line_text(event.cmd)[:90]
    stderr_lines = [ln.strip() for ln in redact_mentor_text(str(event.stderr_tail or "")).splitlines() if ln.strip()]
    matched_line = ""
    for ln in reversed(stderr_lines):
        if rule.pattern.search(ln):
            matched_line = _scrub_line_text(ln)[:140]
            break
    if not matched_line and stderr_lines:
        matched_line = _scrub_line_text(stderr_lines[-1])[:140]

    parts = [rule.label]
    if safe_cmd and safe_cmd != "[REDACTED]":
        parts.append(f"cmd='{safe_cmd}'")
    if matched_line and matched_line != "[REDACTED]":
        parts.append(f"err='{matched_line}'")
    summary = sanitize_untrusted_snippet(" · ".join(parts), max_chars=260)
    if contains_mentor_secret(summary) or not summary:
        return f"{rule.label} ({rule.concept_id})"
    return summary[:260]


class WorkFrictionWatcher:
    """Maps failed ``ShellEvent``s to 8-pillar concepts and emits consent-first suggestions."""

    def __init__(
        self,
        store: MentorStore,
        *,
        threshold: int = 3,
        window_days: int = 7,
    ) -> None:
        self.store = store
        self.threshold = max(1, int(threshold))
        self.window_days = max(1, int(window_days))

    def classify_event(self, event: ShellEvent) -> Optional[tuple[str, str, str]]:
        """Return ``(concept_id, rule_tag, scrubbed_summary)`` or ``None`` if ignored/unmatched."""
        if event is None:
            return None
        raw_code = getattr(event, "exit_code", None)
        if raw_code is None or isinstance(raw_code, bool):
            return None
        try:
            code = int(raw_code)
        except (TypeError, ValueError):
            return None
        if code == 0 or code in IGNORED_INTERRUPT_EXIT_CODES:
            return None

        combined = f"{event.cmd or ''}\n{event.stderr_tail or ''}"
        if not combined.strip():
            return None

        for rule in FRICTION_RULES:
            if rule.pattern.search(combined):
                summary = _extract_safe_snippet(event, rule)
                return (rule.concept_id, rule.rule_tag, summary)
        return None

    def observe_event(
        self,
        event: ShellEvent,
        *,
        now: Optional[datetime] = None,
    ) -> Optional[FrictionSuggestion]:
        """Classify and record a single ``ShellEvent``; return suggestion only when threshold triggers."""
        classified = self.classify_event(event)
        if classified is None:
            return None
        concept_id, rule_tag, summary = classified
        fingerprint = f"friction:{concept_id}:{rule_tag}"
        triggered = self.store.record_friction_hit(
            fingerprint,
            concept_id,
            summary,
            threshold=self.threshold,
            window_days=self.window_days,
            now=now,
        )
        if triggered is None:
            return None
        return FrictionSuggestion(
            suggestion_id=int(triggered["id"]),
            fingerprint=str(triggered["fingerprint"]),
            concept_id=str(triggered["concept_id"]),
            concept_title=str(triggered["concept_title"]),
            pillar=str(triggered["pillar"]),
            summary=str(triggered["summary"]),
            hit_count=int(triggered["hit_count"]),
        )

    def observe_events(
        self,
        events: list[ShellEvent],
        *,
        now: Optional[datetime] = None,
    ) -> list[FrictionSuggestion]:
        """Observe a batch of ``ShellEvent``s and return any newly triggered consent suggestions."""
        out: list[FrictionSuggestion] = []
        for ev in events or []:
            sug = self.observe_event(ev, now=now)
            if sug is not None:
                out.append(sug)
        return out


def build_friction_suggestion_card(
    suggestion: FrictionSuggestion,
    broker: RemoteApprovalBroker,
    *,
    ttl_seconds: float = 86400.0,
) -> tuple[str, dict[str, Any]]:
    """Build a consent-first Telegram card + opaque buttons for a ``FrictionSuggestion``."""
    safe_summary = sanitize_untrusted_snippet(suggestion.summary, max_chars=260)
    if contains_mentor_secret(safe_summary) or not safe_summary:
        safe_summary = f"Repeated error in {suggestion.concept_title}"

    text = "\n".join(
        [
            "🧩 Work-Friction Pattern Detected",
            (
                f"Is hafte **{suggestion.concept_title}** ({suggestion.pillar}) se related error "
                f"{suggestion.hit_count} baar aaya:"
            ),
            f"• {safe_summary}",
            "",
            "Kya main is par kal ke liye ek targeted 5-YoE FSRS-6 revision card add kar doon?",
        ]
    )

    add_tok = broker.register_action(
        "mentor_friction_add",
        {"suggestion_id": int(suggestion.suggestion_id)},
        ttl_seconds=ttl_seconds,
        single_use=True,
    )
    dismiss_tok = broker.register_action(
        "mentor_friction_dismiss",
        {"suggestion_id": int(suggestion.suggestion_id)},
        ttl_seconds=ttl_seconds,
        single_use=True,
    )
    reply_markup = {
        "inline_keyboard": [
            [
                {"text": "✅ Add Revision Card", "callback_data": add_tok},
                {"text": "❌ Ignore", "callback_data": dismiss_tok},
            ]
        ]
    }
    return (redact_mentor_text(text), reply_markup)
