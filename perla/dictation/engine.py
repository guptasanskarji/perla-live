"""Perla Flow — Thread-safe DictationController state machine and voice undo matcher."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from perla.dictation.formatter import DictationFormatter, classify_app_persona
from perla.dictation.injector import TextInjector, check_injection_safety, is_secure_text_field
from perla.utils.context import (
    get_active_browser_tab,
    get_frontmost_app,
    get_frontmost_window_title,
    is_browser_app,
)
from perla.utils.logging_manager import log_event, redact_secrets

logger = logging.getLogger(__name__)

STATE_IDLE = "idle"
STATE_LISTENING = "listening"
STATE_PROCESSING = "processing"
STATE_INJECTING = "injecting"

_UNDO_DICTATION_RE = re.compile(
    r"^(?:please\s+|perla\s+|hey\s+perla\s+)?"
    r"(?:"
    r"(?:undo|revert|delete|remove)\s+(?:my\s+|the\s+)?(?:last\s+|that\s+)?dictation"
    r"|undo\s+what\s+i\s+(?:just\s+)?dictated"
    r"|(?:last\s+|pichla\s+|pichli\s+)?dictation\s+(?:undo|hatao|hata\s+do|mitao|mita\s+do|cancel)(?:\s+karo|\s+kar\s+do)?"
    r")$",
    re.IGNORECASE,
)


def is_undo_dictation_command(text: str) -> bool:
    """Return True if ``text`` is an English or Hinglish command to undo the last dictation."""
    clean = " ".join((text or "").strip().strip(" ?!.,").split())
    if not clean:
        return False
    return bool(_UNDO_DICTATION_RE.match(clean))


@dataclass
class DictationResult:
    """Structured result of a Perla Flow dictation cycle.

    Note: ``text_injected_preview`` is strictly in-memory only and MUST NEVER be written to logs.
    """

    success: bool
    blocked_reason: str = ""
    persona: str = "raw"
    char_count: int = 0
    latency_ms: float = 0.0
    used_llm: bool = False
    text_injected_preview: str = ""
    undone: bool = False


def _default_active_context() -> tuple[str, str, str]:
    """Read `(app_name, window_title, tab_url)` for the current frontmost window."""
    try:
        app_name = get_frontmost_app() or ""
        window_title = get_frontmost_window_title() or ""
        tab_url = ""
        if is_browser_app(app_name):
            browser, tab_title, tab_url = get_active_browser_tab(
                frontmost_app=app_name,
                only_if_frontmost=True,
            )
            if browser:
                app_name = browser
            if tab_title and tab_title not in window_title:
                window_title = f"{tab_title} | {window_title}" if window_title else tab_title
        return (app_name, window_title, tab_url)
    except Exception as exc:
        logger.debug("Active context lookup failed: %s", redact_secrets(str(exc)))
        return ("", "", "")


class DictationController:
    """Thread-safe state machine (`idle -> listening -> processing -> injecting -> idle`).

    Provides:
      - Strict re-entrancy guard so concurrent dictation triggers never overlap
      - Fail-closed privacy & secure-field verification BEFORE any LLM polish or injection
      - Zero cleartext dictation logging (only metadata logged)
      - Optional HUD state notification (`dictating`, `processing`, `idle`)
      - Optional `ClipboardMemory` transient suppression
      - Single-step undo via `undo_last()` or voice command (`"undo dictation"`, `"dictation undo karo"`)
    """

    def __init__(
        self,
        *,
        formatter: Optional[DictationFormatter] = None,
        injector: Optional[TextInjector] = None,
        enabled: bool = True,
        on_state_change: Optional[Callable[[str, str, str], None]] = None,
        context_fn: Optional[Callable[[], tuple[str, ...]]] = None,
        clipboard_suppressor: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.formatter = formatter or DictationFormatter(use_llm_cleanup=False)
        self.injector = injector or TextInjector(
            suppress_clipboard_memory=clipboard_suppressor,
        )
        if clipboard_suppressor is not None and self.injector.suppress_clipboard_memory is None:
            self.injector.suppress_clipboard_memory = clipboard_suppressor

        self.on_state_change = on_state_change
        self._context_fn = context_fn or _default_active_context

        self._lock = threading.RLock()
        self._state: str = STATE_IDLE
        self._in_flight: bool = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._state != STATE_IDLE

    @property
    def can_undo(self) -> bool:
        return self.injector.can_undo

    def _notify_state(self, hud_state: str, title: str, subtitle: str = "") -> None:
        cb = self.on_state_change
        if cb is None:
            return
        try:
            cb(hud_state, title, subtitle)
        except Exception as exc:
            logger.debug("Dictation HUD callback error: %s", redact_secrets(str(exc)))

    def _read_context(self) -> tuple[str, str, str]:
        try:
            ctx = self._context_fn()
            if isinstance(ctx, tuple):
                if len(ctx) >= 3:
                    return (str(ctx[0] or ""), str(ctx[1] or ""), str(ctx[2] or ""))
                if len(ctx) == 2:
                    return (str(ctx[0] or ""), str(ctx[1] or ""), "")
                if len(ctx) == 1:
                    return (str(ctx[0] or ""), "", "")
        except Exception as exc:
            logger.debug("Dictation context_fn failed: %s", redact_secrets(str(exc)))
        return ("", "", "")

    def begin_listening(self) -> bool:
        """Transition `idle -> listening` after checking privacy/secure-field safety. Returns False if busy/disabled/blocked."""
        with self._lock:
            if not self.enabled or self._state != STATE_IDLE or self._in_flight:
                return False

        # Fail-closed privacy & secure-field check BEFORE listening so private/password windows
        # never stream live partial transcripts to the HUD bubble.
        ctx_app, ctx_title, ctx_url = self._read_context()
        checker = self.injector._secure_field_fn or (
            lambda: is_secure_text_field(platform_name=self.injector.platform_name)
        )
        pre_safety = check_injection_safety(
            app_name=ctx_app,
            window_title=ctx_title,
            tab_url=ctx_url,
            check_secure_field=True,
            secure_field_checker=checker,
        )
        if not pre_safety.allowed:
            cat = pre_safety.category or "privacy_blocked"
            logger.info("Dictation blocked before listening (reason=%s)", cat)
            log_event("dictation_blocked", stage="begin_listening", reason=cat)
            self._notify_state("action", "Perla · Privacy Protected", pre_safety.reason)
            return False

        with self._lock:
            if not self.enabled or self._state != STATE_IDLE or self._in_flight:
                return False
            self._state = STATE_LISTENING
        self._notify_state("dictating", "Perla · Dictating", "Bolna shuru karo...")
        return True

    def cancel(self) -> None:
        """Cancel active listening and return cleanly to `idle`."""
        changed = False
        with self._lock:
            if self._state == STATE_LISTENING and not self._in_flight:
                self._state = STATE_IDLE
                changed = True
        if changed:
            self._notify_state("idle", "Perla · Ready", "")

    def close(self) -> None:
        """Release underlying formatter worker resources cleanly."""
        self.cancel()
        if hasattr(self.formatter, "close"):
            try:
                self.formatter.close()
            except Exception:
                pass

    def undo_last(self) -> DictationResult:
        """Undo the most recent dictation injection cleanly."""
        t0 = time.monotonic()
        res = self.injector.undo_last()
        lat_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if res.success:
            log_event("dictation_undo", success=True, chars=res.undone_chars, latency_ms=lat_ms)
            self._notify_state("idle", "Perla · Dictation Undone", f"Undid {res.undone_chars} chars")
            return DictationResult(
                success=True,
                char_count=res.undone_chars,
                latency_ms=lat_ms,
                undone=True,
            )
        log_event("dictation_undo", success=False, reason=res.reason, latency_ms=lat_ms)
        return DictationResult(
            success=False,
            blocked_reason=res.reason or "nothing_to_undo",
            latency_ms=lat_ms,
            undone=False,
        )

    def process_and_inject(
        self,
        raw_text: str,
        *,
        app_name: Optional[str] = None,
        window_title: Optional[str] = None,
        tab_url: Optional[str] = None,
    ) -> DictationResult:
        """Format ``raw_text`` for the active app and inject it at the cursor (fail-closed)."""
        t0 = time.monotonic()

        with self._lock:
            if not self.enabled:
                return DictationResult(
                    success=False,
                    blocked_reason="disabled",
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )
            if self._in_flight or self._state in (STATE_PROCESSING, STATE_INJECTING):
                return DictationResult(
                    success=False,
                    blocked_reason="busy",
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )
            self._in_flight = True
            self._state = STATE_PROCESSING

        preserve_terminal_pill = False
        try:
            clean_raw = (raw_text or "").strip()
            if not clean_raw:
                return DictationResult(
                    success=False,
                    blocked_reason="empty_transcript",
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )

            # Voice undo command inside dictation mode
            if is_undo_dictation_command(clean_raw):
                undo_res = self.undo_last()
                if undo_res.success:
                    preserve_terminal_pill = True
                return undo_res

            if app_name is None and window_title is None and tab_url is None:
                ctx_app, ctx_title, ctx_url = self._read_context()
            else:
                ctx_app = app_name or ""
                ctx_title = window_title or ""
                ctx_url = tab_url or ""

            persona = classify_app_persona(ctx_app, ctx_title)

            # Fail-closed privacy & secure-field gate BEFORE any cloud LLM polish call!
            checker = self.injector._secure_field_fn or (
                lambda: is_secure_text_field(platform_name=self.injector.platform_name)
            )
            pre_safety = check_injection_safety(
                app_name=ctx_app,
                window_title=ctx_title,
                tab_url=ctx_url,
                check_secure_field=True,
                secure_field_checker=checker,
            )
            if not pre_safety.allowed:
                lat_ms = round((time.monotonic() - t0) * 1000.0, 1)
                cat = pre_safety.category or "privacy_blocked"
                logger.info(
                    "Dictation blocked before formatting (persona=%s, reason=%s, duration_ms=%.1f)",
                    persona,
                    cat,
                    lat_ms,
                )
                log_event(
                    "dictation_blocked",
                    persona=persona,
                    reason=cat,
                    latency_ms=lat_ms,
                )
                self._notify_state("action", "Perla · Privacy Protected", pre_safety.reason)
                preserve_terminal_pill = True
                return DictationResult(
                    success=False,
                    blocked_reason=cat,
                    persona=persona,
                    char_count=0,
                    latency_ms=lat_ms,
                    used_llm=False,
                )

            self._notify_state("processing", "Perla · Polishing Dictation...", f"Mode: {persona}")
            fmt = self.formatter.format(
                clean_raw,
                app_name=ctx_app,
                window_title=ctx_title,
                persona=persona,
            )
            if not fmt.text:
                lat_ms = round((time.monotonic() - t0) * 1000.0, 1)
                return DictationResult(
                    success=False,
                    blocked_reason="empty_after_cleanup",
                    persona=fmt.persona,
                    char_count=0,
                    latency_ms=lat_ms,
                    used_llm=fmt.used_llm,
                )

            with self._lock:
                self._state = STATE_INJECTING

            inj = self.injector.inject(
                fmt.text,
                app_name=ctx_app,
                window_title=ctx_title,
                tab_url=ctx_url,
                persona=fmt.persona,
                check_secure_field=True,
            )
            lat_ms = round((time.monotonic() - t0) * 1000.0, 1)

            if not inj.success:
                log_event(
                    "dictation_failed",
                    persona=fmt.persona,
                    reason=inj.blocked_reason or "injection_failed",
                    latency_ms=lat_ms,
                    used_llm=fmt.used_llm,
                )
                return DictationResult(
                    success=False,
                    blocked_reason=inj.blocked_reason or "injection_failed",
                    persona=fmt.persona,
                    char_count=0,
                    latency_ms=lat_ms,
                    used_llm=fmt.used_llm,
                )

            # Zero cleartext logging: only log persona, char count, latency_ms, used_llm
            log_event(
                "dictation_injected",
                persona=fmt.persona,
                chars=inj.char_count,
                latency_ms=lat_ms,
                used_llm=fmt.used_llm,
                method=inj.method,
            )
            preview = fmt.text if len(fmt.text) <= 80 else (fmt.text[:79].rstrip() + "…")
            return DictationResult(
                success=True,
                blocked_reason="",
                persona=fmt.persona,
                char_count=inj.char_count,
                latency_ms=lat_ms,
                used_llm=fmt.used_llm,
                text_injected_preview=preview,
            )
        finally:
            with self._lock:
                self._in_flight = False
                self._state = STATE_IDLE
            if not preserve_terminal_pill:
                self._notify_state("idle", "Perla · Ready", "")
