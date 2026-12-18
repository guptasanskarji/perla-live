"""macOS 26 Native Apple FoundationModels (`--backend apple-fm`) streaming local brain client."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from perla.brain.streaming_client import (
    BrainClientError,
    ProviderUnavailableError,
    StreamResult,
)

logger = logging.getLogger(__name__)

DEFAULT_APPLE_FM_BINARY = Path(__file__).resolve().parent.parent.parent / "ui" / "perla-apple-llm"
APPLE_FM_CONTEXT_TOKENS = 4096
APPLE_FM_SOFT_TOKEN_CAP = 3000
ROLLING_SUMMARY_MAX_TOKENS = 240  # Strictly < 250 tokens for 4,096-token rolling-summary rotation
MAX_INSTRUCTIONS_TOKENS = 600


def estimate_tokens(text: str) -> int:
    """Fast, deterministic ~4 chars/token estimate for 4,096-token budget tracking."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned or max_tokens <= 0:
        return ""
    max_chars = max_tokens * 4
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


def compact_messages_to_summary(
    messages: list[dict[str, Any]],
    *,
    previous_summary: str = "",
    max_tokens: int = ROLLING_SUMMARY_MAX_TOKENS,
) -> str:
    """Compact conversation history into a concise <250-token rolling summary."""
    capped_tokens = max(32, min(int(max_tokens), 249))
    max_chars = capped_tokens * 4

    snippets: list[str] = []
    if previous_summary.strip():
        snippets.append(f"Prev: {_truncate_to_tokens(previous_summary, max(32, capped_tokens // 3))}")

    turn_msgs = [
        m
        for m in messages
        if isinstance(m, dict) and str(m.get("role", "")).lower() in ("user", "assistant")
    ]
    # Keep newest turns with highest fidelity, working backwards until budget is full
    selected: list[str] = []
    budget_remaining = max_chars - (len(snippets[0]) + 3 if snippets else 0)
    per_turn_tokens = max(18, min(55, capped_tokens // max(1, min(len(turn_msgs), 6))))

    for msg in reversed(turn_msgs):
        role = "U" if str(msg.get("role", "")).lower() == "user" else "A"
        content = _truncate_to_tokens(str(msg.get("content", "")), per_turn_tokens)
        if not content:
            continue
        piece = f"{role}: {content}"
        cost = len(piece) + (3 if selected else 0)
        if cost > budget_remaining:
            if not selected and budget_remaining > 16:
                selected.append(_truncate_to_tokens(piece, max(4, budget_remaining // 4)))
            break
        selected.append(piece)
        budget_remaining -= cost

    selected.reverse()
    combined = " | ".join(snippets + selected).strip()
    if len(combined) > max_chars:
        combined = _truncate_to_tokens(combined, capped_tokens)
    return combined


def format_apple_fm_hint(reason: str) -> str:
    """Return a concise user-facing description/hint for an Apple FoundationModels availability reason."""
    r = (reason or "").strip()
    low = r.lower()
    if low == "available":
        return "Ready (macOS 26 on-device Apple FoundationModels, 4096-token context)"
    if low == "appleintelligencenotenabled":
        return (
            "Apple Intelligence disabled "
            "(enable in System Settings > Apple Intelligence & Siri to use `--backend apple-fm`)"
        )
    if low == "devicenoteligible":
        return "Device not eligible for Apple Intelligence (requires Apple Silicon M1+)"
    if low == "modelnotready":
        return "Apple FoundationModels assets downloading/preparing on-device"
    if low == "unsupported_os":
        return "Requires macOS 26+ Apple Silicon"
    return r or "Unavailable"


def _macos_major_version() -> int:
    ver_str = platform.mac_ver()[0] or ""
    if not ver_str:
        return 0
    try:
        return int(ver_str.split(".", 1)[0])
    except ValueError:
        return 0


class AppleFoundationModelsClient:
    """
    Persistent NDJSON client for macOS 26+ Apple FoundationModels (`ui/perla-apple-llm`).

    Features:
    - Cross-platform safe `check_availability()` (never crashes on Windows/Linux/older macOS)
    - Thread-safe warm `LanguageModelSession` subprocess for fast TTFT
    - Immediate barge-in cancellation via `cancel_event` with clean terminate + wait + pipe close
    - 4,096-token context-window protection: tracks estimated token budget (~3,000 soft cap)
      AND catches `context_window_exceeded`, compacting history into a <250-token rolling
      summary, resetting the Swift session, and retrying cleanly.
    """

    def __init__(
        self,
        binary_path: Optional[str | Path] = None,
        *,
        soft_token_cap: int = APPLE_FM_SOFT_TOKEN_CAP,
        context_window_tokens: int = APPLE_FM_CONTEXT_TOKENS,
        summary_max_tokens: int = ROLLING_SUMMARY_MAX_TOKENS,
        check_timeout: float = 5.0,
    ) -> None:
        self.binary_path = Path(binary_path) if binary_path is not None else DEFAULT_APPLE_FM_BINARY
        self.soft_token_cap = max(512, int(soft_token_cap))
        self.context_window_tokens = max(1024, int(context_window_tokens))
        self.summary_max_tokens = max(32, min(int(summary_max_tokens), 249))
        self.check_timeout = max(1.0, float(check_timeout))

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._session_tokens: int = 0
        self._session_primed: bool = False
        self._rolling_summary: str = ""
        self._last_instructions: str = ""
        self.rotation_count: int = 0

    def check_availability(self) -> tuple[bool, str]:
        """Query `ui/perla-apple-llm --check`; cross-platform safe."""
        if sys.platform != "darwin":
            return False, "Requires macOS 26+ Apple Silicon"
        major = _macos_major_version()
        if major and major < 26:
            return False, "Requires macOS 26+ Apple Silicon"
        if not self.binary_path.is_file():
            return False, f"Helper binary missing ({self.binary_path.name})"

        try:
            res = subprocess.run(
                [str(self.binary_path), "--check"],
                capture_output=True,
                text=True,
                timeout=self.check_timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"Availability probe failed: {exc}"

        raw = (res.stdout or "").strip()
        if not raw:
            err = (res.stderr or "").strip()
            return False, err or "Empty response from perla-apple-llm --check"

        last_line = raw.splitlines()[-1].strip()
        try:
            payload = json.loads(last_line)
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON from perla-apple-llm --check: {exc}"

        if not isinstance(payload, dict):
            return False, "Unexpected JSON structure from perla-apple-llm --check"

        ctx = payload.get("context_tokens")
        if isinstance(ctx, int) and ctx >= 1024:
            self.context_window_tokens = ctx

        available = bool(payload.get("available", False))
        reason = str(payload.get("reason") or ("available" if available else "unavailable"))
        return available, reason

    def _spawn_process(self) -> subprocess.Popen[str]:
        if not self.binary_path.is_file():
            raise ProviderUnavailableError(
                f"Apple FoundationModels helper missing: {self.binary_path}",
                provider="apple-fm",
            )
        try:
            proc = subprocess.Popen(
                [str(self.binary_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            raise ProviderUnavailableError(
                f"Failed to launch Apple FoundationModels helper: {exc}",
                provider="apple-fm",
            ) from exc
        self._proc = proc
        self._session_tokens = 0
        self._session_primed = False
        self._last_instructions = ""
        return proc

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if self._proc is not None:
            self._reap_process(self._proc)
            self._proc = None
        return self._spawn_process()

    def _reap_process(self, proc: Optional[subprocess.Popen[str]]) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
            else:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        except OSError:
            pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def _reset_local_session_state(self) -> None:
        self._session_tokens = 0
        self._session_primed = False
        self._last_instructions = ""

    def close(self) -> None:
        """Terminate and reap the persistent Swift helper process cleanly."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._reap_process(proc)
            self._reset_local_session_state()

    def _extract_parts(
        self,
        messages: list[dict[str, Any]],
        *,
        max_instructions_tokens: int = MAX_INSTRUCTIONS_TOKENS,
    ) -> tuple[str, list[dict[str, Any]], str]:
        system_parts: list[str] = []
        convo: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "") or "").strip()
            if not content:
                continue
            if role == "system":
                system_parts.append(content)
            elif role in ("user", "assistant"):
                convo.append({"role": role, "content": content})

        instructions = "\n".join(system_parts).strip()
        instr_cap = max(64, int(max_instructions_tokens))
        if estimate_tokens(instructions) > instr_cap:
            instructions = _truncate_to_tokens(instructions, instr_cap)

        if not convo:
            return instructions, [], ""

        # Latest user turn is the active prompt; everything prior is history
        last_user_idx = -1
        for idx in range(len(convo) - 1, -1, -1):
            if convo[idx]["role"] == "user":
                last_user_idx = idx
                break
        if last_user_idx == -1:
            return instructions, convo[:-1], convo[-1]["content"]
        return instructions, convo[:last_user_idx], convo[last_user_idx]["content"]

    def _prepare_request(
        self,
        messages: list[dict[str, Any]],
        *,
        force_rotate: bool = False,
        compact_retry: bool = False,
    ) -> tuple[dict[str, Any], int, bool, str]:
        eff_soft_cap = max(512, self.soft_token_cap // 2) if compact_retry else self.soft_token_cap
        eff_instr_cap = max(64, MAX_INSTRUCTIONS_TOKENS // 2) if compact_retry else MAX_INSTRUCTIONS_TOKENS
        eff_summary_cap = max(64, self.summary_max_tokens // 2) if compact_retry else self.summary_max_tokens
        prev_summary = "" if compact_retry else self._rolling_summary

        instructions, prior_turns, latest_user = self._extract_parts(
            messages,
            max_instructions_tokens=eff_instr_cap,
        )
        instr_tokens = estimate_tokens(instructions)
        user_budget = max(128, eff_soft_cap - instr_tokens - eff_summary_cap - 256)
        if estimate_tokens(latest_user) > user_budget:
            latest_user = _truncate_to_tokens(latest_user, user_budget)

        # Estimate how big this turn will be inside the Swift session
        prior_text_tokens = sum(estimate_tokens(m["content"]) for m in prior_turns)
        user_tokens = estimate_tokens(latest_user)

        instructions_changed = bool(
            self._session_primed and instructions and instructions != self._last_instructions
        )
        if instructions_changed:
            self._session_tokens = 0

        projected_session_tokens = (
            (self._session_tokens if self._session_primed else (instr_tokens + prior_text_tokens))
            + user_tokens
            + 256  # Reserve output headroom
        )
        should_rotate = (
            force_rotate
            or compact_retry
            or instructions_changed
            or (projected_session_tokens > eff_soft_cap)
        )

        summary_used = ""
        reset_flag = False
        prompt_text = latest_user

        if should_rotate:
            reset_flag = True
            summary_used = compact_messages_to_summary(
                prior_turns,
                previous_summary=prev_summary,
                max_tokens=eff_summary_cap,
            )
            if summary_used:
                prompt_text = f"Context summary: {summary_used}\n\nUser: {latest_user}"
        elif not self._session_primed and prior_turns:
            # First turn on a newly spawned session with existing history
            if prior_text_tokens <= eff_summary_cap:
                history_lines = [
                    f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                    for m in prior_turns
                ]
                prompt_text = "Recent conversation:\n" + "\n".join(history_lines) + f"\n\nUser: {latest_user}"
            else:
                summary_used = compact_messages_to_summary(
                    prior_turns,
                    previous_summary=prev_summary,
                    max_tokens=eff_summary_cap,
                )
                if summary_used:
                    prompt_text = f"Context summary: {summary_used}\n\nUser: {latest_user}"

        payload: dict[str, Any] = {
            "prompt": prompt_text,
            "instructions": instructions,
            "reset": reset_flag,
        }
        est_req_tokens = (instr_tokens if (reset_flag or not self._session_primed) else 0) + estimate_tokens(prompt_text)
        return payload, est_req_tokens, should_rotate, summary_used

    def _run_single_attempt(
        self,
        payload: dict[str, Any],
        *,
        on_delta: Optional[Callable[[str], None]],
        on_token: Optional[Callable[[str], None]],
        cancel_event: Optional[threading.Event],
        timeout: float,
        start_ts: float,
    ) -> tuple[StreamResult, Optional[str], Optional[str]]:
        """Execute one NDJSON request/response turn.

        Returns `(stream_result, error_code, error_message)`.
        """
        proc = self._ensure_process()
        assert proc.stdin is not None and proc.stdout is not None

        watcher_stop = threading.Event()
        timed_out = threading.Event()
        cancelled_by_watcher = threading.Event()
        deadline = time.monotonic() + max(1.0, float(timeout))

        def _terminate_with_escalation() -> None:
            try:
                proc.terminate()
            except OSError:
                return
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
            except OSError:
                pass

        def _watch() -> None:
            while not watcher_stop.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    cancelled_by_watcher.set()
                    _terminate_with_escalation()
                    return
                if time.monotonic() >= deadline:
                    timed_out.set()
                    _terminate_with_escalation()
                    return
                watcher_stop.wait(timeout=0.025)

        watcher = threading.Thread(target=_watch, name="perla-apple-fm-watch", daemon=True)
        watcher.start()

        chunks: list[str] = []
        ttft_ms: Optional[float] = None
        error_code: Optional[str] = None
        error_msg: Optional[str] = None

        try:
            line_out = json.dumps(payload, ensure_ascii=False) + "\n"
            proc.stdin.write(line_out)
            proc.stdin.flush()

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled_by_watcher.set()
                    break
                raw_line = proc.stdout.readline()
                if not raw_line:
                    if cancelled_by_watcher.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        break
                    if timed_out.is_set():
                        break
                    error_code = "eof"
                    error_msg = "Apple FoundationModels helper closed unexpectedly"
                    break

                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    ev = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue

                ev_type = str(ev.get("type", "")).lower()
                if ev_type == "delta":
                    delta = ev.get("text")
                    if isinstance(delta, str) and delta:
                        if ttft_ms is None:
                            ttft_ms = round((time.monotonic() - start_ts) * 1000.0, 1)
                        chunks.append(delta)
                        if on_delta is not None:
                            on_delta(delta)
                        if on_token is not None:
                            on_token(delta)
                elif ev_type == "done":
                    final_text = ev.get("text")
                    if isinstance(final_text, str) and final_text and not chunks:
                        if ttft_ms is None:
                            ttft_ms = round((time.monotonic() - start_ts) * 1000.0, 1)
                        chunks.append(final_text)
                        if on_delta is not None:
                            on_delta(final_text)
                        if on_token is not None:
                            on_token(final_text)
                    break
                elif ev_type == "error":
                    error_code = str(ev.get("code") or "generation_error")
                    error_msg = str(ev.get("error") or "Apple FoundationModels generation error")
                    break
        except OSError as exc:
            if not (cancelled_by_watcher.is_set() or timed_out.is_set()):
                error_code = "eof"
                error_msg = f"Apple FoundationModels pipe error: {exc}"
        finally:
            watcher_stop.set()
            watcher.join(timeout=0.2)

        total_ms = round((time.monotonic() - start_ts) * 1000.0, 1)
        if cancelled_by_watcher.is_set() or (cancel_event is not None and cancel_event.is_set()):
            self._reap_process(proc)
            if self._proc is proc:
                self._proc = None
            self._reset_local_session_state()
            return (
                StreamResult(
                    content="".join(chunks),
                    finish_reason="cancelled",
                    cancelled=True,
                    ttft_ms=ttft_ms,
                    total_ms=total_ms,
                ),
                None,
                None,
            )

        if timed_out.is_set():
            self._reap_process(proc)
            if self._proc is proc:
                self._proc = None
            self._reset_local_session_state()
            return (
                StreamResult(content="".join(chunks), ttft_ms=ttft_ms, total_ms=total_ms),
                "timeout",
                f"Apple FoundationModels timed out after {timeout:.1f}s",
            )

        if error_code == "eof":
            self._reap_process(proc)
            if self._proc is proc:
                self._proc = None
            self._reset_local_session_state()

        return (
            StreamResult(
                content="".join(chunks),
                finish_reason="stop" if error_code is None else "error",
                cancelled=False,
                ttft_ms=ttft_ms,
                total_ms=total_ms,
            ),
            error_code,
            error_msg,
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        on_delta: Optional[Callable[[str], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        timeout: float = 30.0,
    ) -> StreamResult:
        """Stream a chat turn from macOS 26 Apple FoundationModels with rolling-summary rotation."""
        t0 = time.monotonic()
        if cancel_event is not None and cancel_event.is_set():
            return StreamResult(cancelled=True, finish_reason="cancelled", total_ms=0.0)

        with self._lock:
            force_rotate = False
            for attempt in range(2):
                payload, est_req_tokens, rotated, summary_used = self._prepare_request(
                    messages,
                    force_rotate=force_rotate,
                    compact_retry=(attempt == 1),
                )
                if rotated:
                    self._reset_local_session_state()
                    self.rotation_count += 1
                    if summary_used:
                        self._rolling_summary = summary_used

                stream_res, err_code, err_msg = self._run_single_attempt(
                    payload,
                    on_delta=on_delta,
                    on_token=on_token,
                    cancel_event=cancel_event,
                    timeout=timeout,
                    start_ts=t0,
                )

                if stream_res.cancelled:
                    return stream_res

                if err_code is None:
                    self._session_tokens += est_req_tokens + estimate_tokens(stream_res.content)
                    self._session_primed = True
                    self._last_instructions = str(payload.get("instructions") or "")
                    return stream_res

                if err_code == "context_window_exceeded" and attempt == 0 and not stream_res.content:
                    logger.info(
                        "Apple FoundationModels hit 4,096-token limit; compacting history into rolling summary and retrying"
                    )
                    self._reset_local_session_state()
                    force_rotate = True
                    continue

                if err_code in ("unavailable", "eof", "timeout"):
                    raise ProviderUnavailableError(
                        err_msg or f"Apple FoundationModels unavailable ({err_code})",
                        provider="apple-fm",
                    )

                raise BrainClientError(
                    err_msg or f"Apple FoundationModels error ({err_code})",
                    provider="apple-fm",
                )

            raise BrainClientError("Apple FoundationModels failed after context rotation", provider="apple-fm")
