"""Standalone Streaming Brain engine with provider auto-failover, tool calling, and clause streaming."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from perla.actions.browser_agent import BrowserActionGuard
from perla.brain.apple_fm import AppleFoundationModelsClient
from perla.brain.clause_splitter import ClauseSplitter
from perla.brain.providers import (
    ResolvedProvider,
    resolve_provider_chain,
)
from perla.brain.session import BrainSession, build_system_prompt
from perla.brain.streaming_client import (
    AuthError,
    BrainClientError,
    OpenAICompatStreamingClient,
    ProviderUnavailableError,
    RateLimitError,
)
from perla.brain.tools import BrainToolRegistry
from perla.config import BrainConfig
from perla.mcp.client import MCPManager
from perla.memory.store import PersonalMemoryManager
from perla.mentor.prompts import parse_and_strip_mentor_eval
from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.notes_timers import NotesAndTimersManager

logger = logging.getLogger(__name__)

NO_PROVIDER_MESSAGE = (
    "Koi standalone AI provider ready nahi hai. "
    "~/.perla/secrets.env mein free Groq ya Gemini API key set karo, ya Ollama start karo."
)


@dataclass
class BrainTurnResult:
    text: str = ""
    provider: str = ""
    model: str = ""
    clauses: list[str] = field(default_factory=list)
    tool_calls_used: list[str] = field(default_factory=list)
    ttft_ms: Optional[float] = None
    total_ms: float = 0.0
    cancelled: bool = False
    error: str = ""


class StandaloneBrain:
    """
    Perla's built-in streaming LLM brain (no external CLI PTY required).

    Orchestrates:
    - Provider `auto` failover cascade (`groq` -> `gemini` -> `nvidia` -> `ollama`)
    - Pure-stdlib SSE streaming directly into `ClauseSplitter` for minimum TTFA
    - Safe local tool-calling loop (up to `max_tool_rounds`, default 3)
    - Instant barge-in cancellation via `cancel_event`
    - Sliding-window session persistence + `USER.md` + FTS5 personal memory injection
    """

    def __init__(
        self,
        config: Optional[BrainConfig] = None,
        *,
        provider: Optional[str] = None,
        client: Optional[OpenAICompatStreamingClient] = None,
        apple_fm_client: Optional[AppleFoundationModelsClient] = None,
        tools: Optional[BrainToolRegistry] = None,
        session: Optional[BrainSession] = None,
        memory: Optional[PersonalMemoryManager] = None,
        notes_timers: Optional[NotesAndTimersManager] = None,
        default_city: str = "New Delhi",
        memory_enabled: bool = True,
        max_memory_items: int = 3,
        max_memory_chars: int = 320,
        environ: Optional[dict[str, str]] = None,
        ollama_probe: Optional[Callable[[str], bool]] = None,
        apple_fm_probe: Optional[Callable[[], bool]] = None,
        mcp_manager: Optional[MCPManager] = None,
        rag_index: Optional[Any] = None,
        shell_watcher: Optional[Any] = None,
        mentor: Optional[Any] = None,
        browser_guard: Optional[BrowserActionGuard] = None,
    ) -> None:
        if config is None:
            self.config = BrainConfig(provider=provider) if provider else BrainConfig()
            self._default_provider_override: Optional[str] = None
        else:
            self.config = config
            self._default_provider_override = provider
        self.memory = memory or PersonalMemoryManager()
        self.notes_timers = notes_timers or NotesAndTimersManager()
        self.mentor: Optional[Any] = mentor
        self.client = client or OpenAICompatStreamingClient()
        self._apple_fm_client = apple_fm_client
        self.tools = tools or BrainToolRegistry(
            memory=self.memory,
            notes_timers=self.notes_timers,
            default_city=default_city,
            mcp_manager=mcp_manager,
            brain_config=self.config,
            rag_index=rag_index,
            shell_watcher=shell_watcher,
            mentor=self.mentor,
            browser_guard=browser_guard,
        )
        self.session = session or BrainSession(
            sessions_dir=self.config.sessions_dir,
            max_history_turns=self.config.max_history_turns,
        )
        self.memory_enabled = memory_enabled
        self.max_memory_items = max_memory_items
        self.max_memory_chars = max_memory_chars
        self._environ = environ
        self._ollama_probe = ollama_probe
        self._apple_fm_probe = apple_fm_probe

    def _get_apple_fm_client(self) -> AppleFoundationModelsClient:
        if self._apple_fm_client is None:
            self._apple_fm_client = AppleFoundationModelsClient()
        return self._apple_fm_client

    def close(self) -> None:
        """Release any managed MCP server or Apple FoundationModels subprocesses cleanly."""
        if self._apple_fm_client is not None:
            try:
                self._apple_fm_client.close()
            except Exception:
                pass
        self.tools.close()

    def get_provider_chain(self, provider_override: Optional[str] = None) -> list[ResolvedProvider]:
        effective = provider_override if provider_override is not None else self._default_provider_override
        return resolve_provider_chain(
            self.config,
            requested=effective,
            secrets_path=self.config.secrets_file,
            environ=self._environ,
            ollama_probe=self._ollama_probe,
            apple_fm_probe=self._apple_fm_probe,
        )

    def _emit_fallback(
        self,
        message: str,
        *,
        on_token: Optional[Callable[[str], None]],
        on_clause: Optional[Callable[[str], None]],
        on_done: Optional[Callable[[BrainTurnResult], None]],
        error: str,
        start_ts: float,
    ) -> BrainTurnResult:
        if on_token is not None:
            on_token(message)
        if on_clause is not None:
            on_clause(message)
        res = BrainTurnResult(
            text=message,
            clauses=[message],
            total_ms=round((time.monotonic() - start_ts) * 1000.0, 1),
            error=redact_secrets(error),
        )
        if on_done is not None:
            on_done(res)
        return res

    def respond(
        self,
        user_text: str,
        *,
        on_token: Optional[Callable[[str], None]] = None,
        on_clause: Optional[Callable[[str], None]] = None,
        on_done: Optional[Callable[[BrainTurnResult], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        mode_prefix: str = "",
        mentor_context: str = "",
        mode: str = "",
        app_name: str = "",
        auto_persona: bool = True,
        provider_override: Optional[str] = None,
        save_to_session: bool = True,
    ) -> BrainTurnResult:
        """Stream a complete turn (with optional local tool calls and auto-failover)."""
        t0 = time.monotonic()
        clean_user = (user_text or "").strip()
        if not clean_user:
            empty = BrainTurnResult(total_ms=0.0)
            if on_done is not None:
                on_done(empty)
            return empty

        chain = self.get_provider_chain(provider_override=provider_override)
        if not chain:
            log_event(
                "brain_no_provider",
                level="WARNING",
                requested=provider_override or self.config.provider,
            )
            return self._emit_fallback(
                NO_PROVIDER_MESSAGE,
                on_token=on_token,
                on_clause=on_clause,
                on_done=on_done,
                error="no_provider_configured",
                start_ts=t0,
            )

        eff_mentor_context = (mentor_context or "").strip()
        if not eff_mentor_context and self.mentor is not None:
            inferred_mode = (mode or "").strip().lower()
            if not inferred_mode:
                if mode_prefix.startswith("[Drill Mode:"):
                    inferred_mode = "drill"
                elif mode_prefix.startswith("[Study Mode:"):
                    inferred_mode = "study"
            try:
                if self.mentor.should_inject_context(mode=inferred_mode, query=clean_user):
                    eff_mentor_context = self.mentor.build_mentor_context_snippet(
                        query=clean_user,
                        limit=2,
                    )
            except Exception as exc:
                logger.debug("Mentor context build skipped: %s", exc)

        system_prompt = build_system_prompt(
            user_query=clean_user,
            memory=self.memory,
            memory_enabled=self.memory_enabled,
            mode_prefix=mode_prefix,
            mentor_context=eff_mentor_context,
            app_name=app_name,
            auto_persona=auto_persona,
            max_memory_items=self.max_memory_items,
            max_memory_chars=self.max_memory_chars,
        )
        tool_schemas = self.tools.schemas()
        max_rounds = max(1, int(self.config.max_tool_rounds))

        errors: list[str] = []
        for idx, provider in enumerate(chain):
            if cancel_event is not None and cancel_event.is_set():
                cancelled_res = BrainTurnResult(
                    provider=provider.name,
                    model=provider.model,
                    cancelled=True,
                    total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )
                if on_done is not None:
                    on_done(cancelled_res)
                return cancelled_res

            messages = (
                self.session.build_messages(system_prompt, clean_user)
                if save_to_session
                else [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": clean_user},
                ]
            )
            emitted_clauses: list[str] = []
            tools_used: list[str] = []
            final_text_parts: list[str] = []
            first_ttft: Optional[float] = None
            last_round_had_tools = False

            try:
                for _round in range(max_rounds):
                    if cancel_event is not None and cancel_event.is_set():
                        break

                    splitter = ClauseSplitter()

                    def _handle_token(tok: str, _splitter: ClauseSplitter = splitter) -> None:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        if on_token is not None:
                            on_token(tok)
                        for clause in _splitter.feed(tok):
                            emitted_clauses.append(clause)
                            if on_clause is not None:
                                on_clause(clause)

                    if provider.name == "apple-fm":
                        stream_res = self._get_apple_fm_client().stream_chat(
                            messages,
                            on_delta=_handle_token,
                            cancel_event=cancel_event,
                            timeout=self.config.timeout_seconds,
                        )
                    else:
                        stream_res = self.client.stream_chat(
                            provider,
                            messages,
                            tools=tool_schemas,
                            temperature=self.config.temperature,
                            max_tokens=self.config.max_tokens,
                            timeout=self.config.timeout_seconds,
                            on_token=_handle_token,
                            cancel_event=cancel_event,
                        )

                    if first_ttft is None and stream_res.ttft_ms is not None:
                        first_ttft = stream_res.ttft_ms

                    if stream_res.cancelled:
                        cancelled_res = BrainTurnResult(
                            text="".join(final_text_parts) + stream_res.content,
                            provider=provider.name,
                            model=provider.model,
                            clauses=emitted_clauses,
                            tool_calls_used=tools_used,
                            ttft_ms=first_ttft,
                            total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                            cancelled=True,
                        )
                        if on_done is not None:
                            on_done(cancelled_res)
                        return cancelled_res

                    if stream_res.content:
                        final_text_parts.append(stream_res.content)

                    # Flush any remaining text from this round before tool execution or completion
                    for clause in splitter.flush():
                        emitted_clauses.append(clause)
                        if on_clause is not None:
                            on_clause(clause)

                    if stream_res.tool_calls:
                        last_round_had_tools = True
                        assistant_msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": stream_res.content or "",
                            "tool_calls": stream_res.tool_calls,
                        }
                        messages.append(assistant_msg)
                        for tc in stream_res.tool_calls:
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            fn = tc.get("function") or {}
                            tool_name = str(fn.get("name") or "")
                            tool_args = fn.get("arguments") or "{}"
                            tools_used.append(tool_name)
                            tool_output = self.tools.execute(tool_name, tool_args)
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": str(tc.get("id") or "call_1"),
                                    "name": tool_name,
                                    "content": tool_output,
                                }
                            )
                        continue

                    # Final assistant reply complete
                    last_round_had_tools = False
                    break

                # If max_tool_rounds exhausted while still requesting tools and no spoken reply was
                # produced yet, run one final synthesis pass with tools=None so Perla always answers.
                if (
                    last_round_had_tools
                    and not "".join(final_text_parts).strip()
                    and not (cancel_event is not None and cancel_event.is_set())
                ):
                    synth_splitter = ClauseSplitter()

                    def _handle_synth_token(tok: str) -> None:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        if on_token is not None:
                            on_token(tok)
                        for clause in synth_splitter.feed(tok):
                            emitted_clauses.append(clause)
                            if on_clause is not None:
                                on_clause(clause)

                    synth_res = self.client.stream_chat(
                        provider,
                        messages,
                        tools=None,
                        temperature=self.config.temperature,
                        max_tokens=self.config.max_tokens,
                        timeout=self.config.timeout_seconds,
                        on_token=_handle_synth_token,
                        cancel_event=cancel_event,
                    )
                    if first_ttft is None and synth_res.ttft_ms is not None:
                        first_ttft = synth_res.ttft_ms
                    if synth_res.content:
                        final_text_parts.append(synth_res.content)
                    for clause in synth_splitter.flush():
                        emitted_clauses.append(clause)
                        if on_clause is not None:
                            on_clause(clause)

                full_text = "".join(final_text_parts).strip()
                if full_text and "MENTOR_EVAL" in full_text.upper():
                    if self.mentor is not None and hasattr(self.mentor, "apply_eval_trailer_if_active"):
                        full_text, _eval_obj = self.mentor.apply_eval_trailer_if_active(full_text)
                    else:
                        full_text, _eval_obj = parse_and_strip_mentor_eval(full_text)
                cancelled_now = bool(cancel_event is not None and cancel_event.is_set())
                if save_to_session and full_text and not cancelled_now:
                    self.session.append_turn(clean_user, full_text)

                result = BrainTurnResult(
                    text=full_text,
                    provider=provider.name,
                    model=provider.model,
                    clauses=emitted_clauses,
                    tool_calls_used=tools_used,
                    ttft_ms=first_ttft,
                    total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                    cancelled=cancelled_now,
                )
                log_event(
                    "brain_turn",
                    provider=provider.name,
                    model=provider.model,
                    ttft_ms=first_ttft,
                    total_ms=result.total_ms,
                    clauses=len(emitted_clauses),
                    tools=tools_used or None,
                    cancelled=cancelled_now,
                )
                if on_done is not None:
                    on_done(result)
                return result

            except (RateLimitError, ProviderUnavailableError, AuthError, BrainClientError) as exc:
                err_msg = redact_secrets(str(exc))
                errors.append(f"{provider.name}: {err_msg}")
                has_next = (idx + 1) < len(chain)
                logger.warning(
                    "Brain provider %s failed (%s)%s",
                    provider.name,
                    err_msg,
                    " — failing over to next provider" if has_next else "",
                )
                log_event(
                    "brain_failover" if has_next else "brain_error",
                    level="WARNING" if has_next else "ERROR",
                    provider=provider.name,
                    model=provider.model,
                    status_code=exc.status_code,
                    error=err_msg,
                )
                # Do not retry/failover if we already spoke part of the reply to the user
                if emitted_clauses:
                    partial = BrainTurnResult(
                        text="".join(final_text_parts).strip(),
                        provider=provider.name,
                        model=provider.model,
                        clauses=emitted_clauses,
                        tool_calls_used=tools_used,
                        ttft_ms=first_ttft,
                        total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                        error=err_msg,
                    )
                    if on_done is not None:
                        on_done(partial)
                    return partial
                continue

        fallback_msg = (
            "Abhi AI provider se connect nahi ho paya. "
            "Internet ya API key check karo, ya local Ollama chalao."
        )
        return self._emit_fallback(
            fallback_msg,
            on_token=on_token,
            on_clause=on_clause,
            on_done=on_done,
            error="; ".join(errors),
            start_ts=t0,
        )
