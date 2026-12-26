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
from perla.brain.safety_guards import (
    LoopGuard,
    TaintTracker,
    compress_tool_output,
)
from perla.brain.session import BrainSession, build_system_prompt
from perla.brain.smart_router import (
    LOCAL_PROVIDER_NAMES,
    HedgedProviderRace,
    SavingsTelemetry,
    order_providers_by_complexity,
    score_query_complexity,
)
from perla.brain.streaming_client import (
    AuthError,
    BrainClientError,
    OpenAICompatStreamingClient,
    ProviderUnavailableError,
    RateLimitError,
    StreamResult,
)
from perla.brain.tools import BrainToolRegistry
from perla.config import BrainConfig
from perla.mcp.client import MCPManager
from perla.memory.store import PersonalMemoryManager
from perla.mentor.prompts import MentorEvalStreamFilter, parse_and_strip_mentor_eval
from perla.plugins.skill_importer import SkillRegistry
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
    drill_followup: str = ""
    drill_completed: bool = False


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
        skill_registry: Optional[SkillRegistry] = None,
        savings_telemetry: Optional[SavingsTelemetry] = None,
        gmail_client: Optional[Any] = None,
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
        self._apple_fm_lock = threading.Lock()
        self.skill_registry: Optional[SkillRegistry] = skill_registry
        self.savings_telemetry: SavingsTelemetry = (
            savings_telemetry
            if savings_telemetry is not None
            else SavingsTelemetry(path=self.config.savings_stats_path)
        )
        self._hedged_race: HedgedProviderRace = HedgedProviderRace()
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
            gmail_client=gmail_client,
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
        with self._apple_fm_lock:
            if self._apple_fm_client is None:
                self._apple_fm_client = AppleFoundationModelsClient()
            return self._apple_fm_client

    def close(self) -> None:
        """Release any managed MCP server or Apple FoundationModels subprocesses cleanly."""
        with self._apple_fm_lock:
            client = self._apple_fm_client
        if client is not None:
            try:
                client.close()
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
        strip_mentor_eval: bool = True,
        allow_tools: bool = True,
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
        if not eff_mentor_context and self.mentor is not None and strip_mentor_eval:
            inferred_mode = (mode or "").strip().lower()
            if not inferred_mode:
                if mode_prefix.startswith("[Drill Mode:"):
                    inferred_mode = "drill"
                elif mode_prefix.startswith("[Study Mode:"):
                    inferred_mode = "study"
            try:
                if inferred_mode == "drill" and getattr(self.mentor, "is_drill_active", False):
                    eff_mentor_context = self.mentor.build_drill_prompt(
                        include_eval_trailer=True,
                    )
                elif inferred_mode == "study" and hasattr(self.mentor, "build_study_prompt"):
                    eff_mentor_context = self.mentor.build_study_prompt(query=clean_user)
                elif self.mentor.should_inject_context(mode=inferred_mode, query=clean_user):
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
        if self.skill_registry is not None:
            try:
                skill_ctx = self.skill_registry.format_skill_context(
                    clean_user,
                    limit=2,
                    max_chars=900,
                )
                if skill_ctx:
                    system_prompt = f"{system_prompt}\n\nMatched Local Skills:\n{skill_ctx}"
            except Exception as exc:
                logger.debug("Skill context injection skipped: %s", exc)

        tool_schemas = self.tools.schemas() if allow_tools else None
        max_rounds = max(1, int(self.config.max_tool_rounds)) if allow_tools else 1

        effective_provider = (
            provider_override
            if provider_override is not None
            else (self._default_provider_override or self.config.provider)
        )
        complexity_reordered = False
        if (
            str(effective_provider or "").strip().lower() == "auto"
            and self.config.complexity_routing
            and len(chain) > 1
            and any(p.name.lower() in LOCAL_PROVIDER_NAMES for p in chain)
        ):
            assessment = score_query_complexity(clean_user, has_tools=bool(tool_schemas))
            chain = order_providers_by_complexity(
                chain,
                assessment,
                local_first=self.config.local_first_simple,
            )
            complexity_reordered = True

        errors: list[str] = []
        hedged_initial_res: Optional[StreamResult] = None
        hedged_saved = False
        if self.config.hedged_failover and len(chain) >= 2:
            init_messages = (
                self.session.build_messages(system_prompt, clean_user)
                if save_to_session
                else [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": clean_user},
                ]
            )

            def _hedged_call(
                cand: ResolvedProvider,
                child_cancel: threading.Event,
            ) -> StreamResult:
                if cand.name == "apple-fm":
                    res_cand = self._get_apple_fm_client().stream_chat(
                        init_messages,
                        on_delta=None,
                        cancel_event=child_cancel,
                        timeout=self.config.timeout_seconds,
                    )
                else:
                    res_cand = self.client.stream_chat(
                        cand,
                        init_messages,
                        tools=tool_schemas,
                        temperature=self.config.temperature,
                        max_tokens=self.config.max_tokens,
                        timeout=self.config.timeout_seconds,
                        on_token=None,
                        cancel_event=child_cancel,
                    )
                if res_cand.cancelled:
                    raise RuntimeError("hedged_candidate_cancelled")
                return res_cand

            try:
                winner_provider, hedged_initial_res, hedged_saved = self._hedged_race.run_with_meta(
                    chain,
                    _hedged_call,
                    patience_ms=self.config.hedged_patience_ms,
                    cancel_event=cancel_event,
                    promote_preferred=not complexity_reordered,
                )
                chain = [winner_provider]
            except RuntimeError as exc:
                if "hedged_race_cancelled" in str(exc) or (
                    cancel_event is not None and cancel_event.is_set()
                ):
                    cancelled_res = BrainTurnResult(
                        provider=chain[0].name,
                        model=chain[0].model,
                        cancelled=True,
                        total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                    )
                    if on_done is not None:
                        on_done(cancelled_res)
                    return cancelled_res
                errors.append(redact_secrets(str(exc)))
                chain = []
            except (
                RateLimitError,
                ProviderUnavailableError,
                AuthError,
                BrainClientError,
                ValueError,
                OSError,
                TimeoutError,
            ) as exc:
                err_msg = redact_secrets(str(exc))
                errors.append(err_msg)
                log_event(
                    "brain_error",
                    level="ERROR",
                    provider="hedged",
                    status_code=getattr(exc, "status_code", None),
                    error=err_msg,
                )
                chain = []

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

            taint = TaintTracker()
            loop_guard = LoopGuard()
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
                    eval_filter = MentorEvalStreamFilter() if strip_mentor_eval else None

                    def _handle_token(
                        tok: str,
                        _splitter: ClauseSplitter = splitter,
                        _ef: Optional[MentorEvalStreamFilter] = eval_filter,
                    ) -> None:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        safe_tok = _ef.feed(tok) if _ef is not None else tok
                        if not safe_tok:
                            return
                        if on_token is not None:
                            on_token(safe_tok)
                        for clause in _splitter.feed(safe_tok):
                            emitted_clauses.append(clause)
                            if on_clause is not None:
                                on_clause(clause)

                    if _round == 0 and hedged_initial_res is not None:
                        stream_res = hedged_initial_res
                        hedged_initial_res = None
                        if stream_res.content:
                            _handle_token(stream_res.content)
                    elif provider.name == "apple-fm":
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

                    # Flush any remaining buffered text before tool execution or completion
                    if eval_filter is not None:
                        rem_tok = eval_filter.flush()
                        if rem_tok:
                            if on_token is not None:
                                on_token(rem_tok)
                            for clause in splitter.feed(rem_tok):
                                emitted_clauses.append(clause)
                                if on_clause is not None:
                                    on_clause(clause)
                    for clause in splitter.flush():
                        emitted_clauses.append(clause)
                        if on_clause is not None:
                            on_clause(clause)

                    if allow_tools and stream_res.tool_calls:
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
                            parsed_args = (
                                self.tools._parse_args(tool_args)
                                if hasattr(self.tools, "_parse_args")
                                else (tool_args if isinstance(tool_args, dict) else {})
                            )

                            blocked_output: Optional[str] = None
                            if self.config.loop_guard:
                                lg_ok, lg_reason = loop_guard.check_and_record(tool_name, parsed_args)
                                if not lg_ok:
                                    log_event(
                                        "brain_loop_guard_blocked",
                                        level="WARNING",
                                        tool=tool_name,
                                        reason=lg_reason,
                                    )
                                    blocked_output = (
                                        f"LoopGuard blocked tool '{tool_name}' ({lg_reason}): "
                                        "stop repeating tool calls and answer the user directly."
                                    )

                            if blocked_output is None and self.config.taint_tracking:
                                taint_ok, taint_reason = taint.check_sink(tool_name, parsed_args)
                                if not taint_ok:
                                    log_event(
                                        "taint_sink_blocked",
                                        level="WARNING",
                                        tool=tool_name,
                                        reason=taint_reason,
                                    )
                                    blocked_output = (
                                        f"Security policy blocked tool '{tool_name}' ({taint_reason}): "
                                        "sensitive secret or PII data cannot be sent to outbound sinks."
                                    )

                            if blocked_output is not None:
                                tool_output = blocked_output
                            else:
                                tools_used.append(tool_name)
                                tool_output = self.tools.execute(tool_name, tool_args)
                                if self.config.taint_tracking:
                                    taint.record_tool_output(tool_name, tool_output)
                                if self.config.tool_output_compression:
                                    tool_output = compress_tool_output(tool_output, max_chars=2400)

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
                    allow_tools
                    and last_round_had_tools
                    and not "".join(final_text_parts).strip()
                    and not (cancel_event is not None and cancel_event.is_set())
                ):
                    synth_splitter = ClauseSplitter()
                    synth_eval_filter = MentorEvalStreamFilter() if strip_mentor_eval else None

                    def _handle_synth_token(
                        tok: str,
                        _ef: Optional[MentorEvalStreamFilter] = synth_eval_filter,
                    ) -> None:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        safe_tok = _ef.feed(tok) if _ef is not None else tok
                        if not safe_tok:
                            return
                        if on_token is not None:
                            on_token(safe_tok)
                        for clause in synth_splitter.feed(safe_tok):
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
                    if synth_eval_filter is not None:
                        rem_synth = synth_eval_filter.flush()
                        if rem_synth:
                            if on_token is not None:
                                on_token(rem_synth)
                            for clause in synth_splitter.feed(rem_synth):
                                emitted_clauses.append(clause)
                                if on_clause is not None:
                                    on_clause(clause)
                    for clause in synth_splitter.flush():
                        emitted_clauses.append(clause)
                        if on_clause is not None:
                            on_clause(clause)

                full_text = "".join(final_text_parts).strip()
                drill_followup = ""
                drill_completed = False
                if strip_mentor_eval:
                    if full_text and "MENTOR_EVAL" in full_text.upper():
                        if (
                            "mentor_record_review" not in tools_used
                            and self.mentor is not None
                            and hasattr(self.mentor, "apply_eval_trailer_if_active")
                        ):
                            full_text, _eval_obj = self.mentor.apply_eval_trailer_if_active(full_text)
                        else:
                            full_text, _eval_obj = parse_and_strip_mentor_eval(full_text)
                    if self.mentor is not None and hasattr(self.mentor, "consume_pending_drill_turn"):
                        drill_followup, drill_completed = self.mentor.consume_pending_drill_turn()
                        if drill_followup and drill_followup not in full_text:
                            full_text = f"{full_text}\n\n{drill_followup}".strip() if full_text else drill_followup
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
                    drill_followup=drill_followup,
                    drill_completed=drill_completed,
                )
                if not cancelled_now:
                    try:
                        self.savings_telemetry.record_turn(
                            provider=provider.name,
                            is_local=(provider.name.lower() in LOCAL_PROVIDER_NAMES),
                            input_chars=len(system_prompt) + len(clean_user),
                            output_chars=len(full_text),
                            latency_ms=result.total_ms,
                            hedged_saved=hedged_saved,
                        )
                    except Exception as exc:
                        logger.debug("SavingsTelemetry record_turn skipped: %s", exc)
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

            except (
                RateLimitError,
                ProviderUnavailableError,
                AuthError,
                BrainClientError,
                ValueError,
                OSError,
                TimeoutError,
            ) as exc:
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
                    status_code=getattr(exc, "status_code", None),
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
