"""Deterministic unit tests for perla.brain.fast_agy_voice (Zero-Key Fast Streaming Front-Brain)."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Any, Callable, Optional

import pytest

from perla.brain.fast_agy_voice import (
    DEFAULT_FAST_MODEL,
    FAST_VOICE_STUDY_HINT,
    FAST_VOICE_SYSTEM_HINT,
    FastAgyVoiceBrain,
    classify_voice_turn_route,
    extract_json_from_text,
    extract_stream_json_text_delta,
    parse_stream_json_line,
)

# ---------------------------------------------------------------------------
# Fake Pipe / Fake Popen Harness (100% deterministic, zero network/CLI calls)
# ---------------------------------------------------------------------------


class _FakePipe:
    """Thread-safe line-oriented pipe supporting blocking readline() and clean close()."""

    def __init__(self) -> None:
        self._q: queue.Queue[Optional[str]] = queue.Queue()
        self.closed = False

    def push_line(self, line: str) -> None:
        if not self.closed:
            if not line.endswith("\n"):
                line += "\n"
            self._q.put(line)

    def push_json(self, obj: dict[str, Any]) -> None:
        self.push_line(json.dumps(obj, ensure_ascii=False))

    def push_eof(self) -> None:
        self._q.put(None)

    def readline(self) -> str:
        item = self._q.get()
        if item is None:
            return ""
        return item

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._q.put(None)


class _FakeStdin:
    """Captures written NDJSON user lines and triggers an optional callback per line."""

    def __init__(self, on_write_line: Optional[Callable[[str], None]] = None) -> None:
        self.lines: list[str] = []
        self._buf = ""
        self._on_write_line = on_write_line
        self.closed = False

    def write(self, data: str) -> int:
        if self.closed:
            raise BrokenPipeError("stdin closed")
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self.lines.append(line)
            if self._on_write_line is not None:
                self._on_write_line(line)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakePopen:
    """Controllable fake `subprocess.Popen` for stream-json unit testing."""

    def __init__(
        self,
        cmd: list[str],
        *,
        on_stdin_line: Optional[Callable[["_FakePopen", str], None]] = None,
        initial_stdout_events: Optional[list[dict[str, Any]]] = None,
        initial_stderr_lines: Optional[list[str]] = None,
        auto_eof_after_initial: bool = False,
        exit_code: int = 0,
    ) -> None:
        self.cmd = list(cmd)
        self.pid = -1  # Never touch real OS process groups in unit tests
        self.stdout = _FakePipe()
        self.stderr = _FakePipe()
        self.stdin = _FakeStdin(
            on_write_line=(lambda line: on_stdin_line(self, line)) if on_stdin_line else None
        )
        self._rc: Optional[int] = None
        self._exit_code = exit_code
        self.terminated = False
        self.killed = False
        self.waited = False

        for err_line in initial_stderr_lines or []:
            self.stderr.push_line(err_line)
        for ev in initial_stdout_events or []:
            self.stdout.push_json(ev)
        if auto_eof_after_initial:
            self._rc = exit_code
            self.stdout.push_eof()
            self.stderr.push_eof()

    def finish(self, rc: Optional[int] = None) -> None:
        self._rc = self._exit_code if rc is None else rc
        self.stdout.push_eof()
        self.stderr.push_eof()

    def poll(self) -> Optional[int]:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        if self._rc is None:
            self._rc = -15
        self.stdout.close()
        self.stderr.close()

    def kill(self) -> None:
        self.killed = True
        if self._rc is None:
            self._rc = -9
        self.stdout.close()
        self.stderr.close()

    def wait(self, timeout: Optional[float] = None) -> int:
        self.waited = True
        if self._rc is None:
            self._rc = self._exit_code
        return self._rc


# ---------------------------------------------------------------------------
# 1. Intent Classifier Tests (25+ Hinglish & English Utterances)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "active_app", "voice_mode", "expected"),
    [
        # --- fast_voice: greetings, casual Hinglish chat, Q&A, concepts, study/interview ---
        ("Hey Perla", "", "normal", "fast_voice"),
        ("Namaste, kaise ho?", "", "normal", "fast_voice"),
        ("Good morning yaar, aaj ka mood kaisa hai?", "", "normal", "fast_voice"),
        ("ROCE kya hota hai?", "", "normal", "fast_voice"),
        ("idempotency samjhao", "", "normal", "fast_voice"),
        ("Python mein GIL kya hota hai simple Hinglish mein batao", "", "normal", "fast_voice"),
        ("REST aur GraphQL mein kya difference hai?", "", "normal", "fast_voice"),
        ("Docker aur virtual machine mein kya fark hai?", "", "normal", "fast_voice"),
        ("CAP theorem example ke saath explain karo", "", "study", "fast_voice"),
        ("study mode mein ROCE aur ROE samjhao", "", "study", "fast_voice"),
        ("System design interview ke liye rate limiter explain karo", "", "study", "fast_voice"),
        ("SQL window functions ka quick drill lo", "", "drill", "fast_voice"),
        ("Main Redis cache soch raha hoon session ke liye, sahi approach hai?", "", "normal", "fast_voice"),
        ("Binary search step by step samjhao", "", "study", "fast_voice"),
        ("Thoda aur short mein repeat karo", "", "brief", "fast_voice"),
        ("   ", "", "normal", "fast_voice"),
        # --- guided_teach: explicit visual on-screen walkthroughs & UI how-tos ---
        ("WhatsApp pe status kaise lagayein sikhao", "", "normal", "guided_teach"),
        ("is page pe filter kaise karein", "", "normal", "guided_teach"),
        ("pointer se samjhao", "", "normal", "guided_teach"),
        ("teach me step by step on screen", "", "normal", "guided_teach"),
        ("Screen pe dikha ke samjhao Screener pe PE ratio kahan hai", "", "normal", "guided_teach"),
        ("Gmail pe auto filter kaise lagayein sikhao", "", "normal", "guided_teach"),
        ("Show me where to click on this dashboard", "", "normal", "guided_teach"),
        ("Guided tour start karo is website ka", "", "normal", "guided_teach"),
        ("yahan export kaise karein", "Google Chrome", "normal", "guided_teach"),
        # --- deep_coding: workspace edits, shell/build/test, MCP, pinned sessions, artifacts ---
        ("live_pty.py mein bug fix karo", "", "normal", "deep_coding"),
        ("perla/brain/engine.py ko refactor kar do", "", "normal", "deep_coding"),
        ("pytest chalao aur failures check karo", "", "normal", "deep_coding"),
        ("git status aur git diff dikhao", "", "normal", "deep_coding"),
        ("npm run build run karo", "", "normal", "deep_coding"),
        ("swiftc se HUD compile karo", "", "normal", "deep_coding"),
        ("Gmail check karo koi naya important email aaya hai kya", "", "normal", "deep_coding"),
        ("Google Drive mein meri resume file dhoondo", "", "normal", "deep_coding"),
        ("Calendar check karo aaj ki meetings kya hain", "", "normal", "deep_coding"),
        ("daily tracker me dekho aaj kya pending hai", "", "normal", "deep_coding"),
        ("master me dekho pichla progress", "", "normal", "deep_coding"),
        ("study session mein notes check karo", "", "normal", "deep_coding"),
        ("Is repo ke liye implementation plan artifact banao", "", "normal", "deep_coding"),
        ("Pure codebase mein search karo ClauseSplitter kahan use hota hai", "", "normal", "deep_coding"),
        ("Nayi file banao utils/helper.py", "", "normal", "deep_coding"),
        ("Deploy karo production pe", "", "normal", "deep_coding"),
        ("List docker containers", "", "normal", "deep_coding"),
        ("kubectl get pods", "", "normal", "deep_coding"),
        ("Check running processes on port 8080", "", "normal", "deep_coding"),
        ("terraform plan chalao", "", "normal", "deep_coding"),
        ("systemctl status nginx", "", "normal", "deep_coding"),
        ("tmux sessions list karo", "", "normal", "deep_coding"),
        ("brew list", "", "normal", "deep_coding"),
        ("ssh into staging server", "", "normal", "deep_coding"),
        ("helm upgrade release", "", "normal", "deep_coding"),
        ("k8s cluster status dekho", "", "normal", "deep_coding"),
    ],
)
def test_classify_voice_turn_route(
    query: str, active_app: str, voice_mode: str, expected: str
) -> None:
    assert classify_voice_turn_route(query, active_app=active_app, voice_mode=voice_mode) == expected


# ---------------------------------------------------------------------------
# 2. Stream-JSON NDJSON Parsing & Live Clause Streaming BEFORE `result`
# ---------------------------------------------------------------------------


def test_parse_and_extract_stream_json_ignores_thinking_and_tools() -> None:
    assert parse_stream_json_line("") is None
    assert parse_stream_json_line("not json") is None

    thinking_ev = {
        "event": "step_update",
        "step_update": {
            "step_type": "thinking",
            "state": "ACTIVE",
            "text_delta": "internal thought must never be spoken",
        },
    }
    tool_ev = {
        "event": "step_update",
        "step_update": {
            "step_type": "tool_call",
            "state": "ACTIVE",
            "text_delta": "run_command",
        },
    }
    agent_ev = {
        "event": "step_update",
        "step_update": {
            "step_type": "agent_response",
            "state": "ACTIVE",
            "text_delta": "ROCE matlab Return on Capital Employed.",
        },
    }

    assert extract_stream_json_text_delta(thinking_ev) == ""
    assert extract_stream_json_text_delta(tool_ev) == ""
    assert extract_stream_json_text_delta(agent_ev) == "ROCE matlab Return on Capital Employed."


def test_stream_turn_emits_clauses_before_result_arrives_and_reuses_warm_process() -> None:
    """Prove deterministically that `on_clause` fires BEFORE the `result` event arrives."""
    spawned: list[_FakePopen] = []
    first_clause_received = threading.Event()
    result_released = threading.Event()
    clause_timestamps: list[tuple[str, bool]] = []
    sent_payloads: list[dict[str, Any]] = []

    def handle_stdin(proc: _FakePopen, raw_line: str) -> None:
        payload = json.loads(raw_line)
        sent_payloads.append(payload)
        turn_num = len(sent_payloads)

        def _stream_reply() -> None:
            # Non-agent events should be ignored cleanly
            proc.stdout.push_json(
                {
                    "event": "step_update",
                    "step_update": {"step_index": 0, "state": "DONE", "step_type": "user_input"},
                }
            )
            proc.stdout.push_json(
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 1,
                        "state": "ACTIVE",
                        "step_type": "thinking",
                        "text_delta": "secret reasoning",
                    },
                }
            )
            if turn_num == 1:
                # Stream first complete spoken clause immediately
                proc.stdout.push_json(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 2,
                            "state": "ACTIVE",
                            "step_type": "agent_response",
                            "text_delta": "ROCE ka matlab hota hai Return on Capital Employed. ",
                        },
                    }
                )
                # Hold the `result` event until the caller proves it ALREADY received clause 1!
                assert first_clause_received.wait(timeout=2.0), (
                    "Expected on_clause to fire BEFORE result event was emitted!"
                )
                proc.stdout.push_json(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 2,
                            "state": "DONE",
                            "step_type": "agent_response",
                            "text_delta": "Ye batata hai company apne total capital se kitna profit bana rahi hai.",
                        },
                    }
                )
                result_released.set()
                proc.stdout.push_json(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": "conv-fast-001",
                            "status": "SUCCESS",
                            "response": (
                                "ROCE ka matlab hota hai Return on Capital Employed. "
                                "Ye batata hai company apne total capital se kitna profit bana rahi hai."
                            ),
                            "usage": {"input_tokens": 500, "output_tokens": 28},
                        },
                    }
                )
            else:
                proc.stdout.push_json(
                    {
                        "event": "step_update",
                        "step_update": {
                            "step_index": 3,
                            "state": "DONE",
                            "step_type": "agent_response",
                            "text_delta": "ROE sirf equity dekhta hai, ROCE debt aur equity dono dekhta hai.",
                        },
                    }
                )
                proc.stdout.push_json(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": "conv-fast-001",
                            "status": "SUCCESS",
                            "response": "ROE sirf equity dekhta hai, ROCE debt aur equity dono dekhta hai.",
                            "usage": {"input_tokens": 600, "cache_read_tokens": 450, "output_tokens": 18},
                        },
                    }
                )

        threading.Thread(target=_stream_reply, daemon=True).start()

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        proc = _FakePopen(
            cmd,
            on_stdin_line=handle_stdin,
            initial_stdout_events=[
                {
                    "event": "init",
                    "conversation_id": "conv-fast-001",
                    "init": {"model": DEFAULT_FAST_MODEL},
                }
            ],
        )
        spawned.append(proc)
        return proc

    def on_clause(clause: str) -> None:
        clause_timestamps.append((clause, result_released.is_set()))
        if not first_clause_received.is_set():
            first_clause_received.set()

    with FastAgyVoiceBrain(
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
    ) as brain:
        res1 = brain.stream_turn("ROCE kya hota hai?", on_clause=on_clause)
        assert res1.ok is True
        assert res1.fallback_to_pty is False
        assert res1.cancelled is False
        assert res1.conversation_id == "conv-fast-001"
        assert res1.clauses_emitted >= 2
        assert res1.first_delta_ms is not None and res1.first_delta_ms >= 0.0
        assert "secret reasoning" not in res1.text

        # First clause MUST have been emitted BEFORE `result` was released!
        assert clause_timestamps[0][1] is False
        assert "ROCE ka matlab hota hai Return on Capital Employed" in clause_timestamps[0][0]

        # Turn 2 reuses the SAME warm persistent subprocess (only 1 Popen total)
        clauses_t2: list[str] = []
        res2 = brain.stream_turn("Aur ROE se kaise alag hai?", on_clause=clauses_t2.append)
        assert res2.ok is True
        assert len(spawned) == 1
        assert brain.is_warm is True
        assert clauses_t2 == [
            "ROE sirf equity dekhta hai,",
            "ROCE debt aur equity dono dekhta hai.",
        ]

        # Turn 3 switches to study mode -> injects FAST_VOICE_STUDY_HINT cleanly
        res3 = brain.stream_turn("Example do", voice_mode="study")
        assert res3.ok is True
        assert len(spawned) == 1

    # Verify exact verified stdin NDJSON schema and hint behavior
    assert sent_payloads[0]["event"] == "user"
    assert FAST_VOICE_SYSTEM_HINT in sent_payloads[0]["message"]["content"]
    assert "ROCE kya hota hai?" in sent_payloads[0]["message"]["content"]
    # Turn 2 keeps same voice_mode -> no duplicate system hint wall
    assert FAST_VOICE_SYSTEM_HINT not in sent_payloads[1]["message"]["content"]
    assert sent_payloads[1]["message"]["content"] == "Aur ROE se kaise alag hai?"
    # Turn 3 switches to study mode -> includes study hint
    assert FAST_VOICE_STUDY_HINT in sent_payloads[2]["message"]["content"]
    # Context manager `close()` terminated the warm process cleanly
    assert spawned[0].terminated is True


# ---------------------------------------------------------------------------
# 3. Instant Cancellation via `cancel_event` (Zero Zombies)
# ---------------------------------------------------------------------------


def test_stream_turn_instant_cancel_terminates_subprocess_cleanly() -> None:
    spawned: list[_FakePopen] = []

    def handle_stdin(proc: _FakePopen, _line: str) -> None:
        # Emit one delta and then hang indefinitely (simulating slow turn during barge-in)
        proc.stdout.push_json(
            {
                "event": "step_update",
                "step_update": {
                    "step_index": 1,
                    "state": "ACTIVE",
                    "step_type": "agent_response",
                    "text_delta": "Haan dekho, ",
                },
            }
        )

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        proc = _FakePopen(
            cmd,
            on_stdin_line=handle_stdin,
            initial_stdout_events=[{"event": "init", "conversation_id": "conv-cancel"}],
        )
        spawned.append(proc)
        return proc

    cancel_ev = threading.Event()
    timer = threading.Timer(0.05, cancel_ev.set)
    timer.start()

    try:
        with FastAgyVoiceBrain(
            popen_factory=popen_factory,
            binary_resolver=lambda _: "/usr/local/bin/agy",
            turn_timeout=10.0,
        ) as brain:
            t0 = time.monotonic()
            res = brain.stream_turn("Ek lamba story sunao", cancel_event=cancel_ev)
            elapsed = time.monotonic() - t0

            assert res.ok is False
            assert res.cancelled is True
            assert res.fallback_to_pty is False
            assert elapsed < 1.0, f"Cancel took too long: {elapsed:.2f}s"
            assert len(spawned) == 1
            assert spawned[0].terminated or spawned[0].killed
            assert spawned[0].waited is True
            assert spawned[0].stdin.closed is True
            assert brain.is_warm is False
    finally:
        timer.cancel()


def test_stream_turn_pre_cancelled_spawns_nothing() -> None:
    called = False

    def popen_factory(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Should not spawn process when cancel_event is already set")

    cancel_ev = threading.Event()
    cancel_ev.set()

    with FastAgyVoiceBrain(
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
    ) as brain:
        res = brain.stream_turn("Hello", cancel_event=cancel_ev)
        assert res.ok is False
        assert res.cancelled is True
        assert res.fallback_to_pty is False
        assert called is False


# ---------------------------------------------------------------------------
# 4. Graceful Fallback Signaling (`ok=False, fallback_to_pty=True`)
# ---------------------------------------------------------------------------


def test_fallback_when_agy_binary_missing() -> None:
    with FastAgyVoiceBrain(binary_resolver=lambda _: None) as brain:
        res = brain.stream_turn("Hey Perla")
        assert res.ok is False
        assert res.fallback_to_pty is True
        assert res.cancelled is False
        assert "not found" in res.error.lower()


def test_fallback_on_nonzero_exit_and_eof() -> None:
    def handle_stdin(proc: _FakePopen, _line: str) -> None:
        proc.stderr.push_line("error: backend disconnected")
        proc.finish(rc=1)

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        return _FakePopen(
            cmd,
            on_stdin_line=handle_stdin,
            initial_stdout_events=[{"event": "init", "conversation_id": "conv-err"}],
        )

    with FastAgyVoiceBrain(
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
    ) as brain:
        res = brain.stream_turn("Test failure")
        assert res.ok is False
        assert res.fallback_to_pty is True
        assert res.cancelled is False
        assert "backend disconnected" in res.error or "ended unexpectedly" in res.error


def test_fallback_on_error_result_event() -> None:
    def handle_stdin(proc: _FakePopen, _line: str) -> None:
        proc.stdout.push_json(
            {
                "event": "result",
                "result": {
                    "conversation_id": "conv-err-res",
                    "status": "ERROR",
                    "response": "",
                    "error": "quota exceeded",
                },
            }
        )

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        return _FakePopen(
            cmd,
            on_stdin_line=handle_stdin,
            initial_stdout_events=[{"event": "init", "conversation_id": "conv-err-res"}],
        )

    with FastAgyVoiceBrain(
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
    ) as brain:
        res = brain.stream_turn("Hello")
        assert res.ok is False
        assert res.fallback_to_pty is True
        assert "quota exceeded" in res.error


def test_fallback_on_turn_timeout_kills_hung_process() -> None:
    spawned: list[_FakePopen] = []

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        proc = _FakePopen(
            cmd,
            on_stdin_line=lambda _p, _l: None,  # Never responds
            initial_stdout_events=[{"event": "init", "conversation_id": "conv-timeout"}],
        )
        spawned.append(proc)
        return proc

    with FastAgyVoiceBrain(
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
        turn_timeout=0.2,
    ) as brain:
        res = brain.stream_turn("Hang test", timeout=0.2)
        assert res.ok is False
        assert res.fallback_to_pty is True
        assert res.cancelled is False
        assert "timeout" in res.error.lower()
        assert spawned[0].terminated or spawned[0].killed


# ---------------------------------------------------------------------------
# 5. Structured JSON Generation & Markdown Fence Stripping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"steps": [{"id": 1, "label": "Status"}]}', {"steps": [{"id": 1, "label": "Status"}]}),
        (
            '```json\n{"topic": "WhatsApp Status", "steps": [1, 2, 3]}\n```',
            {"topic": "WhatsApp Status", "steps": [1, 2, 3]},
        ),
        (
            "Sure! Here is your lesson plan:\n```\n[{\"step\": 1}, {\"step\": 2}]\n```\nHope this helps!",
            [{"step": 1}, {"step": 2}],
        ),
        (
            'Here is the JSON payload: {"ok": true, "count": 2} — done.',
            {"ok": True, "count": 2},
        ),
        ("No valid json here at all.", None),
        ("", None),
    ],
)
def test_extract_json_from_text(raw: str, expected: Any) -> None:
    assert extract_json_from_text(raw) == expected


def test_generate_structured_json_strips_fences_and_passes_flags() -> None:
    captured_cmds: list[list[str]] = []
    spawned: list[_FakePopen] = []

    fenced_json = '```json\n{"title": "WhatsApp Status", "steps": [{"action": "click", "target": "Updates"}]}\n```'

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        captured_cmds.append(list(cmd))
        proc = _FakePopen(
            cmd,
            initial_stdout_events=[
                {"event": "init", "conversation_id": "conv-json-1"},
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 1,
                        "state": "DONE",
                        "step_type": "agent_response",
                        "text_delta": fenced_json,
                    },
                },
                {
                    "event": "result",
                    "result": {
                        "conversation_id": "conv-json-1",
                        "status": "SUCCESS",
                        "response": fenced_json,
                    },
                },
            ],
            auto_eof_after_initial=True,
        )
        spawned.append(proc)
        return proc

    schema = {"type": "object", "properties": {"title": {"type": "string"}}}
    with FastAgyVoiceBrain(
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
    ) as brain:
        parsed = brain.generate_structured_json(
            "Plan a 1-step lesson for WhatsApp status",
            timeout=5.0,
            json_schema=schema,
        )

    assert parsed == {
        "title": "WhatsApp Status",
        "steps": [{"action": "click", "target": "Updates"}],
    }
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert cmd[0] == "/usr/local/bin/agy"
    assert any(arg.startswith("--print=") for arg in cmd)
    assert "--output-format" in cmd and "stream-json" in cmd
    assert "--disable-slash-commands" in cmd
    assert "--json-schema" in cmd
    # One-shot subprocess pipes are cleaned up
    assert spawned[0].stdout.closed is True


def test_generate_structured_json_returns_none_on_missing_binary_or_invalid_json() -> None:
    with FastAgyVoiceBrain(binary_resolver=lambda _: None) as brain:
        assert brain.generate_structured_json("Return JSON") is None

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        return _FakePopen(
            cmd,
            initial_stdout_events=[
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "response": "Sorry, I cannot produce JSON right now.",
                    },
                }
            ],
            auto_eof_after_initial=True,
        )

    with FastAgyVoiceBrain(
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
    ) as brain:
        assert brain.generate_structured_json("Return JSON") is None


# ---------------------------------------------------------------------------
# 6. Teardown Cleans Up Owned Temporary Working Directory
# ---------------------------------------------------------------------------


def test_close_removes_owned_temp_working_dir() -> None:
    brain = FastAgyVoiceBrain(binary_resolver=lambda _: None)
    temp_dir = brain._working_dir
    assert os.path.isdir(temp_dir)
    brain.close()
    assert not os.path.exists(temp_dir)


# ---------------------------------------------------------------------------
# 7. Pinned `conversation_id` Binding (`--conversation <id>`)
# ---------------------------------------------------------------------------


def test_persistent_cmd_includes_conversation_flag_when_bound() -> None:
    captured_cmds: list[list[str]] = []

    def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
        captured_cmds.append(list(cmd))
        return _FakePopen(
            cmd,
            initial_stdout_events=[{"event": "init", "conversation_id": "perla-study-42"}],
        )

    with FastAgyVoiceBrain(
        conversation_id="  perla-study-42  ",
        popen_factory=popen_factory,
        binary_resolver=lambda _: "/usr/local/bin/agy",
    ) as brain:
        assert brain.bound_conversation_id == "perla-study-42"
        assert brain.conversation_id == "perla-study-42"
        assert brain.warm_up() is True

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--conversation" in cmd
    idx = cmd.index("--conversation")
    assert cmd[idx + 1] == "perla-study-42"


def test_persistent_cmd_omits_conversation_flag_when_none_or_blank() -> None:
    for raw_conv in (None, "", "   "):
        captured_cmds: list[list[str]] = []

        def popen_factory(cmd: list[str], **kwargs: Any) -> _FakePopen:
            captured_cmds.append(list(cmd))
            return _FakePopen(
                cmd,
                initial_stdout_events=[{"event": "init", "conversation_id": "auto-conv-1"}],
            )

        with FastAgyVoiceBrain(
            conversation_id=raw_conv,
            popen_factory=popen_factory,
            binary_resolver=lambda _: "/usr/local/bin/agy",
        ) as brain:
            assert brain.bound_conversation_id is None
            assert brain.warm_up() is True

        assert len(captured_cmds) == 1
        assert "--conversation" not in captured_cmds[0]

