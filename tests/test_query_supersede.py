"""Comprehensive regression tests for In-Flight Query Supersede (abort previous + merge continuation)."""

from __future__ import annotations

import json
import os
import queue
import select
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import numpy as np

from perla.config import load_config
from perla.live_pty import PerlaLivePTY, merge_superseding_query


def _make_app(
    tmp_path: Path,
    *,
    backend: str = "agy",
    headless: bool = False,
) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "ui:",
                "  enabled: false",
                "logging:",
                "  enabled: false",
                "dashboard:",
                "  enabled: false",
                "proactive:",
                "  enabled: false",
                "rag:",
                "  enabled: false",
                "memory:",
                "  enabled: false",
                "wake:",
                '  phrase: "hey perla"',
                "  speech_threshold: 0.01",
                "  min_speech_seconds: 0.16",
                "  end_silence_seconds: 0.16",
                "conversation:",
                "  vad_enabled: false",
                "  auto_persona: false",
                "  continuous_mode: true",
                "  initial_timeout: 2.0",
                "  silence_duration: 0.16",
                "brain:",
                "  backchannels_enabled: false",
                "gateway:",
                "  voice_style_prompt: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    app = PerlaLivePTY(
        cfg,
        tmp_path,
        backend=backend,
        config_path=cfg_path,
        headless=headless,
    )
    app.hud = MagicMock()
    app.cues = MagicMock()
    app.playback = MagicMock()
    app.playback.is_playing = False
    app.kws._ready = False
    return app


def _read_pipe_available(read_fd: int, timeout: float = 0.25) -> bytes:
    """Read all currently available bytes from a non-blocking/pipe fd without hanging."""
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = max(0.0, deadline - time.monotonic())
        r, _, _ = select.select([read_fd], [], [], min(0.05, remaining))
        if not r:
            if chunks or time.monotonic() >= deadline:
                break
            continue
        data = os.read(read_fd, 4096)
        if not data:
            break
        chunks.append(data)
        # Brief drain window for follow-up write bursts (e.g. Escape + sleep + prompt)
        deadline = min(deadline, time.monotonic() + 0.05)
    return b"".join(chunks)


def _drain_queue_items(q: queue.Queue) -> list:
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


class _ControllableCapture:
    """Minimal thread-safe audio capture for real `_voice_worker` E2E tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self.is_running: bool = True
        self.drained_event = threading.Event()

    def push(self, chunks: list[np.ndarray]) -> None:
        with self._lock:
            self._chunks.extend(chunks)

    def read_chunk(self, timeout: float = 0.0) -> Optional[np.ndarray]:
        with self._lock:
            if not self._chunks:
                return None
            return self._chunks.pop(0)

    def drain(self) -> None:
        with self._lock:
            self._chunks.clear()
        self.drained_event.set()

    def drain_keep_tail(self, keep_chunks: int = 4) -> None:
        with self._lock:
            if keep_chunks <= 0:
                self._chunks.clear()
            else:
                self._chunks = self._chunks[-keep_chunks:]

    def stop(self) -> None:
        self.is_running = False

    def start(self) -> None:
        self.is_running = True

    def restart(self) -> None:
        self.is_running = True

    def is_stalled(self, max_silence_seconds: float = 5.0) -> bool:
        return False


def _speech_chunk(amp: int = 6000, samples: int = 1280) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32)
    return (np.sin(2 * np.pi * 440.0 * t / 16000.0) * amp).astype(np.int16)


def _silence_chunk(samples: int = 1280) -> np.ndarray:
    return np.zeros(samples, dtype=np.int16)


class TestMergeSupersedingQuery:
    def test_normal_merge_and_whitespace_normalization(self):
        assert (
            merge_superseding_query("  check   git\nstatus  ", "  and\tshow   diff ")
            == "check git status and show diff"
        )

    def test_duplicate_and_prefix_and_containment_suppression(self):
        assert merge_superseding_query("Explain decorators", "explain decorators") == "explain decorators"
        assert (
            merge_superseding_query("Explain decorators", "Explain decorators with async examples")
            == "Explain decorators with async examples"
        )
        assert (
            merge_superseding_query("Explain decorators.", "Explain decorators with async examples")
            == "Explain decorators with async examples"
        )
        assert (
            merge_superseding_query("Python decorators", "Please explain Python decorators in Hindi")
            == "Please explain Python decorators in Hindi"
        )

    def test_empty_inputs_and_max_chars_cap(self):
        assert merge_superseding_query("", "hello world") == "hello world"
        assert merge_superseding_query("hello world", "") == "hello world"
        merged = merge_superseding_query("alpha " * 20, "beta " * 20, max_chars=40)
        assert len(merged) <= 40
        assert merged.startswith("alpha")


class TestStandaloneBrainSupersedeE2E:
    def test_supersede_cancels_turn1_drops_late_clauses_preserves_turn2_stream_and_merges(
        self, tmp_path: Path
    ):
        app = _make_app(tmp_path, backend="auto", headless=True)
        assert app.is_standalone is True

        turn1_started = threading.Event()
        turn1_allow_finish = threading.Event()
        turn1_finished = threading.Event()
        turn2_started = threading.Event()
        turn2_allow_finish = threading.Event()
        turn2_finished = threading.Event()

        recorded_calls: list[dict] = []
        calls_lock = threading.Lock()

        class _SlowControllableBrain:
            def respond(
                self,
                prompt: str,
                *,
                on_token=None,
                on_clause=None,
                cancel_event: Optional[threading.Event] = None,
                **_kwargs,
            ):
                with calls_lock:
                    idx = len(recorded_calls) + 1
                    entry = {"idx": idx, "prompt": prompt, "cancel_event": cancel_event}
                    recorded_calls.append(entry)

                if idx == 1:
                    turn1_started.set()
                    # Wait until Turn 2 cancels us and test allows us to try emitting a stale clause
                    turn1_allow_finish.wait(timeout=5.0)
                    if on_token is not None:
                        on_token("STALE TOKEN")
                    if on_clause is not None:
                        on_clause("STALE TURN 1 CLAUSE THAT MUST BE DROPPED")
                    turn1_finished.set()
                    return SimpleNamespace(text="stale", error="")

                if idx == 2:
                    turn2_started.set()
                    turn2_allow_finish.wait(timeout=5.0)
                    if on_clause is not None:
                        on_clause("Merged answer for decorators with async examples.")
                    turn2_finished.set()
                    return SimpleNamespace(text="merged answer", error="")

                if on_clause is not None:
                    on_clause(f"Fresh reply for: {prompt}")
                return SimpleNamespace(text=f"Fresh reply for: {prompt}", error="")

        app.brain = _SlowControllableBrain()  # type: ignore[assignment]

        try:
            # 1) Turn 1 starts and blocks inside brain.respond() before emitting any clause
            app._dispatch_user_query("Explain Python decorators")
            assert turn1_started.wait(timeout=2.0)
            assert app._stream_turn_active.is_set()
            assert app._has_inflight_query() is True

            # Queue a stale item to prove supersede drains stale queued speech
            app._enqueue_speech("stale queued item")

            # 2) Turn 2 arrives BEFORE Turn 1 answers -> MUST abort Turn 1 & merge queries!
            app._dispatch_user_query("with async examples")
            assert turn2_started.wait(timeout=2.0)

            with calls_lock:
                assert len(recorded_calls) == 2
                turn1_cancel = recorded_calls[0]["cancel_event"]
                turn2_prompt = recorded_calls[1]["prompt"]
                turn2_cancel = recorded_calls[1]["cancel_event"]

            assert turn1_cancel is not None and turn1_cancel.is_set() is True
            assert turn2_cancel is not None and turn2_cancel.is_set() is False
            assert turn2_prompt == "Explain Python decorators with async examples"
            assert app.hud.update.call_args.kwargs["title"] == "Perla · Updated query..."
            assert app.playback.stop.called

            # 3) Now unblock Turn 1 WHILE Turn 2 is STILL running:
            #    Turn 1 tries to emit a late clause and runs its `finally:` block.
            turn1_allow_finish.set()
            assert turn1_finished.wait(timeout=2.0)
            time.sleep(0.05)  # Allow Turn 1's finally block to execute completely

            # Turn 1's late clause MUST be dropped, and Turn 2's _stream_turn_active MUST remain True!
            assert app._stream_turn_active.is_set() is True
            assert app._has_inflight_query() is True
            assert _drain_queue_items(app._speak_queue) == []

            # 4) Unblock Turn 2 -> emits merged answer, marks turn answered, sends __turn_end__
            turn2_allow_finish.set()
            assert turn2_finished.wait(timeout=2.0)
            deadline = time.monotonic() + 2.0
            while app._stream_turn_active.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)

            items = _drain_queue_items(app._speak_queue)
            assert ("__clause__", "Merged answer for decorators with async examples.") in items
            assert ("__turn_end__", "") in items
            assert not any("STALE TURN 1" in str(x) for x in items)
            assert app._has_inflight_query() is False

            # 5) Turn 3 arrives AFTER Turn 2 answered -> MUST NOT merge Turn 2!
            app._dispatch_user_query("Now explain generators")
            deadline = time.monotonic() + 2.0
            while len(recorded_calls) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert recorded_calls[2]["prompt"] == "Now explain generators"
        finally:
            turn1_allow_finish.set()
            turn2_allow_finish.set()
            app._stop_event.set()
            for th in list(app._worker_threads):
                th.join(timeout=2.0)

    def test_chained_three_way_supersede_merges_all_and_cancels_first_two(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="auto", headless=True)
        release = threading.Event()
        prompts: list[str] = []
        cancels: list[threading.Event] = []
        seen = [threading.Event(), threading.Event(), threading.Event()]

        class _ChainBrain:
            def respond(self, prompt: str, *, on_clause=None, cancel_event=None, **_kw):
                idx = len(prompts)
                prompts.append(prompt)
                cancels.append(cancel_event)
                if idx < len(seen):
                    seen[idx].set()
                release.wait(timeout=5.0)
                if idx == 2 and on_clause is not None:
                    on_clause("Final three-way answer.")
                return SimpleNamespace(text="ok", error="")

        app.brain = _ChainBrain()  # type: ignore[assignment]
        try:
            app._dispatch_user_query("Check python version")
            assert seen[0].wait(timeout=2.0)
            app._dispatch_user_query("and installed packages")
            assert seen[1].wait(timeout=2.0)
            app._dispatch_user_query("only outdated ones")
            assert seen[2].wait(timeout=2.0)

            assert cancels[0].is_set() is True
            assert cancels[1].is_set() is True
            assert cancels[2].is_set() is False
            assert prompts[2] == "Check python version and installed packages only outdated ones"
        finally:
            release.set()
            app._stop_event.set()
            for th in list(app._worker_threads):
                th.join(timeout=2.0)


class TestPTYModeSupersedeE2E:
    def test_pty_supersede_sends_escape_drains_tts_and_injects_merged_query(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="agy", headless=False)
        assert app.is_standalone is False

        r_fd, w_fd = os.pipe()
        app._master_fd = w_fd
        try:
            # 1) Turn 1 injected directly into real POSIX pipe
            app._dispatch_user_query("Check git status")
            first_bytes = _read_pipe_available(r_fd, timeout=0.3)
            assert first_bytes == b"Check git status\r"
            assert app._has_inflight_query() is True

            # Queue stale TTS speech before Turn 2 supersedes
            app._enqueue_speech("stale previous reply")
            assert not app._speak_queue.empty()

            # 2) Turn 2 arrives while Turn 1 is still unanswered
            app._dispatch_user_query("and show last 3 commits")
            second_bytes = _read_pipe_available(r_fd, timeout=0.5)

            # Escape (0x1b) MUST be sent first to cancel Turn 1, followed by merged query + CR
            assert second_bytes.startswith(b"\x1b")
            assert second_bytes == b"\x1bCheck git status and show last 3 commits\r"
            assert app._speak_queue.empty()
            assert app.playback.stop.called
            assert app._pty_cancel_grace_until > time.monotonic()

            # 3) Once Turn 2 is answered (_clear_inflight_query), Turn 3 MUST NOT merge or send Escape
            app._clear_inflight_query()
            assert app._has_inflight_query() is False
            app._dispatch_user_query("Run pytest now")
            third_bytes = _read_pipe_available(r_fd, timeout=0.3)
            assert third_bytes == b"Run pytest now\r"
            assert b"\x1b" not in third_bytes
        finally:
            app._master_fd = None
            os.close(r_fd)
            os.close(w_fd)

    def test_windows_conpty_supersede_sends_escape_and_merged_query(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="agy", headless=False)
        writes: list[str] = []

        class _FakeWinPTY:
            def isalive(self) -> bool:
                return True

            def write(self, data: str) -> None:
                writes.append(data)

        app._win_pty = _FakeWinPTY()
        app._dispatch_user_query("List docker containers")
        assert writes == ["List docker containers", "\r"]

        writes.clear()
        app._dispatch_user_query("including stopped ones")
        assert writes == ["\x1b", "List docker containers including stopped ones", "\r"]

    def test_transcript_watcher_suppresses_aborted_partial_in_grace_and_clears_on_new_user_input(
        self, tmp_path: Path
    ):
        app = _make_app(tmp_path, backend="agy", headless=False)
        transcript = tmp_path / "transcript.jsonl"
        transcript.write_text("", encoding="utf-8")
        app._transcript_path = transcript

        r_fd, w_fd = os.pipe()
        app._master_fd = w_fd

        watcher_thread = threading.Thread(target=app._transcript_watcher, daemon=True)
        watcher_thread.start()
        try:
            time.sleep(0.05)

            # Turn 1 + Turn 2 supersede -> sets _pty_cancel_grace_until (~0.6s)
            app._dispatch_user_query("Explain Kubernetes pods")
            app._dispatch_user_query("in one short sentence")
            _ = _read_pipe_available(r_fd, timeout=0.3)
            assert app._has_inflight_query() is True

            # Extend grace slightly for deterministic watcher poll timing
            with app._inflight_lock:
                app._pty_cancel_grace_until = time.monotonic() + 2.0

            # 1) Stale aborted PLANNER_RESPONSE emitted BEFORE new USER_INPUT -> MUST be ignored!
            with open(transcript, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"type": "PLANNER_RESPONSE", "content": "Aborted partial turn 1 reply"}
                    )
                    + "\n"
                )
            time.sleep(0.35)
            assert _drain_queue_items(app._speak_queue) == []
            assert app._has_inflight_query() is True

            # 2) New local USER_INPUT arrives -> clears grace immediately, then real PLANNER_RESPONSE speaks & clears inflight!
            with open(transcript, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "USER_INPUT",
                            "content": "Explain Kubernetes pods in one short sentence",
                        }
                    )
                    + "\n"
                )
                f.write(
                    json.dumps(
                        {
                            "type": "PLANNER_RESPONSE",
                            "content": "A pod is the smallest deployable unit in Kubernetes.",
                        }
                    )
                    + "\n"
                )

            deadline = time.monotonic() + 2.0
            spoken: list[str] = []
            while not spoken and time.monotonic() < deadline:
                spoken.extend(str(x) for x in _drain_queue_items(app._speak_queue))
                if not spoken:
                    time.sleep(0.05)

            assert spoken == ["A pod is the smallest deployable unit in Kubernetes."]
            assert app._has_inflight_query() is False

            # 3) Next Turn 3 MUST NOT merge Turn 2 or send Escape!
            app._dispatch_user_query("What is a service?")
            turn3_bytes = _read_pipe_available(r_fd, timeout=0.3)
            assert turn3_bytes == b"What is a service?\r"
            assert b"\x1b" not in turn3_bytes
        finally:
            app._stop_event.set()
            watcher_thread.join(timeout=2.0)
            app._master_fd = None
            os.close(r_fd)
            os.close(w_fd)


class TestStateClearingAndWindowExpiry:
    def test_mute_clears_inflight_query(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="agy", headless=False)
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        app._dispatch_user_query("Old pre-mute question")
        assert app._has_inflight_query() is True

        app.toggle_mute(True)
        assert app._has_inflight_query() is False

        app.toggle_mute(False)
        app._dispatch_user_query("Fresh post-unmute question")
        assert injected[-1] == "Fresh post-unmute question"

    def test_emergency_stop_clears_inflight_query(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="agy", headless=False)
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        app._dispatch_user_query("Stopped question")
        assert app._has_inflight_query() is True

        app.trigger_stop_now()
        assert app._has_inflight_query() is False

        app._dispatch_user_query("New question after stop")
        assert injected[-1] == "New question after stop"

    def test_sleep_command_clears_inflight_query(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="agy", headless=False)
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        app._dispatch_user_query("Question before sleep")
        assert app._has_inflight_query() is True

        assert app._handle_quick_command("go to sleep") is True
        assert app._has_inflight_query() is False

        app._dispatch_user_query("Question after waking up")
        assert injected[-1] == "Question after waking up"

    def test_window_expiry_over_20s_does_not_merge_or_send_escape(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="agy", headless=False)
        r_fd, w_fd = os.pipe()
        app._master_fd = w_fd
        try:
            app._dispatch_user_query("Old stale question")
            assert _read_pipe_available(r_fd, timeout=0.3) == b"Old stale question\r"

            # Simulate >20s elapsed without answer
            with app._inflight_lock:
                app._inflight_ts = time.monotonic() - 25.0

            assert app._has_inflight_query() is False
            app._dispatch_user_query("Brand new question")
            new_bytes = _read_pipe_available(r_fd, timeout=0.3)
            assert new_bytes == b"Brand new question\r"
            assert b"\x1b" not in new_bytes
        finally:
            app._master_fd = None
            os.close(r_fd)
            os.close(w_fd)


class TestVoiceWorkerInflightContinuationE2E:
    def test_ptt_while_standalone_turn1_inflight_preserves_and_merges_query(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="auto", headless=True)
        capture = _ControllableCapture()
        app.capture = capture  # type: ignore[assignment]

        turn1_started = threading.Event()
        turn2_done = threading.Event()
        prompts: list[str] = []
        cancels: list[threading.Event] = []

        class _Brain:
            def respond(self, prompt: str, *, on_clause=None, cancel_event=None, **_kw):
                prompts.append(prompt)
                cancels.append(cancel_event)
                if len(prompts) == 1:
                    turn1_started.set()
                    cancel_event.wait(timeout=5.0)
                    return SimpleNamespace(text="", error="")
                if on_clause is not None:
                    on_clause("Done merged PTT reply.")
                turn2_done.set()
                return SimpleNamespace(text="Done", error="")

        app.brain = _Brain()  # type: ignore[assignment]
        app.stt = SimpleNamespace(transcribe=lambda audio, sample_rate=16000, **_kw: "with code examples")

        vt = threading.Thread(target=app._voice_worker, daemon=True)
        vt.start()
        try:
            # Start Turn 1 in-flight
            app._dispatch_user_query("Explain decorators")
            assert turn1_started.wait(timeout=2.0)

            # Press PTT (⌥Space) while Turn 1 is still processing -> cancels Turn 1 WITHOUT wiping _inflight_query
            capture.drained_event.clear()
            app.trigger_push_to_talk()
            assert capture.drained_event.wait(timeout=2.0)
            capture.push([_speech_chunk()] * 4 + [_silence_chunk()] * 15)

            assert turn2_done.wait(timeout=3.0)
            assert cancels[0].is_set() is True
            assert prompts == ["Explain decorators", "Explain decorators with code examples"]
        finally:
            app._stop_event.set()
            vt.join(timeout=2.0)
            for th in list(app._worker_threads):
                th.join(timeout=2.0)

    def test_speaking_after_short_pause_without_wake_phrase_supersedes_inflight_query(
        self, tmp_path: Path
    ):
        app = _make_app(tmp_path, backend="agy", headless=False)
        capture = _ControllableCapture()
        app.capture = capture  # type: ignore[assignment]

        injected: list[str] = []
        injected_second = threading.Event()

        def _capture_inject(text: str) -> None:
            injected.append(text)
            if len(injected) >= 2:
                injected_second.set()

        app._inject_prompt = _capture_inject  # type: ignore[method-assign]

        utterances = iter(["in simple Hinglish", "random ambient chatter"])
        app.stt = SimpleNamespace(
            transcribe=lambda audio, sample_rate=16000, **_kw: next(utterances, "")
        )

        vt = threading.Thread(target=app._voice_worker, daemon=True)
        vt.start()
        try:
            # 1) Turn 1 is in-flight & unanswered
            app._dispatch_user_query("Explain Python decorators")
            assert injected == ["Explain Python decorators"]
            assert app._has_inflight_query() is True

            # 2) User speaks a continuation WITHOUT repeating "Hey Perla" while Turn 1 is still in-flight
            capture.push([_speech_chunk()] * 5 + [_silence_chunk()] * 4)
            assert injected_second.wait(timeout=3.0)
            assert injected[-1] == "Explain Python decorators in simple Hinglish"

            # 3) Once answered, non-wake speech in standby MUST still be dropped normally
            app._clear_inflight_query()
            capture.push([_speech_chunk()] * 5 + [_silence_chunk()] * 4)
            time.sleep(0.35)
            assert len(injected) == 2
        finally:
            app._stop_event.set()
            vt.join(timeout=2.0)

    def test_kws_mode_inflight_continuation_without_wake_phrase_merges(self, tmp_path: Path):
        app = _make_app(tmp_path, backend="agy", headless=False)
        capture = _ControllableCapture()
        app.capture = capture  # type: ignore[assignment]

        # Simulate active KWS detector that does NOT trigger on the continuation phrase
        app.kws = SimpleNamespace(
            is_ready=True,
            active_engine="stub",
            process_frame_detailed=lambda _chunk: SimpleNamespace(
                triggered=False, action="wake", keyword="", score=0.0
            ),
            reset=lambda: None,
        )  # type: ignore[assignment]

        injected: list[str] = []
        injected_second = threading.Event()

        def _capture_inject(text: str) -> None:
            injected.append(text)
            if len(injected) >= 2:
                injected_second.set()

        app._inject_prompt = _capture_inject  # type: ignore[method-assign]
        app.stt = SimpleNamespace(
            transcribe=lambda audio, sample_rate=16000, **_kw: "with error handling"
        )

        vt = threading.Thread(target=app._voice_worker, daemon=True)
        vt.start()
        try:
            app._dispatch_user_query("Write a Python HTTP client")
            assert injected == ["Write a Python HTTP client"]

            # User speaks continuation without repeating "Hey Perla" while KWS is active
            capture.push([_speech_chunk()] * 5 + [_silence_chunk()] * 15)
            assert injected_second.wait(timeout=3.0)
            assert injected[-1] == "Write a Python HTTP client with error handling"
        finally:
            app._stop_event.set()
            vt.join(timeout=2.0)
