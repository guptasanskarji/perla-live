"""Regression tests for wake isolation (proactive speech) and complete listening / safe supersede."""

from __future__ import annotations

import os
import select
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.config import load_config
from perla.live_pty import (
    PerlaLivePTY,
    _QueuedSpeech,
    _SpeechItem,
    compute_inflight_silence_duration,
    is_inflight_cancel_or_sleep,
    is_substantive_supersede,
)
from perla.proactive import SPEAK as PROACTIVE_SPEAK
from perla.proactive import ProactiveNotification
from perla.stt.endpointing import (
    classify_linguistic_turn_cue,
    compute_adaptive_silence_timeout,
)
from perla.stt.smart_turn import SmartTurnDetector


def _make_app(
    tmp_path: Path,
    *,
    backend: str = "agy",
    headless: bool = False,
    silence_duration: float = 1.25,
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
                "gateway:",
                "  voice_style_prompt: false",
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
                f"  silence_duration: {silence_duration}",
                "  follow_up_timeout: 15.0",
                "tts:",
                "  fallback_to_macos_say: false",
                "brain:",
                "  backchannels_enabled: false",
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
        deadline = min(deadline, time.monotonic() + 0.05)
    return b"".join(chunks)


def _speech_chunk(amp: int = 6000, samples: int = 1280) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32)
    return (np.sin(2 * np.pi * 440.0 * t / 16000.0) * amp).astype(np.int16)


def _silence_chunk(samples: int = 1280) -> np.ndarray:
    return np.zeros(samples, dtype=np.int16)


class _ControllableCapture:
    """Thread-safe audio capture for real `_voice_worker` E2E tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self.is_running: bool = True
        self.using_hardware_aec: bool = True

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


class _InMemoryStreamingTTS:
    """Zero-network streaming TTS returning real float32 PCM chunks."""

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def synthesize_stream(self, text: str):
        self.spoken.append(text)
        yield np.ones(800, dtype=np.float32) * 0.1, 24000


class _RecordingPlayback:
    """Deterministic in-memory playback driver with real on_audio_start callback."""

    def __init__(self, *, interrupt_on_play: Optional[threading.Event] = None) -> None:
        self.is_playing = False
        self.played_frames = 0
        self._interrupt_on_play = interrupt_on_play

    def play_pcm_stream(
        self,
        chunk_iter,
        sample_rate: int = 24000,
        on_level=None,
        cancel_event: Optional[threading.Event] = None,
        on_audio_start=None,
    ) -> bool:
        self.is_playing = True
        try:
            for samples, _sr in chunk_iter:
                if on_audio_start is not None:
                    on_audio_start()
                self.played_frames += int(np.asarray(samples).size)
                if self._interrupt_on_play is not None:
                    self._interrupt_on_play.set()
                    return False
                if cancel_event is not None and cancel_event.is_set():
                    return False
            return True
        finally:
            self.is_playing = False

    def stop(self) -> None:
        self.is_playing = False


# =====================================================================
# Fix 1: Proactive / Background Speech Must NEVER Wake Perla
# =====================================================================


class TestSpeechItemAndProactiveNoWake:
    def test_speech_item_is_backwards_compatible_str_subclass(self):
        assert _SpeechItem is _QueuedSpeech

        default_item = _SpeechItem("New Delhi: 26°C, Clear sky")
        assert isinstance(default_item, str)
        assert "26°C" in default_item
        assert default_item == "New Delhi: 26°C, Clear sky"
        assert default_item.strip().startswith("New Delhi")
        assert default_item.follow_up is True
        assert default_item.record_latency is False

        bg_item = _SpeechItem("Heads up: 5 minute mein meeting hai.", record_latency=False, follow_up=False)
        assert isinstance(bg_item, str)
        assert "meeting" in bg_item
        assert bg_item.follow_up is False
        assert bg_item.record_latency is False

    def test_proactive_notifications_and_timer_do_not_wake_follow_up_and_return_idle(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path)
        _real_sleep = time.sleep
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        tts = _InMemoryStreamingTTS()
        playback = _RecordingPlayback()
        app.tts = tts
        app.playback = playback  # type: ignore[assignment]
        app.capture = _ControllableCapture()  # type: ignore[assignment]

        try:
            # 1) Proactive notifications (pre_meeting, break_coach, morning_briefing, follow_up)
            for kind, title, msg in (
                ("pre_meeting", "Perla · Upcoming Event", "Heads up: 5 minute mein standup hai."),
                ("break_coach", "Perla · Break Coach", "90 minute ho gaye, chhota break le lo."),
                ("morning_briefing", "Perla · Morning Briefing", "Good morning! Aaj 2 meetings hain."),
                ("follow_up", "Perla · Follow-Up", "Follow-up reminder: send invoice."),
            ):
                app._follow_up_event.clear()
                app.hud.update.reset_mock()

                note = ProactiveNotification(
                    kind=kind,
                    title=title,
                    message=msg,
                    delivery=PROACTIVE_SPEAK,
                )
                app._on_proactive_notification(note)
                queued = app._speak_queue.get_nowait()
                assert isinstance(queued, str)
                assert msg in queued
                assert queued.follow_up is False

                # Speak via real _speak_text(..., allow_follow_up=queued.follow_up)
                app._speak_text(
                    str(queued),
                    record_latency=queued.record_latency,
                    allow_follow_up=queued.follow_up,
                )
                assert app._follow_up_event.is_set() is False, f"{kind} must NEVER wake Perla!"
                last_hud = app.hud.update.call_args.kwargs
                assert last_hud["state"] == "idle"
                assert "Ready" in last_hud["title"]

            # 2) Background timer fired -> also follow_up=False and returns HUD to idle
            app._follow_up_event.clear()
            app.hud.update.reset_mock()
            app._on_timer_fired("Perla · Timer Done", "Tea timer khatam ho gaya!")
            timer_item = app._speak_queue.get_nowait()
            assert isinstance(timer_item, str)
            assert "Tea timer" in timer_item
            assert timer_item.follow_up is False

            # Run through real _speaker_worker thread end-to-end
            frames_before = playback.played_frames
            app._speak_queue.put(timer_item)
            worker = threading.Thread(target=app._speaker_worker, daemon=True)
            worker.start()
            try:
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    last_hud = app.hud.update.call_args.kwargs if app.hud.update.call_args else {}
                    if (
                        playback.played_frames > frames_before
                        and app._speak_queue.empty()
                        and not app._is_speaking.is_set()
                        and last_hud.get("state") == "idle"
                    ):
                        break
                    _real_sleep(0.01)
                assert playback.played_frames > frames_before
                assert app._follow_up_event.is_set() is False
                assert app.hud.update.call_args.kwargs["state"] == "idle"
            finally:
                app._stop_event.set()
                worker.join(timeout=2.0)
        finally:
            app.notes_timers.shutdown()

    def test_barge_in_during_proactive_announcement_does_not_phantom_wake_perla(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        app.tts = _InMemoryStreamingTTS()
        # Simulate ambient noise triggering _barge_in_event mid-proactive speech
        app.playback = _RecordingPlayback(interrupt_on_play=app._barge_in_event)  # type: ignore[assignment]
        app.capture = _ControllableCapture()  # type: ignore[assignment]
        app._barge_in_audio = [_speech_chunk()]

        try:
            app._speak_text(
                "Heads up: 5 minute mein tumhara event hai.",
                record_latency=False,
                allow_follow_up=False,
            )
            assert app._follow_up_event.is_set() is False
            assert app._barge_in_audio is None
            assert app.hud.update.call_args.kwargs["state"] == "idle"
        finally:
            app.notes_timers.shutdown()

    def test_normal_user_conversation_reply_still_arms_follow_up(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path)
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
        monkeypatch.setattr("perla.live_pty.time.sleep", lambda _s: None)

        app.tts = _InMemoryStreamingTTS()
        app.playback = _RecordingPlayback()  # type: ignore[assignment]
        app.capture = _ControllableCapture()  # type: ignore[assignment]

        try:
            app._enqueue_speech("Should I run the tests now?", record_latency=True)
            item = app._speak_queue.get_nowait()
            assert item.follow_up is True

            app._speak_text(str(item), record_latency=item.record_latency, allow_follow_up=item.follow_up)
            assert app._follow_up_event.is_set() is True
            assert app.hud.update.call_args.kwargs["state"] == "listening"
        finally:
            app.notes_timers.shutdown()


# =====================================================================
# Fix 2: Complete Listening — Continuation Patience & Substantive Supersede
# =====================================================================


class TestSubstantiveSupersedeAndSmartTurnContinuation:
    def test_is_substantive_supersede_drops_filler_and_allows_real_continuations(self):
        # Pure filler / backchannels / hesitation fragments -> rejected
        for noise in (
            "",
            "   ",
            "...",
            "Yeah.",
            "Yes.",
            "Hey.",
            "Hi.",
            "Uh.",
            "Um.",
            "Hmm.",
            "Ok.",
            "Okay.",
            "Oh.",
            "Haan.",
            "Yeah okay.",
            "Uh hmm.",
            "Hey listen.",
            "I mean to say.",
            "first listen me.",
            "Listen people.",
            "Ek second.",
            "Hold on.",
            "Wait a second.",
            "People.",
        ):
            assert is_substantive_supersede(noise) is False, f"Should reject filler: {noise!r}"

        # Real substantive continuations -> accepted
        for real in (
            "also add tests",
            "also check tests",
            "no make it brief",
            "in python",
            "I mean in Python not JS",
            "sirf slot 7 ke liye",
            "with async examples",
            "fix the login timeout bug instead",
        ):
            assert is_substantive_supersede(real) is True, f"Should accept continuation: {real!r}"

    def test_smart_turn_and_endpointing_hold_on_incomplete_english_and_hinglish(self, tmp_path: Path):
        det_prosody = SmartTurnDetector(enabled=True, model_path=None, threshold=0.55)
        # Falling declarative-like audio to prove linguistic continuation overrides prosody/punctuation
        t = np.arange(int(0.8 * 16000), dtype=np.float32) / 16000.0
        audio = (0.25 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32)

        incomplete_phrases = (
            "I mean",
            "I mean to say.",
            "first listen me.",
            "first listen",
            "Listen people.",
            "Listen.",
            "ek second",
            "matlab",
            "aur",
            "toh",
            "lekin",
            "par",
            "ki",
            "so",
            "and",
            "but",
            "actually",
            "like",
            "uh",
            "um",
            "Wait let me think,",
            "So basically...",
        )
        for phrase in incomplete_phrases:
            assert classify_linguistic_turn_cue(phrase, speech_duration=1.5) == "continuation", (
                f"Expected continuation cue for {phrase!r}"
            )
            timeout = compute_adaptive_silence_timeout(
                phrase, speech_duration=1.5, base_short=0.80, base_long=1.25
            )
            assert timeout >= 1.55, f"Expected extended timeout for {phrase!r}, got {timeout}"

            dec = det_prosody.predict(
                audio,
                partial_text=phrase,
                speech_duration=1.5,
                silence_elapsed=0.30,
                base_short=0.80,
                base_long=1.25,
            )
            assert dec.is_complete is False, f"Prosody SmartTurn cut off {phrase!r}: {dec}"
            assert dec.recommended_silence_s >= 1.55

        # ONNX path also honors linguistic continuation veto even when acoustic score is high
        model_file = tmp_path / "smart-turn.onnx"
        model_file.write_bytes(b"fake-onnx")

        class _HighProbONNX:
            def get_inputs(self):
                return [types.SimpleNamespace(name="input_features", shape=[1, 80, 800])]

            def run(self, _out, _feed):
                return [np.array([[0.95]], dtype=np.float32)]

        det_onnx = SmartTurnDetector(
            model_path=model_file,
            threshold=0.55,
            session_factory=lambda _p: _HighProbONNX(),
        )
        dec_onnx = det_onnx.predict(
            audio,
            partial_text="I mean to say.",
            speech_duration=1.5,
            silence_elapsed=0.30,
            base_short=0.80,
            base_long=1.25,
        )
        assert dec_onnx.source == "smart_turn_onnx"
        assert dec_onnx.is_complete is False
        assert dec_onnx.recommended_silence_s >= 1.55

    def test_patient_inflight_record_utterance_waits_full_patient_window(self, tmp_path: Path):
        assert compute_inflight_silence_duration(1.25) == pytest.approx(1.8)
        assert compute_inflight_silence_duration(2.2) == pytest.approx(2.2)
        assert compute_inflight_silence_duration(0.16) == pytest.approx(0.16)

        app = _make_app(tmp_path, silence_duration=1.25)
        try:
            patient_silence = compute_inflight_silence_duration(app.config.conversation.silence_duration)
            assert patient_silence >= 1.8

            # Speech (3 chunks) -> 1.12s mid-thought pause (14 silent chunks) -> continuation speech (3 chunks) -> 2.4s silence (30 chunks)
            chunks = (
                [_speech_chunk()] * 3
                + [_silence_chunk()] * 14
                + [_speech_chunk()] * 3
                + [_silence_chunk()] * 30
            )
            idx = {"n": 0}

            def _read_chunk(timeout=0.0):
                if idx["n"] >= len(chunks):
                    return None
                c = chunks[idx["n"]]
                idx["n"] += 1
                return c

            app.capture.read_chunk = _read_chunk  # type: ignore[method-assign]
            audio = app._record_utterance(
                wait_timeout=patient_silence,
                silence_duration=patient_silence,
                patient_mode=True,
            )
            assert audio is not None
            # MUST NOT have cut off during the 1.12s mid-thought pause (chunk 17)!
            # Must have captured BOTH speech bursts + at least 23 trailing silent chunks (~1.84s).
            assert idx["n"] >= 3 + 14 + 3 + 23
        finally:
            app.notes_timers.shutdown()


# =====================================================================
# Fix 2 + Bonus Fix: Runaway Supersede Prevention, Cap & "Go to sleep"
# =====================================================================


class TestRunawaySupersedeAndInflightSleep:
    def test_filler_fragments_during_inflight_never_abort_or_emit_supersede(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path, backend="agy", headless=False)
        events: list[str] = []
        monkeypatch.setattr(
            "perla.live_pty.log_event",
            lambda name, **kw: events.append(name),
        )

        r_fd, w_fd = os.pipe()
        app._master_fd = w_fd
        try:
            app._dispatch_user_query("Fix that issue.")
            assert _read_pipe_available(r_fd, timeout=0.3) == b"Fix that issue.\r"
            assert app._has_inflight_query() is True

            # Replay the exact real-world filler spam sequence from live events.jsonl!
            for fragment in (
                "I mean to say.",
                "Yeah.",
                "first listen me.",
                "Listen people.",
                "Hey.",
                "Hmm.",
                "...",
            ):
                app._dispatch_user_query(fragment)

            # ZERO Escape bytes sent, ZERO re-prompts, ZERO query_superseded events!
            assert _read_pipe_available(r_fd, timeout=0.15) == b""
            assert "query_superseded" not in events
            assert app._has_inflight_query() is True
            assert app._inflight_query == "Fix that issue."
        finally:
            app._master_fd = None
            os.close(r_fd)
            os.close(w_fd)
            app.notes_timers.shutdown()

    def test_go_to_sleep_during_inflight_cancels_turn_and_never_merges_pty_and_brain(
        self, tmp_path: Path
    ):
        # 1) Pure helper checks
        assert is_inflight_cancel_or_sleep("Go to sleep.") is True
        assert is_inflight_cancel_or_sleep("... What do you want to do? Go to sleep.") is True
        assert is_inflight_cancel_or_sleep("So jao.") is True
        assert is_inflight_cancel_or_sleep("Cancel.") is True
        assert is_inflight_cancel_or_sleep("Stop.") is True
        assert is_inflight_cancel_or_sleep("also add unit tests") is False

        # 2) PTY mode: "Go to sleep." while in-flight cancels PTY with Escape, clears inflight, NEVER merges!
        pty_dir = tmp_path / "pty"
        pty_dir.mkdir(exist_ok=True)
        app_pty = _make_app(pty_dir, backend="agy", headless=False)
        r_fd, w_fd = os.pipe()
        app_pty._master_fd = w_fd
        try:
            app_pty._dispatch_user_query("What do you want to do?")
            assert _read_pipe_available(r_fd, timeout=0.3) == b"What do you want to do?\r"
            assert app_pty._has_inflight_query() is True

            app_pty._dispatch_user_query("Go to sleep.")
            after = _read_pipe_available(r_fd, timeout=0.3)
            # Only Escape (0x1b) sent to abort active generation — NO merged prompt!
            assert after == b"\x1b"
            assert b"Go to sleep" not in after
            assert app_pty._has_inflight_query() is False
            assert app_pty._follow_up_event.is_set() is False
            assert app_pty.hud.update.call_args.kwargs["state"] == "idle"
        finally:
            app_pty._master_fd = None
            os.close(r_fd)
            os.close(w_fd)
            app_pty.notes_timers.shutdown()

        # 3) Voice worker E2E (StandaloneBrain): saying "Go to sleep." cancels turn1 and does NOT call turn2!
        brain_dir = tmp_path / "brain"
        brain_dir.mkdir(exist_ok=True)
        app_b = _make_app(brain_dir, backend="auto", headless=True, silence_duration=0.16)
        capture = _ControllableCapture()
        app_b.capture = capture  # type: ignore[assignment]

        turn1_started = threading.Event()
        turn1_cancelled = threading.Event()
        prompts: list[str] = []

        class _SlowBrain:
            def respond(self, prompt: str, *, cancel_event=None, **_kw):
                prompts.append(prompt)
                turn1_started.set()
                if cancel_event is not None and cancel_event.wait(timeout=3.0):
                    turn1_cancelled.set()
                return SimpleNamespace(text="", error="")

        app_b.brain = _SlowBrain()  # type: ignore[assignment]
        app_b.stt = SimpleNamespace(
            transcribe=lambda audio, sample_rate=16000, **_kw: "What do you want to do? Go to sleep."
        )

        vt = threading.Thread(target=app_b._voice_worker, daemon=True)
        vt.start()
        try:
            app_b._dispatch_user_query("Explain Python async")
            assert turn1_started.wait(timeout=2.0)
            assert app_b._has_inflight_query() is True

            # User says "Go to sleep." while query is in-flight
            capture.push([_speech_chunk()] * 5 + [_silence_chunk()] * 4)
            assert turn1_cancelled.wait(timeout=3.0), "In-flight brain turn was NOT cancelled by Go to sleep!"
            deadline = time.monotonic() + 2.0
            while app_b._has_inflight_query() and time.monotonic() < deadline:
                time.sleep(0.01)

            assert app_b._has_inflight_query() is False
            assert app_b._follow_up_event.is_set() is False
            assert prompts == ["Explain Python async"]
            assert not any("sleep" in p.lower() for p in prompts)
        finally:
            app_b._stop_event.set()
            vt.join(timeout=2.0)
            for th in list(app_b._worker_threads):
                th.join(timeout=2.0)
            app_b.notes_timers.shutdown()

    def test_consecutive_supersede_hard_cap_prevents_infinite_cascade(
        self, tmp_path: Path, monkeypatch
    ):
        app = _make_app(tmp_path, backend="agy", headless=False)
        events: list[str] = []
        monkeypatch.setattr(
            "perla.live_pty.log_event",
            lambda name, **kw: events.append(name),
        )
        r_fd, w_fd = os.pipe()
        app._master_fd = w_fd
        try:
            app._dispatch_user_query("Check the logs")
            assert _read_pipe_available(r_fd, timeout=0.3) == b"Check the logs\r"

            # Up to 3 consecutive substantive supersedes allowed
            for extra in ("for auth service", "from last hour", "only errors"):
                app._dispatch_user_query(extra)
                data = _read_pipe_available(r_fd, timeout=0.3)
                assert data.startswith(b"\x1b")

            assert events.count("query_superseded") == 3

            # 4th consecutive automatic supersede MUST be capped & ignored!
            app._dispatch_user_query("random TV chatter sentence here")
            assert _read_pipe_available(r_fd, timeout=0.15) == b""
            assert events.count("query_superseded") == 3
            assert "query_supersede_capped" in events

            # Even AFTER cap is reached, saying "Go to sleep." STILL cancels & sleeps immediately!
            app._dispatch_user_query("Go to sleep.")
            assert _read_pipe_available(r_fd, timeout=0.3) == b"\x1b"
            assert app._has_inflight_query() is False
        finally:
            app._master_fd = None
            os.close(r_fd)
            os.close(w_fd)
            app.notes_timers.shutdown()
