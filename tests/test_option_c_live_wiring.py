"""Option C Part 4 tests: FastAgyVoiceBrain wiring, Universal Guided Teacher routing,
gapless Qwen3-TTS idle-window prefetch, mid-conversation owner voiceprint grace,
Study watcher hook, turn observability, and clean runtime shutdown.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

import perla.brain as perla_brain
import perla.ui as perla_ui
from perla.audio.voiceprint import VoiceprintResult
from perla.brain import FastAgyVoiceBrain, FastVoiceResult, classify_voice_turn_route
from perla.config import load_config
from perla.live_pty import PerlaLivePTY, _is_external_guided_tour_active
from perla.ui import (
    UIElementCandidate,
    UniversalLessonPlan,
    check_explicit_teaching_privacy,
    discover_live_ui_elements,
    is_visual_teaching_request,
    plan_universal_lesson,
)
from perla.ui.guided_tour import GuidedStep, GuidedTeachingRunner


def _make_live_app(tmp_path: Path, *, backend: str = "agy", headless: bool = False) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "ui": {"enabled": False},
                "conversation": {
                    "vad_enabled": False,
                    "auto_persona": False,
                    "continuous_mode": False,
                },
                "memory": {"enabled": False, "auto_inject": False},
                "mentor": {"enabled": False},
                "orchestrator": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_path))
    app = PerlaLivePTY(cfg, tmp_path, backend=backend, config_path=cfg_path, headless=headless)
    app.playback = MagicMock()
    app.playback.is_playing = False
    app.hud = MagicMock()
    app.capture = MagicMock()
    app.capture.using_hardware_aec = True
    app.stt = MagicMock(spec=["transcribe"])
    return app


def _drain_speak_queue(app: PerlaLivePTY) -> list[object]:
    items: list[object] = []
    while not app._speak_queue.empty():
        items.append(app._speak_queue.get_nowait())
    return items


# ---------------------------------------------------------------------------
# 1. Public Exports
# ---------------------------------------------------------------------------


def test_ui_and_brain_package_exports() -> None:
    assert perla_ui.is_visual_teaching_request is is_visual_teaching_request
    assert perla_ui.check_explicit_teaching_privacy is check_explicit_teaching_privacy
    assert perla_ui.UIElementCandidate is UIElementCandidate
    assert perla_ui.UniversalLessonPlan is UniversalLessonPlan
    assert perla_ui.discover_live_ui_elements is discover_live_ui_elements
    assert perla_ui.plan_universal_lesson is plan_universal_lesson

    assert perla_brain.FastAgyVoiceBrain is FastAgyVoiceBrain
    assert perla_brain.FastVoiceResult is FastVoiceResult
    assert perla_brain.classify_voice_turn_route is classify_voice_turn_route


# ---------------------------------------------------------------------------
# 2. FastAgyVoiceBrain Routing, Streaming Clauses, Fallback & Deep Coding Lane
# ---------------------------------------------------------------------------


def test_init_does_not_spawn_fast_voice_brain_lazily(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        assert app._fast_voice_brain is None
        assert app._fast_voice_enabled is True
        assert app._universal_teach_enabled is True
    finally:
        app.dictation.close()


def test_dispatch_fast_voice_streams_clauses_without_calling_pty_and_logs_summary(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]

        calls: list[dict[str, object]] = []
        seen_stream_active = {"during": False}

        class _FakeFastBrain:
            def stream_turn(
                self,
                prompt_text: str,
                *,
                voice_mode: str = "normal",
                on_clause=None,
                cancel_event=None,
            ) -> FastVoiceResult:
                seen_stream_active["during"] = app._stream_turn_active.is_set()
                calls.append(
                    {
                        "prompt_text": prompt_text,
                        "voice_mode": voice_mode,
                        "cancel_event": cancel_event,
                    }
                )
                assert cancel_event is not None and cancel_event.is_set() is False
                if on_clause is not None:
                    on_clause("Bilkul! Redis ek ultra-fast in-memory store hai.")
                    on_clause("Caching aur session state ke liye best rehta hai.")
                return FastVoiceResult(
                    text=(
                        "Bilkul! Redis ek ultra-fast in-memory store hai. "
                        "Caching aur session state ke liye best rehta hai."
                    ),
                    ok=True,
                    fallback_to_pty=False,
                    clauses_emitted=2,
                    first_delta_ms=145.0,
                    total_ms=420.0,
                )

            def close(self) -> None:
                pass

        app._fast_voice_brain = _FakeFastBrain()

        with caplog.at_level(logging.INFO, logger="perla_live"):
            app._dispatch_user_query("Redis kya hota hai simple Hinglish mein batao?", stt_ms=180.0)
            assert app._fast_voice_thread is not None
            app._fast_voice_thread.join(timeout=2.0)
            assert not app._fast_voice_thread.is_alive()

        assert seen_stream_active["during"] is True
        assert app._stream_turn_active.is_set() is False
        assert pty_injected == []
        assert len(calls) == 1
        assert calls[0]["voice_mode"] == "normal"

        queued = _drain_speak_queue(app)
        assert queued == [
            ("__clause__", "Bilkul! Redis ek ultra-fast in-memory store hai."),
            ("__clause__", "Caching aur session state ke liye best rehta hai."),
            ("__turn_end__", ""),
        ]
        assert "Redis ek ultra-fast" in app._last_written_reply
        app.hud.update.assert_called()

        summary_msgs = [r.getMessage() for r in caplog.records if "turn_summary" in r.getMessage()]
        assert any("route=fast_voice" in m and "stt_ms=180" in m and "llm_ms=145" in m for m in summary_msgs)
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_dispatch_fast_voice_is_nonblocking_tracks_stream_turn_active_and_honours_brain_cancel(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]

        started = threading.Event()
        cancelled_observed = threading.Event()
        worker_tid: dict[str, int] = {}

        class _BlockingFastBrain:
            def stream_turn(
                self,
                prompt_text: str,
                *,
                voice_mode: str = "normal",
                on_clause=None,
                cancel_event=None,
            ) -> FastVoiceResult:
                del prompt_text, voice_mode, on_clause
                worker_tid["id"] = threading.get_ident()
                started.set()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled_observed.set()
                        return FastVoiceResult(text="", ok=False, cancelled=True, fallback_to_pty=False)
                    time.sleep(0.01)
                return FastVoiceResult(text="timeout", ok=True)

            def close(self) -> None:
                pass

        app._fast_voice_brain = _BlockingFastBrain()

        t0 = time.monotonic()
        app._dispatch_user_query("Explain consistent hashing in Hinglish")
        dispatch_elapsed = time.monotonic() - t0

        # Non-blocking: _dispatch_user_query returns immediately while worker runs in background
        assert dispatch_elapsed < 0.3
        assert started.wait(timeout=1.0)
        assert worker_tid["id"] != threading.get_ident()
        assert app._stream_turn_active.is_set() is True

        # Setting _brain_cancel_event cancels stream_turn promptly and clears _stream_turn_active
        app._brain_cancel_event.set()
        assert cancelled_observed.wait(timeout=1.0)
        assert app._fast_voice_thread is not None
        app._fast_voice_thread.join(timeout=1.5)
        assert not app._fast_voice_thread.is_alive()
        assert app._stream_turn_active.is_set() is False
        assert pty_injected == []
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_dispatch_fast_voice_partial_clause_error_emits_turn_end_and_never_falls_back_to_pty(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]

        class _PartialErrorFastBrain:
            def stream_turn(
                self,
                prompt_text: str,
                *,
                voice_mode: str = "normal",
                on_clause=None,
                cancel_event=None,
            ) -> FastVoiceResult:
                del prompt_text, voice_mode, cancel_event
                if on_clause is not None:
                    on_clause("Pehla clause already bol diya gaya.")
                return FastVoiceResult(
                    text="Pehla clause already bol diya gaya.",
                    ok=False,
                    fallback_to_pty=True,
                    clauses_emitted=1,
                    error="stream EOF mid-turn",
                )

            def close(self) -> None:
                pass

        app._fast_voice_brain = _PartialErrorFastBrain()
        app._dispatch_user_query("Kafka partitions ka role samjhao")
        assert app._fast_voice_thread is not None
        app._fast_voice_thread.join(timeout=2.0)

        # Must finish the streaming turn cleanly and NEVER double-speak via PTY fallback!
        assert pty_injected == []
        assert _drain_speak_queue(app) == [
            ("__clause__", "Pehla clause already bol diya gaya."),
            ("__turn_end__", ""),
        ]
        assert app._stream_turn_active.is_set() is False
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_dispatch_fast_voice_fallback_to_pty_is_transparent(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]

        class _FailingFastBrain:
            def stream_turn(self, *_args, **_kwargs) -> FastVoiceResult:
                return FastVoiceResult(
                    text="",
                    ok=False,
                    fallback_to_pty=True,
                    error="agy worker unavailable",
                )

            def close(self) -> None:
                pass

        app._fast_voice_brain = _FailingFastBrain()
        app._dispatch_user_query("Binary search intuition samjhao")
        assert app._fast_voice_thread is not None
        app._fast_voice_thread.join(timeout=2.0)

        assert len(pty_injected) == 1
        assert "Binary search intuition samjhao" in pty_injected[0]
        assert app._last_turn_route == "deep_coding_fallback"
        assert app._stream_turn_active.is_set() is False
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_dispatch_deep_coding_routes_directly_to_pty(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]

        fast_brain = MagicMock()
        app._fast_voice_brain = fast_brain

        app._dispatch_user_query("pytest run karo aur auth.py fix karo")

        fast_brain.stream_turn.assert_not_called()
        assert len(pty_injected) == 1
        assert "pytest run karo aur auth.py fix karo" in pty_injected[0]
        assert app._last_turn_route == "deep_coding"
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


# ---------------------------------------------------------------------------
# 3. Universal Guided Teacher Routing & Privacy Block
# ---------------------------------------------------------------------------


def test_dispatch_guided_teach_routes_whatsapp_to_universal_teacher_and_starts_tour(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]

        fake_elements = [
            UIElementCandidate(
                text="Status",
                role="button",
                x=42.0,
                y=180.0,
                w=44.0,
                h=44.0,
                source="dom",
                confidence=0.98,
                dom_selector='button[aria-label="Status"]',
            ),
            UIElementCandidate(
                text="Add Status",
                role="button",
                x=180.0,
                y=140.0,
                w=120.0,
                h=40.0,
                source="dom",
                confidence=0.96,
                dom_selector='button[aria-label="Add Status"]',
            ),
        ]

        monkeypatch.setattr(
            app,
            "_get_active_window_metadata",
            lambda: {
                "app_name": "Google Chrome",
                "window_title": "WhatsApp",
                "tab_url": "https://web.whatsapp.com/",
                "window_bounds": (0.0, 0.0, 1440.0, 900.0),
                "window_id": 42,
            },
        )
        monkeypatch.setattr(
            "perla.live_pty.discover_live_ui_elements",
            lambda **_kw: fake_elements,
        )

        started_tours: list[dict[str, object]] = []

        def fake_start_tour(steps, **kwargs):
            started_tours.append({"steps": list(steps), "kwargs": dict(kwargs)})
            return MagicMock()

        app.start_guided_tour = fake_start_tour  # type: ignore[method-assign]

        with caplog.at_level(logging.INFO, logger="perla_live"):
            app._dispatch_user_query("WhatsApp pe status kaise add karein sikhao", stt_ms=110.0)
            assert app._universal_teach_thread is not None
            app._universal_teach_thread.join(timeout=2.0)
            assert not app._universal_teach_thread.is_alive()

        assert pty_injected == []
        assert len(started_tours) == 1
        tour = started_tours[0]
        assert len(tour["steps"]) >= 1
        assert tour["kwargs"]["lesson_topic"] == "WhatsApp pe status kaise add karein sikhao"
        assert tour["kwargs"]["lesson_url"] == "https://web.whatsapp.com/"
        assert tour["kwargs"]["interactive"] is True
        assert tour["kwargs"]["background"] is True

        summary_msgs = [r.getMessage() for r in caplog.records if "turn_summary" in r.getMessage()]
        assert any("route=guided_teach" in m for m in summary_msgs)
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_universal_guided_teach_blocks_password_manager_privacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        discover_spy = MagicMock()
        monkeypatch.setattr("perla.live_pty.discover_live_ui_elements", discover_spy)
        start_tour_spy = MagicMock()
        app.start_guided_tour = start_tour_spy  # type: ignore[method-assign]

        plan = app.handle_universal_guided_teach(
            "1Password pe vault kaise add karein sikhao",
            active_meta={
                "app_name": "1Password",
                "window_title": "1Password — Personal Vault",
                "tab_url": "",
                "window_bounds": (0.0, 0.0, 1000.0, 700.0),
                "window_id": 99,
            },
        )

        assert plan.privacy_allowed is False
        assert plan.planner_mode == "privacy_blocked"
        assert plan.steps == []
        discover_spy.assert_not_called()
        start_tour_spy.assert_not_called()

        spoken = _drain_speak_queue(app)
        assert len(spoken) == 1
        assert "privacy" in str(spoken[0]).lower()
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


# ---------------------------------------------------------------------------
# 4. Gapless Qwen3-TTS Post-Synthesis Idle-Window Prefetch
# ---------------------------------------------------------------------------


def test_speak_text_idle_window_prefetch_zero_overlap_and_pre_synthesizes_during_playback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
    app = _make_live_app(tmp_path)
    try:
        state_lock = threading.Lock()
        active_synth = 0
        max_concurrent_synth = 0
        events: list[tuple[str, str]] = []
        clause2_synth_done = threading.Event()
        clause1_still_playing_when_clause2_started = {"yes": False}
        clause1_playing = threading.Event()
        clause1_play_done = threading.Event()

        class _MockQwenNonConcurrentTTS:
            sample_rate = 24000
            is_loaded = True
            supports_concurrent_prefetch = False

            def synthesize_stream(self, text: str, *, cancel_event=None, **_kw):
                nonlocal active_synth, max_concurrent_synth
                with state_lock:
                    active_synth += 1
                    max_concurrent_synth = max(max_concurrent_synth, active_synth)
                    if "Doosra" in text and clause1_playing.is_set() and not clause1_play_done.is_set():
                        clause1_still_playing_when_clause2_started["yes"] = True
                    events.append(("synth_start", text))
                try:
                    for i in range(3):
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        time.sleep(0.01)
                        yield np.full(240, 0.05 * (i + 1), dtype=np.float32), 24000
                finally:
                    with state_lock:
                        events.append(("synth_end", text))
                        active_synth -= 1
                    if "Doosra" in text:
                        clause2_synth_done.set()

        played_clauses: list[int] = []
        play_call_idx = {"n": 0}

        def fake_play_pcm_stream(chunk_iter, *, cancel_event=None, on_audio_start=None, **_kw) -> bool:
            idx = play_call_idx["n"]
            play_call_idx["n"] += 1
            count = 0
            if idx == 0:
                clause1_playing.set()
            for samples, _sr in chunk_iter:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                if count == 0 and on_audio_start is not None:
                    on_audio_start()
                count += 1
                if idx == 0:
                    # Simulate PortAudio playing buffered tail of clause 1 (~180ms total),
                    # giving plenty of idle window for clause 2 to pre-synthesize!
                    time.sleep(0.06)
                else:
                    time.sleep(0.005)
            if idx == 0:
                # Wait briefly if needed to confirm clause 2 already completed during clause 1 tail
                clause2_synth_done.wait(timeout=0.5)
                clause1_play_done.set()
            played_clauses.append(count)
            return True

        app.tts = _MockQwenNonConcurrentTTS()
        app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
        app.playback.play_pcm_stream = fake_play_pcm_stream  # type: ignore[method-assign]

        app._speak_text(
            "Pehla sentence bol rahi hoon. Doosra sentence ready hai. Teesra sentence bhi smooth hai.",
            record_latency=False,
            allow_follow_up=False,
        )

        # 1. STRICT MLX invariant: NEVER two synthesize_stream calls overlapping!
        assert max_concurrent_synth == 1
        # 2. All 3 sentences synthesized and played completely in order
        assert played_clauses == [3, 3, 3]
        # 3. Clause 2 started AND finished pre-synthesizing WHILE Clause 1 was still playing!
        assert clause1_still_playing_when_clause2_started["yes"] is True
        assert clause2_synth_done.is_set() is True

        # Verify strict serialization order in event log: synth_end(i) always precedes synth_start(i+1)
        synth_order = [ev[0] for ev in events]
        assert synth_order == [
            "synth_start",
            "synth_end",
            "synth_start",
            "synth_end",
            "synth_start",
            "synth_end",
        ]
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_speak_text_idle_window_prefetch_exits_cleanly_on_barge_in_without_hanging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
    app = _make_live_app(tmp_path)
    try:
        clause1_started = threading.Event()
        clause1_exited = threading.Event()
        clause2_entered = threading.Event()

        class _SlowNonConcurrentTTS:
            sample_rate = 24000
            is_loaded = True
            supports_concurrent_prefetch = False

            def synthesize_stream(self, text: str, *, cancel_event=None, **_kw):
                if "Doosra" in text:
                    clause2_entered.set()
                else:
                    clause1_started.set()
                try:
                    for _ in range(80):
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        yield np.full(240, 0.1, dtype=np.float32), 24000
                        time.sleep(0.015)
                finally:
                    if "Pehla" in text:
                        clause1_exited.set()

        def slow_play_pcm_stream(chunk_iter, *, cancel_event=None, on_audio_start=None, **_kw) -> bool:
            first = True
            for _samples, _sr in chunk_iter:
                if cancel_event is not None and cancel_event.is_set():
                    return False
                if first and on_audio_start is not None:
                    on_audio_start()
                    first = False
                time.sleep(0.02)
            return True

        app.tts = _SlowNonConcurrentTTS()
        app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
        app.playback.play_pcm_stream = slow_play_pcm_stream  # type: ignore[method-assign]

        done = threading.Event()

        def _run() -> None:
            try:
                app._speak_text(
                    "Pehla lamba sentence bol rahi hoon. Doosra sentence kabhi start nahi hona chahiye.",
                    record_latency=False,
                    allow_follow_up=False,
                )
            finally:
                done.set()

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        try:
            assert clause1_started.wait(timeout=1.5)
            time.sleep(0.04)
            t_barge = time.monotonic()
            app._barge_in_event.set()
            assert done.wait(timeout=1.5), "_speak_text hung on barge-in during idle-window prefetch"
            assert (time.monotonic() - t_barge) < 1.0
            # Bounded join ensured clause 1's MLX worker exited cleanly BEFORE _speak_text returned!
            assert clause1_exited.is_set() is True
            assert clause2_entered.is_set() is False
        finally:
            app._stop_event.set()
            t.join(timeout=1.5)
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


# ---------------------------------------------------------------------------
# 5. Mid-Conversation Owner Voiceprint Grace
# ---------------------------------------------------------------------------


def test_mid_conversation_owner_voiceprint_grace_accepts_owner_rejects_stranger(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.voiceprint = MagicMock()
        app.voiceprint.enabled = True
        app.voiceprint.threshold = 0.38
        app.voiceprint.is_enrolled.return_value = True

        dummy_audio = np.ones(16000, dtype=np.int16)

        # 1. Owner passes initial wake authentication
        app.voiceprint.verify.return_value = VoiceprintResult(
            matched=True,
            score=0.52,
            reason="owner_verified",
            engine="sherpa_campplus",
            speaker="owner",
        )
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="standby") is True
        assert app._last_owner_verified_at > 0.0

        # 2. Follow-up & inflight_continuation scoring 0.31 (>= max(0.22, 0.38 - 0.14) = 0.24) ACCEPTED!
        app.voiceprint.verify.return_value = VoiceprintResult(
            matched=False,
            score=0.31,
            reason="speaker_mismatch",
            engine="sherpa_campplus",
            speaker="owner",
        )
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="follow_up") is True
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="inflight_continuation") is True

        # 3. Stranger scoring 0.10 STILL REJECTED even right after owner verification!
        app.voiceprint.verify.return_value = VoiceprintResult(
            matched=False,
            score=0.10,
            reason="speaker_mismatch",
            engine="sherpa_campplus",
            speaker="owner",
        )
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="follow_up") is False
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="inflight_continuation") is False

        # 4. Standby & ptt_hold NEVER receive grace (score 0.31 rejected)
        app.voiceprint.verify.return_value = VoiceprintResult(
            matched=False,
            score=0.31,
            reason="speaker_mismatch",
            engine="sherpa_campplus",
            speaker="owner",
        )
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="standby") is False
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="ptt_hold") is False

        # 5. Once grace window (>25s) expires, score 0.31 is rejected even on follow_up
        app._last_owner_verified_at = time.monotonic() - 30.0
        assert app._check_owner_voiceprint(dummy_audio, 16000, context="follow_up") is False
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


# ---------------------------------------------------------------------------
# 6. Study Mode Watcher Hook & Runtime Cleanup
# ---------------------------------------------------------------------------


def test_study_mode_auto_starts_and_stops_low_token_screen_watcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        app._study_watcher_enabled = True
        fake_watcher = MagicMock()
        enable_calls: list[bool] = []
        stop_calls: list[bool] = []

        def fake_enable(*, start_polling: bool = True, **_kw):
            enable_calls.append(start_polling)
            app._screen_watcher = fake_watcher
            return fake_watcher

        def fake_stop(timeout: float = 2.0) -> bool:
            stop_calls.append(True)
            app._screen_watcher = None
            return True

        monkeypatch.setattr(app, "enable_low_token_screen_watcher", fake_enable)
        monkeypatch.setattr(app, "stop_low_token_screen_watcher", fake_stop)

        app.set_voice_mode("study", announce=False)
        assert enable_calls == [True]
        assert app._screen_watcher is fake_watcher
        assert app._screen_watcher_auto_started is True

        app.set_voice_mode("normal", announce=False)
        assert stop_calls == [True]
        assert app._screen_watcher is None
        assert app._screen_watcher_auto_started is False
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_cleanup_runtime_closes_fast_voice_brain(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    fake_fast_brain = MagicMock()
    app._fast_voice_brain = fake_fast_brain
    app.proactive = SimpleNamespace(stop=MagicMock())
    app.session_watcher = SimpleNamespace(stop=MagicMock())
    app.meetings = SimpleNamespace(shutdown=MagicMock())
    app.notes_timers = SimpleNamespace(shutdown=MagicMock())
    app.brain = None

    app._cleanup_runtime()

    fake_fast_brain.close.assert_called_once()
    assert app._fast_voice_brain is None


# ---------------------------------------------------------------------------
# 7. External Guided Tour 2-Voice Overlap Guard
# ---------------------------------------------------------------------------


def test_external_guided_tour_active_skips_audio_playback_without_overlap(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        ctx_path = tmp_path / "active_tour_context.json"
        other_alive_pid = os.getppid()
        if other_alive_pid <= 0 or other_alive_pid == os.getpid():
            other_alive_pid = 1
        ctx_path.write_text(
            json.dumps(
                {
                    "active": True,
                    "pid": other_alive_pid,
                    "speaking": True,
                    "paused": False,
                    "doubt_mode": False,
                    "step_index": 0,
                    "total_steps": 3,
                    "updated_at": round(time.time(), 3),
                }
            ),
            encoding="utf-8",
        )
        app._active_tour_context_path = ctx_path

        assert _is_external_guided_tour_active(ctx_path) is True
        assert app._is_external_guided_tour_active() is True

        app.tts = MagicMock()
        app.playback.play_pcm_stream = MagicMock()
        app.playback.play_async = MagicMock()

        app._speak_text(
            "Guided tour start kar diya hai!",
            record_latency=False,
            allow_follow_up=True,
        )
        app.tts.synthesize_stream.assert_not_called()
        app.playback.play_pcm_stream.assert_not_called()
        app.playback.play_async.assert_not_called()
        assert app._muted_event.is_set() is False
        assert app._follow_up_event.is_set() is False
        assert app._is_speaking.is_set() is False
        app.hud.update.assert_called()
        last_hud_kwargs = app.hud.update.call_args.kwargs
        assert last_hud_kwargs["state"] == "action"
        assert "Guided tour start" in last_hud_kwargs["subtitle"]

        app.hud.update.reset_mock()
        ok = app._speak_streaming_clause("Streamed confirmation clause.")
        assert ok is True
        app.tts.synthesize_stream.assert_not_called()
        app.playback.play_pcm_stream.assert_not_called()
        app.playback.play_async.assert_not_called()
        assert app._muted_event.is_set() is False
        assert app._follow_up_event.is_set() is False
        app.hud.update.assert_called()
        assert app.hud.update.call_args.kwargs["state"] == "action"
        assert "Streamed confirmation clause" in app.hud.update.call_args.kwargs["subtitle"]
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_external_guided_tour_inactive_for_same_pid_paused_doubt_stale_or_dead_pid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
    app = _make_live_app(tmp_path)
    try:
        ctx_path = tmp_path / "active_tour_context.json"
        app._active_tour_context_path = ctx_path
        other_alive_pid = os.getppid()
        if other_alive_pid <= 0 or other_alive_pid == os.getpid():
            other_alive_pid = 1
        now_ts = time.time()

        def _write(payload: dict[str, object]) -> None:
            ctx_path.write_text(json.dumps(payload), encoding="utf-8")

        # 1. Same-process tour (pid == os.getpid())
        _write(
            {
                "active": True,
                "pid": os.getpid(),
                "paused": False,
                "doubt_mode": False,
                "updated_at": now_ts,
            }
        )
        assert app._is_external_guided_tour_active(now=now_ts) is False

        # 2. Paused external tour
        _write(
            {
                "active": True,
                "pid": other_alive_pid,
                "paused": True,
                "doubt_mode": False,
                "updated_at": now_ts,
            }
        )
        assert app._is_external_guided_tour_active(now=now_ts) is False

        # 3. Doubt-mode external tour
        _write(
            {
                "active": True,
                "pid": other_alive_pid,
                "paused": False,
                "doubt_mode": True,
                "updated_at": now_ts,
            }
        )
        assert app._is_external_guided_tour_active(now=now_ts) is False

        # 4. Stale updated_at (> max_age_seconds)
        _write(
            {
                "active": True,
                "pid": other_alive_pid,
                "paused": False,
                "doubt_mode": False,
                "updated_at": now_ts - 300.0,
            }
        )
        assert app._is_external_guided_tour_active(now=now_ts) is False

        # 5. Far-future updated_at (> 60s ahead)
        _write(
            {
                "active": True,
                "pid": other_alive_pid,
                "paused": False,
                "doubt_mode": False,
                "updated_at": now_ts + 120.0,
            }
        )
        assert app._is_external_guided_tour_active(now=now_ts) is False

        # 6. Dead external PID (ProcessLookupError -> never mutes perla-live)
        dead_pid = 4_194_300
        _write(
            {
                "active": True,
                "pid": dead_pid,
                "paused": False,
                "doubt_mode": False,
                "updated_at": now_ts,
            }
        )
        real_kill = os.kill

        def _fake_kill(pid: int, sig: int) -> None:
            if pid == dead_pid:
                raise ProcessLookupError("No such process")
            real_kill(pid, sig)

        monkeypatch.setattr("perla.live_pty.os.kill", _fake_kill)
        assert app._is_external_guided_tour_active(now=now_ts) is False

        # 7. Perla speaks normally when _is_external_guided_tour_active() is False
        played_chunks: list[int] = []

        class _SimpleStreamingTTS:
            sample_rate = 24000
            is_loaded = True
            supports_concurrent_prefetch = True

            def synthesize_stream(self, _text: str, *, cancel_event=None, **_kw):
                del cancel_event
                yield np.full(160, 0.05, dtype=np.float32), 24000

        def _fake_play_pcm_stream(chunk_iter, *, on_audio_start=None, **_kw) -> bool:
            count = 0
            for _samples, _sr in chunk_iter:
                if count == 0 and on_audio_start is not None:
                    on_audio_start()
                count += 1
            played_chunks.append(count)
            return True

        app.tts = _SimpleStreamingTTS()
        app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
        app.playback.play_pcm_stream = _fake_play_pcm_stream  # type: ignore[method-assign]

        app._speak_text("Perla normally bol rahi hai.", record_latency=False, allow_follow_up=False)
        assert played_chunks == [1]
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_guided_teaching_runner_writes_pid_in_context_before_speaking(
    tmp_path: Path,
) -> None:
    ctx_path = tmp_path / "active_tour_context.json"
    observed_before_speech: list[dict[str, object]] = []

    class _MockPointer:
        def point(self, *_args, **_kwargs) -> None:
            pass

        def hide(self) -> None:
            pass

    class _SpyStreamingTTS:
        sample_rate = 24000

        def synthesize_stream(self, _text: str, *, cancel_event=None, **_kw):
            del cancel_event
            assert ctx_path.is_file(), "active_tour_context.json must exist BEFORE speaking starts"
            observed_before_speech.append(json.loads(ctx_path.read_text(encoding="utf-8")))
            yield np.zeros(120, dtype=np.float32), 24000

    class _SpyPlayback:
        def play_pcm_stream(self, chunk_iter, **_kw) -> bool:
            for _ in chunk_iter:
                pass
            return True

        def stop(self) -> None:
            pass

    runner = GuidedTeachingRunner(
        pointer=_MockPointer(),
        tts_engine=_SpyStreamingTTS(),
        playback=_SpyPlayback(),
        click_fn=lambda _x, _y: True,
        context_file=ctx_path,
        enable_prefetch=False,
    )
    res = runner.run_steps(
        [
            GuidedStep(
                x=180,
                y=220,
                id="step0",
                label="Intro Step",
                speech="Namaste! Chalo shuru karte hain.",
                glide=0.0,
                pause_after=0.0,
            )
        ]
    )

    assert res.completed is True
    assert len(observed_before_speech) == 1
    ctx_during_speech = observed_before_speech[0]
    assert ctx_during_speech["active"] is True
    assert ctx_during_speech["pid"] == os.getpid()
    assert ctx_during_speech["speaking"] is True
    assert ctx_during_speech["paused"] is False
    assert isinstance(ctx_during_speech["updated_at"], (int, float))

    final_ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
    assert final_ctx["active"] is False
    assert final_ctx["pid"] == os.getpid()
    assert final_ctx["speaking"] is False


# ---------------------------------------------------------------------------
# 8. Automatic Study Mode -> Pinned Study Session Routing
# ---------------------------------------------------------------------------


def _write_pinned_study_file(
    path: Path,
    *,
    session_id: str,
    kind: str = "agy",
    title: str = "perla-study",
    category: str = "study",
) -> None:
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "pinned": [
                    {
                        "kind": kind,
                        "session_id": session_id,
                        "title": title,
                        "category": category,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_study_mode_routes_fast_voice_to_pinned_study_session_and_never_main_pty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        pinned_path = tmp_path / "pinned_sessions.json"
        pinned_id = "194e3eec-1f66-4620-9a7d-32fdc44dbe54"
        _write_pinned_study_file(pinned_path, session_id=pinned_id)
        app._pinned_sessions_path = pinned_path
        app.set_voice_mode("study", announce=False)

        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]
        monkeypatch.setattr(app, "_should_use_fast_voice_brain", lambda: True)

        created_brains: list[object] = []

        class _SpyStudyFastBrain:
            def __init__(self, *, model: str = "", conversation_id: str | None = None) -> None:
                self.model = model
                self.conversation_id = conversation_id
                self.calls: list[dict[str, object]] = []
                self.closed = False
                created_brains.append(self)

            def stream_turn(
                self,
                prompt_text: str,
                *,
                voice_mode: str = "normal",
                on_clause=None,
                cancel_event=None,
            ) -> FastVoiceResult:
                del cancel_event
                self.calls.append({"prompt_text": prompt_text, "voice_mode": voice_mode})
                if on_clause is not None:
                    on_clause("ROCE pure capital pe return dikhata hai, ROE sirf equity pe.")
                return FastVoiceResult(
                    text="ROCE pure capital pe return dikhata hai, ROE sirf equity pe.",
                    ok=True,
                    clauses_emitted=1,
                    first_delta_ms=95.0,
                    total_ms=210.0,
                    conversation_id=self.conversation_id,
                )

            def close(self) -> None:
                self.closed = True

        monkeypatch.setattr("perla.live_pty.FastAgyVoiceBrain", _SpyStudyFastBrain)

        with caplog.at_level(logging.INFO, logger="perla_live"):
            app._dispatch_user_query("ROCE aur ROE me kya farq hai?", stt_ms=115.0)
            assert app._fast_voice_thread is not None
            app._fast_voice_thread.join(timeout=2.0)
            assert not app._fast_voice_thread.is_alive()

        assert pty_injected == []
        assert len(created_brains) == 1
        study_brain = created_brains[0]
        assert study_brain.conversation_id == pinned_id
        assert app._study_voice_brain is study_brain
        assert app._study_voice_session_id == pinned_id
        assert app._fast_voice_brain is None
        assert app._last_turn_route == "study_session"
        assert len(study_brain.calls) == 1
        assert study_brain.calls[0]["voice_mode"] == "study"

        summary_msgs = [r.getMessage() for r in caplog.records if "turn_summary" in r.getMessage()]
        assert any("route=study_session" in m for m in summary_msgs)

        # Second turn in drill mode reuses the exact same warm study brain
        app.set_voice_mode("drill", announce=False)
        app._dispatch_user_query("EBITDA margin ka formula batao")
        assert app._fast_voice_thread is not None
        app._fast_voice_thread.join(timeout=2.0)
        assert len(created_brains) == 1
        assert len(study_brain.calls) == 2
        assert study_brain.calls[1]["voice_mode"] == "drill"
        assert pty_injected == []
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_normal_mode_uses_normal_fast_voice_brain_not_pinned_study_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        pinned_path = tmp_path / "pinned_sessions.json"
        _write_pinned_study_file(pinned_path, session_id="study-pinned-999")
        app._pinned_sessions_path = pinned_path
        assert app.voice_mode == "normal"

        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]

        normal_calls: list[str] = []

        class _FakeNormalBrain:
            def stream_turn(
                self,
                prompt_text: str,
                *,
                voice_mode: str = "normal",
                on_clause=None,
                cancel_event=None,
            ) -> FastVoiceResult:
                del voice_mode, cancel_event
                normal_calls.append(prompt_text)
                if on_clause is not None:
                    on_clause("Normal brain answered cleanly.")
                return FastVoiceResult(text="Normal brain answered cleanly.", ok=True, clauses_emitted=1)

            def close(self) -> None:
                pass

        study_ctor_spy = MagicMock(side_effect=AssertionError("Should not create study brain in normal mode"))
        monkeypatch.setattr("perla.live_pty.FastAgyVoiceBrain", study_ctor_spy)
        app._fast_voice_brain = _FakeNormalBrain()

        app._dispatch_user_query("ROCE aur ROE me kya farq hai?")
        assert app._fast_voice_thread is not None
        app._fast_voice_thread.join(timeout=2.0)

        assert pty_injected == []
        assert len(normal_calls) == 1
        assert app._study_voice_brain is None
        assert app._study_voice_session_id is None
        assert app._last_turn_route == "fast_voice"
        study_ctor_spy.assert_not_called()
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_study_session_repin_replaces_brain_and_cleanup_runtime_closes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        pinned_path = tmp_path / "pinned_sessions.json"
        _write_pinned_study_file(pinned_path, session_id="study-session-v1")
        app._pinned_sessions_path = pinned_path
        app.set_voice_mode("study", announce=False)

        pty_injected: list[str] = []
        app._inject_prompt = lambda p: pty_injected.append(p)  # type: ignore[method-assign]
        monkeypatch.setattr(app, "_should_use_fast_voice_brain", lambda: True)

        created: list[object] = []

        class _TrackingStudyBrain:
            def __init__(self, *, model: str = "", conversation_id: str | None = None) -> None:
                self.model = model
                self.conversation_id = conversation_id
                self.closed = False
                created.append(self)

            def stream_turn(
                self,
                prompt_text: str,
                *,
                voice_mode: str = "normal",
                on_clause=None,
                cancel_event=None,
            ) -> FastVoiceResult:
                del prompt_text, voice_mode, cancel_event
                if on_clause is not None:
                    on_clause("Done.")
                return FastVoiceResult(text="Done.", ok=True, clauses_emitted=1)

            def close(self) -> None:
                self.closed = True

        monkeypatch.setattr("perla.live_pty.FastAgyVoiceBrain", _TrackingStudyBrain)

        # Turn 1 binds to v1
        app._dispatch_user_query("Free cash flow explain karo")
        assert app._fast_voice_thread is not None
        app._fast_voice_thread.join(timeout=2.0)
        assert len(created) == 1
        brain_v1 = created[0]
        assert brain_v1.conversation_id == "study-session-v1"
        assert brain_v1.closed is False

        # Re-pin "study" to v2 -> old brain must close, new brain binds to v2
        _write_pinned_study_file(pinned_path, session_id="study-session-v2")
        app._dispatch_user_query("Working capital cycle samjhao")
        assert app._fast_voice_thread is not None
        app._fast_voice_thread.join(timeout=2.0)
        assert len(created) == 2
        brain_v2 = created[1]
        assert brain_v1.closed is True
        assert brain_v2.conversation_id == "study-session-v2"
        assert brain_v2.closed is False
        assert app._study_voice_brain is brain_v2
        assert app._study_voice_session_id == "study-session-v2"
        assert pty_injected == []

        # Non-agy pinned study session returns None cleanly
        _write_pinned_study_file(pinned_path, session_id="claude-study-1", kind="claude")
        assert app._resolve_pinned_study_session_id() is None

        # _cleanup_runtime() cleanly closes _study_voice_brain and resets state
        app.proactive = SimpleNamespace(stop=MagicMock())
        app.session_watcher = SimpleNamespace(stop=MagicMock())
        app.meetings = SimpleNamespace(shutdown=MagicMock())
        app.notes_timers = SimpleNamespace(shutdown=MagicMock())
        app.brain = None
        app._cleanup_runtime()

        assert brain_v2.closed is True
        assert app._study_voice_brain is None
        assert app._study_voice_session_id is None
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()
