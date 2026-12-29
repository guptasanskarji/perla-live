"""Tests for Global Keyboard Hold-to-Talk (⌥Space) in PerlaHUD, PerlaHUD.swift, and PerlaLivePTY."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from perla.config import load_config
from perla.live_pty import PerlaLivePTY, _build_active_tour_context_prefix
from perla.ui.hud import PerlaHUD

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_live_app(tmp_path: Path, *, backend: str = "agy", headless: bool = False) -> PerlaLivePTY:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "ui": {"enabled": False},
                "conversation": {
                    "vad_enabled": False,
                    "silence_threshold": 0.02,
                    "silence_duration": 0.6,
                    "initial_timeout": 2.0,
                    "max_listen_seconds": 15.0,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(str(cfg_path))
    app = PerlaLivePTY(cfg, tmp_path, backend=backend, config_path=cfg_path, headless=headless)
    app.playback = MagicMock()
    app.playback.is_playing = False
    app.hud = MagicMock()
    app.stt = MagicMock(spec=["transcribe"])
    return app


def test_hud_forwards_ptt_hold_actions(tmp_path: Path) -> None:
    received: list[tuple[str, str | None]] = []

    def on_action(action: str, value: str | None = None) -> None:
        received.append((action, value))

    hud = PerlaHUD(tmp_path, enabled=False, on_action=on_action)
    lines = [
        json.dumps({"action": "ptt_hold_start"}),
        json.dumps({"action": "ptt_hold_end"}),
        json.dumps({"action": "ptt_hold_release_to_auto"}),
        json.dumps({"action": "toggle_speaker_mute"}),
    ]
    hud._proc = SimpleNamespace(stdout=io.StringIO("\n".join(lines) + "\n"))  # type: ignore[assignment]
    hud._read_actions()

    assert received == [
        ("ptt_hold_start", None),
        ("ptt_hold_end", None),
        ("ptt_hold_release_to_auto", None),
        ("toggle_speaker_mute", None),
    ]


def test_ptt_hold_start_sets_events_unmutes_and_aborts_playback(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.toggle_mute(True)
        assert app._muted_event.is_set() is True
        app.playback.reset_mock()
        app.hud.reset_mock()
        app._speak_queue.put("queued tts")
        prev_gen = app._speech_gen

        app.handle_hud_action("ptt_hold_start")

        assert app._muted_event.is_set() is False
        assert app._ptt_hold_active.is_set() is True
        assert app._ptt_event.is_set() is True
        assert app._ptt_hold_finish_event.is_set() is False
        assert app._ptt_hold_release_to_auto_event.is_set() is False
        assert app._ptt_hold_started_at > 0.0
        assert app._barge_in_event.is_set() is True
        assert app._brain_cancel_event.is_set() is True
        assert app._speech_gen == prev_gen + 1
        app.playback.stop.assert_called_once()
        assert app._speak_queue.empty()

        hud_kwargs = app.hud.update.call_args.kwargs
        assert hud_kwargs["state"] == "listening"
        assert hud_kwargs["title"] == "Perla · Hold-to-Talk"
        assert "⌥Space" in hud_kwargs["subtitle"]
    finally:
        app.dictation.close()


def test_ptt_hold_start_key_repeat_is_idempotent(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.handle_hud_action("ptt_hold_start")
        first_started_at = app._ptt_hold_started_at
        first_gen = app._speech_gen
        app.playback.stop.reset_mock()
        app.hud.update.reset_mock()

        # Simulate rapid macOS key-repeat while ⌥Space is held down
        for _ in range(5):
            app.handle_hud_action("ptt_hold_start")

        assert app._ptt_hold_active.is_set() is True
        assert app._ptt_hold_started_at == first_started_at
        assert app._speech_gen == first_gen
        app.playback.stop.assert_not_called()
        app.hud.update.assert_not_called()
    finally:
        app.dictation.close()


def test_ptt_hold_end_clears_hold_and_sets_finish_event(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.handle_hud_action("ptt_hold_start")
        assert app._ptt_hold_active.is_set() is True

        app.handle_hud_action("ptt_hold_end")

        assert app._ptt_hold_active.is_set() is False
        assert app._ptt_hold_finish_event.is_set() is True
        assert app._ptt_hold_release_to_auto_event.is_set() is False
    finally:
        app.dictation.close()


def test_ptt_hold_survives_long_silence_gap_and_finishes_on_release(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.capture = MagicMock()
        app.capture.is_running = True

        # 1280 samples @ 16kHz = 80ms per chunk
        loud = np.full(1280, 4500, dtype=np.int16)
        silent = np.zeros(1280, dtype=np.int16)
        # 5 loud chunks (0.4s) + 45 silent chunks (3.6s gap!) + 5 loud chunks (0.4s) + 5 tail chunks
        stream_chunks = ([loud] * 5) + ([silent] * 45) + ([loud] * 5) + ([loud] * 5)
        idx = {"n": 0}

        def fake_read_chunk():
            i = idx["n"]
            idx["n"] += 1
            if i == 54:
                # Release ⌥Space right at the end of the second spoken segment
                app.handle_hud_action("ptt_hold_end")
            if i < len(stream_chunks):
                return stream_chunks[i]
            return silent

        app.capture.read_chunk = fake_read_chunk

        app.handle_hud_action("ptt_hold_start")
        audio = app._record_utterance(
            wait_timeout=1.0,
            silence_duration=0.4,  # Much shorter than the 3.6s silence gap!
            hold_tail_seconds=0.15,
        )

        assert audio is not None
        # 55 chunks during hold + 2 tail chunks (~160ms >= 150ms tail drain) = 57 chunks
        assert len(audio) == 57 * 1280
        # Verify both initial speech and post-3.6s-silence speech were preserved intact
        assert int(np.max(np.abs(audio[: 5 * 1280]))) == 4500
        assert int(np.max(np.abs(audio[5 * 1280 : 50 * 1280]))) == 0
        assert int(np.max(np.abs(audio[50 * 1280 : 55 * 1280]))) == 4500
        assert app._ptt_hold_active.is_set() is False
        assert app._ptt_hold_finish_event.is_set() is False
    finally:
        app.dictation.close()


def test_ptt_hold_quick_tap_transitions_to_auto_vad_when_speaking_early(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.capture = MagicMock()
        app.capture.is_running = True

        loud = np.full(1280, 4500, dtype=np.int16)
        silent = np.zeros(1280, dtype=np.int16)
        # 2 loud chunks during quick tap -> release_to_auto -> 4 more loud chunks -> 15 silent chunks
        idx = {"n": 0}

        def fake_read_chunk():
            i = idx["n"]
            idx["n"] += 1
            if i == 1:
                app.handle_hud_action("ptt_hold_release_to_auto")
            if i < 6:
                return loud
            return silent

        app.capture.read_chunk = fake_read_chunk

        app.handle_hud_action("ptt_hold_start")
        audio = app._record_utterance(
            wait_timeout=1.5,
            silence_duration=0.4,  # 5 silent chunks = 0.4s ends auto-VAD
        )

        assert audio is not None
        # Must capture all 6 loud chunks + ~5 silent end-of-speech chunks (did NOT abort on release!)
        assert len(audio) >= 10 * 1280
        assert len(audio) <= 13 * 1280
        assert int(np.max(np.abs(audio[: 6 * 1280]))) == 4500
        assert app._ptt_hold_active.is_set() is False
        assert app._ptt_hold_release_to_auto_event.is_set() is False
    finally:
        app.dictation.close()


def test_ptt_hold_quick_tap_before_speaking_waits_for_voice_and_auto_ends(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.capture = MagicMock()
        app.capture.is_running = True

        loud = np.full(1280, 4500, dtype=np.int16)
        silent = np.zeros(1280, dtype=np.int16)
        # 2 silent chunks during quick tap -> release_to_auto -> 3 silent chunks -> 5 loud -> silence
        idx = {"n": 0}

        def fake_read_chunk():
            i = idx["n"]
            idx["n"] += 1
            if i == 1:
                app.handle_hud_action("ptt_hold_release_to_auto")
            if 5 <= i < 10:
                return loud
            return silent

        app.capture.read_chunk = fake_read_chunk

        app.handle_hud_action("ptt_hold_start")
        audio = app._record_utterance(
            wait_timeout=1.5,
            silence_duration=0.4,
        )

        assert audio is not None
        assert int(np.max(np.abs(audio))) == 4500
        assert app._ptt_hold_active.is_set() is False
    finally:
        app.dictation.close()


def test_ptt_hold_safety_cap_prevents_infinite_recording(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.capture = MagicMock()
        app.capture.is_running = True
        silent = np.zeros(1280, dtype=np.int16)
        app.capture.read_chunk = lambda: silent

        # Never emit ptt_hold_end — safety cap must terminate cleanly!
        app.handle_hud_action("ptt_hold_start")
        audio = app._record_utterance(
            wait_timeout=1.0,
            silence_duration=0.4,
            max_hold_seconds=0.8,  # 10 chunks @ 80ms = 0.8s
        )

        assert audio is not None
        assert len(audio) == 10 * 1280
        assert app._ptt_hold_active.is_set() is False
    finally:
        app.dictation.close()


def test_ptt_hold_mute_and_stop_abort_cleanly(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.capture = MagicMock()
        app.capture.is_running = True
        loud = np.full(1280, 4000, dtype=np.int16)

        # 1. Mute during hold returns None and clears hold flags
        reads = {"n": 0}

        def read_then_mute():
            reads["n"] += 1
            if reads["n"] == 3:
                app.toggle_mute(True)
            return loud

        app.capture.read_chunk = read_then_mute
        app.handle_hud_action("ptt_hold_start")
        clip = app._record_utterance(wait_timeout=1.0, silence_duration=0.5)
        assert clip is None
        assert app._muted_event.is_set() is True
        assert app._ptt_hold_active.is_set() is False

        # 2. Stop event during hold returns None and clears hold flags
        app.toggle_mute(False)
        reads["n"] = 0

        def read_then_stop():
            reads["n"] += 1
            if reads["n"] == 3:
                app._stop_event.set()
            return loud

        app.capture.read_chunk = read_then_stop
        app.handle_hud_action("ptt_hold_start")
        clip2 = app._record_utterance(wait_timeout=1.0, silence_duration=0.5)
        assert clip2 is None
        assert app._ptt_hold_active.is_set() is False
    finally:
        app.dictation.close()


def test_ptt_hold_voiceprint_gate_rejects_non_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)
    app = _make_live_app(tmp_path)
    try:
        app.capture = MagicMock()
        app.capture.is_running = True
        app.capture.read_chunk = lambda: None

        vp_checked = threading.Event()
        seen_contexts: list[str] = []

        def fake_vp(audio, sr, *, context="follow_up"):
            seen_contexts.append(context)
            vp_checked.set()
            return False

        transcribe_spy = MagicMock(return_value="unauthorized command")
        dispatch_spy = MagicMock()

        app._record_utterance = lambda **_kw: np.full(3200, 4000, dtype=np.int16)  # type: ignore[method-assign]
        app._check_owner_voiceprint = fake_vp  # type: ignore[method-assign]
        app._transcribe_utterance = transcribe_spy  # type: ignore[method-assign]
        app._dispatch_user_query = dispatch_spy  # type: ignore[method-assign]

        app.handle_hud_action("ptt_hold_start")
        worker = threading.Thread(target=app._voice_worker, daemon=True)
        worker.start()
        try:
            assert vp_checked.wait(timeout=2.0), "Voiceprint gate was not invoked for Hold-to-Talk"
            time.sleep(0.05)
            assert seen_contexts == ["ptt_hold"]
            transcribe_spy.assert_not_called()
            dispatch_spy.assert_not_called()
        finally:
            app._stop_event.set()
            worker.join(timeout=2.0)
    finally:
        app.dictation.close()


def test_toggle_speaker_mute_silences_tts_while_keeping_mic_active(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.tts = MagicMock()
        app.playback.is_playing = True
        app._is_speaking.set()
        app._speak_queue.put("in-flight queued speech")
        app.hud.reset_mock()

        # 1. Mute speaker via HUD action: stops active playback, keeps mic unmuted!
        app.handle_hud_action("toggle_speaker_mute")

        assert app._speaker_muted_event.is_set() is True
        assert app._muted_event.is_set() is False
        assert app._is_speaking.is_set() is False
        assert app._barge_in_event.is_set() is True
        app.playback.stop.assert_called_once()
        assert app._speak_queue.empty()
        hud_kwargs = app.hud.update.call_args.kwargs
        assert hud_kwargs["speaker_muted"] is True
        assert "Speaker muted" in hud_kwargs["subtitle"]

        # 2. _enqueue_speech skips audio queue but still shows HUD caption
        app.hud.reset_mock()
        app._enqueue_speech("Here is your silent reply.")
        assert app._speak_queue.empty()
        assert app.hud.update.call_args.kwargs["subtitle"] == "Here is your silent reply."

        # 3. _speak_text skips TTS synthesis & playback completely, still displays HUD caption
        app.hud.reset_mock()
        app.tts.reset_mock()
        app.playback.reset_mock()
        app._speak_text("Direct speak text while muted.")
        app.tts.synthesize_stream.assert_not_called()
        app.tts.synthesize.assert_not_called()
        app.playback.play_pcm_stream.assert_not_called()
        app.playback.play_async.assert_not_called()
        assert app.hud.update.call_args.kwargs["subtitle"] == "Direct speak text while muted."

        # 4. Mic recording still works normally while speaker is muted!
        app.capture = MagicMock()
        app.capture.is_running = True
        loud = np.full(1280, 4200, dtype=np.int16)
        silent = np.zeros(1280, dtype=np.int16)
        idx = {"n": 0}

        def read_voice():
            i = idx["n"]
            idx["n"] += 1
            return loud if i < 4 else silent

        app.capture.read_chunk = read_voice
        clip = app._record_utterance(wait_timeout=1.0, silence_duration=0.35)
        assert clip is not None
        assert int(np.max(np.abs(clip))) == 4200

        # 5. Toggle speaker mute OFF restores normal speech queuing and syncs HUD
        app.hud.reset_mock()
        app.handle_hud_action("toggle_speaker_mute")
        assert app._speaker_muted_event.is_set() is False
        assert app._muted_event.is_set() is False
        hud_kwargs_unmuted = app.hud.update.call_args.kwargs
        assert hud_kwargs_unmuted["speaker_muted"] is False
        assert hud_kwargs_unmuted["subtitle"] == "Speaker unmuted"

        app._enqueue_speech("Now speaking aloud again.")
        assert not app._speak_queue.empty()
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_hud_update_sends_speaker_muted_field(tmp_path: Path) -> None:
    sent: list[dict[str, object]] = []
    hud = PerlaHUD(tmp_path, enabled=False)
    hud._send = lambda payload: sent.append(dict(payload))  # type: ignore[method-assign]

    hud.update(state="action", title="Perla", subtitle="Muted", speaker_muted=True)
    hud.update(speaker_muted=False)

    assert sent[0]["speaker_muted"] is True
    assert sent[1] == {"speaker_muted": False}


def test_speaker_mute_mid_speech_skips_followup_and_preserves_muted_hud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: False)
    app = _make_live_app(tmp_path)
    started = threading.Event()
    finished = threading.Event()

    class _SlowStreamTTS:
        sample_rate = 24000

        def synthesize_stream(self, text: str, *, cancel_event=None, **_kw):
            started.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    return
                yield np.full(240, 0.1, dtype=np.float32), 24000
                time.sleep(0.01)

    def _play_stream(chunk_iter, *, cancel_event=None, **_kw) -> bool:
        for _ in chunk_iter:
            if cancel_event is not None and cancel_event.is_set():
                return False
        return True

    app.tts = _SlowStreamTTS()
    app._can_use_persistent_turn_stream = lambda: False  # type: ignore[method-assign]
    app.playback.play_pcm_stream = _play_stream  # type: ignore[method-assign]

    def _run_speak() -> None:
        try:
            app._speak_text("Pehla sentence bol rahi hoon. Doosra sentence bhi lamba hai.")
        finally:
            finished.set()

    t = threading.Thread(target=_run_speak, daemon=True)
    t.start()
    try:
        assert started.wait(timeout=2.0), "Speech did not start"
        time.sleep(0.03)
        app.hud.reset_mock()

        app.toggle_speaker_mute(True)
        assert finished.wait(timeout=2.0), "_speak_text stalled after toggle_speaker_mute(True)"

        assert app._speaker_muted_event.is_set() is True
        assert app._muted_event.is_set() is False
        assert app._follow_up_event.is_set() is False
        assert app._barge_in_event.is_set() is False
        assert app._is_speaking.is_set() is False

        titles = [c.kwargs.get("title") for c in app.hud.update.call_args_list]
        assert "Perla · Speaker Muted" in titles
        assert "Perla · Listening..." not in titles
        assert "Perla · Follow-up..." not in titles
        assert "Perla · Ready" not in titles
        assert titles[-1] == "Perla · Speaker Muted"
    finally:
        app._stop_event.set()
        t.join(timeout=2.0)
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_speaker_mute_silences_audio_cues(tmp_path: Path) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.cues = MagicMock()

        app._play_wake_cue(blocking=False)
        app._play_send_cue()
        assert app.cues.play_wake.call_count == 1
        assert app.cues.play_send.call_count == 1

        app.cues.reset_mock()
        app.toggle_speaker_mute(True)
        app._play_wake_cue(blocking=False)
        app._play_send_cue()
        app.cues.play_wake.assert_not_called()
        app.cues.play_send.assert_not_called()

        app.toggle_speaker_mute(False)
        app._play_wake_cue(blocking=False)
        app._play_send_cue()
        assert app.cues.play_wake.call_count == 1
        assert app.cues.play_send.call_count == 1
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_streaming_clauses_and_turn_end_under_speaker_mute_preserve_silent_caption(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.tts = MagicMock()
        app.toggle_speaker_mute(True)
        # Even if _barge_in_event was left set from a prior interruption, silent clauses must still render
        app._barge_in_event.set()
        app.hud.reset_mock()

        app._put_speak_queue(("__clause__", "First silent clause."))
        app._put_speak_queue(("__clause__", "Second silent clause."))
        app._put_speak_queue(("__turn_end__", ""))

        worker = threading.Thread(target=app._speaker_worker, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                subtitles = [c.kwargs.get("subtitle") for c in app.hud.update.call_args_list]
                if "Second silent clause." in subtitles and app._speak_queue.empty():
                    break
                time.sleep(0.01)
            time.sleep(0.05)

            app.tts.synthesize_stream.assert_not_called()
            app.playback.play_pcm_stream.assert_not_called()
            app.playback.begin_turn_stream.assert_not_called()
            assert app._follow_up_event.is_set() is False
            assert app._is_speaking.is_set() is False

            calls = app.hud.update.call_args_list
            subtitles = [c.kwargs.get("subtitle") for c in calls]
            titles = [c.kwargs.get("title") for c in calls]
            assert "First silent clause." in subtitles
            assert "Second silent clause." in subtitles
            assert subtitles[-1] == "Second silent clause."
            assert "Perla · Ready" not in titles
            assert "Perla · Follow-up..." not in titles
            assert "Perla · Listening..." not in titles
        finally:
            app._stop_event.set()
            worker.join(timeout=2.0)
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_stale_record_utterance_finally_does_not_clobber_newer_hold_start(
    tmp_path: Path,
) -> None:
    app = _make_live_app(tmp_path)
    try:
        app.capture = MagicMock()
        app.capture.is_running = True
        loud = np.full(1280, 4000, dtype=np.int16)

        # Start hold #1, then inside capture release #1 and start a brand-new hold #2
        # before _record_utterance for hold #1 finishes its finally block!
        reads = {"n": 0}

        def read_with_overlap():
            reads["n"] += 1
            if reads["n"] == 2:
                app.handle_hud_action("ptt_hold_end")
            elif reads["n"] == 4:
                # Newer hold #2 begins right as hold #1 is finishing its tail drain
                app.handle_hud_action("ptt_hold_start")
            return loud

        app.capture.read_chunk = read_with_overlap

        app.handle_hud_action("ptt_hold_start")
        gen1 = app._ptt_hold_gen
        clip = app._record_utterance(
            wait_timeout=1.0,
            silence_duration=0.4,
            hold_tail_seconds=0.15,
        )

        assert clip is not None
        assert app._ptt_hold_gen == gen1 + 1
        # Hold #2 MUST still be active & queued — hold #1's finally block must NOT have cleared it!
        assert app._ptt_hold_active.is_set() is True
        assert app._ptt_event.is_set() is True
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_active_tour_context_prefix_formats_fresh_active_lesson_and_injects_into_prompt(
    tmp_path: Path,
) -> None:
    ctx_path = tmp_path / "active_tour_context.json"
    now = time.time()
    ctx_path.write_text(
        json.dumps(
            {
                "active": True,
                "updated_at": now - 5.0,
                "step_index": 1,
                "total_steps": 7,
                "step_id": "roe_metric",
                "badge": "STEP 2 / 7 · ROE",
                "label": "ROE 51.8% — Strong capital efficiency",
                "speech": "Ignored long speech",
                "x": 640.0,
                "y": 528.0,
                "paused": True,
                "explain_depth": 0,
            }
        ),
        encoding="utf-8",
    )

    prefix = _build_active_tour_context_prefix(ctx_path, now=now)
    assert (
        prefix
        == "[Guided Lesson Context: Step 2/7 | STEP 2 / 7 · ROE | ROE 51.8% — Strong capital efficiency]"
    )

    # Verify _dispatch_user_query injects the prefix into the outgoing PTY prompt
    app = _make_live_app(tmp_path)
    try:
        app._active_tour_context_path = ctx_path
        injected: list[str] = []
        app._inject_prompt = lambda p: injected.append(p)  # type: ignore[method-assign]
        app._dispatch_user_query("Why is ROE 51.8 percent strong?")
        assert len(injected) == 1
        assert prefix in injected[0]
        assert "Why is ROE 51.8 percent strong?" in injected[0]
    finally:
        app._cancel_hud_reset_timer()
        app.dictation.close()


def test_active_tour_context_prefix_returns_empty_on_missing_inactive_corrupt_or_stale(
    tmp_path: Path,
) -> None:
    now = time.time()
    missing = tmp_path / "does_not_exist.json"
    assert _build_active_tour_context_prefix(missing, now=now) == ""

    ctx_path = tmp_path / "active_tour_context.json"

    # Inactive
    ctx_path.write_text(
        json.dumps({"active": False, "updated_at": now, "step_index": 0, "total_steps": 3, "badge": "B", "label": "L"}),
        encoding="utf-8",
    )
    assert _build_active_tour_context_prefix(ctx_path, now=now) == ""

    # Corrupt JSON
    ctx_path.write_text("{not valid json", encoding="utf-8")
    assert _build_active_tour_context_prefix(ctx_path, now=now) == ""

    # Stale (> 600s)
    ctx_path.write_text(
        json.dumps(
            {
                "active": True,
                "updated_at": now - 605.0,
                "step_index": 0,
                "total_steps": 3,
                "badge": "STEP 1",
                "label": "Old step",
            }
        ),
        encoding="utf-8",
    )
    assert _build_active_tour_context_prefix(ctx_path, now=now) == ""

    # Non-numeric / missing updated_at
    ctx_path.write_text(
        json.dumps({"active": True, "updated_at": "bad", "step_index": 0, "total_steps": 3, "badge": "STEP 1", "label": "L"}),
        encoding="utf-8",
    )
    assert _build_active_tour_context_prefix(ctx_path, now=now) == ""

    # Negative / zero updated_at
    for bad_ts in (0.0, -10.0):
        ctx_path.write_text(
            json.dumps({"active": True, "updated_at": bad_ts, "step_index": 0, "total_steps": 3, "badge": "STEP 1", "label": "L"}),
            encoding="utf-8",
        )
        assert _build_active_tour_context_prefix(ctx_path, now=now) == ""

    # Far-future clock skew (> 60s ahead)
    ctx_path.write_text(
        json.dumps({"active": True, "updated_at": now + 120.0, "step_index": 0, "total_steps": 3, "badge": "STEP 1", "label": "L"}),
        encoding="utf-8",
    )
    assert _build_active_tour_context_prefix(ctx_path, now=now) == ""

    # Negative float step_index (-0.5) must NOT coerce via int(-0.5) == 0 into "Step 1"
    ctx_path.write_text(
        json.dumps({"active": True, "updated_at": now, "step_index": -0.5, "total_steps": 3, "badge": "ROE", "label": "Metric"}),
        encoding="utf-8",
    )
    assert _build_active_tour_context_prefix(ctx_path, now=now) == "[Guided Lesson Context: ROE | Metric]"

    # Tiny max_chars must never exceed max_chars
    tiny_zero = _build_active_tour_context_prefix(ctx_path, now=now, max_chars=20)
    assert tiny_zero == ""
    tiny_one = _build_active_tour_context_prefix(ctx_path, now=now, max_chars=26)
    assert len(tiny_one) <= 26
    assert tiny_one == "[Guided Lesson Context: R]"


def test_active_tour_context_prefix_sanitizes_control_chars_and_clamps_length(
    tmp_path: Path,
) -> None:
    now = time.time()
    ctx_path = tmp_path / "active_tour_context.json"
    ctx_path.write_text(
        json.dumps(
            {
                "active": True,
                "updated_at": now,
                "step_index": 2,
                "total_steps": 5,
                "badge": "STEP 3\n\r\t\x1b[31mINJECT",
                "label": "Line1\nLine2\x00\x07 " + ("VeryLongLessonDetail " * 25),
            }
        ),
        encoding="utf-8",
    )

    prefix = _build_active_tour_context_prefix(ctx_path, now=now)
    assert prefix.startswith("[Guided Lesson Context: Step 3/5 | ")
    assert prefix.endswith("]")
    assert len(prefix) <= 260
    assert "\n" not in prefix
    assert "\r" not in prefix
    assert "\t" not in prefix
    assert "\x1b" not in prefix
    assert "\x00" not in prefix
    assert "\x07" not in prefix


@pytest.mark.ui
def test_swift_hud_global_keyboard_hold_to_talk_contracts() -> None:
    swift_src = REPO_ROOT / "ui" / "PerlaHUD.swift"
    src = swift_src.read_text(encoding="utf-8")

    # Carbon hotkey registers BOTH press and release events
    assert "kEventHotKeyPressed" in src
    assert "kEventHotKeyReleased" in src
    assert "GetEventKind(event)" in src

    # Key-repeat guard + stale-hold lockout recovery (>95s) + tap-vs-hold actions
    assert "optionSpaceIsHeld" in src
    assert "handleOptionSpacePressed" in src
    assert "handleOptionSpaceReleased" in src
    assert "95.0" in src
    assert '"ptt_hold_start"' in src
    assert '"ptt_hold_end"' in src
    assert '"ptt_hold_release_to_auto"' in src

    # 4 clean HUD hover buttons: mic mute, speaker mute, stop, screen (zero extra buttons)
    assert "HoldToTalkButton" not in src
    assert "width: 124, height: 30" in src
    assert "let speaker_muted: Bool?" in src
    assert '"toggle_speaker_mute"' in src
    assert "func onMenuToggleSpeakerMute()" in src
    assert 'tip: "Mute / Unmute Mic (⌥⇧M)"' in src
    assert 'tip: "Mute / Unmute Perla Speaker"' in src
    assert '"Unmute Mic (⌥⇧M)"' in src
    assert '"Mute Mic (⌥⇧M)"' in src
    assert '"mic.slash.fill"' in src
    assert '"speaker.wave.2.fill"' in src
    assert '"speaker.slash.fill"' in src

    # Zero-warning Swift typecheck on macOS
    if sys.platform == "darwin" and not os.environ.get("CI"):
        proc = subprocess.run(
            ["swiftc", "-typecheck", str(swift_src)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"swiftc -typecheck failed: {proc.stderr}"
        assert proc.stderr.strip() == "", f"swiftc warnings found: {proc.stderr}"
