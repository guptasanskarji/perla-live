"""End-to-end use-case, config-protection, and Swift UI regression contract tests for Perla.

Run all fast unit + config + UI contracts (~4s):
    pytest -q

Run only UI contract & compiled binary smoke tests:
    pytest -q -m ui

Run real local MLX Whisper spoken-audio wake E2E (~8s):
    pytest -q -m live
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.actions.commands import InstantCommandEngine
from perla.actions.safety import RiskLevel, SafetyGate
from perla.audio.capture import AudioCapture
from perla.config import load_config
from perla.live_pty import (
    PerlaLivePTY,
    _sanitize_pty_prompt,
    is_self_echo,
    match_sleep_command,
)
from perla.stt.whisper_mlx import (
    WhisperMLXEngine,
    devanagari_to_roman,
    filter_segments,
    is_hallucination,
    normalize_speech_audio,
)
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.tts.text_cleaner import (
    clean_for_speech,
    normalize_hinglish_for_indian_english_tts,
    split_sentences,
)
from perla.ui.hud import PerlaHUD
from perla.utils.context import ActiveContext, build_context_prompt, detect_context_kind
from perla.utils.modes import VoiceModeManager, parse_mode_command
from perla.utils.notes_timers import NotesAndTimersManager, parse_duration_seconds
from perla.utils.screen import build_screen_prompt, is_screen_request
from perla.wake.phrase_detector import match_wake_phrase

REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. REAL USER SETTINGS & CLEAN-ROOM REPO CONTRACTS
# =============================================================================


class TestUserConfigContract:
    """Protects the user's real config.yaml, audio assets, and clean-room license from regressions."""

    def test_real_config_yaml_protects_voice_wake_and_audio_settings(self):
        cfg = load_config(REPO_ROOT / "config.yaml")

        # Wake phrase & comfortable pause timings (prevents mid-sentence cutoff regression)
        assert cfg.wake.phrase.lower() == "hey perla"
        lower_aliases = {a.lower() for a in cfg.wake.aliases}
        assert {"perla", "hey pearl", "hey pearla"}.issubset(lower_aliases)
        assert cfg.wake.end_silence_seconds >= 0.6
        assert 0.001 <= cfg.wake.speech_threshold <= 0.004
        assert cfg.conversation.vad_threshold <= 0.35

        # Dual-model Whisper + native macOS 26 SpeechAnalyzer streaming STT contract
        assert cfg.stt.engine == "hybrid"
        assert cfg.stt.streaming_partials is True
        assert cfg.stt.apple_locale == "en_IN"
        assert "whisper-large-v3-turbo" in cfg.stt.model
        assert cfg.stt.wake_model and "whisper-small" in cfg.stt.wake_model
        assert cfg.stt.task == "transcribe"
        assert cfg.stt.language is None
        assert cfg.stt.romanize_devanagari is True
        assert cfg.stt.initial_prompt and "hey perla" in cfg.stt.initial_prompt.lower()

        # Free expressive Indian English/Hinglish voice contract
        assert cfg.tts.engine == "edge"
        assert cfg.tts.edge_voice == "en-IN-NeerjaExpressiveNeural"
        assert cfg.tts.fallback_to_macos_say is True

        # Conversation safety & Bluetooth stability contract
        assert 1.1 <= cfg.conversation.silence_duration <= 2.0
        assert cfg.conversation.follow_up_timeout >= 15.0
        assert cfg.conversation.vad_enabled is True
        assert cfg.conversation.barge_in is True
        assert cfg.conversation.barge_in_speaker_mode == "adaptive"
        assert cfg.conversation.hot_reload is True
        assert cfg.audio.prefer_builtin_mic is True
        assert cfg.audio.hardware_aec is True
        assert cfg.memory.enabled is True
        assert cfg.memory.auto_inject is True

    def test_audio_cue_assets_are_valid_wav_files(self):
        for name in ("ding.wav", "send.wav", "error.wav"):
            wav_path = REPO_ROOT / "assets" / name
            assert wav_path.is_file(), f"Missing audio cue asset: {wav_path}"
            with wave.open(str(wav_path), "rb") as wf:
                assert wf.getnframes() > 0
                assert wf.getframerate() >= 16000

    def test_clean_room_license_and_zero_legacy_branding(self):
        license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        assert "Rewati Raman Prasad" in license_text
        for forbidden in ("sudarshan", "jupiter", "openclaw", "jarvis"):
            assert forbidden not in license_text.lower()


# =============================================================================
# 2. CORE VOICE PIPELINE USE CASES
# =============================================================================


class TestCoreVoicePipelineUseCases:
    """Guards wake matching, Whisper fast-wake/translate, hallucination filter, PTY safety, and audio."""

    def test_wake_phrase_english_hinglish_and_one_breath_use_cases(self):
        cfg = load_config(REPO_ROOT / "config.yaml")
        cases = [
            ("Hey Perla", True, ""),
            ("Hey, Perla! Chrome khol do", True, "Chrome khol do"),
            ("Hey Pearl check my battery", True, "check my battery"),
            ("Perla, brief mode on", True, "brief mode on"),
            ("Just talking normally about React hooks", False, ""),
        ]
        for spoken, expected_match, expected_tail in cases:
            matched, tail = match_wake_phrase(
                spoken, phrase=cfg.wake.phrase, aliases=cfg.wake.aliases
            )
            assert matched is expected_match, f"Failed on {spoken!r}"
            assert tail == expected_tail, f"Unexpected tail for {spoken!r}: {tail!r}"

    def test_fast_wake_always_passes_initial_prompt_and_thresholds(self):
        captured: dict = {}

        class FakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                captured.update(kwargs)
                return {"text": "Hey Perla", "segments": []}

        stt = WhisperMLXEngine(
            model="mlx-community/whisper-large-v3-turbo",
            wake_model="mlx-community/whisper-small-mlx",
            task="translate",
            initial_prompt="Hey Perla, Perla, agy, Antigravity, Hinglish, batao",
            wake_prompt="Hey Perla, Perla.",
        )
        stt._mlx_whisper = FakeMLX()
        stt._loaded = True

        out = stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=True)
        assert out == "Hey Perla"
        assert captured["path_or_hf_repo"] == "mlx-community/whisper-small-mlx"
        assert captured["language"] == "en"
        assert captured["task"] == "transcribe"
        assert captured["temperature"] == 0.0
        # fast_wake uses ONLY the focused short wake_prompt (never leaks "batao"/"Hinglish")
        assert captured["initial_prompt"] == "Hey Perla, Perla."
        assert "batao" not in captured["initial_prompt"].lower()
        assert "hinglish" not in captured["initial_prompt"].lower()
        assert captured["no_speech_threshold"] == 0.85
        assert captured["logprob_threshold"] == -1.5

        # Soft wake speech with low avg_logprob is NOT discarded during fast_wake
        class SoftWakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                return {"text": "Hey Perla", "segments": [{"avg_logprob": -1.6, "no_speech_prob": 0.72}]}

        stt._mlx_whisper = SoftWakeMLX()
        assert stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=True) == "Hey Perla"
        # Same low-confidence segment is still filtered in strict primary mode
        assert stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False) == ""

        # Primary query mode uses large-v3-turbo + single-pass temperature=0.0 + full initial_prompt
        stt._mlx_whisper = FakeMLX()
        captured.clear()
        stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False)
        assert captured["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
        assert captured["task"] == "translate"
        assert captured["temperature"] == 0.0
        assert "language" not in captured
        assert captured["initial_prompt"] == "Hey Perla, Perla, agy, Antigravity, Hinglish, batao"
        assert captured["no_speech_threshold"] == 0.75
        assert captured["compression_ratio_threshold"] == 2.2

    def test_hallucination_echo_pty_sanitizer_and_text_cleaner_contracts(self):
        # Hallucinations blocked; real Hinglish/English passes
        assert is_hallucination("Thank you for watching!") is True
        assert is_hallucination("that's it, that's it, that's it, that's it, that's it") is True
        assert is_hallucination("감사합니다") is True
        assert is_hallucination("Hey Perla, Chrome khol do") is False

        # Devanagari fallback safety net
        roman = devanagari_to_roman("ये code explain करो")
        assert not any("\u0900" <= ch <= "\u097f" for ch in roman)
        assert "code explain" in roman

        # PTY prompt sanitizer never lets Whisper emit shell escape '!'
        assert _sanitize_pty_prompt("! It looks awesome") == "It looks awesome"
        assert _sanitize_pty_prompt("  !! - status check") == "status check"

        # Self-echo guard blocks speaker reverb, never blocks real short user replies
        assert is_self_echo("Awesome.", "Awesome. Sab fix ho gaya!", elapsed_seconds=1.0) is True
        assert is_self_echo("Yes", "Yes, done!", elapsed_seconds=0.5) is False
        assert is_self_echo("Check battery", "Awesome. Done!", elapsed_seconds=0.5) is False

        # Speech cleaner removes code blocks/markdown & splits sentences cleanly
        cleaned = clean_for_speech("Done!\n```python\nprint('hi')\n```\nCheck **config.yaml** now.")
        assert "print(" not in cleaned and "**" not in cleaned
        assert len(split_sentences(cleaned)) >= 2

    def test_audio_capture_resamples_48khz_to_exact_16khz_chunks(self):
        cap = AudioCapture(sample_rate=16000, chunk_size=1280)
        cap._hw_sample_rate = 48000
        # Push 7680 samples @ 48kHz -> 2560 samples @ 16kHz -> exactly 2 chunks of 1280
        cap._push_samples(np.zeros(7680, dtype=np.int16))
        c1 = cap.read_chunk()
        c2 = cap.read_chunk()
        assert c1 is not None and c1.shape == (1280,) and c1.dtype == np.int16
        assert c2 is not None and c2.shape == (1280,) and c2.dtype == np.int16
        assert cap.read_chunk() is None

    def test_single_pass_temperature_zero_and_per_segment_filtering(self):
        captured: list[dict] = []

        class FakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                captured.append(dict(kwargs))
                return {
                    "text": "Hey Perla check my screen and explain this error ... uh",
                    "segments": [
                        {
                            "text": "Hey Perla check my screen and explain this error",
                            "no_speech_prob": 0.08,
                            "avg_logprob": -0.25,
                            "compression_ratio": 1.3,
                        },
                        {
                            "text": "... uh",
                            "no_speech_prob": 0.92,
                            "avg_logprob": -1.6,
                            "compression_ratio": 1.1,
                        },
                    ],
                }

        # Default task="transcribe" + language="en" + temperature=0.0 on BOTH primary & fast_wake
        stt = WhisperMLXEngine(
            model="mlx-community/whisper-large-v3-turbo",
            wake_model="mlx-community/whisper-small-mlx",
            initial_prompt="Hey Perla, Perla, agy",
        )
        stt._mlx_whisper = FakeMLX()
        stt._loaded = True

        out_primary = stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False)
        assert out_primary == "Hey Perla check my screen and explain this error"
        assert captured[-1]["task"] == "transcribe"
        assert captured[-1]["language"] == "en"
        assert captured[-1]["temperature"] == 0.0

        out_wake = stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=True)
        assert "Hey Perla" in out_wake
        assert captured[-1]["task"] == "transcribe"
        assert captured[-1]["language"] == "en"
        assert captured[-1]["temperature"] == 0.0

        # Direct filter_segments checks: keeps clean segments, drops noisy tail or high compression_ratio
        kept = filter_segments(
            "Check git status and run pytest trailing noise",
            segments=[
                {"text": "Check git status and run pytest", "no_speech_prob": 0.12, "avg_logprob": -0.35, "compression_ratio": 1.2},
                {"text": "trailing noise", "no_speech_prob": 0.92, "avg_logprob": -1.6, "compression_ratio": 1.0},
            ],
            strict_segments=True,
        )
        assert kept == "Check git status and run pytest"

        # High no_speech_prob alone with confident avg_logprob (-0.5) is NOT falsely dropped
        assert (
            filter_segments(
                "Haan kar do",
                segments=[{"text": "Haan kar do", "no_speech_prob": 0.88, "avg_logprob": -0.5, "compression_ratio": 1.1}],
                strict_segments=True,
            )
            == "Haan kar do"
        )
        # All segments noisy -> dropped cleanly
        assert (
            filter_segments(
                "garbled noise",
                segments=[{"text": "garbled noise", "no_speech_prob": 0.91, "avg_logprob": -1.2, "compression_ratio": 1.1}],
                strict_segments=True,
            )
            == ""
        )
        assert (
            filter_segments(
                "looped junk",
                segments=[{"text": "looped junk", "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 3.1}],
                strict_segments=True,
            )
            == ""
        )

    def test_filter_segments_stray_script_strip_vs_full_reject(self):
        # Minor stray script (<40% of non-space chars) is stripped while keeping clean English/Hinglish
        cleaned = filter_segments("Check my screen 대다 and fix the bug please")
        assert cleaned == "Check my screen and fix the bug please"

        # Majority stray script (>=40% of non-space chars) rejects the entire utterance
        assert filter_segments("감사합니다 정말 고맙습니다") == ""
        assert filter_segments("ok 감사합니다") == ""

    def test_audio_capture_bounded_ring_and_drain_keep_tail(self):
        cap = AudioCapture(sample_rate=16000, chunk_size=1280)
        assert cap.max_queue_chunks == 30
        assert cap._queue.maxsize == 30

        # Push 45 tagged chunks -> bounded ring retains ONLY the newest 30 (indices 15..44)
        for i in range(45):
            cap._enqueue_chunk(np.full(1280, i, dtype=np.int16))
        assert cap._queue.qsize() == 30

        # drain_keep_tail(4) discards stale chunks and keeps ONLY the newest 4 in exact order (41..44)
        cap.drain_keep_tail(4)
        remaining = []
        while (c := cap.read_chunk()) is not None:
            remaining.append(int(c[0]))
        assert remaining == [41, 42, 43, 44]

    def test_record_utterance_adaptive_endpointing_one_word_and_no_mid_utterance_abort(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nconversation:\n  vad_enabled: true\n"
            "  silence_threshold: 0.0025\n  silence_duration: 1.25\n  vad_threshold: 0.30\n"
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()

        voice_chunk = np.full(1280, 4000, dtype=np.int16)   # ~0.12 RMS (80ms)
        silent_chunk = np.zeros(1280, dtype=np.int16)       # 0.0 RMS (80ms)

        # Fake Silero VAD tracking calls (proves continuous feed even on silent chunks + min_speech_ms=96)
        vad_calls: list[float] = []
        has_speech_kwargs: list[dict] = []

        class FakeVAD:
            is_loaded = True

            def reset(self):
                pass

            def speech_prob(self, chunk, sample_rate=16000):
                rms = float(np.sqrt(np.mean((chunk.astype(np.float32) / 32768.0) ** 2)))
                vad_calls.append(rms)
                return 0.9 if rms > 0.01 else 0.05

            def has_speech(self, audio, threshold=0.3, min_speech_ms=160, sample_rate=16000):
                has_speech_kwargs.append({"threshold": threshold, "min_speech_ms": min_speech_ms})
                return True

        app.vad = FakeVAD()  # type: ignore[assignment]

        # 1) Continuous VAD: silent chunk (rms < threshold) STILL feeds vad.speech_prob!
        assert app._is_speech_chunk(silent_chunk, rms_threshold=0.0025, vad_threshold=0.30, use_vad=True) is False
        assert len(vad_calls) == 1 and vad_calls[0] == 0.0

        # 2) Crisp 1-word utterance ("haan" = 1 voice chunk = 80ms) is captured (onset_frames=1, min_speech_ms=96)
        #    and submits via adaptive endpointing after <=0.80s silence (10 silent chunks = 0.80s), NOT 1.25s!
        short_stream = [silent_chunk, voice_chunk] + [silent_chunk] * 20
        for c in short_stream:
            app.capture._enqueue_chunk(c)
        short_audio = app._record_utterance(wait_timeout=3.0, silence_duration=1.25)
        assert short_audio is not None
        # 2 pre_roll chunks (silent+voice) + 10 silent chunks = 12 chunks (0.96s) — ended at 0.80s silence!
        assert len(short_audio) == 12 * 1280
        assert has_speech_kwargs[-1]["min_speech_ms"] == 96

        # 3) Longer utterance (speech_elapsed >= 3.5s) gets full 1.25s breathing pause (16 silent chunks = 1.28s)
        app.capture.drain()
        # 46 voice chunks (~3.68s) + 20 silent chunks; with adaptive threshold, should wait 16 silent chunks (>=1.25s)
        long_chunks = iter([voice_chunk] * 46 + [silent_chunk] * 20)
        app.capture.read_chunk = lambda timeout=0.0: next(long_chunks, None)  # type: ignore[method-assign]
        long_audio = app._record_utterance(wait_timeout=3.0, silence_duration=1.25)
        assert long_audio is not None
        # 46 voice + 16 silent = 62 chunks (4.96s; 16 * 0.08s = 1.28s >= 1.25s)
        assert len(long_audio) == 62 * 1280

        # 4) Prevent mid-utterance abort: if _is_speaking flips True AFTER speech_started, keep recording until pause
        mid_chunks = iter([voice_chunk, voice_chunk, voice_chunk] + [silent_chunk] * 12)
        chunk_idx = {"n": 0}

        def _read_and_flip(timeout=0.0):
            c = next(mid_chunks, None)
            chunk_idx["n"] += 1
            if chunk_idx["n"] == 2:
                app._is_speaking.set()
            return c

        app.capture.read_chunk = _read_and_flip  # type: ignore[method-assign]
        mid_audio = app._record_utterance(wait_timeout=3.0, silence_duration=1.25)
        app._is_speaking.clear()
        assert mid_audio is not None
        assert len(mid_audio) == 13 * 1280  # All 3 voice chunks + 10 silence chunks captured cleanly!


# =============================================================================
# 3. ALL FEATURE USE CASES (DESKTOP, SCREEN, CONTEXT, MODES, NOTES/TIMERS)
# =============================================================================


class TestAllFeatureUseCases:
    """End-to-end journey tests protecting Features 1-4 and instant desktop commands."""

    def test_instant_commands_safety_gate_dry_run_and_repeat_journey(self, monkeypatch):
        gate = SafetyGate(dry_run=True)
        assert gate.evaluate("open_app", "Google Chrome").risk == RiskLevel.SAFE
        assert gate.evaluate("type_text", "rm -rf /tmp/x").needs_confirmation is True

        engine = InstantCommandEngine(gate)
        assert engine.handle("open Chrome").dry_run is True
        assert engine.handle("VS Code khol do").dry_run is True
        assert engine.handle("scroll down").dry_run is True
        assert engine.handle("Explain Python asyncio").matched is False

        # Live scroll + repeat ("thoda aur")
        scrolled: list[int] = []
        engine.safety.dry_run = False
        monkeypatch.setattr(engine, "_cg_scroll", lambda d: (scrolled.append(d) or True, ""))
        assert engine.handle("scroll down").executed is True
        assert engine.handle("thoda aur").executed is True
        assert scrolled == [-6, -6]

    def test_screen_and_fast_context_use_cases(self, tmp_path: Path, monkeypatch):
        # Screen triggers
        assert is_screen_request("screen dekho") is True
        assert is_screen_request("check my screen") is True
        assert is_screen_request("how are you") is False
        img_path = Path("/tmp/s.png")
        sp = build_screen_prompt("error check karo", img_path)
        assert str(img_path) in sp and "read_file" in sp

        # Fast clipboard & tab triggers
        assert detect_context_kind("isko explain karo") == "clipboard"
        assert detect_context_kind("is tab mein kya hai") == "tab"
        assert detect_context_kind("what is polymorphism") is None

        # Empty clipboard speaks helpful hint instead of injecting garbage
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n")
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.cues = MagicMock()
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        monkeypatch.setattr("perla.live_pty.gather_context", lambda kind: ActiveContext(app_name="Code"))
        app._dispatch_user_query("clipboard padho")
        assert injected == []
        assert not app._speak_queue.empty()

        # Non-empty clipboard builds clean single-line context prompt
        ctx = ActiveContext(app_name="Code", snippet="KeyError: 'user_id'", snippet_source="clipboard")
        prompt = build_context_prompt("fix this error", ctx)
        assert "\n" not in prompt and "KeyError: 'user_id'" in prompt

    def test_voice_modes_all_four_and_focus_suppression(self, tmp_path: Path):
        assert parse_mode_command("brief mode on") == ("brief", False)
        assert parse_mode_command("study mode on") == ("study", False)
        assert parse_mode_command("focus mode on") == ("focus", False)
        assert parse_mode_command("normal mode") == ("normal", False)
        assert parse_mode_command("kaunsa mode hai") == (None, True)

        mgr = VoiceModeManager()
        assert mgr.allow_follow_up is True
        mgr.set_mode("brief")
        assert mgr.format_prompt("Hi").startswith("[Brief Mode:")
        mgr.set_mode("study")
        assert mgr.format_prompt("React keys").startswith("[Study Mode:")
        mgr.set_mode("focus")
        assert mgr.allow_follow_up is False

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n")
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app._follow_up_event.set()
        app.handle_hud_action("set_mode", "focus")
        assert app.modes.name == "focus"
        assert app._follow_up_event.is_set() is False

    def test_notes_and_timers_full_lifecycle(self, tmp_path: Path, monkeypatch):
        fired: list[tuple[str, str]] = []
        monkeypatch.setattr("perla.utils.notes_timers.send_macos_notification", lambda t, m: None)
        mgr = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            on_timer_fired=lambda t, m: fired.append((t, m)),
        )

        # Notes lifecycle + empty note guard
        assert "kya likhna" in mgr.handle("note save karo").message
        assert mgr.handle("note save karo review unit tests").matched is True
        assert "review unit tests" in mgr.handle("mere notes padho").message

        # Timer duration parsing + limits + non-hijack of coding questions
        secs, _ = parse_duration_seconds("aadha ghanta baad yaad dilana")
        assert secs == 1800.0
        assert mgr.handle("How does a JavaScript timer work?").matched is False
        assert "24 hours" in mgr.handle("set a timer for 48 hours").message

        # Real short timer fires cleanly
        assert mgr.handle("remind me in 0.05 seconds to stretch").matched is True
        time.sleep(0.15)
        assert len(fired) == 1 and "stretch" in fired[0][1]


# =============================================================================
# 3B. ADAPTIVE VOICE BARGE-IN UNIT & INTEGRATION TESTS
# =============================================================================


class TestAdaptiveBargeIn:
    """Unit & live-PTY integration tests for interrupting Perla on headphones AND MacBook speakers."""

    def test_headphones_barge_in_requires_sustained_speech_after_grace(self):
        from perla.audio.barge_in import AdaptiveBargeInDetector, BargeInSettings

        det = AdaptiveBargeInDetector(BargeInSettings(required_frames=3, grace_seconds=0.45))

        # Inside grace window -> never interrupts
        for t in (0.1, 0.2, 0.3, 0.4):
            assert (
                det.evaluate(
                    mic_rms=0.08, vad_prob=0.95, tts_rms=0.20, elapsed_since_speak=t, using_speakers=False
                )
                is False
            )

        # Quiet or low-VAD frames -> no trigger
        assert (
            det.evaluate(
                mic_rms=0.01, vad_prob=0.95, tts_rms=0.20, elapsed_since_speak=0.6, using_speakers=False
            )
            is False
        )
        assert (
            det.evaluate(
                mic_rms=0.05, vad_prob=0.30, tts_rms=0.20, elapsed_since_speak=0.7, using_speakers=False
            )
            is False
        )

        # 3 consecutive real speech frames -> interrupts on 3rd frame!
        assert (
            det.evaluate(
                mic_rms=0.04, vad_prob=0.80, tts_rms=0.20, elapsed_since_speak=0.8, using_speakers=False
            )
            is False
        )
        assert (
            det.evaluate(
                mic_rms=0.04, vad_prob=0.80, tts_rms=0.20, elapsed_since_speak=0.9, using_speakers=False
            )
            is False
        )
        assert (
            det.evaluate(
                mic_rms=0.04, vad_prob=0.80, tts_rms=0.20, elapsed_since_speak=1.0, using_speakers=False
            )
            is True
        )

    def test_speakers_adaptive_rejects_self_echo_bleed(self):
        from perla.audio.barge_in import AdaptiveBargeInDetector, BargeInSettings

        det = AdaptiveBargeInDetector(BargeInSettings(speaker_mode="adaptive", required_frames=3, grace_seconds=0.45))

        # Calibrate speaker bleed during grace window (~0.030 RMS bleed)
        for t in (0.1, 0.2, 0.3, 0.4):
            assert (
                det.evaluate(
                    mic_rms=0.030, vad_prob=0.85, tts_rms=0.18, elapsed_since_speak=t, using_speakers=True
                )
                is False
            )
        assert 0.025 <= det.echo_rms_ema <= 0.035

        # 20 frames of steady speaker echo (even with high VAD!) must NEVER falsely interrupt Perla
        for i in range(20):
            assert (
                det.evaluate(
                    mic_rms=0.032,
                    vad_prob=0.90,
                    tts_rms=0.18,
                    elapsed_since_speak=0.6 + i * 0.08,
                    using_speakers=True,
                )
                is False
            )

    def test_speakers_adaptive_triggers_on_loud_voice_over_spike(self):
        from perla.audio.barge_in import AdaptiveBargeInDetector, BargeInSettings

        det = AdaptiveBargeInDetector(BargeInSettings(speaker_mode="adaptive", required_frames=3, grace_seconds=0.45))

        # Calibrate echo baseline (~0.028 RMS)
        for t in (0.1, 0.2, 0.3):
            det.evaluate(mic_rms=0.028, vad_prob=0.80, tts_rms=0.15, elapsed_since_speak=t, using_speakers=True)

        # User speaks louder/closer over speakers (~0.085 RMS > 0.028 * 1.9) -> triggers on 3rd frame
        results = [
            det.evaluate(
                mic_rms=0.085, vad_prob=0.88, tts_rms=0.15, elapsed_since_speak=0.7 + i * 0.08, using_speakers=True
            )
            for i in range(3)
        ]
        assert results == [False, False, True]

    def test_speakers_adaptive_triggers_during_inter_word_pause_gap(self):
        from perla.audio.barge_in import AdaptiveBargeInDetector, BargeInSettings

        det = AdaptiveBargeInDetector(BargeInSettings(speaker_mode="adaptive", required_frames=2, grace_seconds=0.45))

        # During a pause between Perla's words (tts_rms < 0.015), normal speaking volume interrupts cleanly
        assert (
            det.evaluate(
                mic_rms=0.022, vad_prob=0.78, tts_rms=0.002, elapsed_since_speak=0.8, using_speakers=True
            )
            is False
        )
        assert (
            det.evaluate(
                mic_rms=0.022, vad_prob=0.78, tts_rms=0.002, elapsed_since_speak=0.9, using_speakers=True
            )
            is True
        )

    def test_speakers_off_mode_never_interrupts_on_speakers(self):
        from perla.audio.barge_in import AdaptiveBargeInDetector, BargeInSettings

        det = AdaptiveBargeInDetector(BargeInSettings(speaker_mode="off", required_frames=1, grace_seconds=0.0))
        assert (
            det.evaluate(mic_rms=0.50, vad_prob=0.99, tts_rms=0.0, elapsed_since_speak=1.0, using_speakers=True)
            is False
        )

    def test_live_pty_monitor_barge_in_stops_playback_and_preserves_pre_roll(self, tmp_path: Path, monkeypatch):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n  barge_in: true\n"
            '  barge_in_speaker_mode: "adaptive"\n  barge_in_frames: 2\n  barge_in_grace_seconds: 0.0\n'
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.playback = MagicMock()
        app._is_speaking.set()
        app._speak_started_at = time.monotonic() - 1.0
        app._current_tts_rms = 0.001  # Speaker pause gap

        # Feed 3 chunks of clear user voice (RMS ~ 0.15) into mock capture
        loud_chunk = np.full(1280, 5000, dtype=np.int16)
        chunks = iter([loud_chunk, loud_chunk, loud_chunk])
        monkeypatch.setattr(app.capture, "read_chunk", lambda timeout=0.0: next(chunks, None))
        monkeypatch.setattr("perla.live_pty.is_using_builtin_speakers", lambda: True)

        orig_trigger = app.trigger_barge_in

        def _trigger_and_clear(pre_roll=None):
            orig_trigger(pre_roll=pre_roll)
            app._is_speaking.clear()

        app.trigger_barge_in = _trigger_and_clear  # type: ignore[method-assign]
        app._monitor_barge_in()

        assert app._barge_in_event.is_set() is True
        assert app._barge_in_audio is not None and len(app._barge_in_audio) >= 2
        app.playback.stop.assert_called_once()

        # Quick stop commands ("wait", "ruko", "stop speaking") stop without hitting agy
        assert app._handle_quick_command("wait") is True
        assert app._handle_quick_command("stop speaking") is True

    def test_hardware_aec_source_compiled_binary_and_audio_capture_integration(self, tmp_path: Path, monkeypatch):
        swift_src = REPO_ROOT / "ui" / "PerlaAEC.swift"
        binary = REPO_ROOT / "ui" / "perla-aec"
        assert swift_src.is_file()
        assert binary.is_file() and os.access(binary, os.X_OK)
        assert binary.stat().st_mtime >= swift_src.stat().st_mtime - 2.0, (
            "ui/perla-aec binary is older than ui/PerlaAEC.swift — recompile with swiftc!"
        )

        src = swift_src.read_text(encoding="utf-8")
        assert "kAudioUnitSubType_VoiceProcessingIO" in src
        assert "kAUVoiceIOProperty_OtherAudioDuckingConfiguration" in src

        # Live binary smoke test: streams real 16 kHz mono int16 PCM and exits cleanly
        if sys.platform == "darwin" and not os.environ.get("CI"):
            proc = subprocess.run([str(binary), "--duration", "0.35"], capture_output=True, timeout=6.0)
            assert proc.returncode == 0, f"perla-aec failed: rc={proc.returncode} err={proc.stderr!r}"
            assert len(proc.stdout) >= 4000, f"Too few PCM bytes from perla-aec: {len(proc.stdout)}"

        # AudioCapture hardware-AEC subprocess path is macOS-only
        if sys.platform != "darwin":
            return

        # AudioCapture cleanly slices raw 16kHz PCM stdout chunks from an AEC helper & stops cleanly
        fake_aec = tmp_path / "fake-aec"
        fake_aec.write_text(
            f"#!{sys.executable}\n"
            "import sys, time\n"
            "sys.stdout.buffer.write((b'\\x01\\x00' * 2560))\n"
            "sys.stdout.buffer.flush()\n"
            "sys.stdin.read()\n",
            encoding="utf-8",
        )
        fake_aec.chmod(0o755)

        monkeypatch.setattr("perla.audio.capture._is_builtin_speaker_output", lambda: True)
        cap = AudioCapture(sample_rate=16000, chunk_size=1280, hardware_aec=True, aec_binary=fake_aec)
        cap.start()
        try:
            assert cap.using_hardware_aec is True
            c1 = cap.read_chunk(timeout=1.0)
            c2 = cap.read_chunk(timeout=1.0)
            assert c1 is not None and c1.shape == (1280,) and c1.dtype == np.int16
            assert c2 is not None and c2.shape == (1280,) and c2.dtype == np.int16
            assert int(c1[0]) == 1
        finally:
            cap.stop()
            assert cap.using_hardware_aec is False

        # Automatic fallback: on Bluetooth earbuds (_is_builtin_speaker_output=False), AEC is skipped to preserve A2DP
        monkeypatch.setattr("perla.audio.capture._is_builtin_speaker_output", lambda: False)
        cap_bt = AudioCapture(sample_rate=16000, chunk_size=1280, hardware_aec=True, aec_binary=fake_aec)
        assert cap_bt._should_use_hardware_aec() is False


# =============================================================================
# 4. SWIFT HUD & UI REGRESSION CONTRACTS
# =============================================================================


@pytest.mark.ui
class TestUIContracts:
    """Guards Swift HUD source invariants, compiled binary freshness, IPC bridge, and live execution."""

    def test_swift_source_and_compiled_binary_invariants(self):
        swift_src = REPO_ROOT / "ui" / "PerlaHUD.swift"
        binary = REPO_ROOT / "ui" / "perla-hud"

        assert swift_src.is_file(), "Missing ui/PerlaHUD.swift"
        assert binary.is_file() and os.access(binary, os.X_OK), "Compiled ui/perla-hud binary missing or not executable"
        assert binary.stat().st_mtime >= swift_src.stat().st_mtime - 2.0, (
            "ui/perla-hud binary is older than ui/PerlaHUD.swift — recompile with swiftc!"
        )

        src = swift_src.read_text(encoding="utf-8")
        # 1. Zero square corners behind circular orb & glass bubble
        assert "makeRoundedMaskImage" in src
        assert "panel.hasShadow = false" in src
        # 2. True 3-line wrapping inside pop-out speech bubble (prevents 1-line truncation bug)
        assert "usesSingleLineMode = false" in src
        assert "lineBreakMode = .byWordWrapping" in src
        assert "maximumNumberOfLines = 3" in src
        # 3. Smart left/right auto-flip & multi-monitor clamping
        assert "shouldExpandToRight" in src
        assert 'position.contains("left")' in src
        assert "didChangeScreenParametersNotification" in src
        # 4. All 5 flagship UI features + Mode submenu
        assert "applyMagneticEdgeSnap" in src
        assert "NSPasteboard.general" in src
        assert "handleOrbClicked" in src
        assert "MiniWaveIndicatorView" in src
        assert "enum HUDTheme" in src
        assert "modeChoices" in src
        # 4b. Zero-jump movement animation contract (never resize panel with panel.animator().setFrame!)
        assert "glidePanelOrigin" in src
        assert "CASpringAnimation" in src
        assert "panel.animator().setFrame" not in src
        # 5. User rule: NO emoji badge when idle
        assert "badgeEmoji = nil" in src
        # 6. Stage 2 live streaming caption bubble during listening (excludes static placeholders)
        assert "isLiveListeningTranscript" in src
        assert "listeningPlaceholders" in src
        assert "Perla · Listening" in src

    def test_python_hud_ipc_serialization_and_action_bridge(self, tmp_path: Path):
        sent: list[dict] = []
        hud = PerlaHUD(tmp_path, enabled=False)
        hud._send = sent.append  # type: ignore[method-assign]

        hud.update(
            state="speaking",
            title="Perla · Speaking",
            subtitle="x" * 400,
            backend="agy",
            latency="STT 200ms",
            voice="en-IN-NeerjaExpressiveNeural",
            dry_run=False,
            mode="brief",
        )
        assert len(sent) == 1
        msg = sent[0]
        assert msg["state"] == "speaking"
        assert len(msg["subtitle"]) == 240  # Safe caption truncation
        assert msg["mode"] == "brief"
        assert msg["voice"] == "en-IN-NeerjaExpressiveNeural"

        # Level clamping & throttling
        sent.clear()
        hud.send_level(1.8, min_interval=0.0)
        hud.send_level(-0.5, min_interval=0.0)
        assert sent == [{"level": 1.0}, {"level": 0.0}]

        # Two-way action callback dispatch
        received: list[tuple[str, object]] = []
        hud_cb = PerlaHUD(tmp_path, enabled=False, on_action=lambda a, v=None: received.append((a, v)))
        hud_cb._invoke_action("set_mode", "study")
        hud_cb._invoke_action("push_to_talk", None)
        assert received == [("set_mode", "study"), ("push_to_talk", None)]

    @pytest.mark.skipif(
        sys.platform != "darwin" or bool(os.environ.get("CI")),
        reason="macOS interactive GUI Swift HUD test",
    )
    @pytest.mark.parametrize(
        "position,theme",
        [
            ("right-center", "pearl"),
            ("left-center", "aurora"),
            ("bottom-right", "midnight"),
        ],
    )
    def test_compiled_hud_binary_handles_all_states_and_exits_cleanly(self, position: str, theme: str):
        binary = REPO_ROOT / "ui" / "perla-hud"
        proc = subprocess.Popen(
            [str(binary), "--position", position, "--theme", theme, "--ephemeral"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None
        try:
            sequence = [
                {"state": "idle", "title": "Perla", "subtitle": "", "mode": "normal"},
                {"state": "listening", "title": "Perla · Listening", "subtitle": "Sun rahi hoon...", "level": 0.6},
                {"state": "listening", "title": "Perla · Listening", "subtitle": "Check my screen", "level": 0.7},
                {"state": "listening", "title": "Perla · Listening", "subtitle": "Check my screen and explain this error", "level": 0.75},
                {"state": "processing", "title": "Perla · Thinking", "subtitle": "Check my screen and explain this error", "level": 0.2},
                {
                    "state": "speaking",
                    "title": "Perla · Speaking",
                    "subtitle": "UI regression smoke test passing cleanly across left, right, and themes!",
                    "level": 0.85,
                },
                {"state": "screen", "title": "Perla · Screen", "subtitle": "Watching screen..."},
                {"state": "action", "title": "Perla · Focus", "subtitle": "Focus mode on", "mode": "focus"},
                {"state": "muted", "title": "Perla · Muted", "subtitle": ""},
                {"state": "idle", "title": "Perla", "subtitle": "", "level": 0.0},
            ]
            for payload in sequence:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                time.sleep(0.06)
            proc.stdin.close()
            rc = proc.wait(timeout=5.0)
            err = proc.stderr.read() if proc.stderr else ""
            assert rc == 0, f"HUD exited with rc={rc}, stderr={err!r}"
            assert err == "", f"Unexpected HUD stderr: {err!r}"
        finally:
            if proc.poll() is None:
                proc.kill()


# =============================================================================
# 5. OPTIONAL LIVE SPOKEN-AUDIO MLX WHISPER WAKE E2E (`pytest -m live`)
# =============================================================================


@pytest.mark.live
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Apple Silicon MLX test")
class TestLiveWakeAudioE2E:
    """Real spoken 'Hey Perla' audio through local Metal MLX Whisper fast-wake + RAM cache."""

    def test_real_spoken_hey_perla_wakes_with_dual_model_ram_cache(self):
        import soundfile as sf

        from perla.stt.whisper_mlx import _DualModelCache

        cfg = load_config(REPO_ROOT / "config.yaml")
        stt = WhisperMLXEngine(
            model=cfg.stt.model,
            wake_model=cfg.stt.wake_model,
            batch_size=cfg.stt.batch_size,
            language=cfg.stt.language,
            task=cfg.stt.task,
            romanize_devanagari=cfg.stt.romanize_devanagari,
            initial_prompt=cfg.stt.initial_prompt,
        )
        stt.load()
        assert len(_DualModelCache._models) >= 2

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            subprocess.run(
                ["say", "-o", tmp.name, "--data-format=LEI16@16000", "Hey Perla, check my battery"],
                check=True,
            )
            audio, sr = sf.read(tmp.name, dtype="int16")

        transcript = stt.transcribe(audio, sample_rate=sr, fast_wake=True)
        matched, remainder = match_wake_phrase(
            transcript, phrase=cfg.wake.phrase, aliases=cfg.wake.aliases
        )
        assert matched is True, f"Live wake failed on transcript: {transcript!r}"
        assert "battery" in remainder.lower()

    def test_live_apple_speech_streaming_end_to_end_latency(self):
        import soundfile as sf

        from perla.stt.apple_speech import AppleSpeechSTTEngine

        engine = AppleSpeechSTTEngine(
            binary_path=REPO_ROOT / "ui" / "perla-stt",
            locale="en_IN",
            engine_mode="apple",
            streaming_partials=True,
        )
        avail, detail, installed = engine.check_available()
        assert avail is True, f"Apple SpeechAnalyzer unavailable: {detail}"
        assert installed

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            subprocess.run(
                [
                    "say",
                    "-o",
                    tmp.name,
                    "--data-format=LEI16@16000",
                    "Hey Perla, check my screen and explain this error",
                ],
                check=True,
            )
            audio, sr = sf.read(tmp.name, dtype="int16")

        partials: list[str] = []
        session = engine.start_stream(on_partial=partials.append, sample_rate=sr)
        assert session is not None
        # Stream 16kHz PCM in 80ms chunks (1280 samples) just like live AudioCapture
        for i in range(0, len(audio), 1280):
            session.feed(audio[i : i + 1280], sample_rate=sr)
            time.sleep(0.015)

        t_fin = time.monotonic()
        final_text = session.finish(timeout=4.0)
        fin_ms = (time.monotonic() - t_fin) * 1000.0

        assert len(partials) >= 2, f"Expected progressive live partials, got {partials!r}"
        assert "screen" in final_text.lower() and "error" in final_text.lower(), (
            f"Unexpected Apple Speech final transcript: {final_text!r}"
        )
        assert fin_ms < 1500.0, f"Finalize took too long: {fin_ms:.1f}ms"


# =============================================================================
# 6. STAGE 2 STREAMING STT (NATIVE macOS 26 SpeechAnalyzer + HYBRID/FALLBACK)
# =============================================================================


class TestStreamingSTTStage2:
    """Guards ui/PerlaSTT.swift, AppleSpeechSTTEngine modes/fallbacks, live HUD partials, and doctor."""

    def test_perla_stt_source_binary_check_wav_and_stdin_contract(self, tmp_path: Path):
        swift_src = REPO_ROOT / "ui" / "PerlaSTT.swift"
        binary = REPO_ROOT / "ui" / "perla-stt"

        assert swift_src.is_file(), "Missing ui/PerlaSTT.swift"
        assert binary.is_file() and os.access(binary, os.X_OK), "Compiled ui/perla-stt missing or not executable"
        assert binary.stat().st_mtime >= swift_src.stat().st_mtime - 2.0, (
            "ui/perla-stt binary is older than ui/PerlaSTT.swift — recompile with swiftc!"
        )

        src = swift_src.read_text(encoding="utf-8")
        assert "SpeechAnalyzer" in src
        assert "SpeechTranscriber" in src
        assert ".volatileResults" in src
        assert ".fastResults" in src
        assert "--test-wav" in src
        assert "--check" in src

        mac_ver = platform.mac_ver()[0] if sys.platform == "darwin" else ""
        mac_major = int(mac_ver.split(".")[0]) if mac_ver and mac_ver.split(".")[0].isdigit() else 0
        if sys.platform != "darwin" or os.environ.get("CI") or mac_major < 26:
            return

        # 1) --check probe
        chk = subprocess.run([str(binary), "--check", "--locale", "en_IN"], capture_output=True, text=True, timeout=6.0)
        assert chk.returncode == 0, f"perla-stt --check failed: {chk.stderr!r}"
        info = json.loads(chk.stdout.strip().splitlines()[-1])
        assert info["available"] is True
        assert info["locale"]
        assert len(info["installed_locales"]) >= 1

        # 2) Empty stdin exits cleanly with empty final text (no hang/crash)
        empty = subprocess.run(
            [str(binary), "--locale", "en_IN"],
            input=b"",
            capture_output=True,
            timeout=6.0,
        )
        assert empty.returncode == 0
        empty_events = [json.loads(ln) for ln in empty.stdout.decode().splitlines() if ln.strip()]
        assert any(ev.get("type") == "final" and ev.get("text") == "" for ev in empty_events)

        # 3) Deterministic --test-wav smoke test with real spoken WAV
        wav_path = tmp_path / "stage2_probe.wav"
        subprocess.run(
            ["say", "-o", str(wav_path), "--data-format=LEI16@16000", "Check my screen and explain this error"],
            check=True,
            timeout=8.0,
        )
        wav_proc = subprocess.run(
            [str(binary), "--locale", "en_IN", "--test-wav", str(wav_path)],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert wav_proc.returncode == 0, f"perla-stt --test-wav failed: {wav_proc.stderr!r}"
        events = [json.loads(ln) for ln in wav_proc.stdout.splitlines() if ln.strip()]
        partials = [ev["text"] for ev in events if ev.get("type") == "partial"]
        finals = [ev["text"] for ev in events if ev.get("type") == "final"]
        assert len(partials) >= 2, f"Expected live partial updates, got {partials!r}"
        assert finals and "screen" in finals[-1].lower() and "error" in finals[-1].lower()

    def test_apple_speech_engine_modes_fallback_and_property_proxies(self, tmp_path: Path):
        from perla.stt.apple_speech import AppleSpeechSTTEngine

        calls: list[dict] = []

        class FakeWhisper:
            language = "en"
            task = "transcribe"
            romanize_devanagari = True
            initial_prompt = "Hey Perla"
            wake_prompt = "Hey Perla, Perla."

            def load(self):
                calls.append({"op": "load"})

            def transcribe(self, audio, sample_rate=16000, fast_wake=False):
                calls.append({"op": "transcribe", "fast_wake": fast_wake, "n": len(audio)})
                return "Hey Perla Chrome khol do" if fast_wake else "screen dekho aur error fix karo"

        missing_bin = tmp_path / "does-not-exist-stt"
        fallback = FakeWhisper()
        eng = AppleSpeechSTTEngine(
            binary_path=missing_bin,
            locale="en_IN",
            engine_mode="apple",
            streaming_partials=True,
            fallback=fallback,  # type: ignore[arg-type]
        )

        # Missing binary -> unavailable, start_stream returns None, seamless fallback to Whisper!
        avail, _, _ = eng.check_available()
        assert avail is False
        assert eng.start_stream() is None
        eng.load()
        assert calls[0] == {"op": "load"}

        pcm = np.zeros(1600, dtype=np.int16)
        assert eng.transcribe(pcm, fast_wake=False) == "screen dekho aur error fix karo"
        assert eng.transcribe(pcm, fast_wake=True) == "Hey Perla Chrome khol do"

        # Apple mode with stream_final already ready returns immediately without hitting Whisper
        calls.clear()
        assert eng.transcribe(pcm, fast_wake=False, stream_final="Check my battery.") == "Check my battery."
        assert calls == []

        # Apple mode drops silence phantoms from stream_final and falls back cleanly to Whisper
        assert eng.transcribe(pcm, fast_wake=False, stream_final="Thank you for watching!") == "screen dekho aur error fix karo"
        assert len(calls) == 1 and calls[0]["fast_wake"] is False

        # Hybrid mode uses Whisper for Hinglish-accurate finalization, falling back to stream_final if Whisper returns ""
        eng.engine_mode = "hybrid"
        calls.clear()
        assert eng.transcribe(pcm, fast_wake=False, stream_final="Scream decor.") == "screen dekho aur error fix karo"
        assert len(calls) == 1

        fallback_empty = MagicMock()
        fallback_empty.transcribe.return_value = ""
        eng_empty = AppleSpeechSTTEngine(
            binary_path=missing_bin,
            engine_mode="hybrid",
            fallback=fallback_empty,
        )
        assert eng_empty.transcribe(pcm, fast_wake=False, stream_final="Check git status") == "Check git status"

        # Whisper-only mode never opens streaming helper even when available
        eng.engine_mode = "whisper"
        eng._available = True
        assert eng.start_stream() is None

        # Dynamic config property proxies propagate to fallback Whisper engine
        eng.language = "hi"
        eng.task = "translate"
        eng.romanize_devanagari = False
        eng.initial_prompt = "Custom prompt"
        eng.wake_prompt = "Hey Perla."
        assert fallback.language == "hi"
        assert fallback.task == "translate"
        assert fallback.romanize_devanagari is False
        assert fallback.initial_prompt == "Custom prompt"
        assert fallback.wake_prompt == "Hey Perla."

    @pytest.mark.skipif(sys.platform == "win32", reason="AppleSpeechSTTEngine streaming partials test is POSIX/macOS-only")
    def test_live_pty_streams_partials_to_hud_during_recording_and_hot_reloads(self, tmp_path: Path):
        fake_stt = tmp_path / "fake-perla-stt"
        fake_stt.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "if '--check' in sys.argv:\n"
            "    print(json.dumps({'available': True, 'locale': 'en_IN', 'installed_locales': ['en_IN']}))\n"
            "    sys.exit(0)\n"
            "print(json.dumps({'type': 'ready', 'locale': 'en_IN', 'prepare_ms': 1}), flush=True)\n"
            "total = 0\n"
            "emitted = 0\n"
            "while True:\n"
            "    data = sys.stdin.buffer.read(2560)\n"
            "    if not data:\n"
            "        break\n"
            "    total += len(data)\n"
            "    if total >= 2560 and emitted < 1:\n"
            "        print(json.dumps({'type': 'partial', 'text': 'Check'}), flush=True)\n"
            "        emitted = 1\n"
            "    elif total >= 5120 and emitted < 2:\n"
            "        print(json.dumps({'type': 'partial', 'text': 'Check my screen'}), flush=True)\n"
            "        emitted = 2\n"
            "print(json.dumps({'type': 'final', 'text': 'Check my screen.', 'finalize_ms': 5}), flush=True)\n",
            encoding="utf-8",
        )
        fake_stt.chmod(0o755)

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "stt:\n  engine: apple\n  streaming_partials: true\n  apple_locale: en_IN\n"
            "conversation:\n  vad_enabled: false\n  silence_threshold: 0.0025\n  silence_duration: 1.25\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.stt.binary_path = fake_stt
        app.stt._available = True

        hud_events: list[dict] = []
        app.hud = MagicMock()
        app.hud.update.side_effect = lambda **kw: hud_events.append(kw)

        voice_chunk = np.full(1280, 4000, dtype=np.int16)
        silent_chunk = np.zeros(1280, dtype=np.int16)
        chunks = iter([voice_chunk, voice_chunk, voice_chunk] + [silent_chunk] * 12)
        orig_start_stream = app.stt.start_stream
        active_session: list = []

        def _capture_stream(*args, **kwargs):
            s = orig_start_stream(*args, **kwargs)
            active_session.append(s)
            return s

        app.stt.start_stream = _capture_stream  # type: ignore[method-assign]

        def _paced_read(timeout=0.0):
            if active_session and active_session[0] is not None:
                active_session[0]._ready_event.wait(timeout=2.0)
            c = next(chunks, None)
            time.sleep(0.025)
            return c

        app.capture.read_chunk = _paced_read  # type: ignore[method-assign]
        audio = app._record_utterance(wait_timeout=2.0, silence_duration=1.25)
        assert audio is not None
        assert app._last_stream_final == "Check my screen."

        listening_subs = [e.get("subtitle") for e in hud_events if e.get("state") == "listening"]
        assert "Check" in listening_subs
        assert "Check my screen" in listening_subs

        # Hot-reload updates stt.engine, streaming_partials, and apple_locale live
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "stt:\n  engine: whisper\n  streaming_partials: false\n  apple_locale: en_US\n"
            "conversation:\n  vad_enabled: false\n",
            encoding="utf-8",
        )
        assert app.reload_config() is True
        assert app.stt.engine_mode == "whisper"
        assert app.stt.streaming_partials is False
        assert app.stt.locale == "en_US"

    def test_doctor_reports_streaming_stt_check(self):
        from perla.doctor import run_doctor

        report = run_doctor(REPO_ROOT / "config.yaml", check_screen=False)
        by_name = {c["name"]: c for c in report["checks"]}
        if sys.platform == "win32":
            assert "Faster-Whisper STT" in by_name
            return
        assert "Streaming STT (macOS SpeechAnalyzer)" in by_name
        stt_check = by_name["Streaming STT (macOS SpeechAnalyzer)"]
        mac_ver = platform.mac_ver()[0] if sys.platform == "darwin" else ""
        mac_major = int(mac_ver.split(".")[0]) if mac_ver and mac_ver.split(".")[0].isdigit() else 0
        if sys.platform == "darwin" and not os.environ.get("CI") and mac_major >= 26:
            assert stt_check["ok"] is True
            assert "SpeechAnalyzer ready" in stt_check["detail"]


# =============================================================================
# 7. HINGLISH LISTENING & SPEAKING ACCURACY UPGRADES (OPTION 1)
# =============================================================================


class TestHinglishListeningAndSpeakingUpgrades:
    """Guards audio pre-conditioning, fuzzy sleep matching, one-breath re-decode, and Hinglish TTS."""

    def test_normalize_speech_audio_dc_hpf_soft_voice_and_silence_cap(self):
        sr = 16000
        t = np.arange(sr // 2, dtype=np.float32) / sr  # 0.5s

        # 1) Pure digital silence stays silent
        zeros = np.zeros(1600, dtype=np.float32)
        out_zero = normalize_speech_audio(zeros, sample_rate=sr)
        assert out_zero.dtype == np.float32
        assert float(np.max(np.abs(out_zero))) == 0.0

        # 2) Pure DC offset collapses to zero
        dc_only = np.full(1600, 0.35, dtype=np.float32)
        out_dc = normalize_speech_audio(dc_only, sample_rate=sr)
        assert float(np.max(np.abs(out_dc))) < 1e-5

        # 3) Very quiet noise (peak <= 1e-3) is never amplified; small noise (peak=0.002) is capped at 6.0x
        tiny_noise = 0.0005 * np.sin(2.0 * np.pi * 440.0 * t)
        assert float(np.max(np.abs(normalize_speech_audio(tiny_noise, sample_rate=sr)))) <= 0.0006

        low_noise = 0.002 * np.sin(2.0 * np.pi * 440.0 * t)
        out_low = normalize_speech_audio(low_noise, sample_rate=sr)
        assert float(np.max(np.abs(out_low))) <= 0.013  # max 6x gain -> ~0.012, never blown up to 0.80

        # 4) Soft voice with DC offset + 25Hz desk rumble: removes DC, cuts rumble, boosts soft speech cleanly
        voice = 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
        rumble = 0.08 * np.sin(2.0 * np.pi * 25.0 * t)
        soft_with_dc = 0.25 + voice + rumble
        out_voice = normalize_speech_audio(soft_with_dc, sample_rate=sr)
        assert abs(float(np.mean(out_voice))) < 1e-3
        assert 0.40 <= float(np.max(np.abs(out_voice))) <= 0.85

        # 5) Normal soft speech (peak=0.15) scales cleanly to target peak ~0.80 without clipping
        soft_mid = 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
        out_mid = normalize_speech_audio(soft_mid, sample_rate=sr)
        assert 0.75 <= float(np.max(np.abs(out_mid))) <= 0.81

    def test_match_sleep_command_and_quick_command_wiring(self, tmp_path: Path):
        # Exact + phonetic confusions + Hinglish + fuzzy near-misses match cleanly
        for phrase in (
            "Go to sleep",
            "Go to Select",
            "go to select.",
            "go to slip",
            "go to sleek",
            "good night",
            "so jao",
            "So, Joe.",
            "bas karo",
            "go to sleeep",
            "sleep pearla",
            "stop listenin",
        ):
            assert match_sleep_command(phrase) is True, f"Expected sleep match for {phrase!r}"

        # Coding / SQL / longer prompts are NEVER hijacked
        for non_sleep in (
            "Select all rows from users",
            "select * from orders where id = 1",
            "select user_id",
            "Go to settings and check",
            "Go to settings",
            "Go to definition",
            "Stop the server",
            "Stop my docker container",
            "Explain this error",
            "Check git status",
            "",
        ):
            assert match_sleep_command(non_sleep) is False, f"False sleep match on {non_sleep!r}"

        # Wired into PerlaLivePTY._handle_quick_command
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n", encoding="utf-8")
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app._follow_up_event.set()

        assert app._handle_quick_command("Go to Select") is True
        assert app._follow_up_event.is_set() is False
        assert app._handle_quick_command("Select all rows from users") is False

    def test_hinglish_tts_phonetic_normalizer(self):
        # Respellings + capitalization + dash smoothing
        src = "Accha — thoda zyada samajh aaya, khayal rakhna, chahiye toh batao aur code khatam karo."
        out = normalize_hinglish_for_indian_english_tts(src)
        assert out == "Achha, thodaa zyaada samujh aaya, khayaal rakhna, chaahiye toh bataao aur code khutam karo."

        # Additional variants (achchha, jyada, samjhao, hyphen spacing)
        out2 = normalize_hinglish_for_indian_english_tts("Achchha - jyada detail mein samjhao.")
        assert out2 == "Achha, zyaada detail mein samjhaao."

        # English coding terms & hyphenated identifiers remain completely untouched
        code_text = "Run pytest on whisper-large-v3-turbo with --mode accept-edits and check async TypeError."
        assert normalize_hinglish_for_indian_english_tts(code_text) == code_text

    def test_edge_tts_script_aware_routing_and_normalization(self, monkeypatch):
        import types

        # 1) Direct routing check for en-IN-* voices
        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%")
        v_dev, t_dev = eng.resolve_voice_and_text("ये code explain करो")
        assert v_dev == "hi-IN-SwaraNeural"
        assert t_dev == "ये code explain करो"

        v_rom, t_rom = eng.resolve_voice_and_text("Accha — thoda samajh aaya, batao.")
        assert v_rom == "en-IN-NeerjaExpressiveNeural"
        assert t_rom == "Achha, thodaa samujh aaya, bataao."

        # 2) Non en-IN voices are left completely untouched
        eng_us = EdgeTTSEngine(voice="en-US-AvaMultilingualNeural", rate="+0%")
        assert eng_us.resolve_voice_and_text("ये samajh aaya") == ("en-US-AvaMultilingualNeural", "ये samajh aaya")

        # 3) End-to-end synthesize() passes routed voice + normalized text into edge_tts.Communicate
        comm_calls: list[dict] = []

        class FakeCommunicate:
            def __init__(self, text: str, voice: str, rate: str) -> None:
                comm_calls.append({"text": text, "voice": voice, "rate": rate})

            async def save(self, path: str) -> None:
                Path(path).write_bytes(b"FAKE_MP3")

        fake_edge_mod = types.SimpleNamespace(Communicate=FakeCommunicate)
        monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_mod)
        fake_pcm = np.zeros(240, dtype=np.float32).tobytes()
        monkeypatch.setattr(
            "perla.tts.edge_tts_engine.subprocess.run",
            lambda *a, **kw: types.SimpleNamespace(stdout=fake_pcm, returncode=0),
        )

        samples1, sr1 = eng.synthesize("ये code explain करो")
        assert sr1 == 24000 and samples1.size == 240
        assert comm_calls[-1] == {
            "text": "ये code explain करो",
            "voice": "hi-IN-SwaraNeural",
            "rate": "+2%",
        }

        samples2, sr2 = eng.synthesize("Thoda zyada samajh chahiye")
        assert sr2 == 24000 and samples2.size == 240
        assert comm_calls[-1] == {
            "text": "Thodaa zyaada samujh chaahiye",
            "voice": "en-IN-NeerjaExpressiveNeural",
            "rate": "+2%",
        }

    def test_one_breath_remainder_primary_redecode(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "conversation:\n  vad_enabled: false\n"
            "stt:\n  model: mlx-community/whisper-large-v3-turbo\n"
            "  wake_model: mlx-community/whisper-small-mlx\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        audio = np.zeros(16000, dtype=np.int16)

        calls: list[dict] = []

        class FakePrimarySTT:
            model = "mlx-community/whisper-large-v3-turbo"
            wake_model = "mlx-community/whisper-small-mlx"
            response = "Hey Perla, mera code explain karo"

            def transcribe(self, audio_in, sample_rate=16000, fast_wake=False):
                calls.append({"fast_wake": fast_wake, "sr": sample_rate})
                return self.response

        fake_stt = FakePrimarySTT()
        app.stt = fake_stt  # type: ignore[assignment]

        # 1) Non-instant Hinglish one-breath remainder triggers primary re-decode (fast_wake=False)
        refined, _ = app._resolve_one_breath_remainder(audio, sample_rate=16000, fast_remainder="mayra code explain")
        assert refined == "mera code explain karo"
        assert len(calls) == 1 and calls[0]["fast_wake"] is False

        # 2) Instant local commands skip primary re-decode for ~1ms latency
        calls.clear()
        refined_instant, _ = app._resolve_one_breath_remainder(audio, sample_rate=16000, fast_remainder="open Chrome")
        assert refined_instant == "open Chrome"
        assert calls == []

        # 3) Fallback to fast_remainder when primary returns empty or misses wake phrase
        fake_stt.response = ""
        refined_empty, _ = app._resolve_one_breath_remainder(audio, sample_rate=16000, fast_remainder="check my battery")
        assert refined_empty == "check my battery"

        fake_stt.response = "completely unrelated without wake word"
        refined_no_wake, _ = app._resolve_one_breath_remainder(audio, sample_rate=16000, fast_remainder="check my battery")
        assert refined_no_wake == "check my battery"

        # 4) Same wake_model and primary model skips redundant re-decode
        calls.clear()
        fake_stt.wake_model = fake_stt.model
        refined_same, _ = app._resolve_one_breath_remainder(audio, sample_rate=16000, fast_remainder="mera code explain karo")
        assert refined_same == "mera code explain karo"
        assert calls == []
