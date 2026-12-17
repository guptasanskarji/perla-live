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
from perla.live_pty import PerlaLivePTY, _sanitize_pty_prompt, is_self_echo
from perla.stt.whisper_mlx import WhisperMLXEngine, devanagari_to_roman, is_hallucination
from perla.tts.text_cleaner import clean_for_speech, split_sentences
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

        # Dual-model Whisper + English/Roman Hinglish contract
        assert "whisper-large-v3-turbo" in cfg.stt.model
        assert cfg.stt.wake_model and "whisper-small" in cfg.stt.wake_model
        assert cfg.stt.task == "translate"
        assert cfg.stt.romanize_devanagari is True
        assert cfg.stt.initial_prompt and "hey perla" in cfg.stt.initial_prompt.lower()

        # Free expressive Indian English/Hinglish voice contract
        assert cfg.tts.engine == "edge"
        assert cfg.tts.edge_voice == "en-IN-NeerjaExpressiveNeural"
        assert cfg.tts.fallback_to_macos_say is True

        # Conversation safety & Bluetooth stability contract
        assert cfg.conversation.silence_duration >= 1.5
        assert cfg.conversation.vad_enabled is True
        assert cfg.conversation.barge_in is True
        assert cfg.conversation.barge_in_headphones_only is True
        assert cfg.conversation.hot_reload is True
        assert cfg.audio.prefer_builtin_mic is True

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
            initial_prompt="Hey Perla, Perla, agy",
        )
        stt._mlx_whisper = FakeMLX()
        stt._loaded = True

        out = stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=True)
        assert out == "Hey Perla"
        assert captured["path_or_hf_repo"] == "mlx-community/whisper-small-mlx"
        assert captured["language"] == "en"
        assert captured["task"] == "transcribe"
        assert captured["initial_prompt"] == "Hey Perla, Perla, agy"
        assert captured["no_speech_threshold"] == 0.85
        assert captured["logprob_threshold"] == -1.5

        # Soft wake speech with borderline avg_logprob is NOT discarded during fast_wake
        class SoftWakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                return {"text": "Hey Perla", "segments": [{"avg_logprob": -1.35, "no_speech_prob": 0.72}]}

        stt._mlx_whisper = SoftWakeMLX()
        assert stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=True) == "Hey Perla"
        # Same borderline segment is still filtered in strict primary mode
        assert stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False) == ""

        # Primary query mode uses large-v3-turbo + translate
        stt._mlx_whisper = FakeMLX()
        captured.clear()
        stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False)
        assert captured["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
        assert captured["task"] == "translate"
        assert "language" not in captured
        assert captured["initial_prompt"] == "Hey Perla, Perla, agy"
        assert captured["no_speech_threshold"] == 0.6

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
        sp = build_screen_prompt("error check karo", Path("/tmp/s.png"))
        assert "/tmp/s.png" in sp and "read_file" in sp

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
        # 5. User rule: NO emoji badge when idle
        assert "badgeEmoji = nil" in src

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

    @pytest.mark.skipif(sys.platform != "darwin", reason="macOS native Swift HUD test")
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
                {"state": "processing", "title": "Perla · Thinking", "subtitle": "Checking tests...", "level": 0.2},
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
