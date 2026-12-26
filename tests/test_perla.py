"""Comprehensive test suite for clean-room Perla."""

from __future__ import annotations

import sys
import threading
import time
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import yaml

from perla.audio.capture import AudioCapture
from perla.audio.cues import AudioCues
from perla.audio.playback import AudioPlayback
from perla.audio.vad import SileroVAD
from perla.config import CuesConfig, PerlaConfig, load_config
from perla.live_pty import PerlaLivePTY
from perla.stt.whisper_mlx import (
    WhisperMLXEngine,
    devanagari_to_roman,
    has_repetition_loop,
    is_hallucination,
)
from perla.tts.text_cleaner import clean_for_speech, split_sentences
from perla.wake.phrase_detector import match_wake_phrase


class TestConfigAndCleanRoomGlue:
    def test_load_config_defaults_yaml_and_env(self, tmp_path: Path, monkeypatch):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "wake": {"phrase": "hey perla", "unknown_extra_key": 123},
                    "tts": {"engine": "edge", "edge_voice": "en-IN-NeerjaNeural"},
                    "audio": {"prefer_builtin_mic": False},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("PERLA_BACKEND", "claude")
        monkeypatch.setenv("PERLA_TTS_ENGINE", "macos")
        cfg = load_config(cfg_file)
        assert cfg.wake.phrase == "hey perla"
        assert cfg.audio.prefer_builtin_mic is False
        assert cfg.gateway.active_backend == "claude"
        assert cfg.tts.engine == "macos"

    def test_wake_phrase_matching(self):
        assert match_wake_phrase("Hey Perla") == (True, "")
        assert match_wake_phrase("Hey, Perla! Open Chrome please") == (True, "Open Chrome please")
        assert match_wake_phrase("Hey Paula, check battery", aliases=["hey paula"]) == (True, "check battery")
        assert match_wake_phrase("Just a normal coding question") == (False, "")
        assert match_wake_phrase("") == (False, "")

    def test_text_cleaner_and_sentence_splitter(self):
        md = (
            "## Summary\n\n"
            "Use `pytest -q` and check [the docs](https://example.com/docs).\n"
            "```python\nprint('ignore code')\n```\n"
            "- **Fast** & clean! Visit https://example.org right now."
        )
        cleaned = clean_for_speech(md)
        assert "print('ignore code')" not in cleaned
        assert "https://" not in cleaned
        assert "pytest -q" in cleaned
        assert "the docs" in cleaned
        assert "Fast" in cleaned

        chunks = split_sentences("First sentence done. Second sentence is here! Ready?")
        assert chunks == ["First sentence done.", "Second sentence is here!", "Ready?"]

    def test_synthesized_clean_room_wav_assets_exist_and_are_valid(self):
        assets_dir = Path(__file__).resolve().parent.parent / "assets"
        for name in ("ding.wav", "send.wav", "error.wav"):
            p = assets_dir / name
            assert p.is_file()
            with wave.open(str(p), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 24000
                assert wf.getnframes() > 1000

    def test_cues_disabled_does_not_launch_process(self, tmp_path: Path, monkeypatch):
        called = False

        def fail_popen(*a, **kw):
            nonlocal called
            called = True
            raise AssertionError("Should not run when disabled")

        monkeypatch.setattr("perla.audio.cues.subprocess.Popen", fail_popen)
        cues = AudioCues(CuesConfig(enabled=False), AudioPlayback(), tmp_path)
        cues.play_wake()
        cues.play_send()
        cues.play_error()
        assert called is False


class TestWhisperHallucinationFilter:
    def test_catches_real_repetition_loops(self):
        assert has_repetition_loop("that's it, " * 12)
        assert has_repetition_loop("you can't take the red one, " * 8)
        assert has_repetition_loop("I'm going to be doing " + "a little bit of " * 10)
        assert is_hallucination("that's it, that's it, that's it, that's it")
        assert is_hallucination("you can't take the red one, " * 5)

    def test_catches_stray_foreign_script_and_silence_phantoms(self):
        assert is_hallucination("We're going to just get the대다 we're going to do the same.")
        assert is_hallucination("Thanks for watching!")
        assert is_hallucination("Thank you.")
        assert is_hallucination("   ")

    def test_catches_low_confidence_segments(self):
        assert is_hallucination(
            "Hello there",
            segments=[{"no_speech_prob": 0.91, "compression_ratio": 1.1, "avg_logprob": -0.4}],
        )
        assert is_hallucination(
            "Hello there",
            segments=[{"no_speech_prob": 0.1, "compression_ratio": 2.9, "avg_logprob": -0.4}],
        )
        assert is_hallucination(
            "Hello there",
            segments=[{"no_speech_prob": 0.1, "compression_ratio": 1.1, "avg_logprob": -1.6}],
        )

    def test_allows_normal_english_and_hinglish(self):
        assert not is_hallucination("Hey Perla, laptop ki battery kitni hai?")
        assert not is_hallucination("No no no, wait a second, check GitHub.")
        assert not is_hallucination("Light Kokoro use kar lo.")
        assert not is_hallucination(
            "Open Chrome and check my repos",
            segments=[{"no_speech_prob": 0.05, "compression_ratio": 1.2, "avg_logprob": -0.2}],
        )


class TestSileroVAD:
    def test_silero_vad_loads_and_rejects_silence_and_white_noise(self):
        base_dir = Path(__file__).resolve().parent.parent
        vad = SileroVAD(base_dir=base_dir, sample_rate=16000)
        loaded = vad.load()
        assert loaded is True
        assert vad.is_loaded is True

        silence = np.zeros(16000, dtype=np.int16)
        assert vad.speech_prob(silence[:1280]) < 0.2
        assert vad.has_speech(silence, threshold=0.5) is False

        rng = np.random.default_rng(42)
        fan_noise = (rng.normal(0, 0.02, 16000) * 32767).astype(np.int16)
        assert vad.has_speech(fan_noise, threshold=0.5) is False


class TestBargeInAndHotReload:
    def _make_app(self, tmp_path: Path) -> tuple[PerlaLivePTY, Path]:
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "wake": {"phrase": "hey perla", "speech_threshold": 0.015},
                    "tts": {
                        "engine": "edge",
                        "edge_voice": "en-IN-NeerjaNeural",
                        "edge_rate": "+10%",
                    },
                    "conversation": {
                        "vad_enabled": False,
                        "barge_in": True,
                        "hot_reload": True,
                    },
                    "ui": {"enabled": False},
                }
            )
        )
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        return app, cfg_path

    def test_trigger_barge_in_stops_playback_and_preserves_preroll(self, tmp_path: Path):
        app, _ = self._make_app(tmp_path)
        app.playback = MagicMock()
        app._speak_queue.put("queued sentence 1")
        app._speak_queue.put("queued sentence 2")

        chunk = np.ones(1280, dtype=np.int16) * 500
        app.trigger_barge_in(pre_roll=[chunk])

        assert app._barge_in_event.is_set()
        app.playback.stop.assert_called_once()
        assert app._speak_queue.empty()
        assert app._barge_in_audio is not None
        assert len(app._barge_in_audio) == 1

    def test_play_interruptible_exits_quickly_on_barge_in(self, tmp_path: Path):
        app, _ = self._make_app(tmp_path)
        playing = {"active": True}

        class FakePlayback:
            def play_async(self, samples, sr):
                playing["active"] = True

            @property
            def is_playing(self):
                return playing["active"]

            def stop(self):
                playing["active"] = False

        app.playback = FakePlayback()

        def interrupt_soon():
            time.sleep(0.06)
            app.trigger_barge_in()

        t = threading.Thread(target=interrupt_soon)
        t.start()
        t0 = time.monotonic()
        completed = app._play_interruptible(np.zeros(24000, dtype=np.float32), 24000)
        elapsed = time.monotonic() - t0
        t.join()

        assert completed is False
        assert elapsed < 0.4

    def test_hot_config_reload_updates_tts_and_ignores_invalid_yaml(self, tmp_path: Path):
        app, cfg_path = self._make_app(tmp_path)
        assert app.config.tts.edge_voice == "en-IN-NeerjaNeural"
        assert app.config.wake.phrase == "hey perla"

        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "wake": {"phrase": "hey nova", "speech_threshold": 0.025},
                    "tts": {
                        "engine": "edge",
                        "edge_voice": "en-IN-NeerjaExpressiveNeural",
                        "edge_rate": "+0%",
                    },
                    "stt": {"language": "en", "initial_prompt": "custom prompt"},
                    "conversation": {"vad_enabled": False, "barge_in": True, "hot_reload": True},
                    "ui": {"enabled": False},
                }
            )
        )
        assert app.reload_config() is True
        assert app.config.wake.phrase == "hey nova"
        assert app.config.wake.speech_threshold == 0.025
        assert app.config.tts.edge_voice == "en-IN-NeerjaExpressiveNeural"
        assert app.tts.voice == "en-IN-NeerjaExpressiveNeural"
        assert app.tts.rate == "+0%"
        assert app.stt.initial_prompt == "custom prompt"

        cfg_path.write_text("tts: [broken: yaml: ::\n")
        assert app.reload_config() is False
        assert app.config.wake.phrase == "hey nova"


class TestBluetoothAudioStability:
    def test_capture_rechunks_variable_bluetooth_frames_to_exact_1280(self):
        cap = AudioCapture(sample_rate=16000, chunk_size=1280)
        cap._hw_sample_rate = 16000
        for frame_len in (240, 512, 320, 480, 1024, 256):
            cap._push_samples(np.ones(frame_len, dtype=np.int16) * 100)

        c1 = cap.read_chunk()
        c2 = cap.read_chunk()
        c3 = cap.read_chunk()
        assert c1 is not None and c1.shape == (1280,) and c1.dtype == np.int16
        assert c2 is not None and c2.shape == (1280,) and c2.dtype == np.int16
        assert c3 is None
        assert cap._pending.size == 272

    def test_capture_downsamples_48k_to_16k_exact_chunks(self):
        cap = AudioCapture(sample_rate=16000, chunk_size=1280)
        cap._hw_sample_rate = 48000
        cap._push_samples(np.ones(3840, dtype=np.int16) * 500)
        c1 = cap.read_chunk()
        assert c1 is not None and c1.shape == (1280,)
        assert int(c1[0]) == 500

    def test_capture_prefers_builtin_mac_mic_over_bluetooth_hfp(self, monkeypatch):
        import sounddevice as sd

        fake_devices = [
            {"name": "realme Buds Wireless 3", "max_input_channels": 1, "max_output_channels": 0},
            {"name": "realme Buds Wireless 3", "max_input_channels": 0, "max_output_channels": 2},
            {"name": "MacBook Pro Microphone", "max_input_channels": 1, "max_output_channels": 0},
        ]
        monkeypatch.setattr(sd, "query_devices", lambda *a, **kw: fake_devices)
        monkeypatch.setattr(sd.default, "device", [0, 1])

        cap_auto = AudioCapture(prefer_builtin_mic=True)
        assert cap_auto._resolve_input_device() == 2

        cap_bt = AudioCapture(prefer_builtin_mic=False)
        assert cap_bt._resolve_input_device() is None

        cap_explicit = AudioCapture(device=0, prefer_builtin_mic=True)
        assert cap_explicit._resolve_input_device() == 0


class TestGlobalMuteAndScreenAwareness:
    def _make_app(self, tmp_path: Path) -> PerlaLivePTY:
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "wake": {"phrase": "hey perla"},
                    "tts": {"engine": "edge"},
                    "conversation": {"vad_enabled": False},
                    "ui": {"enabled": False},
                }
            )
        )
        cfg = load_config(str(cfg_path))
        return PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)

    def test_global_mute_toggle_and_hud_action(self, tmp_path: Path):
        app = self._make_app(tmp_path)
        app.playback = MagicMock()
        app.hud = MagicMock()
        app._speak_queue.put("pending reply")
        app._follow_up_event.set()

        assert app.is_muted is False
        app.handle_hud_action("toggle_mute")
        assert app.is_muted is True
        app.playback.stop.assert_called_once()
        assert app._speak_queue.empty()
        assert not app._follow_up_event.is_set()
        assert app.hud.update.call_args.kwargs["state"] == "muted"

        app.handle_hud_action("toggle_mute")
        assert app.is_muted is False
        assert app.hud.update.call_args.kwargs["state"] == "idle"

    def test_screen_request_detection_english_and_hinglish(self):
        from perla.utils.screen import build_screen_prompt, is_screen_request

        assert is_screen_request("Perla screen dekho")
        assert is_screen_request("Mera screen dekho aur error batao")
        assert is_screen_request("Check my screen please")
        assert is_screen_request("What's on my screen right now?")
        assert is_screen_request("Yeh error dekho terminal mein")
        assert is_screen_request("Take a screenshot and explain")
        assert not is_screen_request("What is my battery level?")
        assert not is_screen_request("Git commit kar do")

        img_path = Path("/tmp/screen_1.png")
        prompt = build_screen_prompt("Yeh error dekho", img_path)
        assert str(img_path) in prompt
        assert "read_file" in prompt

    def test_dispatch_screen_request_success_and_permission_fallback(self, tmp_path: Path, monkeypatch):
        import perla.live_pty as live_pty_mod

        app = self._make_app(tmp_path)
        app.cues = MagicMock()
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        fake_img = tmp_path / "screen_123.png"
        fake_img.write_bytes(b"PNG")
        monkeypatch.setattr(live_pty_mod, "capture_screen", lambda: (fake_img, None))

        app._dispatch_user_query("Screen dekho aur fix batao")
        assert len(injected) == 1
        assert str(fake_img) in injected[0]
        assert "Screen dekho aur fix batao" in injected[0]

        injected.clear()
        monkeypatch.setattr(
            live_pty_mod,
            "capture_screen",
            lambda: (None, "macOS Screen Recording permission off hai."),
        )
        app._dispatch_user_query("Check my screen")
        assert injected == []
        assert app._speak_queue.get_nowait() == "macOS Screen Recording permission off hai."


class TestSelfEchoPrevention:
    def test_is_self_echo_catches_perla_own_voice_snippets(self):
        from perla.live_pty import is_self_echo

        spoken = "Exact bug pakad liya! Awesome, chalo React wahin se continue karte hain."
        assert is_self_echo("Exact.", spoken, elapsed_seconds=0.8) is True
        assert is_self_echo("Awesome.", spoken, elapsed_seconds=1.2) is True
        assert is_self_echo("Exact bug pakad liya", spoken, elapsed_seconds=2.0) is True
        assert is_self_echo("Awesome.", spoken, elapsed_seconds=6.0) is False
        assert is_self_echo("Yes", "Yes, done!", elapsed_seconds=0.5) is False
        assert is_self_echo("Continue", spoken, elapsed_seconds=0.5) is False
        assert is_self_echo("Check my battery level", spoken, elapsed_seconds=0.5) is False

    def test_is_using_builtin_speakers_distinguishes_speakers_vs_earbuds(self, monkeypatch):
        import sounddevice as sd

        from perla.live_pty import is_using_builtin_speakers

        monkeypatch.setattr(sd.default, "device", [0, 1])
        monkeypatch.setattr(
            sd,
            "query_devices",
            lambda dev, kind=None: {"name": "MacBook Pro Speakers"},
        )
        assert is_using_builtin_speakers() is True

        monkeypatch.setattr(
            sd,
            "query_devices",
            lambda dev, kind=None: {"name": "realme Buds Wireless 3"},
        )
        assert is_using_builtin_speakers() is False


class TestLocalActionsDoctorAndModels:
    def test_safety_gate_flags_risky_and_allows_safe(self):
        from perla.actions.safety import RiskLevel, SafetyGate

        gate = SafetyGate(dry_run=False)
        assert gate.evaluate("scroll", "down").allowed is True
        assert gate.evaluate("open_app", "Google Chrome").risk == RiskLevel.SAFE

        d1 = gate.evaluate("type_text", "my password is secret")
        assert d1.allowed is False and d1.needs_confirmation is True and d1.risk == RiskLevel.RISKY

        d2 = gate.evaluate("type_text", "rm -rf /tmp/foo")
        assert d2.needs_confirmation is True

        d3 = gate.evaluate("type_text", "send payment 500")
        assert d3.needs_confirmation is True

    def test_instant_commands_dry_run_confirmation_and_repeat(self, monkeypatch):
        from perla.actions.commands import InstantCommandEngine
        from perla.actions.safety import SafetyGate

        engine = InstantCommandEngine(SafetyGate(dry_run=True))

        r1 = engine.handle("open Chrome")
        assert r1.matched is True and r1.dry_run is True and "Google Chrome" in r1.action_desc

        r2 = engine.handle("VS Code khol do")
        assert r2.matched is True and r2.dry_run is True and "Visual Studio Code" in r2.action_desc

        r3 = engine.handle("scroll down")
        assert r3.matched is True and r3.dry_run is True

        r4 = engine.handle("click at 420, 310")
        assert r4.matched is True and r4.dry_run is True and "420, 310" in r4.action_desc

        assert engine.handle("Explain React useEffect hook").matched is False

        risky = engine.handle("type my password 1234")
        assert risky.matched is True and risky.needs_confirmation is True
        assert engine.has_pending_confirmation is True
        cancelled = engine.handle("cancel")
        assert cancelled.matched is True and cancelled.executed is False
        assert engine.has_pending_confirmation is False

        calls: list[int] = []
        engine.safety.dry_run = False
        monkeypatch.setattr(engine, "_cg_scroll", lambda delta: (calls.append(delta) or True, ""))
        assert engine.handle("scroll down").executed is True
        assert engine.handle("thoda aur").executed is True
        assert calls == [-6, -6]

    def test_push_to_talk_and_stop_now_hud_actions(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.safe_dump({"ui": {"enabled": False}, "conversation": {"vad_enabled": False}}))
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.playback = MagicMock()
        app.hud = MagicMock()

        app.toggle_mute(True)
        assert app.is_muted is True
        app.handle_hud_action("push_to_talk")
        assert app.is_muted is False
        assert app._ptt_event.is_set() is True

        app._speak_queue.put("hello")
        app._follow_up_event.set()
        app.handle_hud_action("stop_now")
        assert not app._ptt_event.is_set()
        assert not app._follow_up_event.is_set()
        assert app._speak_queue.empty()
        assert app.playback.stop.call_count >= 2

    def test_latency_profiler_records_summarizes_and_trims(self, tmp_path: Path):
        from perla.utils.latency import LatencyProfiler

        log = tmp_path / "latency.jsonl"
        prof = LatencyProfiler(log_path=log, max_entries=5)
        for i in range(8):
            prof.record(mode="llm", backend="agy", stt_ms=100 + i * 10, llm_ms=800, tts_first_ms=250, total_ms=1150 + i * 10)

        recent = prof.read_recent(limit=20)
        assert len(recent) == 5
        summary = prof.summarize(limit=20)
        assert summary["count"] == 5
        assert summary["llm_ms"]["median"] == 800.0
        assert summary["tts_first_ms"]["avg"] == 250.0

    def test_perla_doctor_runs_cleanly(self):
        from perla.doctor import run_doctor

        cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
        report = run_doctor(cfg_path, check_screen=False)
        names = [c["name"] for c in report["checks"]]
        assert "Microphone" in names
        assert "Silero ONNX VAD" in names
        if sys.platform == "win32":
            assert "Windows HUD" in names
            assert "Windows ConPTY (pywinpty)" in names
        else:
            assert "Accessibility Permission" in names
            assert "Floating HUD & Hotkeys" in names

    def test_qwen3_tts_engine_routing_and_hot_reload_signature(self):
        from perla.live_pty import _tts_signature
        from perla.tts.qwen3_tts import Qwen3TTSEngine

        calls: list[dict] = []

        class FakeModel:
            sample_rate = 24000

            def generate(self, **kwargs):
                calls.append(kwargs)
                yield types.SimpleNamespace(audio=np.ones(2400, dtype=np.float32), sample_rate=24000)

        engine = Qwen3TTSEngine(
            model="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit",
            instruct="Warm Indian female voice",
            lang_code="english",
        )
        engine._model = FakeModel()
        samples, sr = engine.synthesize("Hello Perla!")
        assert sr == 24000 and samples.shape == (2400,) and samples.dtype == np.float32
        assert calls[0]["instruct"] == "Warm Indian female voice"

        cfg1 = PerlaConfig()
        cfg2 = PerlaConfig()
        cfg2.tts.engine = "qwen3"
        assert _tts_signature(cfg1) != _tts_signature(cfg2)

    def test_devanagari_to_roman_and_translate_mode(self):
        roman = devanagari_to_roman("मुझे ये जानना है कि सर्वम AI कैसे Hinglish improve कर पाया?")
        assert not any("\u0900" <= ch <= "\u097f" for ch in roman)
        assert "AI" in roman and "Hinglish" in roman and "improve" in roman

        seen_kwargs: dict = {}

        class FakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                seen_kwargs.update(kwargs)
                return {"text": "Check सर्वम AI", "segments": []}

        stt = WhisperMLXEngine(task="translate", romanize_devanagari=True)
        stt._mlx_whisper = FakeMLX()
        stt._loaded = True
        out = stt.transcribe(np.zeros(1600, dtype=np.int16))
        assert seen_kwargs["task"] == "translate"
        assert "language" not in seen_kwargs
        assert not any("\u0900" <= ch <= "\u097f" for ch in out)
        assert "Check" in out and "AI" in out

    def test_hud_menu_voice_switch_dry_run_and_level_throttling(self, tmp_path: Path):
        from perla.ui.hud import PerlaHUD

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            'tts:\n  engine: "edge"\n  edge_voice: "en-IN-NeerjaExpressiveNeural"\n  edge_rate: "+2%"\n'
            'ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n'
        )
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()

        app.handle_hud_action("set_voice", "en-US-AvaMultilingualNeural")
        assert app.config.tts.edge_voice == "en-US-AvaMultilingualNeural"
        assert app.tts.voice == "en-US-AvaMultilingualNeural"
        assert 'edge_voice: "en-US-AvaMultilingualNeural"' in cfg_path.read_text()

        assert app.commands.safety.dry_run is False
        app.handle_hud_action("toggle_dry_run")
        assert app.commands.safety.dry_run is True
        app.handle_hud_action("toggle_dry_run")
        assert app.commands.safety.dry_run is False

        sent: list[dict] = []
        hud = PerlaHUD(tmp_path, enabled=False)
        hud._send = sent.append  # type: ignore[method-assign]
        hud.send_level(0.75, min_interval=1.0)
        hud.send_level(0.95, min_interval=1.0)
        assert len(sent) == 1
        assert sent[0] == {"level": 0.75}

    def test_sanitize_pty_prompt_strips_leading_bang_and_fast_wake(self):
        from perla.live_pty import _sanitize_pty_prompt

        assert _sanitize_pty_prompt("! It looks awesome but there is some issue") == "It looks awesome but there is some issue"
        assert _sanitize_pty_prompt("  !! - Check battery") == "Check battery"
        assert _sanitize_pty_prompt("!!!") == ""

        seen: dict = {}

        class FakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                seen.update(kwargs)
                return {"text": "Hey Perla", "segments": []}

        stt = WhisperMLXEngine(
            model="mlx-community/whisper-large-v3-turbo",
            wake_model="mlx-community/whisper-small-mlx",
            task="translate",
            initial_prompt="Hey Perla, Perla, agy",
        )
        stt._mlx_whisper = FakeMLX()
        stt._loaded = True
        assert stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=True) == "Hey Perla"
        assert seen["language"] == "en"
        assert seen["task"] == "transcribe"
        assert seen["path_or_hf_repo"] == "mlx-community/whisper-small-mlx"
        assert seen["initial_prompt"] == "Hey Perla, Perla."

        seen.clear()
        stt.transcribe(np.zeros(1600, dtype=np.int16), fast_wake=False)
        assert seen["task"] == "translate"
        assert seen["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"


class TestContextAndVoiceModes:
    def test_detect_context_kind_and_prompt_builder(self):
        from perla.utils.context import ActiveContext, build_context_prompt, detect_context_kind

        assert detect_context_kind("isko explain karo") == "clipboard"
        assert detect_context_kind("Read my clipboard") == "clipboard"
        assert detect_context_kind("fix this error") == "clipboard"
        assert detect_context_kind("yeh code samjhao") == "clipboard"
        assert detect_context_kind("What page am I on?") == "tab"
        assert detect_context_kind("is tab mein kya hai") == "tab"
        assert detect_context_kind("browser mein kya khula hai") == "tab"
        assert detect_context_kind("How does React useEffect work?") is None

        ctx = ActiveContext(
            app_name="Google Chrome",
            tab_title="React Docs",
            tab_url="https://react.dev/reference/react/useEffect",
            snippet="const [x, setX] = useState(0);",
            snippet_source="clipboard",
        )
        prompt = build_context_prompt("Explain this", ctx)
        assert "\n" not in prompt
        assert "App: Google Chrome" in prompt
        assert "https://react.dev/reference/react/useEffect" in prompt
        assert "Clipboard: const [x, setX] = useState(0);" in prompt
        assert "User request: Explain this" in prompt

    def test_voice_mode_parsing_and_formatting(self):
        from perla.utils.modes import VoiceModeManager, parse_mode_command

        assert parse_mode_command("brief mode on") == ("brief", False)
        assert parse_mode_command("coding mode lagao") == ("brief", False)
        assert parse_mode_command("study mode on") == ("study", False)
        assert parse_mode_command("padhai mode chalu karo") == ("study", False)
        assert parse_mode_command("focus mode on") == ("focus", False)
        assert parse_mode_command("focus mode off") == ("normal", False)
        assert parse_mode_command("normal mode") == ("normal", False)
        assert parse_mode_command("kaunsa mode hai") == (None, True)
        assert parse_mode_command(
            "Can you tell me how macOS focus mode works with notifications and calendars today"
        ) == (None, False)

        mgr = VoiceModeManager()
        assert mgr.name == "normal"
        assert mgr.allow_follow_up is True
        assert mgr.format_prompt("Hi") == "Hi"

        mgr.set_mode("brief")
        assert mgr.format_prompt("What is GIL?").startswith("[Brief Mode:")
        assert mgr.allow_follow_up is True

        mgr.set_mode("focus")
        assert mgr.allow_follow_up is False
        assert "Focus" in mgr.status_message()

    def test_live_pty_voice_modes_and_context_dispatch(self, tmp_path: Path, monkeypatch):
        from perla.utils.context import ActiveContext

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            'ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n  continuous_mode: true\n'
        )
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.cues = MagicMock()
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        app._follow_up_event.set()
        assert app._handle_quick_command("focus mode on") is True
        assert app.modes.name == "focus"
        assert app.modes.allow_follow_up is False
        assert app._follow_up_event.is_set() is False

        app.handle_hud_action("set_mode", "brief")
        assert app.modes.name == "brief"
        app._dispatch_user_query("Explain Python decorators")
        assert len(injected) == 1
        assert injected[0].startswith("[Brief Mode:")
        assert "Explain Python decorators" in injected[0]

        monkeypatch.setattr(
            "perla.live_pty.gather_context",
            lambda kind: ActiveContext(
                app_name="Code",
                snippet="TypeError: cannot read properties of undefined",
                snippet_source="clipboard",
            ),
        )
        app._dispatch_user_query("isko explain karo")
        assert len(injected) == 2
        assert "[Brief Mode:" in injected[1]
        assert "App: Code" in injected[1]
        assert "TypeError: cannot read properties of undefined" in injected[1]


class TestNotesAndTimers:
    def test_duration_parsing_english_hinglish_and_compound(self):
        from perla.utils.notes_timers import format_duration, parse_duration_seconds

        secs, _ = parse_duration_seconds("10 minute ka timer lagao")
        assert secs == 600.0
        secs, _ = parse_duration_seconds("half an hour ka reminder")
        assert secs == 1800.0
        secs, _ = parse_duration_seconds("aadha ghanta baad yaad dilana")
        assert secs == 1800.0
        secs, _ = parse_duration_seconds("1 hour 30 minutes timer")
        assert secs == 5400.0
        secs, _ = parse_duration_seconds("paanch minute baad paani peena")
        assert secs == 300.0
        secs, _ = parse_duration_seconds("set a timer for thirty seconds")
        assert secs == 30.0
        assert format_duration(5400) == "1 hour 30 minutes"
        assert format_duration(45) == "45 seconds"

    def test_notes_save_read_and_empty_edge_case(self, tmp_path: Path):
        from perla.utils.notes_timers import NotesAndTimersManager

        notes_file = tmp_path / "notes.md"
        mgr = NotesAndTimersManager(notes_path=notes_file)

        empty_read = mgr.handle("mere notes padho")
        assert empty_read.matched is True and "nahi hai" in empty_read.message

        empty_save = mgr.handle("note save karo")
        assert empty_save.matched is True and "kya likhna" in empty_save.message
        assert not notes_file.exists()

        r1 = mgr.handle("note save karo kal subah React revise karna hai")
        assert r1.matched is True and "React revise" in r1.message
        r2 = mgr.handle("save note check PR comments before standup")
        assert r2.matched is True

        read_back = mgr.handle("read my notes")
        assert read_back.matched is True
        assert "PR comments" in read_back.message
        assert "React revise" in read_back.message

    def test_timers_fire_status_cancel_limits_and_non_hijack(self, tmp_path: Path, monkeypatch):
        from perla.utils.notes_timers import NotesAndTimersManager

        fired: list[tuple[str, str]] = []
        monkeypatch.setattr("perla.utils.notes_timers.send_macos_notification", lambda t, m: None)
        mgr = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            on_timer_fired=lambda t, m: fired.append((t, m)),
        )

        assert mgr.handle("Explain how setTimeout timer works in JavaScript").matched is False

        over = mgr.handle("set a timer for 30 hours")
        assert over.matched is True and "24 hours" in over.message
        assert mgr.active_timer_count == 0

        missing = mgr.handle("set a timer")
        assert missing.matched is True and "Kitne time" in missing.message

        r_fire = mgr.handle("remind me in 0.05 seconds to drink water")
        assert r_fire.matched is True and "drink water" in r_fire.message
        deadline = time.monotonic() + 1.0
        while not fired and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(fired) == 1
        assert "drink water" in fired[0][1]

        mgr.handle("10 minute baad yaad dilana stretch karna hai")
        mgr.handle("5 minute ka timer lagao")
        assert mgr.active_timer_count == 2
        st = mgr.handle("timers check karo")
        assert st.matched is True and "stretch karna hai" in st.message
        cn = mgr.handle("timer cancel karo")
        assert cn.matched is True and mgr.active_timer_count == 0

    def test_live_pty_handles_notes_and_timers_locally(self, tmp_path: Path, monkeypatch):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text('ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n')
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.notes_timers.notes_path = tmp_path / "notes.md"
        monkeypatch.setattr("perla.utils.notes_timers.send_macos_notification", lambda t, m: None)

        assert app._handle_quick_command("note save karo buy coffee beans") is True
        assert "buy coffee beans" in (tmp_path / "notes.md").read_text(encoding="utf-8")

        assert app._handle_quick_command("15 minute ka timer lagao") is True
        assert app.notes_timers.active_timer_count == 1
        assert app._handle_quick_command("cancel timer") is True
        assert app.notes_timers.active_timer_count == 0


class TestOpenSourceAgyConversationPortability:
    def test_repo_config_has_no_hardcoded_personal_conversation_id(self):
        repo_cfg = Path(__file__).resolve().parent.parent / "config.yaml"
        raw = yaml.safe_load(repo_cfg.read_text(encoding="utf-8"))
        extra = list(((raw.get("gateway") or {}).get("backends") or {}).get("agy", {}).get("extra_args") or [])
        assert "--conversation" not in extra
        assert not any(str(a).startswith("--conversation") for a in extra)

    def test_agy_conversation_env_override_and_latest_transcript_discovery(self, tmp_path: Path, monkeypatch):
        from perla.live_pty import (
            _build_interactive_cmd,
            _discover_latest_agy_transcript,
            _extract_agy_conversation_id,
        )

        cfg = load_config(str(Path(__file__).resolve().parent.parent / "config.yaml"))
        monkeypatch.setattr("perla.live_pty.load_secrets_env", lambda: {})
        monkeypatch.delenv("PERLA_AGY_CONVERSATION", raising=False)
        assert _extract_agy_conversation_id(cfg) is None
        assert "--conversation" not in _build_interactive_cmd(cfg, "agy")

        monkeypatch.setenv("PERLA_AGY_CONVERSATION", "conv-user-123")
        assert _extract_agy_conversation_id(cfg) == "conv-user-123"
        cmd = _build_interactive_cmd(cfg, "agy")
        assert "--conversation" in cmd and "conv-user-123" in cmd

        fake_home = tmp_path / "home"
        t_dir = fake_home / ".gemini/antigravity-cli/brain/auto-conv/.system_generated/logs"
        t_dir.mkdir(parents=True)
        t_file = t_dir / "transcript.jsonl"
        t_file.write_text('{"step":"ok"}\n', encoding="utf-8")
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
        assert _discover_latest_agy_transcript(since_epoch=0.0) == t_file
