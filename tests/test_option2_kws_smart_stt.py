"""Unit tests for Option 2: Streaming KWS, Smart Hybrid STT, Adaptive Endpointing, and Lazy Idle Unload."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from perla.audio.wake_word import StreamingWakeWordDetector
from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.stt.apple_speech import AppleSpeechSTTEngine, should_accept_apple_final
from perla.stt.endpointing import compute_adaptive_silence_timeout
from perla.stt.faster_whisper_engine import FasterWhisperEngine
from perla.stt.whisper_mlx import WhisperMLXEngine, _DualModelCache


class _FakeOWWModel:
    """Minimal openWakeWord-compatible mock model for deterministic frame scoring tests."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = list(scores)
        self.calls: list[int] = []
        self.reset_count: int = 0

    def predict(self, frame: np.ndarray) -> dict[str, float]:
        self.calls.append(len(frame))
        score = self._scores.pop(0) if self._scores else 0.0
        return {"hey_perla": score}

    def reset(self) -> None:
        self.reset_count += 1


class TestStreamingWakeWordDetector:
    def test_missing_path_or_missing_file_never_fakes_ready(self, tmp_path: Path):
        det_unset = StreamingWakeWordDetector(model_path=None)
        assert det_unset.load() is False
        assert det_unset.is_ready is False
        assert det_unset.process_frame(np.zeros(1280, dtype=np.int16)) == (False, 0.0)

        det_missing = StreamingWakeWordDetector(model_path=tmp_path / "nonexistent_hey_perla.onnx")
        assert det_missing.load() is False
        assert det_missing.is_ready is False
        assert "not found" in det_missing.status_detail.lower()

    def test_graceful_fallback_when_openwakeword_not_installed(self, tmp_path: Path, monkeypatch):
        fake_onnx = tmp_path / "hey_perla.onnx"
        fake_onnx.write_bytes(b"fake-onnx-header")
        monkeypatch.setitem(sys.modules, "openwakeword", None)
        monkeypatch.setitem(sys.modules, "openwakeword.model", None)

        det = StreamingWakeWordDetector(model_path=fake_onnx)
        assert det.load() is False
        assert det.is_ready is False
        assert "falling back" in det.status_detail.lower()

    def test_frame_scoring_rechunking_and_cooldown(self, tmp_path: Path):
        fake_onnx = tmp_path / "hey_perla.onnx"
        fake_onnx.write_bytes(b"onnx")
        fake_model = _FakeOWWModel([0.12, 0.78, 0.91, 0.85])

        det = StreamingWakeWordDetector(
            model_path=fake_onnx,
            threshold=0.55,
            cooldown_seconds=1.5,
            frame_samples=1280,
            model_loader=lambda path, fw: fake_model,
        )
        assert det.load() is True
        assert det.is_ready is True

        frame = np.zeros(1280, dtype=np.int16)
        # Below threshold
        hit, score = det.process_frame(frame, now=10.0)
        assert hit is False and abs(score - 0.12) < 1e-6

        # Above threshold -> triggers & resets model state
        hit, score = det.process_frame(frame, now=10.08)
        assert hit is True and abs(score - 0.78) < 1e-6
        assert fake_model.reset_count == 1

        # Inside cooldown window -> suppressed even with high score
        hit, score = det.process_frame(frame, now=10.50)
        assert hit is False and abs(score - 0.91) < 1e-6

        # After cooldown expires + arbitrary float32 chunk rechunking (640 + 640 = 1280)
        half = np.zeros(640, dtype=np.float32)
        assert det.process_frame(half, now=11.80) == (False, 0.0)
        hit, score = det.process_frame(half, now=11.88)
        assert hit is True and abs(score - 0.85) < 1e-6
        assert fake_model.calls == [1280, 1280, 1280, 1280]

    def test_skip_wake_model_when_kws_ready(self, tmp_path: Path):
        fake_onnx = tmp_path / "hey_perla.onnx"
        fake_onnx.write_bytes(b"onnx")
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            f"ui:\n  enabled: false\n"
            f"conversation:\n  vad_enabled: false\n"
            f"wake:\n  kws_model_path: {fake_onnx}\n  skip_wake_model_when_kws_ready: true\n"
            f"stt:\n  model: mlx-community/whisper-large-v3-turbo\n  wake_model: mlx-community/whisper-small-mlx\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.kws._model_loader = lambda path, fw: _FakeOWWModel([0.0])

        assert app.stt.wake_model == "mlx-community/whisper-small-mlx"
        assert app._prepare_kws_and_wake_model() is True
        assert app.kws.is_ready is True
        assert app.stt.wake_model is None

        # When skip_wake_model_when_kws_ready is False, wake_model is preserved
        cfg_path.write_text(
            f"ui:\n  enabled: false\n"
            f"conversation:\n  vad_enabled: false\n"
            f"wake:\n  kws_model_path: {fake_onnx}\n  skip_wake_model_when_kws_ready: false\n"
            f"stt:\n  model: mlx-community/whisper-large-v3-turbo\n  wake_model: mlx-community/whisper-small-mlx\n",
            encoding="utf-8",
        )
        app2 = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app2.kws._model_loader = lambda path, fw: _FakeOWWModel([0.0])
        assert app2._prepare_kws_and_wake_model() is True
        assert app2.stt.wake_model == "mlx-community/whisper-small-mlx"


class TestSmartHybridSTT:
    def test_should_accept_clean_english_and_commands(self):
        assert should_accept_apple_final("Open Chrome") is True
        assert should_accept_apple_final("Check git status") is True
        assert should_accept_apple_final("What is the weather in New Delhi?") is True
        assert should_accept_apple_final("Explain how Python decorators work") is True
        assert should_accept_apple_final("Volume up") is True
        assert should_accept_apple_final("Go to sleep") is True
        assert should_accept_apple_final("Stop", confidence=0.92) is True
        assert should_accept_apple_final("Yes", confidence=0.85) is True

    def test_should_escalate_hinglish_garble_low_conf_and_short_ambiguous(self):
        # Hinglish code-switching -> escalate to Whisper
        assert should_accept_apple_final("Chrome khol do") is False
        assert should_accept_apple_final("Screen dekho aur error fix karo") is False
        assert should_accept_apple_final("Laptop ki battery kitni hai?") is False
        assert should_accept_apple_final("Is pdf ko summarize karo") is False
        assert should_accept_apple_final("मुझे बताओ") is False

        # Known phonetic garbles & suspicious consonant-only garbage
        assert should_accept_apple_final("Scream decor.") is False
        assert should_accept_apple_final("Cold dough.") is False
        assert should_accept_apple_final("Check xqzptk status now") is False

        # Low confidence -> escalate
        assert should_accept_apple_final("Open Chrome", confidence=0.55) is False
        assert should_accept_apple_final("Check git status", confidence=0.71) is False

        # Ambiguous single/2-word or silence phantoms -> escalate
        assert should_accept_apple_final("Hm") is False
        assert should_accept_apple_final("Car") is False
        assert should_accept_apple_final("Thank you for watching!") is False
        assert should_accept_apple_final("") is False

    def test_apple_speech_smart_hybrid_routing(self, tmp_path: Path):
        whisper_calls: list[bool] = []

        class FakeWhisper:
            model = "mlx-community/whisper-large-v3-turbo"
            wake_model = "mlx-community/whisper-small-mlx"

            def transcribe(self, audio, sample_rate=16000, fast_wake=False):
                whisper_calls.append(fast_wake)
                return "screen dekho aur error fix karo"

        eng = AppleSpeechSTTEngine(
            binary_path=tmp_path / "missing-stt",
            engine_mode="hybrid",
            smart_hybrid=True,
            fallback=FakeWhisper(),  # type: ignore[arg-type]
        )
        pcm = np.zeros(1600, dtype=np.int16)

        # Clean English fast-path: skips Whisper completely!
        out = eng.transcribe(pcm, stream_final="Open Chrome", stream_confidence=0.95)
        assert out == "Open Chrome"
        assert eng.last_route == "apple_smart_hybrid"
        assert whisper_calls == []

        # Hinglish utterance: escalates to Whisper!
        out_hi = eng.transcribe(pcm, stream_final="Screen dekho aur fix karo", stream_confidence=0.95)
        assert out_hi == "screen dekho aur error fix karo"
        assert eng.last_route == "whisper_hybrid_escalated"
        assert whisper_calls == [False]

        # Low confidence English: escalates to Whisper!
        whisper_calls.clear()
        out_low = eng.transcribe(pcm, stream_final="Open Chrome", stream_confidence=0.45)
        assert out_low == "screen dekho aur error fix karo"
        assert whisper_calls == [False]

        # smart_hybrid=False: always calls Whisper in hybrid mode
        whisper_calls.clear()
        eng.smart_hybrid = False
        out_classic = eng.transcribe(pcm, stream_final="Open Chrome", stream_confidence=0.99)
        assert out_classic == "screen dekho aur error fix karo"
        assert whisper_calls == [False]


class TestAdaptiveEndpointing:
    def test_shortens_on_complete_commands_and_questions(self):
        assert compute_adaptive_silence_timeout("Open Chrome", speech_duration=1.2) == 0.50
        assert compute_adaptive_silence_timeout("Screen dekho", speech_duration=1.0) == 0.50
        assert compute_adaptive_silence_timeout("Yes", speech_duration=0.4) == 0.50
        assert compute_adaptive_silence_timeout("What is the weather in Delhi?", speech_duration=2.1) == 0.50
        assert compute_adaptive_silence_timeout("Laptop ki battery kitni hai", speech_duration=2.0) == 0.50

    def test_extends_on_mid_thought_connectives_and_fillers(self):
        for tail in ("aur", "matlab", "toh", "ki", "and", "but", "because", "so", "like", "um"):
            timeout = compute_adaptive_silence_timeout(f"Check my code {tail}", speech_duration=1.5)
            assert timeout >= 1.35, f"Expected extended timeout for trailing {tail!r}, got {timeout}"

        assert compute_adaptive_silence_timeout("Wait, let me check,", speech_duration=2.0) >= 1.35
        assert compute_adaptive_silence_timeout("I think...", speech_duration=1.5) >= 1.35

    def test_falls_back_to_duration_baselines_when_no_partial(self):
        assert compute_adaptive_silence_timeout("", speech_duration=1.0, base_short=0.80, base_long=1.25) == 0.80
        assert compute_adaptive_silence_timeout("", speech_duration=5.0, base_short=0.80, base_long=1.25) == 1.25

    def test_record_utterance_preserves_kws_preroll_chunks(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "stt:\n  engine: whisper\n"
            "conversation:\n  vad_enabled: false\n  silence_threshold: 0.01\n  silence_duration: 0.5\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()

        pre_chunk = np.full(1280, 123, dtype=np.int16)
        voice_chunk = np.full(1280, 4000, dtype=np.int16)
        silent_chunk = np.zeros(1280, dtype=np.int16)
        stream = iter([voice_chunk, voice_chunk] + [silent_chunk] * 10)
        app.capture.read_chunk = lambda timeout=0.0: next(stream, None)  # type: ignore[method-assign]

        audio = app._record_utterance(
            wait_timeout=1.0,
            silence_duration=0.5,
            pre_roll_chunks=[pre_chunk],
        )
        assert audio is not None
        assert int(audio[0]) == 123


class TestLazyIdleWhisperUnload:
    def test_whisper_mlx_idle_unload_and_transparent_reload(self, monkeypatch):
        load_calls = 0

        class FakeMLX:
            @staticmethod
            def transcribe(audio, **kwargs):
                return {"text": "Hello Perla", "segments": []}

        engine = WhisperMLXEngine(idle_unload_seconds=60.0)

        def fake_load():
            nonlocal load_calls
            load_calls += 1
            engine._mlx_whisper = FakeMLX()
            engine._loaded = True
            engine._last_used_at = 100.0
            _DualModelCache._models[("m", "f16")] = object()

        monkeypatch.setattr(engine, "load", fake_load)
        engine.load()
        assert engine._loaded is True
        assert load_calls == 1

        # Not idle long enough yet
        assert engine.maybe_unload_if_idle(now=130.0) is False
        assert engine._loaded is True

        # Exceeds idle_unload_seconds -> unloads and clears cache
        assert engine.maybe_unload_if_idle(now=161.0) is True
        assert engine._loaded is False
        assert len(_DualModelCache._models) == 0

        # Second unload is a clean no-op
        assert engine.unload_models() is False

        # Transparent reload on next transcribe()
        out = engine.transcribe(np.zeros(1600, dtype=np.int16))
        assert out == "Hello Perla"
        assert load_calls == 2
        assert engine._loaded is True

    def test_faster_whisper_idle_unload_and_transparent_reload(self, monkeypatch):
        created: list[str] = []

        class FakeWhisperModel:
            def __init__(self, name, device="cpu", compute_type="int8"):
                created.append(name)

            def transcribe(self, audio, **kwargs):
                seg = types.SimpleNamespace(
                    text="Check battery",
                    no_speech_prob=0.05,
                    compression_ratio=1.1,
                    avg_logprob=-0.2,
                )
                return [seg], None

        fake_mod = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
        monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)

        eng = FasterWhisperEngine(
            model="mlx-community/whisper-small-mlx",
            wake_model=None,
            idle_unload_seconds=30.0,
        )
        eng.load()
        assert eng._loaded is True
        assert eng._primary_model is not None
        assert len(created) == 1

        # Simulate idle timeout
        eng._last_used_at = 10.0
        assert eng.maybe_unload_if_idle(now=25.0) is False
        assert eng.maybe_unload_if_idle(now=45.0) is True
        assert eng._loaded is False
        assert eng._primary_model is None

        # Disabled when idle_unload_seconds == 0
        eng.idle_unload_seconds = 0.0
        out = eng.transcribe(np.zeros(1600, dtype=np.int16))
        assert out == "Check battery"
        assert len(created) == 2
        assert eng.maybe_unload_if_idle(now=99999.0) is False
