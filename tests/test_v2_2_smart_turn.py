"""Unit tests for V2-2: Acoustic Semantic End-of-Turn (`SmartTurnDetector`)."""

from __future__ import annotations

import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.stt.endpointing import compute_adaptive_silence_timeout
from perla.stt.smart_turn import SmartTurnDetector, TurnDecision


def _make_falling_complete_audio(sr: int = 16000) -> np.ndarray:
    """Voice with falling declarative pitch and clean energy decay + trailing pause."""
    t_speech = np.arange(int(0.8 * sr), dtype=np.float32) / sr
    # Pitch drops from 180 Hz -> 125 Hz and amplitude fades smoothly
    f0 = np.linspace(180.0, 125.0, t_speech.size, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    env = np.linspace(0.35, 0.04, t_speech.size, dtype=np.float32)
    speech = env * (np.sin(phase) + 0.5 * np.sin(2.0 * phase) + 0.25 * np.sin(3.0 * phase))
    pause = np.zeros(int(0.4 * sr), dtype=np.float32)
    return np.concatenate([speech, pause]).astype(np.float32)


def _make_rising_incomplete_audio(sr: int = 16000) -> np.ndarray:
    """Voice with rising mid-thought pitch and sustained energy right up to the end."""
    t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    # Pitch rises sharply from 130 Hz -> 240 Hz with sustained energy (no pause yet)
    f0 = np.linspace(130.0, 240.0, t.size, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    env = np.linspace(0.18, 0.34, t.size, dtype=np.float32)
    sig = env * (np.sin(phase) + 0.5 * np.sin(2.0 * phase) + 0.25 * np.sin(3.0 * phase))
    return sig.astype(np.float32)


class _FakeONNXSession:
    def __init__(self, input_shape: tuple, output_value: np.ndarray) -> None:
        self._shape = input_shape
        self._output = output_value
        self.received_shapes: list[tuple[int, ...]] = []

    def get_inputs(self):
        return [types.SimpleNamespace(name="input_features", shape=list(self._shape))]

    def run(self, _output_names, feed_dict: dict[str, np.ndarray]):
        arr = feed_dict["input_features"]
        self.received_shapes.append(tuple(arr.shape))
        return [self._output]


class TestSmartTurnONNXPath:
    def test_missing_model_path_never_fakes_onnx_ready(self, tmp_path: Path):
        det = SmartTurnDetector(model_path=tmp_path / "missing_smart_turn.onnx")
        assert det.onnx_ready is False
        assert "fallback" in det.status_detail.lower()

    def test_onnx_3d_whisper_log_mel_complete_and_incomplete(self, tmp_path: Path):
        model_file = tmp_path / "smart-turn-v3.2-cpu.onnx"
        model_file.write_bytes(b"fake-onnx")

        # High completion probability -> fast silence timeout
        sess_complete = _FakeONNXSession((1, 80, 800), np.array([[0.89]], dtype=np.float32))
        det_c = SmartTurnDetector(
            model_path=model_file,
            threshold=0.55,
            session_factory=lambda p: sess_complete,
        )
        assert det_c.onnx_ready is True
        audio = _make_falling_complete_audio()
        dec_c = det_c.predict(audio, speech_duration=1.2, silence_elapsed=0.25)
        assert dec_c.source == "smart_turn_onnx"
        assert dec_c.is_complete is True
        assert dec_c.probability == pytest.approx(0.89, abs=1e-3)
        assert dec_c.recommended_silence_s <= 0.36
        assert sess_complete.received_shapes == [(1, 80, 800)]

        # Low completion probability (2-class logits favoring incomplete) -> extended hold
        sess_inc = _FakeONNXSession((1, 80, 800), np.array([[2.2, -1.8]], dtype=np.float32))
        det_i = SmartTurnDetector(
            model_path=model_file,
            threshold=0.55,
            session_factory=lambda p: sess_inc,
        )
        dec_i = det_i.predict(audio, speech_duration=1.2, silence_elapsed=0.25)
        assert dec_i.source == "smart_turn_onnx"
        assert dec_i.is_complete is False
        assert dec_i.probability < 0.10
        assert dec_i.recommended_silence_s >= 1.50

    def test_onnx_2d_raw_waveform_input(self, tmp_path: Path):
        model_file = tmp_path / "smart-turn-raw.onnx"
        model_file.write_bytes(b"fake-onnx")
        sess_raw = _FakeONNXSession((1, 128000), np.array([1.5], dtype=np.float32))
        det = SmartTurnDetector(
            model_path=model_file,
            threshold=0.55,
            session_factory=lambda p: sess_raw,
        )
        dec = det.predict(_make_falling_complete_audio())
        assert dec.source == "smart_turn_onnx"
        assert dec.is_complete is True
        assert dec.probability > 0.75
        assert sess_raw.received_shapes == [(1, 128000)]


class TestSmartTurnProsodyFallback:
    def test_complete_english_and_hinglish_commands_shorten_silence(self):
        det = SmartTurnDetector(enabled=True, model_path=None, threshold=0.55)
        audio = _make_falling_complete_audio()

        for phrase in (
            "Open Chrome",
            "What is the weather in New Delhi?",
            "Screen dekho aur error fix karo",
            "Naya feature start kariye",
        ):
            dec = det.predict(
                audio,
                partial_text=phrase,
                speech_duration=1.8,
                silence_elapsed=0.25,
                base_short=0.80,
                base_long=1.25,
            )
            assert dec.source == "prosody_heuristic"
            assert dec.is_complete is True, f"Expected complete for {phrase!r}, got {dec}"
            assert dec.probability >= 0.72
            assert dec.recommended_silence_s <= 0.48

    def test_mid_thought_hinglish_and_english_pauses_extend_silence(self):
        det = SmartTurnDetector(enabled=True, model_path=None, threshold=0.55)
        audio = _make_rising_incomplete_audio()

        for phrase in (
            "mujhe ek file dhundni hai aur",
            "ye code dekho matlab",
            "ek minute toh",
            "check the logs because",
            "I was thinking and",
            "wait a second um",
        ):
            dec = det.predict(
                audio,
                partial_text=phrase,
                speech_duration=2.1,
                silence_elapsed=0.25,
                base_short=0.80,
                base_long=1.25,
            )
            assert dec.source == "prosody_heuristic"
            assert dec.is_complete is False, f"Expected incomplete for {phrase!r}, got {dec}"
            assert dec.probability < 0.55
            assert dec.recommended_silence_s >= 1.45

    def test_pure_acoustic_prosody_without_partial_text(self):
        det = SmartTurnDetector(enabled=True, model_path=None, threshold=0.55)
        dec_complete = det.predict(
            _make_falling_complete_audio(),
            partial_text="",
            speech_duration=1.2,
            silence_elapsed=0.30,
        )
        dec_incomplete = det.predict(
            _make_rising_incomplete_audio(),
            partial_text="",
            speech_duration=1.2,
            silence_elapsed=0.10,
        )
        assert dec_complete.probability > dec_incomplete.probability + 0.15
        assert dec_complete.recommended_silence_s < dec_incomplete.recommended_silence_s

    def test_disabled_smart_turn_returns_baseline(self):
        det = SmartTurnDetector(enabled=False)
        dec = det.predict(_make_falling_complete_audio(), speech_duration=1.5, base_short=0.80, base_long=1.25)
        assert dec.source == "disabled"
        assert dec.recommended_silence_s == pytest.approx(0.80)

    def test_endpointing_delegates_to_smart_turn(self):
        det = SmartTurnDetector(enabled=True, model_path=None)
        t_hold = compute_adaptive_silence_timeout(
            "mujhe ek file dhundni hai aur",
            speech_duration=2.0,
            smart_turn=det,
            audio_tail=_make_rising_incomplete_audio(),
            silence_elapsed=0.25,
        )
        t_snap = compute_adaptive_silence_timeout(
            "Open Chrome",
            speech_duration=1.2,
            smart_turn=det,
            audio_tail=_make_falling_complete_audio(),
            silence_elapsed=0.25,
        )
        assert t_hold >= 1.45
        assert t_snap <= 0.48


class TestRecordUtteranceSmartTurnWiring:
    def test_config_and_record_utterance_uses_smart_turn(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "stt:\n  engine: whisper\n  smart_turn_enabled: true\n  smart_turn_threshold: 0.55\n"
            "conversation:\n  vad_enabled: false\n  silence_threshold: 0.01\n  silence_duration: 1.25\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        assert cfg.stt.smart_turn_enabled is True
        assert cfg.stt.smart_turn_model_path is None
        assert cfg.stt.smart_turn_threshold == pytest.approx(0.55)

        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()

        # Spy on smart_turn.predict returning crisp 0.32s recommended silence (4 chunks @ 80ms)
        predict_calls: list[float] = []

        def fake_predict(audio, **kwargs):
            predict_calls.append(float(kwargs.get("silence_elapsed", 0.0)))
            return TurnDecision(
                is_complete=True,
                probability=0.92,
                recommended_silence_s=0.32,
                source="smart_turn_onnx",
            )

        app.smart_turn.predict = fake_predict  # type: ignore[method-assign]

        voice_chunk = np.full(1280, 5000, dtype=np.int16)
        silent_chunk = np.zeros(1280, dtype=np.int16)
        # 3 voice chunks (240ms) + 20 silent chunks (1.6s): SmartTurn should finalize right around 4 silent chunks!
        chunks = [voice_chunk] * 3 + [silent_chunk] * 20
        consumed = 0

        def _read_chunk(timeout=0.0):
            nonlocal consumed
            if consumed >= len(chunks):
                return None
            c = chunks[consumed]
            consumed += 1
            return c

        app.capture.read_chunk = _read_chunk  # type: ignore[method-assign]
        audio = app._record_utterance(wait_timeout=1.0, silence_duration=1.25)

        assert audio is not None
        assert len(predict_calls) >= 1
        assert predict_calls[0] >= 0.24 - 1e-6
        # Must have stopped much earlier than the 1.25s (16 silent chunks) baseline!
        assert consumed <= 9
