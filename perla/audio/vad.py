"""Lightweight local Silero VAD (ONNX Runtime) for accurate human speech detection."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Silero VAD v4 expects 512 samples per frame at 16 kHz (32 ms)
_FRAME_SAMPLES_16K = 512


def find_silero_vad_model(base_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate bundled silero_vad.onnx (from openwakeword or local models dir)."""
    candidates: list[Path] = []
    if base_dir is not None:
        candidates.append(base_dir / "models" / "silero_vad.onnx")
        candidates.append(base_dir / "assets" / "silero_vad.onnx")

    try:
        import openwakeword

        oww_model = Path(openwakeword.__file__).parent / "resources" / "models" / "silero_vad.onnx"
        candidates.append(oww_model)
    except Exception:
        pass

    for path in candidates:
        if path.is_file():
            return path
    return None


class SileroVAD:
    """
    Ultra-light ONNX Silero VAD (~5 MB RAM, <0.5% CPU on Apple Silicon).

    Distinguishes real human speech from background fan noise, clicks, typing,
    and room hum so Whisper isn't fed silence/noise that causes hallucination loops.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        base_dir: Optional[Path] = None,
        sample_rate: int = 16000,
    ) -> None:
        self.model_path = model_path
        self.base_dir = base_dir
        self.sample_rate = sample_rate
        self._session = None
        self._lock = threading.Lock()
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._remainder = np.zeros(0, dtype=np.float32)

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> bool:
        """Load silero_vad.onnx via onnxruntime. Returns False cleanly if unavailable."""
        path = self.model_path or find_silero_vad_model(self.base_dir)
        if path is None or not path.is_file():
            logger.warning("silero_vad.onnx not found; falling back to RMS-only VAD")
            return False

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.model_path = path
            self.reset()
            logger.info("Silero VAD loaded from %s", path)
            return True
        except Exception as e:
            logger.warning("Failed to load Silero VAD (%s); falling back to RMS-only VAD", e)
            self._session = None
            return False

    def reset(self) -> None:
        """Reset streaming LSTM state and leftover sample buffer."""
        with self._lock:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)
            self._remainder = np.zeros(0, dtype=np.float32)

    @staticmethod
    def _to_float32(audio: np.ndarray) -> np.ndarray:
        if audio.dtype == np.int16:
            return audio.astype(np.float32) / 32768.0
        if audio.dtype != np.float32:
            return audio.astype(np.float32)
        return audio

    def speech_prob(self, chunk: np.ndarray, sample_rate: Optional[int] = None) -> float:
        """
        Compute max human-speech probability (0.0..1.0) across frames in `chunk`.

        Maintains streaming LSTM state across consecutive calls.
        """
        if self._session is None:
            return 1.0  # Pass-through if model not loaded

        sr = sample_rate or self.sample_rate
        f32 = self._to_float32(chunk).reshape(-1)
        if f32.size == 0:
            return 0.0

        with self._lock:
            buf = np.concatenate([self._remainder, f32]) if self._remainder.size else f32
            n_frames = buf.size // _FRAME_SAMPLES_16K
            if n_frames == 0:
                self._remainder = buf
                return 0.0

            sr_arr = np.array(sr, dtype=np.int64)
            max_prob = 0.0
            for i in range(n_frames):
                start = i * _FRAME_SAMPLES_16K
                frame = buf[start : start + _FRAME_SAMPLES_16K][np.newaxis, :]
                out, hn, cn = self._session.run(
                    None,
                    {
                        "input": frame,
                        "sr": sr_arr,
                        "h": self._h,
                        "c": self._c,
                    },
                )
                self._h = hn
                self._c = cn
                prob = float(out[0][0])
                if prob > max_prob:
                    max_prob = prob

            self._remainder = buf[n_frames * _FRAME_SAMPLES_16K :]
            return max_prob

    def is_speech(
        self,
        chunk: np.ndarray,
        threshold: float = 0.5,
        sample_rate: Optional[int] = None,
    ) -> bool:
        """Return True if `chunk` contains human speech above `threshold`."""
        return self.speech_prob(chunk, sample_rate=sample_rate) >= threshold

    def has_speech(
        self,
        audio: np.ndarray,
        threshold: float = 0.5,
        min_speech_ms: int = 160,
        sample_rate: Optional[int] = None,
    ) -> bool:
        """
        Stateless utterance-level speech check (does not disturb streaming state).

        Returns True only if at least `min_speech_ms` of frames exceed `threshold`.
        """
        if self._session is None:
            return True

        sr = sample_rate or self.sample_rate
        f32 = self._to_float32(audio).reshape(-1)
        n_frames = f32.size // _FRAME_SAMPLES_16K
        if n_frames == 0:
            return False

        frame_ms = (_FRAME_SAMPLES_16K / sr) * 1000.0
        needed_frames = max(1, int(round(min_speech_ms / frame_ms)))

        h = np.zeros((2, 1, 64), dtype=np.float32)
        c = np.zeros((2, 1, 64), dtype=np.float32)
        sr_arr = np.array(sr, dtype=np.int64)
        speech_frames = 0

        for i in range(n_frames):
            start = i * _FRAME_SAMPLES_16K
            frame = f32[start : start + _FRAME_SAMPLES_16K][np.newaxis, :]
            out, h, c = self._session.run(
                None,
                {"input": frame, "sr": sr_arr, "h": h, "c": c},
            )
            if float(out[0][0]) >= threshold:
                speech_frames += 1
                if speech_frames >= needed_frames:
                    return True

        return False
