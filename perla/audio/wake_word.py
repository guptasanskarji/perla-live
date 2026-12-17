"""Streaming openWakeWord ONNX wake-word detector with graceful fallback to Silero VAD + Whisper."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _to_int16_mono(chunk: np.ndarray) -> np.ndarray:
    """Convert int16 or float32 mono/multichannel audio to 1-D int16 PCM."""
    arr = np.asarray(chunk)
    if arr.size == 0:
        return np.empty(0, dtype=np.int16)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if arr.dtype == np.int16:
        return arr.reshape(-1)
    f32 = arr.astype(np.float32, copy=False).reshape(-1)
    return np.clip(f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)


class StreamingWakeWordDetector:
    """80ms (1280-sample @ 16kHz) streaming ONNX keyword spotter powered by `openWakeWord`.

    Never fakes a missing `.onnx` model: if `openwakeword` is not installed or the configured
    `.onnx` model path does not exist, `load()` returns `False` and Perla automatically falls
    back to Silero VAD + Whisper phrase wake detection.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        base_dir: Optional[Path] = None,
        threshold: float = 0.5,
        cooldown_seconds: float = 1.5,
        sample_rate: int = 16000,
        frame_samples: int = 1280,
        inference_framework: str = "onnx",
        model_loader: Optional[Callable[[Path, str], Any]] = None,
    ) -> None:
        self.model_path = str(model_path).strip() if model_path else None
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.threshold = float(threshold)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.sample_rate = int(sample_rate)
        self.frame_samples = max(160, int(frame_samples))
        self.inference_framework = (inference_framework or "onnx").strip().lower()
        self._model_loader = model_loader

        self._model: Any = None
        self._resolved_path: Optional[Path] = None
        self._ready: bool = False
        self._status_detail: str = "Disabled (no KWS model configured)"
        self._last_trigger_ts: float = -1e9
        self._last_score: float = 0.0
        self._buffer: np.ndarray = np.empty(0, dtype=np.int16)

    @property
    def is_ready(self) -> bool:
        return self._ready and self._model is not None

    @property
    def resolved_path(self) -> Optional[Path]:
        return self._resolved_path

    @property
    def status_detail(self) -> str:
        return self._status_detail

    @property
    def last_score(self) -> float:
        return self._last_score

    def _resolve_model_path(self) -> Optional[Path]:
        if not self.model_path:
            return None
        candidate = Path(self.model_path).expanduser()
        if candidate.is_file():
            return candidate
        if not candidate.is_absolute() and self.base_dir is not None:
            rel = self.base_dir / candidate
            if rel.is_file():
                return rel
        return None

    def load(self) -> bool:
        """Load the configured `.onnx` wake-word model if available; never fakes missing files."""
        self._ready = False
        self._model = None
        self._resolved_path = None

        if not self.model_path:
            self._status_detail = "Disabled (no wake.kws_model_path configured; using Silero VAD + Whisper)"
            return False

        resolved = self._resolve_model_path()
        if resolved is None:
            self._status_detail = (
                f"KWS model file not found ({self.model_path}); falling back to Silero VAD + Whisper"
            )
            logger.info("%s", self._status_detail)
            return False

        try:
            if self._model_loader is not None:
                model = self._model_loader(resolved, self.inference_framework)
            else:
                from openwakeword.model import Model  # type: ignore[import-not-found]

                try:
                    model = Model(
                        wakeword_models=[str(resolved)],
                        inference_framework=self.inference_framework,
                    )
                except TypeError:
                    model = Model(wakeword_models=[str(resolved)])
        except ImportError:
            self._status_detail = (
                "openwakeword package not installed; falling back to Silero VAD + Whisper"
            )
            logger.info("%s", self._status_detail)
            return False
        except Exception as exc:
            self._status_detail = (
                f"KWS load failed ({exc}); falling back to Silero VAD + Whisper"
            )
            logger.warning("%s", self._status_detail)
            return False

        if model is None or not hasattr(model, "predict"):
            self._status_detail = "Invalid KWS model object (missing predict()); falling back"
            return False

        self._model = model
        self._resolved_path = resolved
        self._ready = True
        self._buffer = np.empty(0, dtype=np.int16)
        self._status_detail = (
            f"Streaming KWS ready ({resolved.name}, threshold={self.threshold:.2f}, "
            f"cooldown={self.cooldown_seconds:.1f}s)"
        )
        logger.info("%s", self._status_detail)
        return True

    def reset(self) -> None:
        """Clear pending audio buffer and underlying model state."""
        self._buffer = np.empty(0, dtype=np.int16)
        self._last_score = 0.0
        if self._model is not None and hasattr(self._model, "reset"):
            try:
                self._model.reset()
            except Exception:
                logger.debug("KWS model reset ignored error", exc_info=True)

    def _score_single_frame(self, frame: np.ndarray) -> float:
        raw = self._model.predict(frame)
        if isinstance(raw, dict):
            scores = [float(v) for v in raw.values() if isinstance(v, (int, float, np.floating))]
            return max(scores) if scores else 0.0
        if isinstance(raw, (int, float, np.floating)):
            return float(raw)
        return 0.0

    def process_frame(
        self,
        chunk: np.ndarray,
        now: Optional[float] = None,
    ) -> tuple[bool, float]:
        """Score an incoming audio chunk in 1280-sample (80ms) steps.

        Returns ``(triggered, max_score)`` while enforcing cooldown between triggers.
        """
        if not self.is_ready:
            return False, 0.0

        pcm = _to_int16_mono(chunk)
        if pcm.size == 0:
            return False, 0.0

        if self._buffer.size == 0 and pcm.size == self.frame_samples:
            frames = [pcm]
        else:
            combined = np.concatenate((self._buffer, pcm)) if self._buffer.size else pcm
            n_frames = combined.size // self.frame_samples
            frames = [
                combined[i * self.frame_samples : (i + 1) * self.frame_samples]
                for i in range(n_frames)
            ]
            rem = combined.size % self.frame_samples
            self._buffer = combined[-rem:].copy() if rem else np.empty(0, dtype=np.int16)

        if not frames:
            return False, 0.0

        ts = time.monotonic() if now is None else float(now)
        max_score = 0.0
        triggered = False

        for frame in frames:
            try:
                score = self._score_single_frame(frame)
            except Exception as exc:
                logger.debug("KWS frame predict failed: %s", exc)
                continue
            if score > max_score:
                max_score = score
            if score >= self.threshold and (ts - self._last_trigger_ts) >= self.cooldown_seconds:
                triggered = True
                self._last_trigger_ts = ts
                self.reset()
                break

        self._last_score = max_score
        return triggered, max_score
