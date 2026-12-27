"""Cross-platform Faster-Whisper (CTranslate2) STT engine for Windows/Linux with Hinglish & hallucination filters."""

from __future__ import annotations

import gc
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from perla.stt.whisper_mlx import (
    _DEVANAGARI_RE,
    devanagari_to_roman,
    filter_segments,
    normalize_speech_audio,
)

logger = logging.getLogger(__name__)

_EXPLICIT_MLX_MODEL_MAP: dict[str, str] = {
    "mlx-community/whisper-large-v3-turbo": "large-v3-turbo",
    "mlx-community/whisper-large-v3-mlx": "large-v3",
    "mlx-community/whisper-large-v3": "large-v3",
    "mlx-community/whisper-large-v2-mlx": "large-v2",
    "mlx-community/whisper-large-v2": "large-v2",
    "mlx-community/whisper-medium-mlx": "medium",
    "mlx-community/whisper-medium": "medium",
    "mlx-community/whisper-medium.en-mlx": "medium.en",
    "mlx-community/whisper-small-mlx": "small",
    "mlx-community/whisper-small": "small",
    "mlx-community/whisper-small.en-mlx": "small.en",
    "mlx-community/whisper-base-mlx": "base",
    "mlx-community/whisper-base": "base",
    "mlx-community/whisper-base.en-mlx": "base.en",
    "mlx-community/whisper-tiny-mlx": "tiny",
    "mlx-community/whisper-tiny": "tiny",
    "mlx-community/whisper-tiny.en-mlx": "tiny.en",
    "mlx-community/distil-whisper-large-v3": "distil-large-v3",
}

_MLX_SUFFIX_RE = re.compile(r"(?:-mlx|-4bit|-8bit|-fp16|-q4)$", re.IGNORECASE)


def map_mlx_model_to_faster_whisper(model_name: str) -> str:
    """Map HuggingFace MLX Whisper model identifiers to standard faster-whisper model names."""
    cleaned = (model_name or "").strip()
    if not cleaned:
        return "small"

    # Preserve existing local filesystem directories/models (with `~` expansion)
    try:
        expanded = Path(cleaned).expanduser()
        if expanded.exists():
            return str(expanded)
    except (OSError, RuntimeError):
        pass

    lowered = cleaned.lower()
    if lowered in _EXPLICIT_MLX_MODEL_MAP:
        return _EXPLICIT_MLX_MODEL_MAP[lowered]

    if lowered.startswith("mlx-community/whisper-"):
        tail = cleaned[len("mlx-community/whisper-") :]
        tail = _MLX_SUFFIX_RE.sub("", tail)
        return tail or "small"

    if lowered.startswith("mlx-community/distil-whisper-"):
        tail = cleaned[len("mlx-community/distil-whisper-") :]
        tail = _MLX_SUFFIX_RE.sub("", tail)
        return f"distil-{tail}" if tail else "distil-large-v3"

    return cleaned


def _has_cuda_device() -> bool:
    """Detect CUDA GPU availability via ctranslate2 (preferred) or torch."""
    try:
        import ctranslate2

        get_count = getattr(ctranslate2, "get_cuda_device_count", None)
        if callable(get_count):
            return int(get_count()) > 0
    except Exception:
        pass

    try:
        import torch

        if hasattr(torch, "cuda") and callable(torch.cuda.is_available):
            return bool(torch.cuda.is_available())
    except Exception:
        pass

    return False


def select_device_and_compute_type(
    device: str = "auto",
    compute_type: str = "auto",
) -> tuple[str, str]:
    """Select CUDA float16 when a CUDA GPU is available, else CPU int8."""
    dev = (device or "auto").strip().lower()
    ctype = (compute_type or "auto").strip().lower()

    if dev == "auto":
        dev = "cuda" if _has_cuda_device() else "cpu"

    if ctype == "auto":
        ctype = "float16" if dev == "cuda" else "int8"

    return dev, ctype


def _segment_to_dict(seg: Any) -> dict[str, Any]:
    """Normalize a faster-whisper Segment dataclass or dict for `filter_segments`."""
    if isinstance(seg, dict):
        return seg
    return {
        "text": getattr(seg, "text", ""),
        "no_speech_prob": getattr(seg, "no_speech_prob", None),
        "compression_ratio": getattr(seg, "compression_ratio", None),
        "avg_logprob": getattr(seg, "avg_logprob", None),
    }


class FasterWhisperEngine:
    """Faster-Whisper (CTranslate2) STT wrapper matching `WhisperMLXEngine`'s public interface."""

    def __init__(
        self,
        model: str = "mlx-community/whisper-large-v3-turbo",
        wake_model: Optional[str] = None,
        batch_size: int = 12,
        language: Optional[str] = "en",
        task: str = "transcribe",
        romanize_devanagari: bool = True,
        initial_prompt: Optional[str] = None,
        wake_prompt: Optional[str] = "Hey Perla, Perla.",
        device: str = "auto",
        compute_type: str = "auto",
        idle_unload_seconds: float = 0.0,
    ) -> None:
        self.model = model
        self.wake_model = wake_model
        self.batch_size = int(batch_size)
        self.language = language
        self.task = task
        self.romanize_devanagari = bool(romanize_devanagari)
        self.initial_prompt = initial_prompt
        self.wake_prompt = wake_prompt
        self.device = device
        self.compute_type = compute_type
        self.idle_unload_seconds = max(0.0, float(idle_unload_seconds))

        self._resolved_model: str = map_mlx_model_to_faster_whisper(model)
        self._resolved_wake_model: str = (
            map_mlx_model_to_faster_whisper(wake_model) if wake_model else self._resolved_model
        )
        self._active_device: str = "cpu"
        self._active_compute_type: str = "int8"
        self._primary_model: Any = None
        self._wake_model_inst: Any = None
        self._loaded = False
        self._last_used_at: float = 0.0
        self._stt_lock = threading.RLock()

    def load(self) -> None:
        """Load primary (and optional wake) CTranslate2 Whisper models into memory."""
        with self._stt_lock:
            if self._loaded and self._primary_model is not None:
                return

            from faster_whisper import WhisperModel

            dev, ctype = select_device_and_compute_type(self.device, self.compute_type)
            self._active_device = dev
            self._active_compute_type = ctype
            self._resolved_model = map_mlx_model_to_faster_whisper(self.model)
            self._resolved_wake_model = (
                map_mlx_model_to_faster_whisper(self.wake_model)
                if self.wake_model
                else self._resolved_model
            )

            self._primary_model = WhisperModel(
                self._resolved_model,
                device=dev,
                compute_type=ctype,
            )

            if self._resolved_wake_model and self._resolved_wake_model != self._resolved_model:
                self._wake_model_inst = WhisperModel(
                    self._resolved_wake_model,
                    device=dev,
                    compute_type=ctype,
                )
            else:
                self._wake_model_inst = self._primary_model

            self._loaded = True
            self._last_used_at = time.monotonic()
            logger.info(
                "FasterWhisperEngine ready (model=%s, wake_model=%s, device=%s, compute_type=%s)",
                self._resolved_model,
                self._resolved_wake_model,
                dev,
                ctype,
            )

    def unload_models(self) -> bool:
        """Release loaded CTranslate2 Whisper models from RAM when idle."""
        with self._stt_lock:
            if not self._loaded and self._primary_model is None and self._wake_model_inst is None:
                return False
            self._primary_model = None
            self._wake_model_inst = None
            self._loaded = False
            gc.collect()
            logger.info("Unloaded idle FasterWhisperEngine models to reclaim RAM")
            return True

    unload = unload_models

    def maybe_unload_if_idle(self, now: Optional[float] = None) -> bool:
        """Unload cached models when idle longer than ``idle_unload_seconds`` (0 disables)."""
        with self._stt_lock:
            if self.idle_unload_seconds <= 0.0 or not self._loaded or self._last_used_at <= 0.0:
                return False
            current = time.monotonic() if now is None else float(now)
            if (current - self._last_used_at) >= self.idle_unload_seconds:
                return self.unload_models()
            return False

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        fast_wake: bool = False,
    ) -> str:
        """Transcribe int16 or float32 mono audio and apply hallucination + Hinglish filters."""
        with self._stt_lock:
            if not self._loaded or self._primary_model is None:
                self.load()
            self._last_used_at = time.monotonic()

            arr = np.asarray(audio)
            if arr.size == 0:
                return ""
            if arr.dtype == np.int16:
                audio_f32 = arr.astype(np.float32) / 32768.0
            else:
                audio_f32 = arr.astype(np.float32)

            audio_f32 = normalize_speech_audio(audio_f32, sample_rate=sample_rate)

            target_model = (
                self._wake_model_inst
                if (fast_wake and self._wake_model_inst is not None)
                else self._primary_model
            )

            if fast_wake:
                kwargs: dict[str, Any] = {
                    "language": "en",
                    "task": "transcribe",
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                    "no_speech_threshold": 0.85,
                    "compression_ratio_threshold": 2.4,
                    "log_prob_threshold": -1.5,
                    "vad_filter": False,
                    "beam_size": 1,
                }
                if self.wake_prompt:
                    kwargs["initial_prompt"] = self.wake_prompt
            else:
                kwargs = {
                    "task": self.task,
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                    "no_speech_threshold": 0.6,
                    "compression_ratio_threshold": 2.4,
                    "log_prob_threshold": -1.0,
                    "vad_filter": False,
                    "beam_size": 1,
                }
                if self.task != "translate" and self.language:
                    kwargs["language"] = self.language
                if self.initial_prompt:
                    kwargs["initial_prompt"] = self.initial_prompt

            segments_iter, _info = target_model.transcribe(audio_f32, **kwargs)
            seg_dicts = [_segment_to_dict(seg) for seg in segments_iter]
            raw_text = " ".join(
                str(s.get("text", "")).strip() for s in seg_dicts if str(s.get("text", "")).strip()
            ).strip()

            text = filter_segments(raw_text, segments=seg_dicts, strict_segments=not fast_wake)
            if not text:
                if raw_text:
                    logger.debug("Filtered Faster-Whisper hallucination: %r", raw_text)
                return ""

            if self.romanize_devanagari and _DEVANAGARI_RE.search(text):
                text = devanagari_to_roman(text)

            return text.strip()
