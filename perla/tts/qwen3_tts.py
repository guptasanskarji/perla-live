"""Local Apple Silicon MLX Qwen3-TTS engine (VoiceDesign, CustomVoice, or Base cloning)."""

from __future__ import annotations

import gc
import logging
import threading
from typing import Optional

import numpy as np

from perla.stt.whisper_mlx import (
    DEFAULT_MLX_CACHE_LIMIT_MB,
    clear_mlx_cache,
    configure_mlx_cache_limit,
)

logger = logging.getLogger(__name__)

DEFAULT_QWEN3_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit"
DEFAULT_QWEN3_INSTRUCT = (
    "A warm, friendly young Indian woman speaking naturally and cheerfully "
    "in a clear, relaxed conversational tone."
)


class Qwen3TTSEngine:
    """
    100% free, local Apple Silicon MLX Qwen3-TTS synthesizer via `mlx-audio`.

    Supports all three Qwen3-TTS model types automatically via `model.generate()`:
    - VoiceDesign (`1.7B-VoiceDesign-4bit`): describe the target voice in `instruct`.
    - CustomVoice (`0.6B/1.7B-CustomVoice-4bit`): pick a built-in `voice` + style `instruct`.
    - Base (`0.6B/1.7B-Base-4bit`): zero-shot voice cloning via `ref_audio` + `ref_text`.
    """

    def __init__(
        self,
        model: str = DEFAULT_QWEN3_MODEL,
        voice: Optional[str] = None,
        instruct: str = DEFAULT_QWEN3_INSTRUCT,
        lang_code: str = "english",
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
    ) -> None:
        self.model_name = model
        self.voice = voice
        self.instruct = instruct
        self.lang_code = lang_code
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load the MLX Qwen3-TTS model into unified memory (downloads once if missing)."""
        from mlx_audio.tts.utils import load_model

        configure_mlx_cache_limit(DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024)
        logger.info("Loading Qwen3-TTS MLX model: %s", self.model_name)
        with self._lock:
            self._model = load_model(self.model_name)
            clear_mlx_cache()
        logger.info("Qwen3-TTS MLX model ready (sr=%s)", getattr(self._model, "sample_rate", 24000))

    def unload(self) -> bool:
        """Release Qwen3-TTS MLX weights and Metal cache buffers."""
        with self._lock:
            if self._model is None:
                return False
            self._model = None
            gc.collect()
            clear_mlx_cache()
        logger.info("Unloaded Qwen3-TTS MLX model to reclaim RAM")
        return True

    def close(self) -> None:
        """Close Qwen3-TTS engine cleanly (idempotent)."""
        self.unload()

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """
        Synthesize speech audio locally on Apple Silicon Metal.

        Returns:
            (audio_samples_float32, sample_rate)
        """
        if self._model is None:
            raise RuntimeError("Qwen3-TTS not loaded. Call load() first.")

        cleaned = (text or "").strip()
        if not cleaned:
            return np.zeros(0, dtype=np.float32), int(getattr(self._model, "sample_rate", 24000))

        kwargs: dict = {
            "text": cleaned,
            "lang_code": self.lang_code or "auto",
            "verbose": False,
        }
        if self.voice:
            kwargs["voice"] = self.voice
        if self.instruct:
            kwargs["instruct"] = self.instruct
        if self.ref_audio:
            kwargs["ref_audio"] = self.ref_audio
        if self.ref_text:
            kwargs["ref_text"] = self.ref_text

        chunks: list[np.ndarray] = []
        sr = int(getattr(self._model, "sample_rate", 24000))

        with self._lock:
            if self._model is None:
                raise RuntimeError("Qwen3-TTS not loaded. Call load() first.")
            try:
                for result in self._model.generate(**kwargs):
                    if getattr(result, "sample_rate", None):
                        sr = int(result.sample_rate)
                    audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                    if audio.size > 0:
                        chunks.append(audio)
            finally:
                clear_mlx_cache()

        if not chunks:
            return np.zeros(0, dtype=np.float32), sr
        return np.concatenate(chunks).astype(np.float32), sr

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
