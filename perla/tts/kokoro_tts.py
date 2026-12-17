"""Optional 100% offline Kokoro ONNX text-to-speech engine wrapper."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class KokoroTTSEngine:
    """Minimal wrapper around ``kokoro_onnx.Kokoro`` for local ONNX speech synthesis."""

    def __init__(
        self,
        voice: str = "af_heart",
        speed: float = 1.05,
        lang: str = "en-us",
        model_dir: str = "models",
    ) -> None:
        self.voice = voice
        self.speed = float(speed)
        self.lang = lang
        self.model_dir = Path(model_dir)
        self._kokoro = None

    def load(self) -> None:
        if self._kokoro is not None:
            return
        from kokoro_onnx import Kokoro

        model_path = self.model_dir / "kokoro-v1.0.onnx"
        voices_path = self.model_dir / "voices-v1.0.bin"
        if not model_path.is_file() or not voices_path.is_file():
            raise FileNotFoundError(
                f"Kokoro ONNX model files not found in {self.model_dir} "
                "(expected kokoro-v1.0.onnx and voices-v1.0.bin)"
            )
        self._kokoro = Kokoro(str(model_path), str(voices_path))
        logger.info("Loaded Kokoro ONNX voice=%s lang=%s", self.voice, self.lang)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if self._kokoro is None:
            self.load()
        samples, sr = self._kokoro.create(
            text,
            voice=self.voice,
            speed=self.speed,
            lang=self.lang,
        )
        return np.asarray(samples, dtype=np.float32), int(sr)
