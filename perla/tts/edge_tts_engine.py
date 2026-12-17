"""Zero-RAM neural TTS using Microsoft Edge TTS (requires internet, decoded via ffmpeg)."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from perla.tts.text_cleaner import normalize_hinglish_for_indian_english_tts

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_DEVANAGARI_FALLBACK_VOICE = "hi-IN-SwaraNeural"


class EdgeTTSEngine:
    """Synthesizes natural neural speech using edge-tts with 0 MB local model RAM."""

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        rate: str = "+5%",
    ) -> None:
        self.voice = voice
        self.rate = rate
        self._loaded = False

    def load(self) -> None:
        """Verify edge-tts and ffmpeg are available."""
        import edge_tts  # noqa: F401

        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is required for edge-tts playback")
        self._loaded = True
        logger.info("Edge TTS ready: voice=%s, rate=%s", self.voice, self.rate)

    def resolve_voice_and_text(self, text: str) -> tuple[str, str]:
        """Route Devanagari chunks to hi-IN-SwaraNeural and phonetically normalize Roman Hinglish for en-IN."""
        voice = self.voice
        spoken_text = text
        if voice.startswith("en-IN-"):
            if _DEVANAGARI_RE.search(spoken_text):
                voice = _DEVANAGARI_FALLBACK_VOICE
            else:
                spoken_text = normalize_hinglish_for_indian_english_tts(spoken_text)
        return voice, spoken_text

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Convert text to (float32_samples, sample_rate) at 24kHz mono."""
        import edge_tts

        target_voice, spoken_text = self.resolve_voice_and_text(text)
        sample_rate = 24000
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "speech.mp3"

            async def _save() -> None:
                comm = edge_tts.Communicate(spoken_text, voice=target_voice, rate=self.rate)
                await comm.save(str(mp3_path))

            asyncio.run(_save())

            # Decode mp3 to raw float32 PCM via ffmpeg (fast, zero heavy Python audio libs)
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(mp3_path),
                    "-f",
                    "f32le",
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
            )
            samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return samples, sample_rate

    @property
    def is_loaded(self) -> bool:
        return self._loaded
