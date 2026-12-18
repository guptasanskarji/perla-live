"""Streaming wake-word detector supporting `sherpa-onnx` KWS, `openWakeWord`, and Whisper fallback."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.audio.sherpa_kws import (
    DEFAULT_KEYWORDS_PATH,
    SherpaKWSDetector,
    SherpaKWSResult,
)
from perla.utils.model_provisioner import discover_kws_model_dir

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
    """Streaming keyword spotter supporting `sherpa-onnx` (zero-training), `openWakeWord`, or Whisper fallback.

    Never fakes missing ONNX models or uninstalled packages: if the selected engine cannot
    load, `load()` returns `False` and Perla automatically falls back to Silero VAD + Whisper.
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
        kws_engine: str = "auto",
        keywords_file: Optional[str | Path] = None,
        sherpa_model_dir: Optional[str | Path] = None,
        sherpa_detector: Optional[SherpaKWSDetector] = None,
        model_loader: Optional[Callable[[Path, str], Any]] = None,
    ) -> None:
        self.model_path = str(model_path).strip() if model_path else None
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.threshold = float(threshold)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.sample_rate = int(sample_rate)
        self.frame_samples = max(160, int(frame_samples))
        self.inference_framework = (inference_framework or "onnx").strip().lower()
        self.kws_engine = (kws_engine or "auto").strip().lower()
        self.keywords_file = str(keywords_file).strip() if keywords_file else str(DEFAULT_KEYWORDS_PATH)
        self.sherpa_model_dir = str(sherpa_model_dir).strip() if sherpa_model_dir else None
        self._sherpa_injected = sherpa_detector
        self._sherpa: Optional[SherpaKWSDetector] = None
        self._model_loader = model_loader

        self._model: Any = None
        self._resolved_path: Optional[Path] = None
        self._ready: bool = False
        self._active_engine: str = "whisper"
        self._status_detail: str = "Disabled (no KWS model configured)"
        self._last_trigger_ts: float = -1e9
        self._last_score: float = 0.0
        self._last_action: str = ""
        self._last_keyword: str = ""
        self._buffer: np.ndarray = np.empty(0, dtype=np.int16)

    @property
    def is_ready(self) -> bool:
        if not self._ready:
            return False
        if self._active_engine == "sherpa":
            return self._sherpa is not None and self._sherpa.is_ready
        return self._model is not None

    @property
    def active_engine(self) -> str:
        return self._active_engine

    @property
    def resolved_path(self) -> Optional[Path]:
        return self._resolved_path

    @property
    def status_detail(self) -> str:
        return self._status_detail

    @property
    def last_score(self) -> float:
        return self._last_score

    @property
    def last_action(self) -> str:
        return self._last_action

    @property
    def last_keyword(self) -> str:
        return self._last_keyword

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

    def _should_try_sherpa_in_auto(self) -> bool:
        if self._sherpa_injected is not None or self.sherpa_model_dir:
            return True
        if self.model_path:
            p = Path(self.model_path).expanduser()
            if p.is_dir():
                return True
            if not p.is_absolute() and self.base_dir is not None and (self.base_dir / p).is_dir():
                return True
        if discover_kws_model_dir() is not None:
            return True
        if self.base_dir is not None:
            base_dirs = (
                self.base_dir / "models" / "sherpa-kws",
                self.base_dir / "models" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01",
            )
            if any((d / "tokens.txt").is_file() for d in base_dirs):
                return True
        return False

    def _load_sherpa(self) -> bool:
        if self._sherpa_injected is not None:
            detector = self._sherpa_injected
            detector.cooldown_seconds = self.cooldown_seconds
        else:
            model_dir = self.sherpa_model_dir
            if not model_dir and self.model_path:
                p = Path(self.model_path).expanduser()
                if p.is_dir():
                    model_dir = str(p)
                elif not p.is_absolute() and self.base_dir is not None and (self.base_dir / p).is_dir():
                    model_dir = str(self.base_dir / p)
            detector = SherpaKWSDetector(
                model_dir=model_dir,
                keywords_file=self.keywords_file,
                base_dir=self.base_dir,
                threshold=min(max(self.threshold, 0.05), 0.95),
                cooldown_seconds=self.cooldown_seconds,
                sample_rate=self.sample_rate,
            )

        if detector.load():
            self._sherpa = detector
            self._resolved_path = detector.resolved_model_dir
            self._active_engine = "sherpa"
            self._ready = True
            self._status_detail = detector.status_detail
            return True

        self._sherpa = None
        self._status_detail = detector.status_detail
        return False

    def _load_openwakeword(self) -> bool:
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
        self._active_engine = "openwakeword"
        self._ready = True
        self._buffer = np.empty(0, dtype=np.int16)
        self._status_detail = (
            f"Streaming KWS ready ({resolved.name}, threshold={self.threshold:.2f}, "
            f"cooldown={self.cooldown_seconds:.1f}s)"
        )
        logger.info("%s", self._status_detail)
        return True

    def load(self) -> bool:
        """Load the configured KWS engine (`sherpa`, `openwakeword`, `auto`, or `whisper`/`off`/`none`/`disabled`)."""
        self._ready = False
        self._model = None
        self._sherpa = None
        self._resolved_path = None
        self._active_engine = "whisper"
        self._last_action = ""
        self._last_keyword = ""
        self._buffer = np.empty(0, dtype=np.int16)

        engine = (self.kws_engine or "auto").strip().lower()
        if engine in ("whisper", "off", "none", "disabled"):
            self._status_detail = f"Disabled (kws_engine={engine}; using Silero VAD + Whisper)"
            return False

        if engine == "sherpa":
            return self._load_sherpa()

        if engine == "openwakeword":
            return self._load_openwakeword()

        # Default "auto": prefer zero-training sherpa-onnx when configured/available, then openWakeWord
        if self._should_try_sherpa_in_auto():
            if self._load_sherpa():
                return True
            if self.model_path and not Path(self.model_path).expanduser().is_dir():
                return self._load_openwakeword()
            return False

        return self._load_openwakeword()

    def reset(self) -> None:
        """Clear pending audio buffer and underlying model state."""
        self._buffer = np.empty(0, dtype=np.int16)
        self._last_score = 0.0
        self._last_action = ""
        self._last_keyword = ""
        if self._sherpa is not None:
            self._sherpa.reset()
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

    def process_frame_detailed(
        self,
        chunk: np.ndarray,
        now: Optional[float] = None,
    ) -> SherpaKWSResult:
        """Process an audio frame and return structured keyword + action (`wake`/`sleep`/`stop`)."""
        if not self.is_ready:
            return SherpaKWSResult(triggered=False)

        if self._active_engine == "sherpa" and self._sherpa is not None:
            self._sherpa.cooldown_seconds = self.cooldown_seconds
            res = self._sherpa.process_frame(chunk, now=now)
            self._last_score = res.score
            if res.triggered:
                self._last_action = res.action
                self._last_keyword = res.keyword
            return res

        triggered, score = self._process_openwakeword_frame(chunk, now=now)
        if triggered:
            self._last_action = "wake"
            self._last_keyword = "wake"
            return SherpaKWSResult(triggered=True, keyword="wake", action="wake", score=score)
        return SherpaKWSResult(triggered=False, score=score)

    def _process_openwakeword_frame(
        self,
        chunk: np.ndarray,
        now: Optional[float] = None,
    ) -> tuple[bool, float]:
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

    def process_frame(
        self,
        chunk: np.ndarray,
        now: Optional[float] = None,
    ) -> tuple[bool, float]:
        """Score an incoming audio chunk and return ``(triggered, max_score)``."""
        if not self.is_ready:
            return False, 0.0
        if self._active_engine == "sherpa":
            res = self.process_frame_detailed(chunk, now=now)
            return res.triggered, res.score
        triggered, score = self._process_openwakeword_frame(chunk, now=now)
        if triggered:
            self._last_action = "wake"
            self._last_keyword = "wake"
        return triggered, score
