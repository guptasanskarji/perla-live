"""Local Apple Silicon MLX Chatterbox (Multilingual / Turbo) expressive TTS engine.

Lazy-loaded via `mlx_audio.tts.utils.load_model`:
  - Consumes 0 MB RAM until `load()` / first `synthesize*()` call.
  - Supports optional 10s voice cloning reference (`ref_audio`, e.g. `~/.perla/voice_ref.wav`).
  - Sentence/clause-level incremental `synthesize_stream()` with cooperative `cancel_event`
    checks so barge-in stops generation immediately.
  - Idle auto-unload via `maybe_unload_if_idle()` + `unload()` calling `gc.collect()`
    and `clear_mlx_cache()` (`mx.clear_cache()`).
  - Graceful fallback (`load() -> False`, `synthesize() -> None`) on non-Apple-Silicon /
    Windows / Linux or when `mlx_audio` is unavailable.
"""

from __future__ import annotations

import gc
import importlib.util
import inspect
import logging
import platform
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from perla.stt.whisper_mlx import (
    DEFAULT_MLX_CACHE_LIMIT_MB,
    clear_mlx_cache,
    configure_mlx_cache_limit,
)
from perla.tts.text_cleaner import split_sentences
from perla.utils.stdio_guard import suppress_library_stdio

logger = logging.getLogger(__name__)

DEFAULT_CHATTERBOX_MODEL = "mlx-community/chatterbox-multilingual-4bit"
CHATTERBOX_TURBO_MODEL = "mlx-community/chatterbox-turbo-4bit"
DEFAULT_CHATTERBOX_LANG = "hi"
DEFAULT_CHATTERBOX_SAMPLE_RATE = 24000
DEFAULT_CHATTERBOX_IDLE_UNLOAD_SECONDS = 120.0

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_HINGLISH_HINT_RE = re.compile(
    r"\b(?:namaste|haan|nahi|nahin|theek|achha|accha|kya|kaise|hai|hain|hoon|"
    r"karo|karna|batao|bhai|yaar|abhi|kal|aaj|shukriya|dhanyawad|chalo|ruko)\b",
    re.IGNORECASE,
)


def is_apple_silicon() -> bool:
    """Return True when running natively on Apple Silicon macOS (arm64)."""
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _detect_chatterbox_lang(text: str, configured_lang: str) -> str:
    """Resolve `lang_code` with lightweight Hindi/English auto-hint when set to `'auto'`."""
    lang = (configured_lang or "").strip().lower()
    if lang and lang != "auto":
        return lang
    if _DEVANAGARI_RE.search(text) or _HINGLISH_HINT_RE.search(text):
        return "hi"
    return "en"


def _build_generate_kwargs(
    gen_fn: Any,
    *,
    text: str,
    lang_code: str,
    ref_audio: Optional[str],
    exaggeration: float,
    cfg_weight: float,
    is_turbo: bool,
) -> dict[str, Any]:
    """Filter generation kwargs safely against `model.generate` signature."""
    candidates: dict[str, Any] = {
        "text": text,
        "exaggeration": float(exaggeration),
        "cfg_weight": float(cfg_weight),
        "verbose": False,
    }
    if not is_turbo and lang_code:
        candidates["lang_code"] = lang_code
    if ref_audio:
        candidates["ref_audio"] = ref_audio

    try:
        sig = inspect.signature(gen_fn)
    except (TypeError, ValueError):
        return candidates

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return candidates
    return {k: v for k, v in candidates.items() if k in params}


class ChatterboxTTSEngine:
    """Lazy-loaded local Apple Silicon MLX Chatterbox (Multilingual / Turbo) TTS engine."""

    def __init__(
        self,
        model_id: str = DEFAULT_CHATTERBOX_MODEL,
        *,
        ref_audio: Optional[str | Path] = None,
        lang_code: str = DEFAULT_CHATTERBOX_LANG,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        idle_unload_seconds: float = DEFAULT_CHATTERBOX_IDLE_UNLOAD_SECONDS,
        model_loader: Optional[Callable[[str], Any]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.model_id = (model_id or DEFAULT_CHATTERBOX_MODEL).strip() or DEFAULT_CHATTERBOX_MODEL
        self.ref_audio: Optional[str] = (
            str(Path(ref_audio).expanduser())
            if ref_audio is not None and str(ref_audio).strip()
            else None
        )
        self.lang_code = (lang_code or DEFAULT_CHATTERBOX_LANG).strip() or DEFAULT_CHATTERBOX_LANG
        self.exaggeration = float(exaggeration)
        self.cfg_weight = float(cfg_weight)
        self.idle_unload_seconds = max(0.0, float(idle_unload_seconds))

        self._model_loader = model_loader
        self._clock_fn = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._model: Any = None
        self._sample_rate: int = DEFAULT_CHATTERBOX_SAMPLE_RATE
        self._last_used_at: float = 0.0

    @property
    def model_name(self) -> str:
        return self.model_id

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _is_turbo_model(self) -> bool:
        return "turbo" in self.model_id.lower()

    def is_available(self) -> bool:
        """Return True when Chatterbox MLX can run on this host (or an injected loader is set)."""
        if self._model_loader is not None:
            return True
        if not is_apple_silicon():
            return False
        try:
            return importlib.util.find_spec("mlx_audio.tts.utils") is not None
        except Exception:
            return False

    def load(self) -> bool:
        """Lazy-load Chatterbox MLX weights into unified memory. Graceful no-op if unsupported."""
        with self._lock:
            if self._model is not None:
                self._last_used_at = float(self._clock_fn())
                return True

            if self._model_loader is None and not is_apple_silicon():
                logger.debug("ChatterboxTTSEngine unavailable on non-Apple-Silicon platform")
                return False

            try:
                if self._model_loader is not None:
                    loader = self._model_loader
                else:
                    from mlx_audio.tts.utils import load_model

                    loader = load_model

                configure_mlx_cache_limit(DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024)
                logger.info("Loading Chatterbox MLX model: %s", self.model_id)
                with suppress_library_stdio(logger=logger):
                    model = loader(self.model_id)
                clear_mlx_cache()
            except Exception as exc:
                logger.warning("ChatterboxTTSEngine failed to load %s: %s", self.model_id, exc)
                self._model = None
                return False

            if model is None:
                self._model = None
                return False

            self._model = model
            self._sample_rate = int(
                getattr(model, "sample_rate", DEFAULT_CHATTERBOX_SAMPLE_RATE)
                or DEFAULT_CHATTERBOX_SAMPLE_RATE
            )
            self._last_used_at = float(self._clock_fn())
            logger.info(
                "Chatterbox MLX model ready: %s (sr=%d)",
                self.model_id,
                self._sample_rate,
            )
            return True

    def _unload_locked(self) -> bool:
        if self._model is None:
            return False
        self._model = None
        gc.collect()
        clear_mlx_cache()
        logger.info("Unloaded Chatterbox MLX model to reclaim RAM")
        return True

    def unload(self) -> bool:
        """Release Chatterbox MLX weights and clear Metal cache buffers."""
        with self._lock:
            return self._unload_locked()

    def maybe_unload_if_idle(self, now: Optional[float] = None) -> bool:
        """Unload model when idle longer than `idle_unload_seconds` (0 disables)."""
        with self._lock:
            if self._model is None or self.idle_unload_seconds <= 0.0 or self._last_used_at <= 0.0:
                return False
            current = float(self._clock_fn()) if now is None else float(now)
            if (current - self._last_used_at) >= self.idle_unload_seconds:
                return self._unload_locked()
            return False

    def _resolve_ref_audio(self, ref_audio: Optional[str | Path]) -> Optional[str]:
        raw = ref_audio if ref_audio is not None else self.ref_audio
        if raw is None or not str(raw).strip():
            return None
        expanded = str(Path(raw).expanduser())
        if self._model_loader is not None:
            return expanded
        if Path(expanded).is_file():
            return expanded
        logger.warning("Chatterbox ref_audio not found at %s; synthesizing without ref_audio", expanded)
        return None

    def _generate_sentence_locked(
        self,
        sentence: str,
        *,
        lang_code: str,
        ref_audio: Optional[str],
        exaggeration: float,
        cfg_weight: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[np.ndarray], int]:
        if self._model is None:
            return [], self._sample_rate
        if cancel_event is not None and cancel_event.is_set():
            return [], self._sample_rate

        kwargs = _build_generate_kwargs(
            self._model.generate,
            text=sentence,
            lang_code=lang_code,
            ref_audio=ref_audio,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            is_turbo=self._is_turbo_model(),
        )

        chunks: list[np.ndarray] = []
        sr = self._sample_rate
        try:
            with suppress_library_stdio(logger=logger):
                for result in self._model.generate(**kwargs):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    res_sr = getattr(result, "sample_rate", None)
                    if res_sr:
                        sr = int(res_sr)
                    raw_audio = getattr(result, "audio", result)
                    audio = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
                    if audio.size > 0:
                        chunks.append(audio)
        finally:
            self._last_used_at = float(self._clock_fn())
            clear_mlx_cache()

        return chunks, sr

    def synthesize_stream(
        self,
        text: str,
        *,
        lang_code: Optional[str] = None,
        ref_audio: Optional[str | Path] = None,
        exaggeration: Optional[float] = None,
        cfg_weight: Optional[float] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield `(audio_f32, sample_rate)` per sentence/clause with cooperative barge-in cancel."""
        _ = (rate, pitch)
        if cancel_event is not None and cancel_event.is_set():
            return

        cleaned = (text or "").strip()
        if not cleaned:
            return

        if not self.is_loaded:
            if not self.load():
                return

        sentences = split_sentences(cleaned, max_chars=220) or [cleaned]
        eff_ref = self._resolve_ref_audio(ref_audio)
        eff_exag = self.exaggeration if exaggeration is None else float(exaggeration)
        eff_cfg = self.cfg_weight if cfg_weight is None else float(cfg_weight)
        eff_lang_cfg = lang_code if lang_code is not None else self.lang_code

        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return
            eff_lang = _detect_chatterbox_lang(sentence, eff_lang_cfg)
            with self._lock:
                if self._model is None:
                    return
                chunks, sr = self._generate_sentence_locked(
                    sentence,
                    lang_code=eff_lang,
                    ref_audio=eff_ref,
                    exaggeration=eff_exag,
                    cfg_weight=eff_cfg,
                    cancel_event=cancel_event,
                )
            for audio in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    return
                if audio.size > 0:
                    yield audio, sr

    def synthesize(
        self,
        text: str,
        *,
        lang_code: Optional[str] = None,
        ref_audio: Optional[str | Path] = None,
        exaggeration: Optional[float] = None,
        cfg_weight: Optional[float] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[tuple[np.ndarray, int]]:
        """Synthesize `text` locally via Chatterbox MLX, returning `None` if unavailable/cancelled."""
        if cancel_event is not None and cancel_event.is_set():
            return None
        cleaned = (text or "").strip()
        if not cleaned:
            return None

        chunks: list[np.ndarray] = []
        sr = self._sample_rate
        for audio, chunk_sr in self.synthesize_stream(
            cleaned,
            lang_code=lang_code,
            ref_audio=ref_audio,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            rate=rate,
            pitch=pitch,
            cancel_event=cancel_event,
        ):
            sr = chunk_sr
            if audio.size > 0:
                chunks.append(audio)

        if not chunks:
            return None
        if len(chunks) == 1:
            return chunks[0], sr
        return np.concatenate(chunks).astype(np.float32, copy=False), sr

    def close(self) -> None:
        """Release Chatterbox MLX model cleanly (idempotent)."""
        self.unload()
