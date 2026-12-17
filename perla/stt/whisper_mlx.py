"""Apple Silicon MLX Whisper STT engine with dual-model RAM cache, Devanagari romanization, and hallucination filtering."""

from __future__ import annotations

import gc
import logging
import re
import sys
import threading
import time
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Pure-Python Devanagari-to-Roman phonetic tables (for clean Hinglish output)
_INDEPENDENT_VOWELS: dict[str, str] = {
    "\u0905": "a",
    "\u0906": "aa",
    "\u0907": "i",
    "\u0908": "ee",
    "\u0909": "u",
    "\u090a": "oo",
    "\u090b": "ri",
    "\u090f": "e",
    "\u0910": "ai",
    "\u0913": "o",
    "\u0914": "au",
    "\u090d": "e",
    "\u0911": "o",
}

_MATRAS: dict[str, str] = {
    "\u093e": "a",
    "\u093f": "i",
    "\u0940": "ee",
    "\u0941": "u",
    "\u0942": "oo",
    "\u0943": "ri",
    "\u0945": "e",
    "\u0947": "e",
    "\u0948": "ai",
    "\u0949": "o",
    "\u094b": "o",
    "\u094c": "au",
}

_CONSONANTS: dict[str, str] = {
    "\u0915": "k",
    "\u0916": "kh",
    "\u0917": "g",
    "\u0918": "gh",
    "\u0919": "ng",
    "\u091a": "ch",
    "\u091b": "chh",
    "\u091c": "j",
    "\u091d": "jh",
    "\u091e": "ny",
    "\u091f": "t",
    "\u0920": "th",
    "\u0921": "d",
    "\u0922": "dh",
    "\u0923": "n",
    "\u0924": "t",
    "\u0925": "th",
    "\u0926": "d",
    "\u0927": "dh",
    "\u0928": "n",
    "\u0929": "n",
    "\u092a": "p",
    "\u092b": "ph",
    "\u092c": "b",
    "\u092d": "bh",
    "\u092e": "m",
    "\u092f": "y",
    "\u0930": "r",
    "\u0931": "r",
    "\u0932": "l",
    "\u0933": "l",
    "\u0935": "v",
    "\u0936": "sh",
    "\u0937": "sh",
    "\u0938": "s",
    "\u0939": "h",
    "\u0958": "q",
    "\u0959": "kh",
    "\u095a": "gh",
    "\u095b": "z",
    "\u095c": "r",
    "\u095d": "rh",
    "\u095e": "f",
    "\u095f": "y",
}

_NUKTA_MAP: dict[str, str] = {
    "\u0915": "q",
    "\u0916": "kh",
    "\u0917": "gh",
    "\u091c": "z",
    "\u0921": "r",
    "\u0922": "rh",
    "\u092b": "f",
}

_DEVANAGARI_DIGITS: dict[str, str] = {chr(0x0966 + i): str(i) for i in range(10)}
_VIRAMA = "\u094d"
_NUKTA = "\u093c"
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")

# Stray non-Latin, non-Devanagari scripts (Hangul, CJK, Hiragana/Katakana, Cyrillic, Arabic)
_STRAY_SCRIPT_RE = re.compile(
    r"[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]"
)
_WORD_RE = re.compile(r"[a-z0-9']+")

_SILENCE_PHANTOMS: set[str] = {
    "thank you",
    "thank you.",
    "thanks",
    "thanks.",
    "thanks for watching",
    "thanks for watching.",
    "thanks for watching!",
    "thank you for watching",
    "thank you for watching.",
    "thank you for watching!",
    "please subscribe",
    "subscribe",
    "subtitles by",
    "you",
    "bye",
    "bye.",
    "bye-bye",
    "bye bye",
    "so",
    "um",
    "uh",
    "hmm",
    "...",
}


def normalize_speech_audio(audio_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Pre-condition mono float32 speech audio for Whisper: DC removal, ~80 Hz HPF, clamped gain."""
    x = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x

    # 1. Remove DC offset
    x = x - float(np.mean(x))

    # 2. Light zero-phase ~80 Hz high-pass filter (moving-average subtraction) to cut desk rumble
    #    Boxcar half-power cutoff ≈ 0.443 * sr / win -> ~89 samples (~5.5 ms) at 16 kHz
    target_win = max(3, int(round(0.443 * float(sample_rate) / 80.0)))
    if target_win % 2 == 0:
        target_win += 1
    if x.size > target_win:
        half = target_win // 2
        padded = np.pad(x, (half, half), mode="edge")
        csum = np.empty(padded.size + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(padded, dtype=np.float64, out=csum[1:])
        low_freq = ((csum[target_win:] - csum[:-target_win]) / float(target_win)).astype(np.float32)
        x = x - low_freq

    # 3. Peak normalization toward 0.80 with gain clamped to [0.5, 6.0] (max +15.5 dB)
    peak = float(np.max(np.abs(x)))
    if peak > 1e-3:
        gain = float(np.clip(0.80 / peak, 0.5, 6.0))
        x = np.clip(x * gain, -1.0, 1.0)

    return x.astype(np.float32, copy=False)


def devanagari_to_roman(text: str) -> str:
    """Transliterate any Devanagari characters to readable Roman Hinglish while preserving ASCII."""
    if not text or not _DEVANAGARI_RE.search(text):
        return text

    out: list[str] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if not ("\u0900" <= ch <= "\u097f"):
            out.append(ch)
            i += 1
            continue

        if ch in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[ch])
            i += 1
        elif ch in _CONSONANTS:
            base = _CONSONANTS[ch]
            if i + 1 < n and text[i + 1] == _NUKTA:
                base = _NUKTA_MAP.get(ch, base)
                i += 1
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == _VIRAMA:
                out.append(base)
                i += 2
            elif nxt in _MATRAS:
                out.append(base + _MATRAS[nxt])
                i += 2
            else:
                # Word-final schwa deletion when followed by non-Devanagari or punctuation/space
                word_end = nxt == "" or not ("\u0900" <= nxt <= "\u097f") or nxt in ("\u0964", "\u0965")
                out.append(base if word_end else base + "a")
                i += 1
        elif ch in ("\u0901", "\u0902"):  # chandrabindu / anusvara
            out.append("n")
            i += 1
        elif ch == "\u0903":  # visarga
            out.append("h")
            i += 1
        elif ch in ("\u0964", "\u0965"):  # danda
            out.append(".")
            i += 1
        elif ch in _DEVANAGARI_DIGITS:
            out.append(_DEVANAGARI_DIGITS[ch])
            i += 1
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
        else:
            i += 1

    return "".join(out)


def has_repetition_loop(text: str) -> bool:
    """Detect Whisper n-gram hallucination loops (e.g., 'that's it, that's it, ...')."""
    words = _WORD_RE.findall((text or "").lower())
    total = len(words)
    if total < 8:
        return False

    # Check consecutive repeating n-grams of length 2..8
    for n in range(2, min(9, total // 3 + 1)):
        max_run = 1
        run = 1
        i = 0
        while i + 2 * n <= total:
            if words[i : i + n] == words[i + n : i + 2 * n]:
                run += 1
                if run > max_run:
                    max_run = run
                i += n
            else:
                run = 1
                i += 1
        if max_run >= 4 or (n >= 3 and max_run >= 3):
            return True

    # Also catch very low unique-word ratio over long outputs
    if total >= 16 and (len(set(words)) / total) < 0.28:
        return True

    return False


def _clean_stray_scripts(text: str) -> str:
    """Strip minor stray-script artifacts (<40% of non-space chars); reject utterances with >=40%."""
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return ""
    stray_count = len(_STRAY_SCRIPT_RE.findall(text))
    if stray_count == 0:
        return text
    if (stray_count / len(non_space)) >= 0.40:
        return ""
    stripped = _STRAY_SCRIPT_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", stripped).strip()


def filter_segments(
    text: str,
    segments: Optional[list[dict[str, Any]]] = None,
    strict_segments: bool = True,
) -> str:
    """Filter Whisper output per-segment so one noisy tail segment never nukes a clean sentence.

    Returns cleaned text or ``""`` when the entire utterance is silence/hallucination.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    if strict_segments and segments:
        dict_segs = [seg for seg in segments if isinstance(seg, dict)]
        if dict_segs:
            kept: list[dict[str, Any]] = []
            for seg in dict_segs:
                no_speech = seg.get("no_speech_prob")
                comp_ratio = seg.get("compression_ratio")
                avg_logprob = seg.get("avg_logprob")

                drop = False
                if (
                    no_speech is not None
                    and avg_logprob is not None
                    and float(no_speech) > 0.85
                    and float(avg_logprob) < -1.0
                ):
                    drop = True
                elif comp_ratio is not None and float(comp_ratio) > 2.8:
                    drop = True
                elif avg_logprob is not None and float(avg_logprob) < -1.5:
                    drop = True

                if not drop:
                    kept.append(seg)

            if not kept:
                return ""

            seg_texts = [str(seg.get("text", "")).strip() for seg in kept if str(seg.get("text", "")).strip()]
            if seg_texts:
                cleaned = " ".join(seg_texts).strip()

    cleaned = _clean_stray_scripts(cleaned)
    if not cleaned:
        return ""

    if cleaned.lower().strip() in _SILENCE_PHANTOMS:
        return ""

    if has_repetition_loop(cleaned):
        return ""

    return cleaned


def is_hallucination(
    text: str,
    segments: Optional[list[dict[str, Any]]] = None,
    strict_segments: bool = True,
) -> bool:
    """Return True if Whisper output looks like silence phantom, stray script, low-confidence, or loop."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True

    lowered = cleaned.lower().strip()
    if lowered in _SILENCE_PHANTOMS:
        return True

    if _STRAY_SCRIPT_RE.search(cleaned):
        return True

    if has_repetition_loop(cleaned):
        return True

    if strict_segments and segments:
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            no_speech = seg.get("no_speech_prob")
            comp_ratio = seg.get("compression_ratio")
            avg_logprob = seg.get("avg_logprob")
            if no_speech is not None and float(no_speech) > 0.85:
                return True
            if comp_ratio is not None and float(comp_ratio) > 2.4:
                return True
            if avg_logprob is not None and float(avg_logprob) < -1.2:
                return True

    return False


class _DualModelCache:
    """Patches mlx_whisper's ModelHolder.get_model so primary + wake models stay cached in RAM."""

    _installed = False
    _lock = threading.Lock()
    _models: dict[tuple[str, Any], Any] = {}

    @classmethod
    def install(cls) -> None:
        with cls._lock:
            if cls._installed:
                return
            mod = sys.modules.get("mlx_whisper.transcribe")
            if mod is None or not hasattr(mod, "ModelHolder"):
                return
            holder = mod.ModelHolder
            load_fn = getattr(mod, "load_model", None)
            orig_get = holder.get_model

            @classmethod  # type: ignore[misc]
            def cached_get_model(holder_cls: Any, model_path: str, dtype: Any):
                key = (model_path, dtype)
                with cls._lock:
                    cached = cls._models.get(key)
                if cached is None:
                    if callable(load_fn):
                        cached = load_fn(model_path, dtype=dtype)
                    else:
                        cached = orig_get(model_path, dtype)
                    with cls._lock:
                        cls._models[key] = cached
                holder_cls.model = cached
                holder_cls.model_path = model_path
                return cached

            holder.get_model = cached_get_model
            cls._installed = True
            logger.debug("Installed dual-model RAM cache on mlx_whisper.transcribe.ModelHolder")

    @classmethod
    def clear(cls) -> int:
        """Drop all cached MLX Whisper model weights from RAM and reset ModelHolder."""
        with cls._lock:
            count = len(cls._models)
            cls._models.clear()
        mod = sys.modules.get("mlx_whisper.transcribe")
        if mod is not None and hasattr(mod, "ModelHolder"):
            try:
                mod.ModelHolder.model = None
                mod.ModelHolder.model_path = None
            except Exception:
                pass
        return count


class WhisperMLXEngine:
    """Apple Silicon Metal Whisper wrapper supporting dual wake/primary models and Hinglish translation."""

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
        self.idle_unload_seconds = max(0.0, float(idle_unload_seconds))
        self._mlx_whisper: Any = None
        self._model_path: str = model
        self._wake_model_path: Optional[str] = wake_model
        self._loaded = False
        self._last_used_at: float = 0.0
        self._stt_lock = threading.RLock()

    @staticmethod
    def _resolve_local_model(repo_or_path: str) -> str:
        """Resolve local HF snapshot directory once so live turns never touch the network."""
        try:
            from pathlib import Path

            if Path(repo_or_path).exists():
                return repo_or_path
            from huggingface_hub import snapshot_download

            return snapshot_download(repo_or_path, local_files_only=True)
        except Exception:
            return repo_or_path

    def load(self) -> None:
        with self._stt_lock:
            if self._loaded and self._mlx_whisper is not None:
                return
            import mlx_whisper

            self._mlx_whisper = mlx_whisper
            _DualModelCache.install()
            self._model_path = self._resolve_local_model(self.model)

            # Warm up primary + wake models on Metal at startup so first "Hey Perla" is ~180ms
            silent = np.zeros(8000, dtype=np.float32)
            warm_kwargs: dict[str, Any] = {
                "path_or_hf_repo": self._model_path,
                "task": self.task,
                "temperature": 0.0,
                "condition_on_previous_text": False,
            }
            if self.task != "translate" and self.language:
                warm_kwargs["language"] = self.language
            try:
                mlx_whisper.transcribe(silent, **warm_kwargs)
            except Exception as exc:
                logger.debug("Primary Whisper warmup skipped: %s", exc)

            if self.wake_model and self.wake_model != self.model:
                self._wake_model_path = self._resolve_local_model(self.wake_model)
                try:
                    mlx_whisper.transcribe(
                        silent,
                        path_or_hf_repo=self._wake_model_path,
                        language="en",
                        task="transcribe",
                        temperature=0.0,
                        condition_on_previous_text=False,
                    )
                except Exception as exc:
                    logger.debug("Wake Whisper warmup skipped: %s", exc)
            else:
                self._wake_model_path = self._model_path

            self._loaded = True
            self._last_used_at = time.monotonic()
            logger.info("WhisperMLXEngine ready (model=%s, wake_model=%s)", self.model, self.wake_model)

    def unload_models(self) -> bool:
        """Release cached Whisper MLX weights and Metal cache to reclaim RAM when idle."""
        with self._stt_lock:
            if not self._loaded:
                return False
            _DualModelCache.clear()
            self._loaded = False
            gc.collect()
            try:
                import mlx.core as mx

                clear_fn = getattr(mx, "clear_cache", None)
                if callable(clear_fn):
                    clear_fn()
                elif hasattr(mx, "metal") and callable(getattr(mx.metal, "clear_cache", None)):
                    mx.metal.clear_cache()
            except Exception:
                pass
            logger.info("Unloaded idle WhisperMLXEngine models to reclaim RAM")
            return True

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
            if not self._loaded or self._mlx_whisper is None:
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

            if fast_wake:
                kwargs: dict[str, Any] = {
                    "path_or_hf_repo": self._wake_model_path or self._model_path or self.wake_model or self.model,
                    "language": "en",
                    "task": "transcribe",
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                    "no_speech_threshold": 0.85,
                    "compression_ratio_threshold": 2.4,
                    "logprob_threshold": -1.5,
                }
                # Use focused 2-word wake prompt ONLY so whisper-small never hallucinates unrelated words
                if self.wake_prompt:
                    kwargs["initial_prompt"] = self.wake_prompt
            else:
                kwargs = {
                    "path_or_hf_repo": self._model_path or self.model,
                    "task": self.task,
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                    "no_speech_threshold": 0.6,
                    "compression_ratio_threshold": 2.4,
                    "logprob_threshold": -1.0,
                }
                if self.task != "translate" and self.language:
                    kwargs["language"] = self.language
                if self.initial_prompt:
                    kwargs["initial_prompt"] = self.initial_prompt

            result = self._mlx_whisper.transcribe(audio_f32, **kwargs)
            raw_text = str(result.get("text", "")).strip() if isinstance(result, dict) else str(result).strip()
            segments = result.get("segments") if isinstance(result, dict) else None

            text = filter_segments(raw_text, segments=segments, strict_segments=not fast_wake)
            if not text:
                if raw_text:
                    logger.debug("Filtered Whisper hallucination: %r", raw_text)
                return ""

            if self.romanize_devanagari and _DEVANAGARI_RE.search(text):
                text = devanagari_to_roman(text)

            return text.strip()
