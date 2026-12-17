"""Instant 0ms cached Roman-Hinglish backchannels for smooth latency masking."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_BACKCHANNEL_DIR = Path.home() / ".cache" / "perla" / "backchannels"
DEFAULT_BACKCHANNEL_PHRASES: tuple[str, ...] = (
    "Ek second...",
    "Hmm, dekh rahi hoon...",
    "Check kar rahi hoon...",
)


def _save_wav_atomic(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples)
    if arr.dtype != np.int16:
        arr = np.clip(arr.astype(np.float32), -1.0, 1.0)
        pcm = np.rint(arr * 32767.0).astype(np.int16)
    else:
        pcm = arr
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def _load_wav(path: Path) -> Optional[tuple[np.ndarray, int]]:
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if not raw:
            return None
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return pcm, int(sr)
    except Exception:
        return None


class BackchannelBank:
    """
    Rotates 3 short Roman-Hinglish backchannel clips cached under `~/.cache/perla/backchannels/`.

    Clips are lazily synthesized in a background daemon thread so startup is never blocked,
    and `next_clip()` only serves already-cached clips at ~0ms latency.
    """

    def __init__(
        self,
        cache_dir: Optional[str | Path] = None,
        phrases: tuple[str, ...] = DEFAULT_BACKCHANNEL_PHRASES,
        voice_key: str = "default",
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_BACKCHANNEL_DIR
        self.phrases = tuple(phrases) if phrases else DEFAULT_BACKCHANNEL_PHRASES
        self.voice_key = voice_key or "default"
        self._lock = threading.Lock()
        self._mem_cache: dict[str, tuple[np.ndarray, int]] = {}
        self._idx = 0
        self._warming = False

    def _clip_path(self, phrase: str) -> Path:
        digest = hashlib.sha1(f"{self.voice_key}|{phrase}".encode("utf-8")).hexdigest()[:12]
        return self.cache_dir / f"bc_{digest}.wav"

    def set_voice_key(self, voice_key: str) -> None:
        with self._lock:
            if voice_key and voice_key != self.voice_key:
                self.voice_key = voice_key
                self._mem_cache.clear()

    def warm_sync(self, tts_engine: Any) -> int:
        """Synthesize any missing backchannel clips using `tts_engine` and cache them on disk."""
        if tts_engine is None or not hasattr(tts_engine, "synthesize"):
            return 0
        voice_tag = str(
            getattr(tts_engine, "voice", None)
            or getattr(tts_engine, "edge_voice", None)
            or self.voice_key
        )
        self.set_voice_key(voice_tag)
        synthesized = 0
        for phrase in self.phrases:
            path = self._clip_path(phrase)
            if path.is_file():
                continue
            try:
                samples, sr = tts_engine.synthesize(phrase)
                arr = np.asarray(samples)
                if arr.size > 0:
                    _save_wav_atomic(path, arr, int(sr))
                    with self._lock:
                        self._mem_cache[phrase] = (arr.astype(np.float32), int(sr))
                    synthesized += 1
            except Exception as exc:
                logger.debug("Backchannel warm skipped for %r: %s", phrase, exc)
                break
        return synthesized

    def warm_async(self, tts_engine: Any) -> None:
        """Warm missing clips lazily in a single background daemon thread."""
        if tts_engine is None:
            return
        with self._lock:
            if self._warming:
                return
            self._warming = True

        def _bg() -> None:
            try:
                self.warm_sync(tts_engine)
            finally:
                with self._lock:
                    self._warming = False

        threading.Thread(target=_bg, name="perla-backchannels-warm", daemon=True).start()

    def next_clip(self) -> Optional[tuple[np.ndarray, int]]:
        """Return the next cached `(samples, sample_rate)` clip in round-robin order (0ms), or None."""
        with self._lock:
            n = len(self.phrases)
            for offset in range(n):
                phrase = self.phrases[(self._idx + offset) % n]
                cached = self._mem_cache.get(phrase)
                if cached is None:
                    loaded = _load_wav(self._clip_path(phrase))
                    if loaded is not None:
                        self._mem_cache[phrase] = loaded
                        cached = loaded
                if cached is not None:
                    self._idx = (self._idx + offset + 1) % n
                    return cached
        return None


class BackchannelTimer:
    """
    Plays a subtle 0ms cached backchannel ONLY if an LLM call exceeds `delay_ms` (default 750ms)
    without yet emitting its first spoken clause, and is neither cancelled nor suppressed.
    """

    def __init__(
        self,
        *,
        bank: BackchannelBank,
        play_fn: Callable[[np.ndarray, int], None],
        delay_ms: int = 750,
        should_suppress: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.bank = bank
        self.play_fn = play_fn
        self.delay_ms = max(50, int(delay_ms))
        self.should_suppress = should_suppress
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._cancelled = False
        self._first_clause_emitted = False
        self._fired = False

    def start(self) -> None:
        with self._lock:
            if self._cancelled or self._first_clause_emitted or self._timer is not None:
                return
            timer = threading.Timer(self.delay_ms / 1000.0, self._on_timeout)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def mark_first_clause(self) -> None:
        """Mark that the LLM emitted its first spoken clause — prevents backchannel from firing."""
        with self._lock:
            self._first_clause_emitted = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()

    def cancel(self) -> None:
        """Cancel pending backchannel (e.g. barge-in, mute, error, or turn completion)."""
        with self._lock:
            self._cancelled = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()

    def _on_timeout(self) -> None:
        with self._lock:
            if self._cancelled or self._first_clause_emitted or self._fired:
                return
            self._timer = None
            if self.should_suppress is not None:
                try:
                    if self.should_suppress():
                        return
                except Exception:
                    return
            clip = self.bank.next_clip()
            if clip is None:
                return
            self._fired = True

        try:
            self.play_fn(clip[0], clip[1])
        except Exception as exc:
            logger.debug("Backchannel playback failed: %s", exc)

    @property
    def fired(self) -> bool:
        with self._lock:
            return self._fired
