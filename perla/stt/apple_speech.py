"""Native macOS 26 SpeechAnalyzer / SpeechTranscriber streaming STT engine with Whisper MLX fallback."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.stt.whisper_mlx import WhisperMLXEngine, filter_segments

logger = logging.getLogger(__name__)

_DEFAULT_BINARY = Path(__file__).resolve().parent.parent.parent / "ui" / "perla-stt"


def _to_pcm16_16k(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert int16 or float32 mono/multichannel audio to 16 kHz mono int16 little-endian PCM bytes."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return b""
    if arr.ndim > 1:
        arr = arr[:, 0]

    if sample_rate != 16000 and sample_rate > 0:
        f32 = arr.astype(np.float32) / 32768.0 if arr.dtype == np.int16 else arr.astype(np.float32)
        new_len = max(1, int(round(f32.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, num=f32.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        resampled = np.interp(x_new, x_old, f32)
        arr = np.clip(resampled * 32767.0, -32768.0, 32767.0).astype(np.int16)
    elif arr.dtype != np.int16:
        f32 = arr.astype(np.float32)
        arr = np.clip(f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)

    return arr.astype("<i2", copy=False).tobytes()


class AppleSpeechStreamSession:
    """Single-utterance live PCM stream backed by `ui/perla-stt` (macOS 26 SpeechAnalyzer)."""

    def __init__(
        self,
        binary_path: Path,
        locale: str = "en_IN",
        on_partial: Optional[Callable[[str], None]] = None,
        sample_rate: int = 16000,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.locale = locale
        self.on_partial = on_partial
        self.sample_rate = sample_rate

        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._done_event = threading.Event()
        self._closed_stdin = False
        self._aborted = False

        self.resolved_locale: str = locale
        self.prepare_ms: Optional[int] = None
        self.finalize_ms: Optional[int] = None
        self.latest_partial: str = ""
        self.final_text: str = ""
        self.error: Optional[str] = None

    def start(self) -> bool:
        """Spawn the `ui/perla-stt` helper and begin reading JSONL partial/final events."""
        if not self.binary_path.is_file() or not os.access(self.binary_path, os.X_OK):
            self.error = f"perla-stt binary missing or not executable: {self.binary_path}"
            return False
        try:
            self._proc = subprocess.Popen(
                [str(self.binary_path), "--locale", self.locale],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            self.error = str(exc)
            logger.warning("Failed to launch perla-stt: %s", exc)
            return False

        self._reader_thread = threading.Thread(
            target=self._read_stdout_loop,
            name="perla-apple-stt-reader",
            daemon=True,
        )
        self._reader_thread.start()
        return True

    def _read_stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            self._done_event.set()
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                ev_type = msg.get("type")
                if ev_type == "ready":
                    self.resolved_locale = str(msg.get("locale") or self.locale)
                    if msg.get("prepare_ms") is not None:
                        self.prepare_ms = int(msg["prepare_ms"])
                    self._ready_event.set()
                elif ev_type == "partial":
                    text = str(msg.get("text") or "").strip()
                    if text and text != self.latest_partial:
                        self.latest_partial = text
                        if self.on_partial is not None and not self._aborted:
                            try:
                                self.on_partial(text)
                            except Exception:
                                logger.debug("on_partial callback raised", exc_info=True)
                elif ev_type == "final":
                    text = str(msg.get("text") or "").strip()
                    self.final_text = text
                    if msg.get("finalize_ms") is not None:
                        self.finalize_ms = int(msg["finalize_ms"])
                    self._done_event.set()
                elif ev_type == "error":
                    self.error = str(msg.get("error") or "unknown SpeechAnalyzer error")
                    self._done_event.set()
        except Exception as exc:
            self.error = str(exc)
        finally:
            self._ready_event.set()
            self._done_event.set()

    def feed(self, chunk: np.ndarray, sample_rate: Optional[int] = None) -> bool:
        """Stream a PCM chunk into `perla-stt` stdin (non-throwing)."""
        if self._aborted or self._closed_stdin:
            return False
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        pcm = _to_pcm16_16k(chunk, sample_rate=sample_rate or self.sample_rate)
        if not pcm:
            return True
        with self._write_lock:
            if self._closed_stdin or self._aborted or proc.stdin is None:
                return False
            try:
                proc.stdin.write(pcm)
                proc.stdin.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                return False

    def finish(self, timeout: float = 3.0) -> str:
        """Close stdin (EOF) so `SpeechAnalyzer` finalizes and return the final transcript."""
        proc = self._proc
        if proc is None:
            return ""
        with self._write_lock:
            if not self._closed_stdin and proc.stdin is not None:
                self._closed_stdin = True
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        self._done_event.wait(timeout=timeout)
        try:
            proc.wait(timeout=max(0.2, min(1.0, timeout)))
        except subprocess.TimeoutExpired:
            self.abort()
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass

        if self.error:
            return ""
        return (self.final_text or self.latest_partial).strip()

    def abort(self) -> None:
        """Terminate the streaming subprocess immediately (e.g. on mute/timeout/cancel)."""
        self._aborted = True
        proc = self._proc
        if proc is None:
            return
        with self._write_lock:
            self._closed_stdin = True
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except OSError:
                    pass
        self._done_event.set()


class AppleSpeechSTTEngine:
    """Streaming macOS 26 SpeechAnalyzer STT with automatic seamless Whisper MLX fallback.

    Modes (`engine_mode`):
      - ``"hybrid"`` (default): Real-time word-by-word streaming captions from macOS 26
        ``SpeechAnalyzer`` while speaking + Hinglish-accurate ``WhisperMLXEngine`` finalization.
      - ``"apple"``: Real-time streaming captions AND ~110-150ms ultra-fast finalization via
        macOS 26 ``SpeechAnalyzer``, with automatic fallback to ``WhisperMLXEngine`` if
        unavailable/unpermitted/empty.
      - ``"whisper"``: Pure ``WhisperMLXEngine`` without launching ``ui/perla-stt``.
    """

    def __init__(
        self,
        binary_path: Optional[str | Path] = None,
        locale: str = "en_IN",
        engine_mode: str = "hybrid",
        streaming_partials: bool = True,
        fallback: Optional[WhisperMLXEngine] = None,
    ) -> None:
        self.binary_path = Path(binary_path) if binary_path is not None else _DEFAULT_BINARY
        self.locale = locale
        self.engine_mode = (engine_mode or "hybrid").strip().lower()
        self.streaming_partials = bool(streaming_partials)
        self.fallback = fallback

        self._available: Optional[bool] = None
        self._resolved_locale: str = locale
        self._installed_locales: list[str] = []
        self._availability_detail: str = ""

    # Proxy dynamic Whisper properties so PerlaLivePTY.reload_config() stays drop-in compatible
    @property
    def model(self) -> Optional[str]:
        return self.fallback.model if self.fallback is not None else None

    @property
    def wake_model(self) -> Optional[str]:
        return self.fallback.wake_model if self.fallback is not None else None

    @property
    def language(self) -> Optional[str]:
        return self.fallback.language if self.fallback is not None else "en"

    @language.setter
    def language(self, value: Optional[str]) -> None:
        if self.fallback is not None:
            self.fallback.language = value

    @property
    def task(self) -> str:
        return self.fallback.task if self.fallback is not None else "transcribe"

    @task.setter
    def task(self, value: str) -> None:
        if self.fallback is not None:
            self.fallback.task = value

    @property
    def romanize_devanagari(self) -> bool:
        return self.fallback.romanize_devanagari if self.fallback is not None else True

    @romanize_devanagari.setter
    def romanize_devanagari(self, value: bool) -> None:
        if self.fallback is not None:
            self.fallback.romanize_devanagari = bool(value)

    @property
    def initial_prompt(self) -> Optional[str]:
        return self.fallback.initial_prompt if self.fallback is not None else None

    @initial_prompt.setter
    def initial_prompt(self, value: Optional[str]) -> None:
        if self.fallback is not None:
            self.fallback.initial_prompt = value

    @property
    def wake_prompt(self) -> Optional[str]:
        return self.fallback.wake_prompt if self.fallback is not None else None

    @wake_prompt.setter
    def wake_prompt(self, value: Optional[str]) -> None:
        if self.fallback is not None:
            self.fallback.wake_prompt = value

    @property
    def is_available(self) -> bool:
        if self._available is None:
            self.check_available()
        return bool(self._available)

    @property
    def resolved_locale(self) -> str:
        return self._resolved_locale

    @property
    def installed_locales(self) -> list[str]:
        return list(self._installed_locales)

    @property
    def availability_detail(self) -> str:
        return self._availability_detail

    def check_available(self, timeout: float = 3.0) -> tuple[bool, str, list[str]]:
        """Probe `ui/perla-stt --check` without ever crashing or bypassing permissions."""
        if sys.platform != "darwin":
            self._available = False
            self._availability_detail = "Non-macOS platform"
            return False, self._availability_detail, []
        if not self.binary_path.is_file() or not os.access(self.binary_path, os.X_OK):
            self._available = False
            self._availability_detail = f"Binary missing: {self.binary_path}"
            return False, self._availability_detail, []
        try:
            proc = subprocess.run(
                [str(self.binary_path), "--check", "--locale", self.locale],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            payload: dict[str, Any] = {}
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if line:
                    try:
                        parsed = json.loads(line)
                        if isinstance(parsed, dict):
                            payload = parsed
                    except json.JSONDecodeError:
                        pass
            avail = bool(payload.get("available")) and proc.returncode == 0
            loc = str(payload.get("locale") or "")
            installed = [str(x) for x in (payload.get("installed_locales") or [])]
            self._available = avail
            self._installed_locales = installed
            if loc:
                self._resolved_locale = loc
            self._availability_detail = (
                f"SpeechAnalyzer ready (locale={loc or self.locale}, installed={len(installed)})"
                if avail
                else f"SpeechAnalyzer unavailable (rc={proc.returncode})"
            )
            return avail, self._availability_detail, installed
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._available = False
            self._availability_detail = f"Probe failed: {exc}"
            return False, self._availability_detail, []

    def load(self) -> None:
        """Check native macOS 26 SpeechAnalyzer availability and warm up Whisper fallback."""
        if self.engine_mode in ("apple", "hybrid"):
            avail, detail, _ = self.check_available()
            if avail:
                logger.info("Apple SpeechAnalyzer ready: %s", detail)
            else:
                logger.warning("Apple SpeechAnalyzer unavailable (%s); using Whisper MLX fallback", detail)
        if self.fallback is not None:
            self.fallback.load()

    def start_stream(
        self,
        on_partial: Optional[Callable[[str], None]] = None,
        sample_rate: int = 16000,
    ) -> Optional[AppleSpeechStreamSession]:
        """Start a non-blocking live streaming session for the current utterance (or None if disabled/unavailable)."""
        if self.engine_mode == "whisper":
            return None
        if not self.streaming_partials and self.engine_mode != "apple":
            return None
        if not self.is_available:
            return None

        session = AppleSpeechStreamSession(
            binary_path=self.binary_path,
            locale=self._resolved_locale or self.locale,
            on_partial=on_partial if self.streaming_partials else None,
            sample_rate=sample_rate,
        )
        if not session.start():
            logger.warning("Apple Speech stream start failed (%s); falling back", session.error)
            return None
        return session

    def transcribe_wav(self, wav_path: str | Path, timeout: float = 10.0) -> str:
        """Transcribe a WAV file directly using `ui/perla-stt --test-wav`."""
        if not self.is_available:
            return ""
        try:
            proc = subprocess.run(
                [str(self.binary_path), "--locale", self._resolved_locale or self.locale, "--test-wav", str(wav_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode != 0:
                return ""
            final_text = ""
            last_partial = ""
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "final":
                    final_text = str(msg.get("text") or "").strip()
                elif msg.get("type") == "partial":
                    last_partial = str(msg.get("text") or "").strip()
            return final_text or last_partial
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def _transcribe_apple_oneshot(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Run one-shot PCM buffer through `ui/perla-stt` when no live stream was active."""
        if not self.is_available:
            return ""
        session = AppleSpeechStreamSession(
            binary_path=self.binary_path,
            locale=self._resolved_locale or self.locale,
            on_partial=None,
            sample_rate=sample_rate,
        )
        if not session.start():
            return ""
        session.feed(audio, sample_rate=sample_rate)
        raw = session.finish(timeout=4.0)
        return filter_segments(raw, strict_segments=False) if raw else ""

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        fast_wake: bool = False,
        stream_final: Optional[str] = None,
    ) -> str:
        """Transcribe utterance using configured engine mode with seamless Whisper MLX fallback."""
        t0 = time.monotonic()

        # Standby wake-phrase check stays on warm ~150ms whisper-small-mlx so Hinglish
        # one-breath commands ("Hey Perla, Chrome khol do") preserve 100% accuracy.
        if fast_wake:
            if self.fallback is not None:
                return self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=True)
            return self._transcribe_apple_oneshot(audio, sample_rate=sample_rate)

        mode = self.engine_mode

        if mode == "whisper":
            if self.fallback is not None:
                return self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=False)
            return ""

        cleaned_stream = filter_segments(stream_final, strict_segments=False) if stream_final else ""

        if mode == "apple":
            if cleaned_stream:
                logger.debug("Apple Speech stream final reused in %.1fms", (time.monotonic() - t0) * 1000.0)
                return cleaned_stream
            apple_text = self._transcribe_apple_oneshot(audio, sample_rate=sample_rate)
            if apple_text:
                return apple_text
            if self.fallback is not None:
                logger.info("Apple Speech empty/unavailable; seamlessly falling back to Whisper MLX")
                return self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=False)
            return ""

        # mode == "hybrid" (default):
        # Live words already streamed to HUD via macOS 26 SpeechAnalyzer; finalize with
        # Whisper MLX for full English + Hinglish accuracy, falling back to Apple stream if needed.
        if self.fallback is not None:
            try:
                whisper_text = self.fallback.transcribe(audio, sample_rate=sample_rate, fast_wake=False)
                if whisper_text:
                    return whisper_text
            except Exception as exc:
                logger.warning("Whisper MLX finalization failed (%s); falling back to Apple Speech", exc)

        if cleaned_stream:
            return cleaned_stream
        return self._transcribe_apple_oneshot(audio, sample_rate=sample_rate)
