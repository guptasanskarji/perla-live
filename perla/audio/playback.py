"""Interruptible audio playback: zero-disk sounddevice streaming + afplay/sounddevice fallback."""

from __future__ import annotations

import collections
import inspect
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

from perla.utils.subprocess_utils import reap_popen_async

logger = logging.getLogger(__name__)


def _to_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    return np.clip(arr.astype(np.float32), -1.0, 1.0)


def _write_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    arr = np.asarray(samples)
    if arr.dtype != np.int16:
        arr = np.clip(arr.astype(np.float32), -1.0, 1.0)
        pcm = np.rint(arr * 32767.0).astype(np.int16)
    else:
        pcm = arr

    channels = 1 if pcm.ndim == 1 else int(pcm.shape[1])
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _supports_callback_output_stream(output_stream_cls: Any, sd_mod: Any) -> bool:
    """Return True when `output_stream_cls` supports callback-driven playback (real sounddevice)."""
    if getattr(sd_mod, "CallbackStop", None) is None:
        return False
    try:
        sig = inspect.signature(output_stream_cls)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "callback" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _supports_blocksize_kwarg(output_stream_cls: Any) -> bool:
    try:
        sig = inspect.signature(output_stream_cls)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "blocksize" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class _CallbackStreamState:
    """Thread-safe bounded PCM buffer shared between producer thread and PortAudio callback."""

    def __init__(self, max_samples: int) -> None:
        self.cond = threading.Condition()
        self.buf: collections.deque[np.ndarray] = collections.deque()
        self.buf_samples: int = 0
        self.max_samples: int = max(1024, int(max_samples))
        self.eof: bool = False
        self.aborted: bool = False
        self.done_event = threading.Event()

    def abort_and_clear(self) -> None:
        with self.cond:
            self.aborted = True
            self.buf.clear()
            self.buf_samples = 0
            self.cond.notify_all()


class AudioPlayback:
    """
    Non-blocking and zero-disk streaming audio playback with instant (<15ms) barge-in stop.

    - `play_pcm_stream()` / `play_pcm()` stream float32 PCM directly via a callback-driven
      `sounddevice.OutputStream` (zero temp WAV files on disk, zero cross-thread `abort()`
      deadlocks on macOS CoreAudio/PortAudio) with automatic fallback to blocking `.write()`
      for legacy mock streams and `play_async()` (`afplay`) if needed.
    - `play_async()` / `play()` / `play_file()` preserve native `afplay` on macOS and `sounddevice` on Windows/Linux.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream_op_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._temp_file: Optional[str] = None
        self._sd_playing: bool = False
        self._sd_end_time: float = 0.0
        self._out_stream: Any = None
        self._active_cb_state: Optional[_CallbackStreamState] = None
        self._stream_playing: bool = False
        self._stream_gen: int = 0
        self._active_call_stop: Optional[threading.Event] = None
        self._stream_stop_event = threading.Event()

    def _cleanup_temp_locked(self) -> None:
        if self._temp_file:
            try:
                os.unlink(self._temp_file)
            except OSError:
                pass
            self._temp_file = None

    @property
    def is_playing(self) -> bool:
        with self._lock:
            if self._stream_playing:
                return True

        if sys.platform == "darwin":
            with self._lock:
                if self._proc is None:
                    return False
                if self._proc.poll() is None:
                    return True
                self._proc = None
                self._cleanup_temp_locked()
                return False

        with self._lock:
            if not self._sd_playing:
                return False
            try:
                import sounddevice as sd

                stream = sd.get_stream()
                active = getattr(stream, "active", None)
                if isinstance(active, bool):
                    if not active:
                        self._sd_playing = False
                        return False
                    return True
            except Exception:
                pass

            if time.monotonic() >= self._sd_end_time:
                self._sd_playing = False
                return False
            return True

    def play_pcm_stream(
        self,
        chunk_iter: Iterable[np.ndarray | tuple[np.ndarray, int]],
        sample_rate: int = 24000,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        on_audio_start: Optional[Callable[[], None]] = None,
    ) -> bool:
        """
        Stream PCM chunks directly to `sounddevice.OutputStream` with zero disk files.

        Returns True if playback finished uninterrupted, False if interrupted by `stop()` or `cancel_event`.
        Falls back gracefully to `play_async` if `sounddevice.OutputStream` is unavailable.
        """
        if cancel_event is not None and cancel_event.is_set():
            return False

        self.stop()
        sr = max(1, int(sample_rate))
        call_stop_event = threading.Event()
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._stream_gen += 1
            my_gen = self._stream_gen
            if self._active_call_stop is not None:
                self._active_call_stop.set()
            self._active_call_stop = call_stop_event
            self._stream_stop_event.clear()

        def _aborted() -> bool:
            return (
                call_stop_event.is_set()
                or self._stream_gen != my_gen
                or (cancel_event is not None and cancel_event.is_set())
            )

        if _aborted():
            return False

        try:
            import sounddevice as sd

            output_stream_cls = getattr(sd, "OutputStream", None)
            if output_stream_cls is None:
                raise RuntimeError("sounddevice.OutputStream unavailable")
        except Exception:
            output_stream_cls = None

        if output_stream_cls is None:
            return self._fallback_play_chunks(
                chunk_iter,
                sr,
                on_level=on_level,
                cancel_event=cancel_event,
                on_audio_start=on_audio_start,
                call_stop_event=call_stop_event,
                my_gen=my_gen,
            )

        use_callback = _supports_callback_output_stream(output_stream_cls, sd)
        callback_stop_cls = getattr(sd, "CallbackStop", None) if use_callback else None
        supports_blocksize = _supports_blocksize_kwarg(output_stream_cls) if use_callback else False

        active_sr = sr
        sub_block = max(256, int(active_sr * 0.04))
        stream = None
        cb_state: Optional[_CallbackStreamState] = None
        closed_streams: list[Any] = []
        fallback_chunks: list[tuple[np.ndarray, int]] = []
        used_stream = False
        audio_started = False

        def _drain_callback_stream(target_stream: Any, state: Optional[_CallbackStreamState], *, sr_val: int) -> bool:
            """Wait for PortAudio callback to drain remaining buffered PCM (or abort immediately)."""
            if target_stream is None or state is None:
                return not _aborted()
            with state.cond:
                state.eof = True
                rem_samples = state.buf_samples
                state.cond.notify_all()
            drain_budget = max(2.0, (rem_samples / max(1, sr_val)) + 1.5)
            deadline = time.monotonic() + drain_budget
            while not state.done_event.wait(timeout=0.015):
                if _aborted():
                    state.abort_and_clear()
                    state.done_event.wait(timeout=0.06)
                    return False
                if not getattr(target_stream, "active", True):
                    break
                if time.monotonic() >= deadline:
                    break
            return not _aborted()

        def _close_stream_once(
            target_stream: Any,
            *,
            aborted: bool,
            state: Optional[_CallbackStreamState] = None,
        ) -> None:
            """Idempotent sole-owner stream shutdown/close."""
            if target_stream is None:
                return
            if state is not None and aborted:
                state.abort_and_clear()
                state.done_event.wait(timeout=0.06)
            with self._stream_op_lock:
                if any(s is target_stream for s in closed_streams):
                    return
                closed_streams.append(target_stream)
                with self._lock:
                    if self._out_stream is target_stream:
                        self._out_stream = None
                        if self._stream_gen == my_gen:
                            self._stream_playing = False
                    if state is not None and self._active_cb_state is state:
                        self._active_cb_state = None
                try:
                    if aborted:
                        target_stream.abort()
                    else:
                        target_stream.stop()
                except Exception:
                    pass
                try:
                    target_stream.close()
                except Exception:
                    pass

        def _open_stream(target_sr: int) -> tuple[Any, Optional[_CallbackStreamState]]:
            if use_callback and callback_stop_cls is not None:
                state = _CallbackStreamState(max_samples=max(2048, int(target_sr * 0.5)))

                def _audio_callback(outdata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
                    if _aborted() or state.aborted:
                        outdata.fill(0.0)
                        state.done_event.set()
                        raise callback_stop_cls()

                    filled = 0
                    finished = False
                    with state.cond:
                        if state.aborted or _aborted():
                            state.buf.clear()
                            state.buf_samples = 0
                            outdata.fill(0.0)
                            state.done_event.set()
                            raise callback_stop_cls()

                        while filled < frames and state.buf:
                            head = state.buf[0]
                            need = frames - filled
                            avail = head.size
                            if avail <= need:
                                outdata[filled : filled + avail, 0] = head
                                state.buf.popleft()
                                filled += avail
                                state.buf_samples -= avail
                            else:
                                outdata[filled : filled + need, 0] = head[:need]
                                state.buf[0] = head[need:]
                                filled += need
                                state.buf_samples -= need

                        if filled > 0:
                            state.cond.notify_all()
                        if filled < frames:
                            outdata[filled:, 0] = 0.0
                            if state.eof and state.buf_samples == 0:
                                finished = True

                    if finished:
                        state.done_event.set()
                        raise callback_stop_cls()

                kwargs: dict[str, Any] = {
                    "samplerate": target_sr,
                    "channels": 1,
                    "dtype": "float32",
                    "callback": _audio_callback,
                }
                if supports_blocksize:
                    kwargs["blocksize"] = 256
                new_stream = output_stream_cls(**kwargs)
                aborted_before_start = False
                with self._stream_op_lock:
                    with self._lock:
                        if _aborted():
                            aborted_before_start = True
                        else:
                            self._out_stream = new_stream
                            self._active_cb_state = state
                            self._stream_playing = True
                if aborted_before_start:
                    try:
                        new_stream.close()
                    except Exception:
                        pass
                    return None, None
                new_stream.start()
                return new_stream, state

            new_stream = output_stream_cls(samplerate=target_sr, channels=1, dtype="float32")
            aborted_before_start = False
            with self._stream_op_lock:
                with self._lock:
                    if _aborted():
                        aborted_before_start = True
                    else:
                        self._out_stream = new_stream
                        self._active_cb_state = None
                        self._stream_playing = True
            if aborted_before_start:
                try:
                    new_stream.close()
                except Exception:
                    pass
                return None, None
            new_stream.start()
            return new_stream, None

        try:
            for item in chunk_iter:
                if _aborted():
                    return False
                if isinstance(item, tuple) and len(item) >= 2:
                    raw_samples = item[0]
                    chunk_sr = max(1, int(item[1])) if item[1] else active_sr
                elif isinstance(item, tuple):
                    raw_samples = item[0]
                    chunk_sr = active_sr
                else:
                    raw_samples = item
                    chunk_sr = active_sr

                f32 = _to_float32(raw_samples).reshape(-1)
                if f32.size == 0:
                    continue

                if stream is None or chunk_sr != active_sr:
                    if stream is not None:
                        if cb_state is not None:
                            if not _drain_callback_stream(stream, cb_state, sr_val=active_sr):
                                return False
                        _close_stream_once(stream, aborted=False, state=cb_state)
                        stream = None
                        cb_state = None
                    active_sr = chunk_sr
                    sub_block = max(256, int(active_sr * 0.04))
                    try:
                        stream, cb_state = _open_stream(active_sr)
                        if stream is None:
                            return False
                        used_stream = True
                    except Exception:
                        if not used_stream:
                            fallback_chunks.append((f32, active_sr))
                            raise
                        raise

                for start in range(0, f32.size, sub_block):
                    if _aborted():
                        return False
                    seg = f32[start : start + sub_block]
                    if not audio_started and seg.size > 0:
                        audio_started = True
                        if on_audio_start is not None:
                            try:
                                on_audio_start()
                            except Exception:
                                pass
                    if on_level is not None and seg.size > 0:
                        rms = float(np.sqrt(np.mean(seg**2)))
                        on_level(rms)
                    if cb_state is not None:
                        with cb_state.cond:
                            while (
                                cb_state.buf_samples >= cb_state.max_samples
                                and not cb_state.aborted
                                and not _aborted()
                                and getattr(stream, "active", True)
                            ):
                                cb_state.cond.wait(timeout=0.015)
                            if cb_state.aborted or _aborted():
                                return False
                            cb_state.buf.append(np.ascontiguousarray(seg, dtype=np.float32))
                            cb_state.buf_samples += seg.size
                            cb_state.cond.notify_all()
                    else:
                        stream.write(seg.reshape(-1, 1))

            if stream is not None and cb_state is not None:
                if not _drain_callback_stream(stream, cb_state, sr_val=active_sr):
                    return False

            return not _aborted()
        except Exception as exc:
            if _aborted():
                return False
            if not used_stream:
                logger.debug("OutputStream unavailable (%s), falling back to play_async", exc)
                # Collect any remaining chunks for fallback playback
                for item in chunk_iter:
                    if _aborted():
                        return False
                    if isinstance(item, tuple) and len(item) >= 2:
                        raw_samples, item_sr = item[0], max(1, int(item[1]))
                    elif isinstance(item, tuple):
                        raw_samples, item_sr = item[0], active_sr
                    else:
                        raw_samples, item_sr = item, active_sr
                    arr = _to_float32(raw_samples).reshape(-1)
                    if arr.size > 0:
                        fallback_chunks.append((arr, item_sr))
                if fallback_chunks:
                    return self._fallback_play_chunks(
                        fallback_chunks,
                        active_sr,
                        on_level=on_level,
                        cancel_event=cancel_event,
                        on_audio_start=on_audio_start,
                        call_stop_event=call_stop_event,
                        my_gen=my_gen,
                    )
                return True
            logger.warning("Streaming PCM playback error: %s", exc)
            return False
        finally:
            if on_level is not None:
                try:
                    on_level(0.0)
                except Exception:
                    pass
            _close_stream_once(stream, aborted=_aborted(), state=cb_state)
            with self._lock:
                if self._stream_gen == my_gen:
                    self._stream_playing = False
                    if self._active_call_stop is call_stop_event:
                        self._active_call_stop = None
                if cb_state is not None and self._active_cb_state is cb_state:
                    self._active_cb_state = None

    def _fallback_play_chunks(
        self,
        chunk_iter: Iterable[np.ndarray | tuple[np.ndarray, int]],
        sample_rate: int,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        on_audio_start: Optional[Callable[[], None]] = None,
        call_stop_event: Optional[threading.Event] = None,
        my_gen: Optional[int] = None,
    ) -> bool:
        parts: list[np.ndarray] = []
        sr = sample_rate

        def _pre_aborted() -> bool:
            if call_stop_event is not None and call_stop_event.is_set():
                return True
            if my_gen is not None and self._stream_gen != my_gen:
                return True
            return self._stream_stop_event.is_set() or (
                cancel_event is not None and cancel_event.is_set()
            )

        for item in chunk_iter:
            if _pre_aborted():
                return False
            if isinstance(item, tuple):
                raw_samples, sr = item[0], int(item[1])
            else:
                raw_samples = item
            arr = _to_float32(raw_samples).reshape(-1)
            if arr.size > 0:
                parts.append(arr)
        if not parts:
            return True
        combined = parts[0] if len(parts) == 1 else np.concatenate(parts)
        self.play_async(combined, sr)
        fb_stop = threading.Event()
        with self._lock:
            self._active_call_stop = fb_stop
            self._stream_stop_event.clear()
        if on_audio_start is not None:
            try:
                on_audio_start()
            except Exception:
                pass
        win = max(1, int(sr * 0.05))
        t_start = time.monotonic()
        while self.is_playing:
            if fb_stop.is_set() or (cancel_event is not None and cancel_event.is_set()):
                self.stop()
                if on_level is not None:
                    on_level(0.0)
                return False
            if on_level is not None and combined.size > 0:
                idx = int((time.monotonic() - t_start) * sr)
                if 0 <= idx < combined.size:
                    seg = combined[idx : min(idx + win, combined.size)]
                    if seg.size > 0:
                        on_level(float(np.sqrt(np.mean(seg**2))))
            time.sleep(0.025)
        if on_level is not None:
            on_level(0.0)
        return not (fb_stop.is_set() or (cancel_event is not None and cancel_event.is_set()))

    def play_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 24000,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Play an in-memory PCM array directly via `play_pcm_stream` (zero temp WAV files)."""
        arr = np.asarray(samples)
        if arr.size == 0:
            return True
        return self.play_pcm_stream(
            [(arr, sample_rate)],
            sample_rate=sample_rate,
            on_level=on_level,
            cancel_event=cancel_event,
        )

    def play_async(self, samples: np.ndarray, sample_rate: int) -> None:
        """Start audio playback asynchronously without blocking."""
        arr = np.asarray(samples)
        if arr.size == 0:
            return

        if sys.platform == "darwin":
            self.stop()
            fd, tmp_path = tempfile.mkstemp(prefix="perla_tts_", suffix=".wav")
            os.close(fd)
            try:
                _write_wav(tmp_path, arr, sample_rate)
                proc = subprocess.Popen(
                    ["afplay", tmp_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._lock:
                    self._proc = proc
                    self._temp_file = tmp_path
            except Exception as exc:
                logger.warning("afplay playback failed: %s", exc)
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return

        self.stop()
        try:
            import sounddevice as sd

            f32 = _to_float32(arr)
            sr = max(1, int(sample_rate))
            duration = float(f32.shape[0]) / float(sr)
            sd.play(f32, samplerate=sr, blocking=False)
            with self._lock:
                self._sd_playing = True
                self._sd_end_time = time.monotonic() + duration
        except Exception as exc:
            logger.warning("sounddevice playback failed: %s", exc)
            with self._lock:
                self._sd_playing = False
                self._sd_end_time = 0.0

    def play(self, samples: np.ndarray, sample_rate: int, blocking: bool = True) -> None:
        """Play audio samples, optionally blocking until completion."""
        if sys.platform == "darwin":
            self.play_async(samples, sample_rate)
            if blocking:
                proc = None
                with self._lock:
                    proc = self._proc
                if proc is not None:
                    try:
                        proc.wait()
                    except Exception:
                        pass
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None
                            self._cleanup_temp_locked()
            return

        self.play_async(samples, sample_rate)
        if blocking:
            try:
                import sounddevice as sd

                sd.wait()
            except Exception:
                pass
            with self._lock:
                self._sd_playing = False
                self._sd_end_time = 0.0

    def play_file(self, path: str | Path, blocking: bool = False) -> None:
        """Play an existing audio file."""
        target = Path(path)
        if not target.is_file():
            return
        if sys.platform == "darwin":
            try:
                proc = subprocess.Popen(
                    ["afplay", str(target)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if blocking:
                    proc.wait()
                else:
                    reap_popen_async(proc, timeout=30.0)
            except OSError as exc:
                logger.debug("Failed to play file %s: %s", target, exc)
            return

        try:
            import soundfile as sf

            data, sr = sf.read(str(target), dtype="float32")
            if blocking:
                self.play(data, int(sr), blocking=True)
            else:
                self.play_async(data, int(sr))
        except Exception as exc:
            logger.debug("Failed to play file %s via sounddevice: %s", target, exc)

    def stop(self) -> None:
        """Immediately halt active playback (~2-10 ms) without cross-thread CoreAudio abort() deadlocks."""
        self._stream_stop_event.set()
        with self._lock:
            self._stream_gen += 1
            if self._active_call_stop is not None:
                self._active_call_stop.set()
            cb_state = self._active_cb_state
            if cb_state is not None:
                self._stream_playing = False
        if cb_state is not None:
            # Callback-driven OutputStream: signal + clear buffer ONLY; NEVER call out_stream.abort()
            # from a foreign thread while PortAudio/CoreAudio is active. The callback immediately
            # emits silence and raises CallbackStop so play_pcm_stream's single owner thread closes it.
            cb_state.abort_and_clear()
        else:
            # Legacy blocking `.write()` mode (mock streams without `callback` support)
            with self._stream_op_lock:
                with self._lock:
                    out_stream = self._out_stream
                    self._stream_playing = False
                if out_stream is not None:
                    try:
                        out_stream.abort()
                    except Exception:
                        pass

        if sys.platform == "darwin":
            with self._lock:
                proc = self._proc
                self._proc = None
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.15)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=0.5)
                        except Exception:
                            pass
                self._cleanup_temp_locked()
            return

        with self._lock:
            was_playing = self._sd_playing
            self._sd_playing = False
            self._sd_end_time = 0.0
        if was_playing:
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:
                pass
