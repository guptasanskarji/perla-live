"""Zero-RAM, zero-disk streaming neural TTS using Microsoft Edge TTS (decoded in-memory via ffmpeg)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from perla.tts.text_cleaner import normalize_hinglish_for_indian_english_tts

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_DEVANAGARI_FALLBACK_VOICE = "hi-IN-SwaraNeural"
_DEFAULT_SAMPLE_RATE = 24000


def _win_subprocess_kwargs() -> dict[str, Any]:
    """Suppress console window flashes on Windows without passing creationflags on POSIX."""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            return {"creationflags": flags}
    return {}


class EdgeTTSEngine:
    """
    Synthesizes natural neural speech using edge-tts with 0 MB local model RAM and zero disk I/O.

    Uses a single persistent background asyncio event loop thread (eliminating per-sentence
    `asyncio.run()` overhead) and pipes MP3 chunks directly into `ffmpeg` stdin -> float32 PCM stdout.
    """

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        rate: str = "+5%",
    ) -> None:
        self.voice = voice
        self.rate = rate
        self._loaded = False
        self._loop_lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Lazily start a single persistent background asyncio event-loop thread."""
        with self._loop_lock:
            if (
                self._loop is not None
                and not self._loop.is_closed()
                and self._loop_thread is not None
                and self._loop_thread.is_alive()
            ):
                return self._loop

            ready = threading.Event()
            holder: dict[str, asyncio.AbstractEventLoop] = {}

            def _run_loop() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                holder["loop"] = loop
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    try:
                        pending = asyncio.all_tasks(loop)
                        for task in pending:
                            task.cancel()
                        if pending:
                            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    except Exception:
                        pass
                    try:
                        loop.close()
                    except Exception:
                        pass

            thread = threading.Thread(target=_run_loop, name="perla-edge-tts-loop", daemon=True)
            thread.start()
            ready.wait(timeout=2.0)
            self._loop = holder["loop"]
            self._loop_thread = thread
            return self._loop

    def close(self) -> None:
        """Cleanly stop the persistent background asyncio event-loop thread (idempotent)."""
        with self._loop_lock:
            loop = self._loop
            thread = self._loop_thread
            self._loop = None
            self._loop_thread = None

        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def load(self) -> None:
        """Verify edge-tts and ffmpeg are available and warm the persistent event loop."""
        import edge_tts  # noqa: F401

        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is required for edge-tts playback")
        self._ensure_loop()
        self._loaded = True
        logger.info("Edge TTS ready (zero-disk streaming): voice=%s, rate=%s", self.voice, self.rate)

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

    def _synthesize_via_save_fallback(
        self,
        comm: Any,
        ffmpeg_bin: str,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
    ) -> tuple[np.ndarray, int]:
        """Fallback decode path when Communicate only provides `save()` (e.g. older mocks/wrappers)."""
        loop = self._ensure_loop()
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "speech.mp3"
            fut = asyncio.run_coroutine_threadsafe(comm.save(str(mp3_path)), loop)
            fut.result(timeout=30.0)
            proc = subprocess.run(
                [
                    ffmpeg_bin,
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
                **_win_subprocess_kwargs(),
            )
            samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return samples, sample_rate

    def synthesize_stream(
        self,
        text: str,
        *,
        chunk_bytes: int = 9600,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """
        Stream decoded float32 PCM chunks at 24kHz mono directly from edge-tts -> ffmpeg pipe.

        Zero temp MP3 files are written to disk; closing the generator or setting `cancel_event`
        terminates ffmpeg cleanly and unblocks reads immediately.
        """
        import edge_tts

        if cancel_event is not None and cancel_event.is_set():
            return

        clean_text = (text or "").strip()
        if not clean_text:
            return

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg is required for edge-tts playback")

        target_voice, spoken_text = self.resolve_voice_and_text(clean_text)
        sample_rate = _DEFAULT_SAMPLE_RATE
        comm = edge_tts.Communicate(spoken_text, voice=target_voice, rate=self.rate)
        if not hasattr(comm, "stream"):
            samples, sr = self._synthesize_via_save_fallback(comm, ffmpeg_bin, sample_rate)
            if samples.size > 0 and not (cancel_event is not None and cancel_event.is_set()):
                yield samples, sr
            return

        # Ensure chunk_bytes is a multiple of 4 (float32 sample width)
        read_size = max(1024, (int(chunk_bytes) // 4) * 4)

        loop = self._ensure_loop()
        proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "mp3",
                "-i",
                "pipe:0",
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **_win_subprocess_kwargs(),
        )

        abort_flag = threading.Event()
        done_event = threading.Event()
        stdin_lock = threading.Lock()
        stdin_closed = False
        producer_error: list[BaseException] = []

        def _close_stdin_safe() -> None:
            nonlocal stdin_closed
            with stdin_lock:
                if stdin_closed or proc.stdin is None:
                    return
                stdin_closed = True
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        def _write_stdin_blocking(data: bytes) -> bool:
            """Blocking pipe write executed off the asyncio loop thread to prevent deadlocks."""
            with stdin_lock:
                if stdin_closed or abort_flag.is_set() or proc.stdin is None:
                    return False
                try:
                    proc.stdin.write(data)
                    proc.stdin.flush()
                    return True
                except (BrokenPipeError, OSError, ValueError):
                    return False

        def _is_cancelled() -> bool:
            return abort_flag.is_set() or (cancel_event is not None and cancel_event.is_set())

        async def _stream_mp3_to_ffmpeg() -> None:
            try:
                async for item in comm.stream():
                    if _is_cancelled():
                        break
                    if item.get("type") == "audio":
                        data = item.get("data")
                        if data:
                            ok = await loop.run_in_executor(None, _write_stdin_blocking, data)
                            if not ok:
                                break
            except asyncio.CancelledError:
                pass
            except BaseException as exc:
                producer_error.append(exc)
            finally:
                await loop.run_in_executor(None, _close_stdin_safe)

        fut: concurrent.futures.Future = asyncio.run_coroutine_threadsafe(_stream_mp3_to_ffmpeg(), loop)

        def _terminate_proc_safe(wait_timeout: float = 0.5) -> None:
            """Terminate ffmpeg FIRST so any blocked stdin.write() breaks with BrokenPipeError."""
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=wait_timeout)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass

        cancel_watcher: Optional[threading.Thread] = None
        if cancel_event is not None:
            def _watch_cancel() -> None:
                while not done_event.is_set():
                    if cancel_event.wait(timeout=0.02):
                        abort_flag.set()
                        if not fut.done():
                            fut.cancel()
                        # Terminate ffmpeg BEFORE acquiring stdin_lock to prevent backpressure deadlock
                        _terminate_proc_safe(wait_timeout=0.3)
                        _close_stdin_safe()
                        return

            cancel_watcher = threading.Thread(
                target=_watch_cancel,
                name="perla-edge-tts-cancel",
                daemon=True,
            )
            cancel_watcher.start()

        yielded_any = False
        remainder = b""
        try:
            assert proc.stdout is not None
            while True:
                if _is_cancelled():
                    break
                raw = proc.stdout.read(read_size)
                if not raw:
                    break
                if _is_cancelled():
                    break
                buf = remainder + raw
                aligned_len = (len(buf) // 4) * 4
                remainder = buf[aligned_len:]
                if aligned_len > 0:
                    samples = np.frombuffer(buf[:aligned_len], dtype=np.float32).copy()
                    if samples.size > 0:
                        yielded_any = True
                        yield samples, sample_rate

            if _is_cancelled():
                return

            # Wait for producer and ffmpeg exit
            try:
                fut.result(timeout=5.0)
            except Exception as exc:
                if not yielded_any and not _is_cancelled():
                    raise RuntimeError(f"Edge TTS stream failed: {exc}") from exc

            stderr_bytes = b""
            if proc.stderr is not None:
                try:
                    stderr_bytes = proc.stderr.read() or b""
                except OSError:
                    pass
            ret = proc.wait(timeout=5.0)

            if producer_error and not yielded_any and not _is_cancelled():
                raise RuntimeError(f"Edge TTS stream error: {producer_error[0]}") from producer_error[0]
            if ret != 0 and not yielded_any and not _is_cancelled():
                err_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg decode failed (rc={ret}): {err_txt}")
        finally:
            done_event.set()
            abort_flag.set()
            if not fut.done():
                fut.cancel()
            # Terminate ffmpeg BEFORE acquiring stdin_lock so any blocked stdin writer breaks immediately
            _terminate_proc_safe(wait_timeout=0.5)
            _close_stdin_safe()
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            if cancel_watcher is not None and cancel_watcher.is_alive():
                cancel_watcher.join(timeout=0.2)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Convert text to (float32_samples, sample_rate) at 24kHz mono with zero disk files."""
        chunks: list[np.ndarray] = []
        sample_rate = _DEFAULT_SAMPLE_RATE
        for samples, sr in self.synthesize_stream(text):
            sample_rate = sr
            if samples.size > 0:
                chunks.append(samples)
        if not chunks:
            return np.zeros(0, dtype=np.float32), sample_rate
        if len(chunks) == 1:
            return chunks[0], sample_rate
        return np.concatenate(chunks), sample_rate

    @property
    def is_loaded(self) -> bool:
        return self._loaded
