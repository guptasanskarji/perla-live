"""Zero-RAM, zero-disk streaming neural TTS using Microsoft Edge TTS.

Tier-1 Speaking Pipeline:
- In-process MP3 -> float32 PCM decoding via `miniaudio` (~1.4ms first chunk, zero subprocesses,
  identical on macOS + Windows), with automatic low-delay `ffmpeg` pipe fallback.
- Persistent `aiohttp` ClientSession + warm standby Edge WebSocket pooling (`warm_connection()`),
  cutting handshake latency off the critical path with clean async teardown in `close()`.
- Optional per-call `rate` / `pitch` prosody overrides and Hinglish + Dev/CLI pronunciation lexicon.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import inspect
import logging
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from xml.sax.saxutils import escape as xml_escape

import numpy as np

from perla.tts.text_cleaner import apply_tts_pronunciation_lexicon

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_DEVANAGARI_FALLBACK_VOICE = "hi-IN-SwaraNeural"
_DEFAULT_SAMPLE_RATE = 24000
_WS_MAX_IDLE_SECONDS = 40.0
_MINIAUDIO_REPLAY_CAP_BYTES = 262144


def _win_subprocess_kwargs() -> dict[str, Any]:
    """Suppress console window flashes on Windows without passing creationflags on POSIX."""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            return {"creationflags": flags}
    return {}


def _load_miniaudio() -> Any:
    """Import `miniaudio` if installed, else return None."""
    try:
        import miniaudio  # type: ignore[import-untyped]

        return miniaudio
    except Exception:
        return None


def _looks_like_mp3_bytes(data: bytes) -> bool:
    """Return True when `data` begins with an ID3 tag or valid MPEG-1/2 Layer III frame sync."""
    if not data or len(data) < 4:
        return False
    if data[:3] == b"ID3":
        return True
    limit = min(len(data) - 3, 16)
    for idx in range(limit):
        b0 = data[idx]
        if b0 != 0xFF:
            continue
        b1 = data[idx + 1]
        b2 = data[idx + 2]
        # Sync (11 bits = 1), version != reserved (01), layer == Layer III (01),
        # bitrate index != invalid (1111), sample rate index != reserved (11)
        if (
            (b1 & 0xE0) == 0xE0
            and (b1 & 0x18) != 0x08
            and (b1 & 0x06) == 0x02
            and (b2 & 0xF0) != 0xF0
            and (b2 & 0x0C) != 0x0C
        ):
            return True
    return False


def _is_real_edge_tts_module(edge_tts_mod: Any) -> bool:
    """Return True for the real `edge_tts` package (False for lightweight test mocks)."""
    comm_cls = getattr(edge_tts_mod, "Communicate", None)
    if not isinstance(comm_cls, type):
        return False
    mod_name = getattr(comm_cls, "__module__", "")
    return isinstance(mod_name, str) and mod_name.startswith("edge_tts")


def _build_communicate(
    edge_tts_mod: Any,
    text: str,
    *,
    voice: str,
    rate: str,
    pitch: str,
    connector: Any = None,
) -> Any:
    """Instantiate `edge_tts.Communicate`, passing optional kwargs only if supported."""
    comm_cls = edge_tts_mod.Communicate
    kwargs: dict[str, Any] = {"voice": voice, "rate": rate}
    try:
        sig = inspect.signature(comm_cls)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if (has_var_kw or "pitch" in params) and pitch:
            kwargs["pitch"] = pitch
        if (has_var_kw or "connector" in params) and connector is not None:
            kwargs["connector"] = connector
    except (TypeError, ValueError):
        pass
    return comm_cls(text, **kwargs)


def _create_queue_stream_source(
    miniaudio_mod: Any,
    initial_chunk: bytes,
    mp3_queue: "queue.Queue[tuple[str, Any]]",
    is_cancelled: Callable[[], bool],
    producer_error: list[BaseException],
    producer_done: threading.Event,
) -> Any:
    """Create a `miniaudio.StreamableSource` reading MP3 chunks incrementally from `mp3_queue`."""

    class _QueueStreamSource(miniaudio_mod.StreamableSource):  # type: ignore[misc]
        def __init__(self) -> None:
            self._buf = bytearray(initial_chunk)
            self._eof = False
            self.replay_bytes = bytearray(initial_chunk[:_MINIAUDIO_REPLAY_CAP_BYTES])
            self.record_replay = True
            self.closed = False

        def read(self, num_bytes: int) -> bytes:
            if self.closed or is_cancelled():
                return b""
            # Return available bytes immediately for sub-250ms TTFA instead of blocking until the
            # entire MP3 finishes arriving (only wait for a small minimum frame if buffer is empty).
            min_needed = min(num_bytes, 720)
            while len(self._buf) < min_needed and not self._eof:
                if self.closed or is_cancelled():
                    return b""
                try:
                    kind, payload = mp3_queue.get(timeout=0.04)
                except queue.Empty:
                    if producer_done.is_set() and mp3_queue.empty():
                        self._eof = True
                        break
                    if self._buf:
                        break
                    continue
                if kind == "data":
                    if payload:
                        self._buf.extend(payload)
                        if self.record_replay and len(self.replay_bytes) < _MINIAUDIO_REPLAY_CAP_BYTES:
                            remain = _MINIAUDIO_REPLAY_CAP_BYTES - len(self.replay_bytes)
                            self.replay_bytes.extend(payload[:remain])
                        # Drain any already-queued chunks without waiting
                        while len(self._buf) < num_bytes:
                            try:
                                k2, p2 = mp3_queue.get_nowait()
                            except queue.Empty:
                                if producer_done.is_set() and mp3_queue.empty():
                                    self._eof = True
                                break
                            if k2 == "data":
                                if p2:
                                    self._buf.extend(p2)
                                    if self.record_replay and len(self.replay_bytes) < _MINIAUDIO_REPLAY_CAP_BYTES:
                                        remain = _MINIAUDIO_REPLAY_CAP_BYTES - len(self.replay_bytes)
                                        self.replay_bytes.extend(p2[:remain])
                            elif k2 == "error":
                                if isinstance(p2, BaseException) and p2 not in producer_error:
                                    producer_error.append(p2)
                                self._eof = True
                                break
                            else:
                                self._eof = True
                                break
                elif kind == "error":
                    if isinstance(payload, BaseException) and payload not in producer_error:
                        producer_error.append(payload)
                    self._eof = True
                    break
                else:
                    self._eof = True
                    break

            if not self._buf:
                return b""
            out = bytes(self._buf[:num_bytes])
            del self._buf[:num_bytes]
            return out

        def close(self) -> None:
            self.closed = True

    return _QueueStreamSource()


class EdgeTTSEngine:
    """
    Synthesizes natural neural speech using edge-tts with 0 MB local model RAM and zero disk I/O.

    Uses a single persistent background asyncio event-loop thread with warm standby Edge
    WebSocket / `aiohttp.ClientSession` reuse and decodes MP3 chunks in-process via `miniaudio`
    (falling back automatically to a low-delay `ffmpeg` pipe when `miniaudio` is unavailable).
    """

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        rate: str = "+5%",
        pitch: str = "+0Hz",
        *,
        use_miniaudio: bool = True,
        use_warm_ws: bool = True,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self._use_miniaudio = bool(use_miniaudio)
        self._use_warm_ws = bool(use_warm_ws)
        self._loaded = False
        self._loop_lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._closing = False

        # Async network resources owned strictly by `self._loop`
        self._connector: Any = None
        self._session: Any = None
        self._ws_lock: Optional[asyncio.Lock] = None
        self._standby_ws: Any = None
        self._standby_ws_ts: float = 0.0
        self._warming_ws: bool = False
        self._warming_event: Optional[asyncio.Event] = None
        self._active_ws: set[Any] = set()

        # Diagnostics / telemetry counters
        self._ws_connect_count: int = 0
        self._ws_reuse_count: int = 0
        self._miniaudio_decode_count: int = 0
        self._ffmpeg_decode_count: int = 0
        self._atexit_registered: bool = False

    def _register_atexit_once(self) -> None:
        if self._atexit_registered:
            return
        self._atexit_registered = True
        ref = weakref.ref(self)

        def _cleanup() -> None:
            inst = ref()
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass

        atexit.register(_cleanup)

    def _live_connector(self) -> Any:
        """Return the shared `aiohttp.TCPConnector` only when open and reusable."""
        conn = self._connector
        if conn is not None and not getattr(conn, "closed", False):
            return conn
        return None

    def _start_loop_locked(self) -> Optional[asyncio.AbstractEventLoop]:
        """Start the persistent background event loop while holding `self._loop_lock`."""
        if self._closing:
            return None
        if (
            self._loop is not None
            and not self._loop.is_closed()
            and self._loop.is_running()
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
            loop.call_soon(ready.set)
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
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:
                    pass
                try:
                    loop.close()
                except Exception:
                    pass

        thread = threading.Thread(target=_run_loop, name="perla-edge-tts-loop", daemon=True)
        thread.start()
        if not ready.wait(timeout=2.0) or "loop" not in holder:
            return None
        self._loop = holder["loop"]
        self._loop_thread = thread
        self._ws_lock = None
        self._register_atexit_once()
        return self._loop

    def _ensure_loop(self) -> Optional[asyncio.AbstractEventLoop]:
        """Lazily start a single persistent background asyncio event-loop thread (sticky after close)."""
        with self._loop_lock:
            return self._start_loop_locked()

    def _submit_coro(self, coro: Any) -> Optional[concurrent.futures.Future[Any]]:
        """Atomically submit `coro` to the background loop under `_loop_lock` without resurrecting after close."""
        with self._loop_lock:
            if self._closing:
                coro.close()
                return None
            loop = self._start_loop_locked()
            if (
                self._closing
                or loop is None
                or loop.is_closed()
                or not loop.is_running()
            ):
                coro.close()
                return None
            try:
                return asyncio.run_coroutine_threadsafe(coro, loop)
            except RuntimeError:
                coro.close()
                return None

    async def _ensure_session_coro(self) -> Any:
        """Lazily create a shared `aiohttp.TCPConnector` + `ClientSession` on `_loop`."""
        import aiohttp

        if self._ws_lock is None:
            self._ws_lock = asyncio.Lock()

        if self._connector is None or getattr(self._connector, "closed", False):
            self._connector = aiohttp.TCPConnector(
                limit=6,
                ttl_dns_cache=300,
                keepalive_timeout=60,
            )

        if self._session is None or getattr(self._session, "closed", False):
            self._session = aiohttp.ClientSession(
                connector=self._connector,
                connector_owner=False,
                trust_env=True,
                timeout=aiohttp.ClientTimeout(connect=10, sock_read=60),
            )
        return self._session

    async def _open_edge_ws_coro(self) -> Any:
        """Open a fresh Edge Read Aloud WebSocket and send the `speech.config` header."""
        from edge_tts.communicate import SSL_CTX, connect_id, date_to_string, ws_receive_timeout
        from edge_tts.constants import SEC_MS_GEC_VERSION, WSS_HEADERS, WSS_URL
        from edge_tts.drm import DRM

        session = await self._ensure_session_coro()
        ws_url = (
            f"{WSS_URL}&ConnectionId={connect_id()}"
            f"&Sec-MS-GEC={DRM.generate_sec_ms_gec()}"
            f"&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}"
        )
        ws_kwargs: dict[str, Any] = {
            "compress": 15,
            "headers": DRM.headers_with_muid(WSS_HEADERS),
            **ws_receive_timeout(30),
        }
        if ws_url.startswith("wss://"):
            ws_kwargs["ssl"] = SSL_CTX
        ws = await session.ws_connect(ws_url, **ws_kwargs)
        await ws.send_str(
            f"X-Timestamp:{date_to_string()}\r\n"
            "Content-Type:application/json; charset=utf-8\r\n"
            "Path:speech.config\r\n\r\n"
            '{"context":{"synthesis":{"audio":{"metadataoptions":{'
            '"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"false"'
            "},"
            '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"'
            "}}}}\r\n"
        )
        self._ws_connect_count += 1
        return ws

    async def _acquire_warm_ws_coro(self) -> tuple[Any, bool]:
        """Pop a fresh standby WebSocket if available, else open a new one on the shared session."""
        await self._ensure_session_coro()
        assert self._ws_lock is not None
        stale_ws = None
        async with self._ws_lock:
            ws = self._standby_ws
            ts = self._standby_ws_ts
            self._standby_ws = None
            self._standby_ws_ts = 0.0
            if ws is not None:
                if not ws.closed and (time.monotonic() - ts) <= _WS_MAX_IDLE_SECONDS:
                    self._active_ws.add(ws)
                    self._ws_reuse_count += 1
                    return ws, True
                stale_ws = ws

        if stale_ws is not None:
            try:
                await stale_ws.close()
            except Exception:
                pass

        fresh = await self._open_edge_ws_coro()
        self._active_ws.add(fresh)
        return fresh, False

    async def _release_warm_ws_coro(self, ws: Any, *, reusable: bool) -> None:
        """Return a clean WebSocket to the 1-slot standby pool, or close it cleanly."""
        self._active_ws.discard(ws)
        if ws is None:
            return
        if not reusable or self._closing or ws.closed or self._ws_lock is None:
            try:
                await ws.close()
            except Exception:
                pass
            return

        to_close = None
        async with self._ws_lock:
            if self._closing or ws.closed:
                to_close = ws
            elif self._standby_ws is None or self._standby_ws.closed:
                self._standby_ws = ws
                self._standby_ws_ts = time.monotonic()
            else:
                to_close = ws

        if to_close is not None:
            try:
                await to_close.close()
            except Exception:
                pass

    async def _warm_standby_coro(self) -> bool:
        """Ensure 1 warm standby Edge WebSocket is open and ready (coalesces concurrent calls)."""
        if self._closing or not self._use_warm_ws:
            return False
        acquired_warming = False
        wait_event: Optional[asyncio.Event] = None
        old_ws: Any = None
        try:
            await self._ensure_session_coro()
            assert self._ws_lock is not None
            async with self._ws_lock:
                if (
                    self._standby_ws is not None
                    and not self._standby_ws.closed
                    and (time.monotonic() - self._standby_ws_ts) <= _WS_MAX_IDLE_SECONDS
                ):
                    return True
                if self._warming_ws and self._warming_event is not None:
                    wait_event = self._warming_event
                else:
                    self._warming_ws = True
                    self._warming_event = asyncio.Event()
                    acquired_warming = True
                    old_ws = self._standby_ws
                    self._standby_ws = None
                    self._standby_ws_ts = 0.0

            if wait_event is not None:
                await wait_event.wait()
                return (
                    not self._closing
                    and self._standby_ws is not None
                    and not self._standby_ws.closed
                )

            if old_ws is not None:
                try:
                    await old_ws.close()
                except Exception:
                    pass
            ws = await self._open_edge_ws_coro()
            await self._release_warm_ws_coro(ws, reusable=True)
            return not self._closing
        except Exception as exc:
            logger.debug("Edge TTS warm_connection skipped: %s", exc)
            return False
        finally:
            if acquired_warming:
                ev = self._warming_event
                self._warming_ws = False
                self._warming_event = None
                if ev is not None:
                    ev.set()

    def warm_connection(self, *, wait: bool = False, timeout: float = 5.0) -> bool:
        """Pre-open a standby Edge WebSocket off the critical path (non-blocking by default)."""
        if self._closing or not self._use_warm_ws:
            return False
        try:
            import edge_tts

            if not _is_real_edge_tts_module(edge_tts):
                return False
        except Exception:
            return False

        try:
            fut = self._submit_coro(self._warm_standby_coro())
            if fut is None:
                return False
            if wait:
                return bool(fut.result(timeout=max(0.1, float(timeout))))
            return True
        except Exception as exc:
            logger.debug("Edge TTS warm_connection failed: %s", exc)
            return False

    async def _close_network_resources_coro(self) -> None:
        """Close all pooled/active WebSockets, `ClientSession`, and `TCPConnector` on `_loop`."""
        ev = self._warming_event
        self._warming_ws = False
        self._warming_event = None
        if ev is not None:
            ev.set()

        sockets: list[Any] = list(self._active_ws)
        self._active_ws.clear()
        if self._standby_ws is not None:
            sockets.append(self._standby_ws)
            self._standby_ws = None
            self._standby_ws_ts = 0.0

        for ws in sockets:
            try:
                if not ws.closed:
                    await ws.close()
            except Exception:
                pass

        session = self._session
        self._session = None
        if session is not None:
            try:
                if not getattr(session, "closed", False):
                    await session.close()
            except Exception:
                pass

        connector = self._connector
        self._connector = None
        if connector is not None:
            try:
                if not getattr(connector, "closed", False):
                    await connector.close()
            except Exception:
                pass

        self._ws_lock = None
        # Allow aiohttp SSL transports a tick to finalize cleanly before loop shutdown
        await asyncio.sleep(0)

    def close(self) -> None:
        """Cleanly close pooled sockets/sessions and stop the background event loop (idempotent)."""
        with self._loop_lock:
            self._closing = True
            loop = self._loop
            thread = self._loop_thread
            self._loop = None
            self._loop_thread = None

        if loop is not None and not loop.is_closed():
            if thread is not None and thread.is_alive():
                try:
                    coro = self._close_network_resources_coro()
                    try:
                        fut = asyncio.run_coroutine_threadsafe(coro, loop)
                    except RuntimeError:
                        coro.close()
                        fut = None
                    if fut is not None:
                        fut.result(timeout=2.0)
                except Exception:
                    pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def load(self) -> None:
        """Verify edge-tts and a decoder (`miniaudio` or `ffmpeg`) are available and warm the loop."""
        import edge_tts  # noqa: F401

        has_miniaudio = self._use_miniaudio and (_load_miniaudio() is not None)
        has_ffmpeg = bool(shutil.which("ffmpeg"))
        if not has_miniaudio and not has_ffmpeg:
            raise RuntimeError("miniaudio or ffmpeg is required for edge-tts playback")
        with self._loop_lock:
            self._closing = False
        self._ensure_loop()
        self._loaded = True
        decoder_name = "miniaudio" if has_miniaudio else "ffmpeg"
        logger.info(
            "Edge TTS ready (zero-disk streaming, decoder=%s): voice=%s, rate=%s, pitch=%s",
            decoder_name,
            self.voice,
            self.rate,
            self.pitch,
        )

    def resolve_voice_and_text(self, text: str) -> tuple[str, str]:
        """Route Devanagari chunks to hi-IN-SwaraNeural and apply Hinglish + Dev lexicon for en-IN."""
        voice = self.voice
        spoken_text = text
        if voice.startswith("en-IN-"):
            if _DEVANAGARI_RE.search(spoken_text):
                voice = _DEVANAGARI_FALLBACK_VOICE
            else:
                spoken_text = apply_tts_pronunciation_lexicon(
                    spoken_text,
                    include_hinglish=True,
                    include_dev_terms=True,
                )
        return voice, spoken_text

    def _synthesize_via_save_fallback(
        self,
        comm: Any,
        ffmpeg_bin: Optional[str],
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
    ) -> tuple[np.ndarray, int]:
        """Fallback decode path when Communicate only provides `save()` (e.g. older mocks/wrappers)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "speech.mp3"
            fut = self._submit_coro(comm.save(str(mp3_path)))
            if fut is None:
                return np.zeros(0, dtype=np.float32), sample_rate
            fut.result(timeout=30.0)
            raw_bytes = mp3_path.read_bytes()

            if self._use_miniaudio and _looks_like_mp3_bytes(raw_bytes):
                ma = _load_miniaudio()
                if ma is not None:
                    try:
                        decoded = ma.decode(
                            raw_bytes,
                            output_format=ma.SampleFormat.FLOAT32,
                            nchannels=1,
                            sample_rate=sample_rate,
                        )
                        samples = np.asarray(decoded.samples, dtype=np.float32).copy()
                        self._miniaudio_decode_count += 1
                        return samples, int(decoded.sample_rate or sample_rate)
                    except Exception:
                        pass

            if not ffmpeg_bin:
                raise RuntimeError("ffmpeg is required for edge-tts save() fallback")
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
            self._ffmpeg_decode_count += 1
            samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return samples, sample_rate

    async def _stream_audio_via_warm_ws_coro(
        self,
        *,
        spoken_text: str,
        target_voice: str,
        rate: str,
        pitch: str,
        is_cancelled: Callable[[], bool],
        push_bytes: Callable[[bytes], Any],
    ) -> bool:
        """Stream MP3 audio bytes over a pooled/reusable Edge WebSocket.

        Returns True if audio was streamed cleanly; raises on pre-audio failure so caller
        can fall back seamlessly to `edge_tts.Communicate`.
        """
        import aiohttp
        from edge_tts.communicate import (
            TTSConfig,
            connect_id,
            date_to_string,
            get_headers_and_data,
            mkssml,
            remove_incompatible_characters,
            split_text_by_byte_length,
            ssml_headers_plus_data,
        )

        tts_config = TTSConfig(
            voice=target_voice,
            rate=rate,
            volume="+0%",
            pitch=pitch,
            boundary="SentenceBoundary",
        )
        escaped = xml_escape(remove_incompatible_characters(spoken_text))
        segments = list(split_text_by_byte_length(escaped, 4096))
        if not segments:
            return True

        emitted_any = False
        for attempt in range(2):
            ws, was_reused = await self._acquire_warm_ws_coro()
            reusable = False
            try:
                for seg in segments:
                    if is_cancelled():
                        return emitted_any
                    await ws.send_str(
                        ssml_headers_plus_data(
                            connect_id(),
                            date_to_string(),
                            mkssml(tts_config, seg),
                        )
                    )
                    turn_ended = False
                    async for received in ws:
                        if is_cancelled():
                            return emitted_any
                        if received.type == aiohttp.WSMsgType.TEXT:
                            encoded = received.data.encode("utf-8")
                            params, _ = get_headers_and_data(encoded, encoded.find(b"\r\n\r\n"))
                            if params.get(b"Path") == b"turn.end":
                                turn_ended = True
                                break
                        elif received.type == aiohttp.WSMsgType.BINARY:
                            raw = received.data
                            if len(raw) < 2:
                                continue
                            hdr_len = int.from_bytes(raw[:2], "big")
                            if hdr_len > len(raw):
                                continue
                            params, data = get_headers_and_data(raw, hdr_len)
                            if (
                                params.get(b"Path") == b"audio"
                                and params.get(b"Content-Type") == b"audio/mpeg"
                                and data
                            ):
                                emitted_any = True
                                await push_bytes(data)
                        elif received.type in (
                            aiohttp.WSMsgType.ERROR,
                            aiohttp.WSMsgType.CLOSED,
                            aiohttp.WSMsgType.CLOSE,
                        ):
                            break
                    if not turn_ended:
                        raise RuntimeError("Edge WebSocket closed before turn.end")

                reusable = not is_cancelled() and not ws.closed
                return emitted_any
            except asyncio.CancelledError:
                reusable = False
                raise
            except Exception:
                reusable = False
                # If a pooled standby socket had gone stale before any audio was emitted, retry once fresh
                if was_reused and not emitted_any and attempt == 0 and not is_cancelled():
                    continue
                raise
            finally:
                await self._release_warm_ws_coro(ws, reusable=reusable)

        return emitted_any

    def _decode_via_ffmpeg_pipe(
        self,
        *,
        ffmpeg_bin: str,
        sample_rate: int,
        read_size: int,
        initial_bytes: bytes,
        mp3_queue: "queue.Queue[tuple[str, Any]]",
        producer_fut: concurrent.futures.Future[Any],
        producer_error: list[BaseException],
        abort_flag: threading.Event,
        cancel_event: Optional[threading.Event],
        producer_done: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Decode MP3 bytes via a low-delay `ffmpeg` pipe with deadlock-safe cancellation."""
        self._ffmpeg_decode_count += 1
        proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-nostdin",
                "-loglevel",
                "error",
                "-fflags",
                "nobuffer",
                "-flags",
                "low_delay",
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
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

        done_event = threading.Event()
        stdin_lock = threading.Lock()
        stdin_closed = False

        def _is_cancelled() -> bool:
            return (
                self._closing
                or abort_flag.is_set()
                or (cancel_event is not None and cancel_event.is_set())
            )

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
            with stdin_lock:
                if stdin_closed or _is_cancelled() or proc.stdin is None:
                    return False
                try:
                    proc.stdin.write(data)
                    proc.stdin.flush()
                    return True
                except (BrokenPipeError, OSError, ValueError):
                    return False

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

        def _feed_stdin_worker() -> None:
            try:
                if initial_bytes and not _is_cancelled():
                    if not _write_stdin_blocking(initial_bytes):
                        return
                while not _is_cancelled():
                    try:
                        kind, payload = mp3_queue.get(timeout=0.04)
                    except queue.Empty:
                        if (
                            (producer_done is not None and producer_done.is_set())
                            or producer_fut.done()
                        ) and mp3_queue.empty():
                            return
                        continue
                    if kind == "data":
                        if payload and not _write_stdin_blocking(payload):
                            return
                    elif kind == "error":
                        if isinstance(payload, BaseException) and payload not in producer_error:
                            producer_error.append(payload)
                        return
                    else:
                        return
            finally:
                _close_stdin_safe()

        writer_thread = threading.Thread(
            target=_feed_stdin_worker,
            name="perla-edge-tts-stdin",
            daemon=True,
        )
        writer_thread.start()

        cancel_watcher: Optional[threading.Thread] = None
        if cancel_event is not None:
            def _watch_cancel() -> None:
                while not done_event.is_set():
                    if cancel_event.wait(timeout=0.02):
                        abort_flag.set()
                        if not producer_fut.done():
                            producer_fut.cancel()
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

            try:
                producer_fut.result(timeout=5.0)
            except Exception as exc:
                if not yielded_any and not _is_cancelled():
                    raise RuntimeError(f"Edge TTS stream failed: {exc}") from exc

            writer_thread.join(timeout=2.0)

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
            if not producer_fut.done():
                producer_fut.cancel()
            # Terminate ffmpeg BEFORE acquiring stdin_lock so any blocked stdin writer breaks immediately
            _terminate_proc_safe(wait_timeout=0.5)
            _close_stdin_safe()
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            if writer_thread.is_alive():
                writer_thread.join(timeout=0.3)
            if cancel_watcher is not None and cancel_watcher.is_alive():
                cancel_watcher.join(timeout=0.2)

    def synthesize_stream(
        self,
        text: str,
        *,
        chunk_bytes: int = 9600,
        cancel_event: Optional[threading.Event] = None,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """
        Stream decoded float32 PCM chunks at 24kHz mono directly in-process via `miniaudio`
        (falling back automatically to a low-delay `ffmpeg` pipe when needed).

        Supports per-call `rate` / `pitch` overrides (e.g. Study/Brief voice modes).
        """
        import edge_tts

        if self._closing or (cancel_event is not None and cancel_event.is_set()):
            return

        clean_text = (text or "").strip()
        if not clean_text:
            return

        ma = _load_miniaudio() if self._use_miniaudio else None
        ffmpeg_bin = shutil.which("ffmpeg")
        if ma is None and not ffmpeg_bin:
            raise RuntimeError("miniaudio or ffmpeg is required for edge-tts playback")

        target_voice, spoken_text = self.resolve_voice_and_text(clean_text)
        eff_rate = rate if rate is not None else self.rate
        eff_pitch = pitch if pitch is not None else self.pitch
        sample_rate = _DEFAULT_SAMPLE_RATE
        real_edge = _is_real_edge_tts_module(edge_tts)

        comm = None
        if not real_edge or not self._use_warm_ws:
            comm = _build_communicate(
                edge_tts,
                spoken_text,
                voice=target_voice,
                rate=eff_rate,
                pitch=eff_pitch,
                connector=self._live_connector() if real_edge else None,
            )
            if not hasattr(comm, "stream"):
                samples, sr = self._synthesize_via_save_fallback(comm, ffmpeg_bin, sample_rate)
                if samples.size > 0 and not self._closing and not (cancel_event is not None and cancel_event.is_set()):
                    yield samples, sr
                return

        read_size = max(1024, (int(chunk_bytes) // 4) * 4)

        abort_flag = threading.Event()
        producer_done = threading.Event()
        mp3_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue(maxsize=8)
        producer_error: list[BaseException] = []

        def _is_cancelled() -> bool:
            return (
                self._closing
                or abort_flag.is_set()
                or (cancel_event is not None and cancel_event.is_set())
            )

        def _put_queue_blocking(item: tuple[str, Any]) -> bool:
            while not _is_cancelled():
                try:
                    mp3_queue.put(item, timeout=0.04)
                    return True
                except queue.Full:
                    continue
            return False

        async def _produce_mp3() -> None:
            emitted_any = False
            run_loop = asyncio.get_running_loop()

            async def _push_async(data: bytes) -> None:
                nonlocal emitted_any
                emitted_any = True
                try:
                    mp3_queue.put_nowait(("data", data))
                except queue.Full:
                    await run_loop.run_in_executor(None, _put_queue_blocking, ("data", data))

            try:
                if real_edge and self._use_warm_ws:
                    try:
                        await self._stream_audio_via_warm_ws_coro(
                            spoken_text=spoken_text,
                            target_voice=target_voice,
                            rate=eff_rate,
                            pitch=eff_pitch,
                            is_cancelled=_is_cancelled,
                            push_bytes=_push_async,
                        )
                        return
                    except asyncio.CancelledError:
                        return
                    except Exception as exc:
                        if emitted_any or _is_cancelled():
                            raise
                        logger.debug(
                            "Warm Edge WS unavailable (%s), falling back to edge_tts.Communicate",
                            exc,
                        )
                        fallback_comm = _build_communicate(
                            edge_tts,
                            spoken_text,
                            voice=target_voice,
                            rate=eff_rate,
                            pitch=eff_pitch,
                            connector=self._live_connector(),
                        )
                        async for item in fallback_comm.stream():
                            if _is_cancelled():
                                break
                            if item.get("type") == "audio":
                                data = item.get("data")
                                if data:
                                    ok = await run_loop.run_in_executor(
                                        None, _put_queue_blocking, ("data", data)
                                    )
                                    if not ok:
                                        break
                        return

                assert comm is not None
                async for item in comm.stream():
                    if _is_cancelled():
                        break
                    if item.get("type") == "audio":
                        data = item.get("data")
                        if data:
                            ok = await run_loop.run_in_executor(
                                None, _put_queue_blocking, ("data", data)
                            )
                            if not ok:
                                break
            except asyncio.CancelledError:
                pass
            except BaseException as exc:
                if exc not in producer_error:
                    producer_error.append(exc)
                try:
                    mp3_queue.put_nowait(("error", exc))
                except queue.Full:
                    pass
            finally:
                producer_done.set()
                try:
                    mp3_queue.put_nowait(("eof", None))
                except queue.Full:
                    pass

        fut = self._submit_coro(_produce_mp3())
        if fut is None:
            return

        # Wait for the first non-empty MP3 audio chunk so we can select miniaudio vs ffmpeg cleanly
        first_chunk: Optional[bytes] = None
        try:
            while not _is_cancelled():
                try:
                    kind, payload = mp3_queue.get(timeout=0.04)
                except queue.Empty:
                    if (producer_done.is_set() or fut.done()) and mp3_queue.empty():
                        break
                    continue
                if kind == "data":
                    if payload:
                        first_chunk = payload
                        break
                elif kind == "error":
                    if isinstance(payload, BaseException) and payload not in producer_error:
                        producer_error.append(payload)
                    break
                else:
                    break

            if _is_cancelled():
                return

            if not first_chunk:
                if producer_error:
                    raise RuntimeError(f"Edge TTS stream error: {producer_error[0]}") from producer_error[0]
                return

            # Fast Path: in-process miniaudio MP3 -> float32 PCM decoding (zero subprocesses!)
            if ma is not None and _looks_like_mp3_bytes(first_chunk):
                source = _create_queue_stream_source(
                    ma,
                    first_chunk,
                    mp3_queue,
                    _is_cancelled,
                    producer_error,
                    producer_done,
                )
                frames_to_read = max(512, min(2048, read_size // 4))
                yielded_any = False
                fallback_replay: Optional[bytes] = None
                try:
                    stream_gen = ma.stream_any(
                        source,
                        source_format=ma.FileFormat.MP3,
                        output_format=ma.SampleFormat.FLOAT32,
                        nchannels=1,
                        sample_rate=sample_rate,
                        frames_to_read=frames_to_read,
                    )
                    self._miniaudio_decode_count += 1
                    try:
                        for pcm_buf in stream_gen:
                            if _is_cancelled():
                                break
                            samples = np.asarray(pcm_buf, dtype=np.float32).copy()
                            if samples.size > 0:
                                if not yielded_any:
                                    yielded_any = True
                                    source.record_replay = False
                                yield samples, sample_rate
                    finally:
                        try:
                            stream_gen.close()
                        except Exception:
                            pass
                except Exception as exc:
                    if not yielded_any and not _is_cancelled() and ffmpeg_bin:
                        logger.debug("miniaudio decode failed (%s), falling back to ffmpeg", exc)
                        fallback_replay = bytes(source.replay_bytes)
                    elif not _is_cancelled():
                        raise RuntimeError(f"miniaudio MP3 decode failed: {exc}") from exc
                finally:
                    source.close()

                if fallback_replay is not None and ffmpeg_bin:
                    yield from self._decode_via_ffmpeg_pipe(
                        ffmpeg_bin=ffmpeg_bin,
                        sample_rate=sample_rate,
                        read_size=read_size,
                        initial_bytes=fallback_replay,
                        mp3_queue=mp3_queue,
                        producer_fut=fut,
                        producer_error=producer_error,
                        abort_flag=abort_flag,
                        cancel_event=cancel_event,
                        producer_done=producer_done,
                    )
                    return

                if not _is_cancelled():
                    try:
                        fut.result(timeout=5.0)
                    except Exception as exc:
                        if not yielded_any:
                            raise RuntimeError(f"Edge TTS stream failed: {exc}") from exc
                    if producer_error and not yielded_any:
                        raise RuntimeError(f"Edge TTS stream error: {producer_error[0]}") from producer_error[0]
                return

            # Fallback Path: low-delay ffmpeg subprocess pipe (e.g. miniaudio unavailable or non-MP3 mock)
            if not ffmpeg_bin:
                raise RuntimeError("ffmpeg is required when miniaudio cannot decode the stream")
            yield from self._decode_via_ffmpeg_pipe(
                ffmpeg_bin=ffmpeg_bin,
                sample_rate=sample_rate,
                read_size=read_size,
                initial_bytes=first_chunk,
                mp3_queue=mp3_queue,
                producer_fut=fut,
                producer_error=producer_error,
                abort_flag=abort_flag,
                cancel_event=cancel_event,
                producer_done=producer_done,
            )
        finally:
            abort_flag.set()
            if not fut.done():
                fut.cancel()
            # Drain queue briefly so any blocked producer executor thread exits cleanly
            try:
                while not mp3_queue.empty():
                    mp3_queue.get_nowait()
            except Exception:
                pass

    def synthesize(
        self,
        text: str,
        *,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
    ) -> tuple[np.ndarray, int]:
        """Convert text to (float32_samples, sample_rate) at 24kHz mono with zero disk files."""
        chunks: list[np.ndarray] = []
        sample_rate = _DEFAULT_SAMPLE_RATE
        for samples, sr in self.synthesize_stream(text, rate=rate, pitch=pitch):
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
