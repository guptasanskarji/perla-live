"""Thread-safe suppression of noisy third-party library stdout/stderr writes.

Native ML/audio libraries (such as ``mlx_audio``, ``transformers``, ``tqdm``,
and ``huggingface_hub``) frequently emit raw ``print(...)`` calls or progress
bars directly to ``sys.stdout`` / ``sys.stderr`` during model loading and
inference.  In interactive PTY terminal sessions (``perla live``), unguarded
stdout/stderr writes corrupt the live TUI.

Unlike :func:`contextlib.redirect_stdout`, :func:`suppress_library_stdio` uses
a refcounted, lock-protected thread-local stream proxy:

- Only threads currently inside ``suppress_library_stdio()`` have their
  ``sys.stdout`` and ``sys.stderr`` writes captured into private per-thread
  :class:`io.StringIO` buffers.
- All other threads continue forwarding transparently to the original
  underlying streams without contention or stolen output.
- Nesting on the same thread is supported via a per-thread buffer stack.
- When the global active count drops back to ``0``, the exact original
  ``sys.stdout`` and ``sys.stderr`` objects are restored (preserving full
  compatibility with ``pytest``'s ``capsys`` fixture).
"""

from __future__ import annotations

import contextlib
import io
import logging
import sys
import threading
from typing import Any, Iterable, Iterator, Optional

__all__ = ["suppress_library_stdio"]


class _CaptureBytesBuffer:
    """Minimal binary buffer view for suppressed threads writing to ``stream.buffer``."""

    def __init__(self, target: io.StringIO, encoding: str) -> None:
        self._target = target
        self._encoding = encoding

    def write(self, b: bytes | bytearray | memoryview) -> int:
        raw = memoryview(b).tobytes()
        self._target.write(raw.decode(self._encoding, errors="replace"))
        return len(raw)

    def writelines(self, lines: Iterable[bytes | bytearray | memoryview]) -> None:
        for chunk in lines:
            self.write(chunk)

    def flush(self) -> None:
        self._target.flush()

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True


class _ThreadLocalStreamProxy:
    """Stream proxy that diverts writes only for threads with active suppression frames."""

    def __init__(
        self,
        fallback: Any,
        local: threading.local,
        slot: int,
    ) -> None:
        self._fallback = fallback
        self._local = local
        self._slot = slot

    def _current_buf(self) -> Optional[io.StringIO]:
        frames: Optional[list[tuple[io.StringIO, io.StringIO]]] = getattr(
            self._local, "frames", None
        )
        if frames:
            return frames[-1][self._slot]
        return None

    def write(self, s: str) -> int:
        buf = self._current_buf()
        if buf is not None:
            return buf.write(s)
        return self._fallback.write(s)

    def writelines(self, lines: Iterable[str]) -> None:
        buf = self._current_buf()
        if buf is not None:
            buf.writelines(lines)
            return
        self._fallback.writelines(lines)

    def flush(self) -> None:
        buf = self._current_buf()
        if buf is not None:
            buf.flush()
            return
        self._fallback.flush()

    def isatty(self) -> bool:
        if self._current_buf() is not None:
            return False
        return bool(self._fallback.isatty())

    def fileno(self) -> int:
        buf = self._current_buf()
        if buf is not None:
            return buf.fileno()
        return self._fallback.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self._fallback, "encoding", "utf-8") or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(self._fallback, "errors", "replace") or "replace"

    @property
    def buffer(self) -> Any:
        buf = self._current_buf()
        if buf is not None:
            return _CaptureBytesBuffer(buf, self.encoding)
        return self._fallback.buffer

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fallback, name)


_guard_lock = threading.Lock()
_local = threading.local()
_active_count: int = 0
_orig_stdout: Any = None
_orig_stderr: Any = None
_stdout_proxy: Optional[_ThreadLocalStreamProxy] = None
_stderr_proxy: Optional[_ThreadLocalStreamProxy] = None


def _emit_captured(
    logger: Optional[logging.Logger],
    stream_name: str,
    raw: str,
) -> None:
    if logger is None or not raw:
        return
    is_enabled = getattr(logger, "isEnabledFor", None)
    if callable(is_enabled) and not is_enabled(logging.DEBUG):
        return
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped:
            logger.debug("[suppressed %s] %s", stream_name, stripped)


@contextlib.contextmanager
def suppress_library_stdio(
    logger: Optional[logging.Logger] = None,
) -> Iterator[None]:
    """Capture and silence raw stdout/stderr output on the current thread only.

    Args:
        logger: Optional logger receiving non-empty captured lines at ``DEBUG``
            level once the context exits.
    """
    global _active_count, _orig_stdout, _orig_stderr, _stdout_proxy, _stderr_proxy

    out_buf = io.StringIO()
    err_buf = io.StringIO()

    frames: Optional[list[tuple[io.StringIO, io.StringIO]]] = getattr(
        _local, "frames", None
    )
    if frames is None:
        frames = []
        _local.frames = frames

    acquired = False
    pushed = False
    try:
        with _guard_lock:
            if _active_count == 0:
                _orig_stdout = sys.stdout
                _orig_stderr = sys.stderr
                if _orig_stdout is not None:
                    _stdout_proxy = _ThreadLocalStreamProxy(_orig_stdout, _local, 0)
                    sys.stdout = _stdout_proxy  # type: ignore[assignment]
                else:
                    _stdout_proxy = None
                if _orig_stderr is not None:
                    _stderr_proxy = _ThreadLocalStreamProxy(_orig_stderr, _local, 1)
                    sys.stderr = _stderr_proxy  # type: ignore[assignment]
                else:
                    _stderr_proxy = None
            _active_count += 1
            acquired = True

        frames.append((out_buf, err_buf))
        pushed = True
        yield
    finally:
        if pushed:
            frames.pop()
        if acquired:
            with _guard_lock:
                _active_count -= 1
                if _active_count == 0:
                    if _stdout_proxy is not None and sys.stdout is _stdout_proxy:
                        sys.stdout = _orig_stdout
                    if _stderr_proxy is not None and sys.stderr is _stderr_proxy:
                        sys.stderr = _orig_stderr
                    _orig_stdout = None
                    _orig_stderr = None
                    _stdout_proxy = None
                    _stderr_proxy = None

        try:
            _emit_captured(logger, "stdout", out_buf.getvalue())
        except Exception:
            pass
        try:
            _emit_captured(logger, "stderr", err_buf.getvalue())
        except Exception:
            pass
