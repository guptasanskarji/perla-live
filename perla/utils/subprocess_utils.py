"""Cross-platform subprocess helpers: zombie reaping, pipe cleanup, and Windows CREATE_NO_WINDOW."""

from __future__ import annotations

import subprocess
import sys
import threading
from typing import Any


def win_no_window_kwargs() -> dict[str, Any]:
    """Return `{'creationflags': CREATE_NO_WINDOW}` on Windows to prevent console flashes."""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            return {"creationflags": flags}
    return {}


def close_proc_pipes(proc: Any) -> None:
    """Safely close any open stdin/stdout/stderr pipes on a Popen object."""
    if proc is None:
        return
    for attr in ("stdin", "stdout", "stderr"):
        pipe = getattr(proc, attr, None)
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass


def reap_popen_async(proc: Any, *, timeout: float = 15.0) -> None:
    """Wait on a fire-and-forget subprocess in a tiny daemon thread so zero zombies accumulate."""
    if proc is None:
        return

    def _reaper() -> None:
        try:
            proc.wait(timeout=timeout)
        except Exception:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        finally:
            close_proc_pipes(proc)

    threading.Thread(target=_reaper, name="perla-proc-reaper", daemon=True).start()
