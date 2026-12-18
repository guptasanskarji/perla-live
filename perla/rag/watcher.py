"""Background incremental folder watcher for Local "Second Brain" RAG.

Uses optional ``watchfiles`` when installed for instant filesystem change detection,
and cleanly falls back to lightweight mtime polling with zero extra dependencies.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from pathlib import Path
from typing import Optional, Sequence

from perla.rag.indexer import IndexStats, SecondBrainIndex
from perla.utils.logging_manager import log_event
from perla.vision.documents import is_sensitive_document_path

logger = logging.getLogger(__name__)


def has_watchfiles() -> bool:
    """Return True if optional ``watchfiles`` package is installed."""
    return importlib.util.find_spec("watchfiles") is not None


class SecondBrainWatcher:
    """Daemon watcher thread that keeps ``SecondBrainIndex`` synced with local folders."""

    def __init__(
        self,
        index: SecondBrainIndex,
        folders: Sequence[str | Path],
        *,
        poll_interval_seconds: float = 30.0,
        use_watchfiles: bool = True,
    ) -> None:
        self.index = index
        self.folders: list[str] = [str(f).strip() for f in folders if str(f or "").strip()]
        self.poll_interval_seconds = max(0.2, float(poll_interval_seconds))
        self._use_watchfiles = bool(use_watchfiles and has_watchfiles())

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._initial_sync_done = threading.Event()
        self.last_stats: Optional[IndexStats] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """Start background indexing + watching thread. Returns False if already running or no folders."""
        if not self.folders:
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self._initial_sync_done.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="perla-rag-watcher",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background watcher cleanly without leaving leaked threads."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.1, float(timeout)))
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                self._thread = None

    def wait_initial_sync(self, timeout: float = 5.0) -> bool:
        """Wait for the initial incremental sync pass to finish (useful for tests/diagnostics)."""
        return self._initial_sync_done.wait(timeout=max(0.05, float(timeout)))

    def _safe_existing_dirs(self) -> list[str]:
        out: list[str] = []
        for raw in self.folders:
            try:
                p = Path(raw).expanduser()
                if is_sensitive_document_path(p):
                    continue
                resolved = p.resolve(strict=False)
                if is_sensitive_document_path(resolved):
                    continue
                if resolved.is_dir():
                    out.append(str(resolved))
            except OSError as exc:
                logger.debug("Second Brain watcher skipped unreadable folder %s: %s", raw, exc)
                continue
        return out

    def _sync_once(self) -> None:
        try:
            self.last_stats = self.index.index_folders(
                self.folders,
                cancel_event=self._stop_event,
            )
        except Exception as exc:
            logger.debug("Second Brain watcher sync failed: %s", exc)
            log_event("rag_watcher_error", level="WARNING", error=str(exc))

    def _run(self) -> None:
        # 1. Immediate initial incremental pass
        self._sync_once()
        self._initial_sync_done.set()

        if self._stop_event.is_set():
            return

        # 2. Optional watchfiles fast path
        if self._use_watchfiles:
            watch_dirs = self._safe_existing_dirs()
            if watch_dirs:
                try:
                    import watchfiles  # type: ignore[import-not-found]

                    for _changes in watchfiles.watch(
                        *watch_dirs,
                        stop_event=self._stop_event,
                        debounce=1000,
                        step=200,
                    ):
                        if self._stop_event.is_set():
                            return
                        self._sync_once()
                    return
                except Exception as exc:
                    logger.debug("watchfiles loop stopped (%s); falling back to polling", exc)

        # 3. Lightweight mtime polling fallback
        while not self._stop_event.wait(timeout=self.poll_interval_seconds):
            if self._stop_event.is_set():
                break
            self._sync_once()
