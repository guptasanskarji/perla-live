"""100% non-blocking async write-only diagnostic logging & background auto-cleanup for Perla.

Architecture (strictly write-only diagnostics — never pulled into LLM prompts/memory/runtime):
- ``perla.log``    Bounded ``QueueHandler`` (``put_nowait``, drops if full) -> background
                   ``QueueListener`` -> ``RotatingFileHandler`` (never blocks voice/STT/LLM/TTS).
- ``events.jsonl`` Bounded ``queue.Queue`` (``put_nowait``, drops if full) -> background daemon
                   writer thread appending redacted JSONL events asynchronously.
- ``LogMaintainer`` Background daemon thread that erases expired logs & stale temp files,
                   trims oversized JSONL files atomically, and enforces total disk caps.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import tempfile
import threading
import time
from datetime import datetime, timezone
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from perla.config import LoggingConfig

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = Path.home() / ".perla" / "logs"
DEFAULT_LATENCY_LOG = Path.home() / ".cache" / "perla" / "latency.jsonl"
DEFAULT_QUEUE_MAXSIZE = 1024

_TEMP_CAPTURE_PATTERNS: tuple[str, ...] = (
    "perla_screen_*.png",
    "perla_screen_*.jpg",
    "perla_tts_*.mp3",
    "perla_tts_*.wav",
)

# Canonical secret token patterns shared across logging_manager, memory/store, and web/dashboard
SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"),
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"),
    re.compile(r"\bghp_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"),
    re.compile(r"\bxox[bp]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?:bot)?(?<!\d)\d{8,12}:[A-Za-z0-9_-]{30,}"),
    re.compile(
        r"\b(?:https?|ftp|postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?|amqp)://[^/\s:@]+:[^/\s@]+@",
        re.IGNORECASE,
    ),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(
        r"\b(?:api[_-]?key|password|passwd|secret[_-]?key|access[_-]?token|telegram[_-]?bot[_-]?token|google[_-]?calendar[_-]?ics[_-]?url)\s*[:=]\s*['\"]?[^\s'\",;}{]+['\"]?",
        re.IGNORECASE,
    ),
)

# Secret redaction rules (ordered from specific token prefixes to generic key=value pairs)
_REDACT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"), "gsk_[REDACTED]"),
    (re.compile(r"\bnvapi-[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"), "nvapi-[REDACTED]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"), "AIza[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"), "sk-[REDACTED]"),
    (re.compile(r"\bghp_[A-Za-z0-9]{12,}\b"), "ghp_[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b"), "github_pat_[REDACTED]"),
    (re.compile(r"\bxox([bp])-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])"), r"xox\1-[REDACTED]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "AKIA[REDACTED]"),
    (re.compile(r"(?:bot)?(?<!\d)\d{8,12}:[A-Za-z0-9_-]{30,}"), "[REDACTED_BOT_TOKEN]"),
    (
        re.compile(
            r"\b(https?|ftp|postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?|amqp)://[^/\s:@]+:[^/\s@]+@",
            re.IGNORECASE,
        ),
        r"\1://[REDACTED]@",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED_JWT]",
    ),
    (re.compile(r"(private-)[A-Za-z0-9_-]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE), r"\1 [REDACTED]"),
    (
        re.compile(
            r"\b(api[_-]?key|password|passwd|secret[_-]?key|access[_-]?token|telegram[_-]?bot[_-]?token|google[_-]?calendar[_-]?ics[_-]?url)\s*([:=])\s*['\"]?[^\s'\",;}{]+['\"]?",
            re.IGNORECASE,
        ),
        r"\1\2[REDACTED]",
    ),
)

_EVENTS_FILE_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_ACTIVE_LOG_DIR: Path = DEFAULT_LOG_DIR
_LOGGING_ENABLED: bool = True
_QUEUE_LISTENER: Optional[QueueListener] = None
_LOG_QUEUE: Optional[queue.Queue[Any]] = None
_ACTIVE_FILE_HANDLER: Optional[RotatingFileHandler] = None


def _get_active_file_handler(path: Path) -> Optional[RotatingFileHandler]:
    """Return the active RotatingFileHandler if it currently owns `path`, else None."""
    with _STATE_LOCK:
        handler = _ACTIVE_FILE_HANDLER
    if handler is None:
        return None
    try:
        if Path(handler.baseFilename).resolve(strict=False) == path.resolve(strict=False):
            return handler
    except OSError:
        pass
    return None


def _rollover_active_handler(handler: RotatingFileHandler) -> bool:
    """Safely roll over the active RotatingFileHandler under its lock without orphaning its FD."""
    try:
        handler.acquire()
        try:
            handler.flush()
            handler.doRollover()
            return True
        finally:
            handler.release()
    except Exception:
        return False


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer tokens, and passwords from diagnostic strings."""
    if not text:
        return text
    out = str(text)
    for pat, repl in _REDACT_RULES:
        out = pat.sub(repl, out)
    return out


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for k, v in value.items():
            key_low = str(k).lower()
            if any(tok in key_low for tok in ("api_key", "apikey", "password", "passwd", "secret", "authorization", "bot_token", "ics_url")):
                redacted[str(k)] = "[REDACTED]"
            else:
                redacted[str(k)] = _redact_value(v)
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    return value


class SecretRedactionFilter(logging.Filter):
    """Logging filter that scrubs secrets from log messages, args, and formatted tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                if record.args:
                    try:
                        formatted = record.msg % record.args
                        record.msg = redact_secrets(formatted)
                        record.args = ()
                    except Exception:
                        record.msg = redact_secrets(record.msg)
                        if isinstance(record.args, tuple):
                            record.args = tuple(_redact_value(a) for a in record.args)
                        elif isinstance(record.args, dict):
                            record.args = _redact_value(record.args)
                else:
                    record.msg = redact_secrets(record.msg)
            else:
                record.msg = _redact_value(record.msg)

            if record.exc_text:
                record.exc_text = redact_secrets(record.exc_text)
        except Exception:
            pass
        return True


class _NonBlockingQueueHandler(QueueHandler):
    """QueueHandler that uses `put_nowait` and drops silently when full (zero hot-path blocking)."""

    def __init__(self, log_queue: queue.Queue[Any]) -> None:
        super().__init__(log_queue)
        self.dropped_count: int = 0

    def enqueue(self, record: logging.LogRecord) -> None:
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped_count += 1


class _AsyncEventWriter:
    """Bounded-queue background daemon writer for `events.jsonl` (100% non-blocking on callers)."""

    def __init__(self, maxsize: int = DEFAULT_QUEUE_MAXSIZE) -> None:
        self.maxsize = max(16, int(maxsize))
        self._queue: queue.Queue[Optional[tuple[Path, str]]] = queue.Queue(maxsize=self.maxsize)
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.dropped_count: int = 0

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._worker,
                name="perla-event-writer",
                daemon=True,
            )
            self._thread.start()

    def enqueue(self, path: Path, line: str) -> bool:
        """Enqueue one JSONL line without blocking; returns False if dropped due to full queue."""
        if self._thread is None or not self._thread.is_alive():
            self.start()
        try:
            self._queue.put_nowait((path, line))
            return True
        except queue.Full:
            self.dropped_count += 1
            return False

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                path, line = item
                # Batch any immediately available items for the same file to minimize syscalls
                batch: dict[Path, list[str]] = {path: [line]}
                stop_after = False
                for _ in range(32):
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    self._queue.task_done()
                    if nxt is None:
                        stop_after = True
                        break
                    batch.setdefault(nxt[0], []).append(nxt[1])

                for target_path, lines in batch.items():
                    with _EVENTS_FILE_LOCK:
                        try:
                            target_path.parent.mkdir(parents=True, exist_ok=True)
                            with open(target_path, "a", encoding="utf-8") as f:
                                f.write("\n".join(lines) + "\n")
                        except OSError:
                            pass
                if stop_after:
                    return
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait until currently queued events have been written to disk (used on shutdown/tests)."""
        deadline = time.monotonic() + max(0.05, float(timeout))
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        return self._queue.unfinished_tasks == 0

    def shutdown(self, timeout: float = 2.0) -> None:
        """Flush queued events and cleanly stop the background writer thread."""
        with self._lock:
            thread = self._thread
        if thread is None or not thread.is_alive():
            return
        self.flush(timeout=timeout)
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            pass
        thread.join(timeout=timeout)
        with self._lock:
            if self._thread is thread:
                self._thread = None


_EVENT_WRITER = _AsyncEventWriter(maxsize=DEFAULT_QUEUE_MAXSIZE)


def resolve_log_dir(log_dir: Optional[str | Path] = None) -> Path:
    if log_dir is not None:
        return Path(log_dir).expanduser()
    return _ACTIVE_LOG_DIR


def flush_logging(timeout: float = 2.0) -> None:
    """Drain async diagnostic log & event queues cleanly (for shutdown and tests)."""
    deadline = time.monotonic() + max(0.05, float(timeout))
    with _STATE_LOCK:
        lq = _LOG_QUEUE
        listener = _QUEUE_LISTENER
    if lq is not None:
        while not lq.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
    if listener is not None:
        for h in listener.handlers:
            try:
                h.flush()
            except Exception:
                pass
    _EVENT_WRITER.flush(timeout=max(0.1, deadline - time.monotonic()))


def shutdown_logging(timeout: float = 2.0) -> None:
    """Flush and stop the async QueueListener and async JSONL event writer cleanly."""
    global _QUEUE_LISTENER, _LOG_QUEUE, _ACTIVE_FILE_HANDLER
    with _STATE_LOCK:
        listener = _QUEUE_LISTENER
        _QUEUE_LISTENER = None
        _LOG_QUEUE = None
        _ACTIVE_FILE_HANDLER = None

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_perla_diag_handler", False):
            root.removeHandler(existing)
            try:
                existing.close()
            except Exception:
                pass

    if listener is not None:
        try:
            listener.stop()
        except Exception:
            pass
        for h in listener.handlers:
            try:
                h.flush()
                h.close()
            except Exception:
                pass

    _EVENT_WRITER.shutdown(timeout=timeout)


def init_logging(
    cfg: Optional[LoggingConfig] = None,
    *,
    log_dir: Optional[str | Path] = None,
    level: Optional[str] = None,
    max_file_mb: Optional[float] = None,
    backup_count: Optional[int] = None,
    queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
) -> Optional[Path]:
    """
    Configure 100% non-blocking async rotating log (`perla.log`) and async `events.jsonl`.

    Uses a bounded `QueueHandler` (`put_nowait`) + background `QueueListener` + background
    `_AsyncEventWriter` so voice/STT/LLM/TTS threads never wait on disk I/O.
    """
    global _ACTIVE_LOG_DIR, _LOGGING_ENABLED, _QUEUE_LISTENER, _LOG_QUEUE, _ACTIVE_FILE_HANDLER

    enabled = True if cfg is None else bool(getattr(cfg, "enabled", True))
    _LOGGING_ENABLED = enabled
    if not enabled:
        shutdown_logging()
        return None

    shutdown_logging()

    dir_raw = log_dir if log_dir is not None else (getattr(cfg, "dir", None) or DEFAULT_LOG_DIR)
    target_dir = Path(dir_raw).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    _ACTIVE_LOG_DIR = target_dir

    lvl_name = (level or (getattr(cfg, "level", "INFO") if cfg is not None else "INFO") or "INFO").upper()
    lvl = getattr(logging, lvl_name, logging.INFO)

    mb = float(
        max_file_mb
        if max_file_mb is not None
        else (getattr(cfg, "max_file_mb", 5.0) if cfg is not None else 5.0)
    )
    backups = int(
        backup_count
        if backup_count is not None
        else (getattr(cfg, "backup_count", 3) if cfg is not None else 3)
    )
    max_bytes = max(16 * 1024, int(mb * 1024 * 1024))
    log_file = target_dir / "perla.log"

    file_handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=max_bytes,
        backupCount=max(1, backups),
        encoding="utf-8",
    )
    file_handler.setLevel(lvl)
    file_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    file_handler.addFilter(SecretRedactionFilter())

    log_q: queue.Queue[Any] = queue.Queue(maxsize=max(16, int(queue_maxsize)))
    q_handler = _NonBlockingQueueHandler(log_q)
    q_handler.setLevel(lvl)
    q_handler.addFilter(SecretRedactionFilter())
    setattr(q_handler, "_perla_diag_handler", True)

    listener = QueueListener(log_q, file_handler, respect_handler_level=True)
    listener.start()

    with _STATE_LOCK:
        _LOG_QUEUE = log_q
        _QUEUE_LISTENER = listener
        _ACTIVE_FILE_HANDLER = file_handler

    root = logging.getLogger()
    root.addHandler(q_handler)
    if root.level == logging.NOTSET or root.level > lvl:
        root.setLevel(lvl)

    _EVENT_WRITER.start()

    events_path = target_dir / "events.jsonl"
    if not events_path.exists():
        try:
            events_path.touch()
        except OSError:
            pass

    return target_dir


def log_event(
    event: str,
    *,
    level: str = "INFO",
    log_dir: Optional[str | Path] = None,
    **fields: Any,
) -> dict[str, Any]:
    """
    Enqueue a structured, secret-redacted diagnostic event for async background writing.

    Strictly non-blocking (`put_nowait`, silently drops if queue is saturated) — never performs
    synchronous disk I/O on the caller thread.
    """
    now = time.time()
    entry: dict[str, Any] = {
        "ts": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "epoch": round(now, 3),
        "level": str(level or "INFO").upper(),
        "event": str(event),
    }
    redacted_fields = _redact_value({k: v for k, v in fields.items() if v is not None})
    entry.update(redacted_fields)

    if not _LOGGING_ENABLED and log_dir is None:
        return entry

    target_dir = resolve_log_dir(log_dir)
    events_path = target_dir / "events.jsonl"
    line = json.dumps(entry, ensure_ascii=False)
    _EVENT_WRITER.enqueue(events_path, line)
    return entry


def trim_jsonl_file(
    path: Path,
    max_lines: int = 2000,
    max_bytes: Optional[int] = None,
) -> bool:
    """Atomically trim a JSONL file to keep the newest lines (and stay under max_bytes if set)."""
    if not path.is_file():
        return False
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False

    lines = [ln for ln in raw.splitlines() if ln.strip()]
    changed = False
    if max_lines > 0 and len(lines) > max_lines:
        lines = lines[-max_lines:]
        changed = True

    if max_bytes is not None and max_bytes > 0:
        encoded = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        if len(encoded) > max_bytes:
            kept: list[str] = []
            acc = 0
            for ln in reversed(lines):
                sz = len(ln.encode("utf-8")) + 1
                if acc + sz > max_bytes and kept:
                    break
                kept.append(ln)
                acc += sz
            lines = list(reversed(kept))
            changed = True

    if not changed:
        return False

    content = ("\n".join(lines) + "\n") if lines else ""
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
        return True
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return False


class LogMaintainer:
    """Background daemon that automatically erases expired logs, trims JSONLs, and enforces disk caps."""

    def __init__(
        self,
        log_dir: Optional[str | Path] = None,
        *,
        retention_days: int = 7,
        max_total_mb: float = 25.0,
        cleanup_interval_minutes: int = 60,
        max_events_lines: int = 2000,
        latency_log_path: Optional[Path] = None,
        temp_dirs: Optional[list[Path]] = None,
    ) -> None:
        self.log_dir = Path(log_dir).expanduser() if log_dir is not None else resolve_log_dir()
        self.retention_days = max(1, int(retention_days))
        self.max_total_mb = max(0.01, float(max_total_mb))
        self.cleanup_interval_minutes = max(1, int(cleanup_interval_minutes))
        self.max_events_lines = max(10, int(max_events_lines))
        self.latency_log_path = latency_log_path if latency_log_path is not None else DEFAULT_LATENCY_LOG
        if temp_dirs is not None:
            self.temp_dirs = [Path(p).expanduser() for p in temp_dirs]
        else:
            cache_dir = Path.home() / ".cache" / "perla"
            self.temp_dirs = [
                Path(tempfile.gettempdir()),
                cache_dir,
                cache_dir / "screenshots",
            ]
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._run_lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: LoggingConfig) -> "LogMaintainer":
        return cls(
            log_dir=cfg.dir,
            retention_days=cfg.retention_days,
            max_total_mb=cfg.max_total_mb,
            cleanup_interval_minutes=cfg.cleanup_interval_minutes,
            max_events_lines=getattr(cfg, "max_events_lines", 2000),
        )

    def run_once(self, now: Optional[float] = None) -> dict[str, int]:
        """Run one synchronous maintenance pass (retention TTL, temp cleanup, JSONL trim, size cap)."""
        with self._run_lock:
            ref_now = time.time() if now is None else float(now)
            cutoff = ref_now - (self.retention_days * 86400.0)
            stats = {
                "deleted_expired": 0,
                "deleted_temp": 0,
                "deleted_size_cap": 0,
                "trimmed_files": 0,
            }

            # 1. Delete expired files in log_dir (NEVER unlink the actively open perla.log!)
            if self.log_dir.is_dir():
                for entry in list(self.log_dir.iterdir()):
                    if not entry.is_file():
                        continue
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    if st.st_mtime < cutoff:
                        active_handler = _get_active_file_handler(entry)
                        if active_handler is not None:
                            _rollover_active_handler(active_handler)
                            continue
                        try:
                            entry.unlink()
                            stats["deleted_expired"] += 1
                        except OSError:
                            pass

            # 2. Delete stale temporary screen/TTS captures in temp/cache dirs
            seen_temp: set[Path] = set()
            for tdir in self.temp_dirs:
                if not tdir.is_dir():
                    continue
                for pat in _TEMP_CAPTURE_PATTERNS:
                    for fp in tdir.glob(pat):
                        if fp in seen_temp or not fp.is_file():
                            continue
                        seen_temp.add(fp)
                        try:
                            st = fp.stat()
                        except OSError:
                            continue
                        if st.st_mtime < cutoff:
                            try:
                                fp.unlink()
                                stats["deleted_temp"] += 1
                            except OSError:
                                pass

            # 3. Atomically trim events.jsonl & latency.jsonl
            events_path = self.log_dir / "events.jsonl"
            with _EVENTS_FILE_LOCK:
                if trim_jsonl_file(events_path, max_lines=self.max_events_lines):
                    stats["trimmed_files"] += 1
            if self.latency_log_path is not None:
                if trim_jsonl_file(self.latency_log_path, max_lines=self.max_events_lines):
                    stats["trimmed_files"] += 1

            # 4. Enforce max_total_mb across log_dir (delete oldest rotated logs first)
            max_total_bytes = int(self.max_total_mb * 1024 * 1024)
            if self.log_dir.is_dir():
                files_info: list[tuple[int, float, Path, int]] = []
                total_bytes = 0
                for entry in self.log_dir.iterdir():
                    if not entry.is_file():
                        continue
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    total_bytes += st.st_size
                    if entry.name in ("perla.log", "events.jsonl"):
                        prio = 2
                    elif ".log." in entry.name or entry.suffix in (".1", ".2", ".3", ".4", ".5", ".old", ".bak"):
                        prio = 0
                    else:
                        prio = 1
                    files_info.append((prio, st.st_mtime, entry, st.st_size))

                if total_bytes > max_total_bytes:
                    files_info.sort(key=lambda item: (item[0], item[1]))
                    for prio, _mtime, fp, sz in files_info:
                        if total_bytes <= max_total_bytes:
                            break
                        if prio < 2:
                            try:
                                fp.unlink()
                                total_bytes -= sz
                                stats["deleted_size_cap"] += 1
                            except OSError:
                                pass
                        else:
                            if fp.name == "events.jsonl":
                                with _EVENTS_FILE_LOCK:
                                    if trim_jsonl_file(
                                        fp,
                                        max_lines=max(10, self.max_events_lines // 2),
                                        max_bytes=max_total_bytes // 2,
                                    ):
                                        try:
                                            new_sz = fp.stat().st_size
                                        except OSError:
                                            new_sz = 0
                                        total_bytes -= max(0, sz - new_sz)
                                        stats["trimmed_files"] += 1
                            else:
                                active_handler = _get_active_file_handler(fp)
                                if active_handler is not None:
                                    # Roll over under handler lock instead of writing/truncating open FD
                                    if _rollover_active_handler(active_handler):
                                        rotated = fp.with_name(f"{fp.name}.1")
                                        try:
                                            if rotated.is_file():
                                                rot_sz = rotated.stat().st_size
                                                rotated.unlink()
                                                total_bytes -= rot_sz
                                                stats["deleted_size_cap"] += 1
                                        except OSError:
                                            pass
                                        stats["trimmed_files"] += 1
                                else:
                                    try:
                                        keep_bytes = max(1024, max_total_bytes // 2)
                                        data = fp.read_bytes()
                                        if len(data) > keep_bytes:
                                            fp.write_bytes(data[-keep_bytes:])
                                            total_bytes -= len(data) - keep_bytes
                                            stats["trimmed_files"] += 1
                                    except OSError:
                                        pass

            return stats

    def _loop(self) -> None:
        try:
            self.run_once()
        except Exception as exc:
            logger.debug("LogMaintainer startup pass error: %s", exc)

        interval_sec = float(self.cleanup_interval_minutes * 60)
        while not self._stop_event.wait(timeout=interval_sec):
            try:
                self.run_once()
            except Exception as exc:
                logger.debug("LogMaintainer periodic pass error: %s", exc)

    def start(self) -> None:
        """Start the background daemon thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="perla-log-maintainer",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background daemon thread cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


def get_log_health(log_dir: Optional[str | Path] = None) -> dict[str, Any]:
    """Metadata-only folder health check (write-only design: never reads log contents at runtime)."""
    target_dir = resolve_log_dir(log_dir)
    total_bytes = 0
    file_count = 0
    if target_dir.is_dir():
        for entry in target_dir.iterdir():
            if entry.is_file():
                file_count += 1
                try:
                    total_bytes += entry.stat().st_size
                except OSError:
                    pass
    return {
        "log_dir": str(target_dir),
        "exists": target_dir.is_dir(),
        "file_count": file_count,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
    }


def summarize_recent_issues(
    log_dir: Optional[str | Path] = None,
    max_lines: int = 10,
) -> dict[str, Any]:
    """
    Offline debugging helper to inspect recent ERROR/WARNING entries in `~/.perla/logs/`.

    Note: Strictly for manual/offline troubleshooting — NEVER called during runtime or fed into LLM prompts.
    """
    health = get_log_health(log_dir)
    target_dir = Path(health["log_dir"])
    error_count = 0
    warning_count = 0
    recent: list[str] = []

    events_path = target_dir / "events.jsonl"
    if events_path.is_file():
        try:
            for raw in events_path.read_text(encoding="utf-8", errors="replace").splitlines()[-500:]:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                lvl = str(item.get("level", "")).upper()
                if lvl in ("ERROR", "CRITICAL"):
                    error_count += 1
                    ts = item.get("ts", "")
                    ev = item.get("event", "error")
                    msg = item.get("error") or item.get("message") or item.get("detail") or ""
                    recent.append(redact_secrets(f"[{ts}] {lvl} {ev}: {msg}".strip(": ")))
                elif lvl == "WARNING":
                    warning_count += 1
                    ts = item.get("ts", "")
                    ev = item.get("event", "warning")
                    msg = item.get("error") or item.get("message") or item.get("detail") or ""
                    recent.append(redact_secrets(f"[{ts}] {lvl} {ev}: {msg}".strip(": ")))
        except OSError:
            pass

    log_path = target_dir / "perla.log"
    if log_path.is_file():
        try:
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-500:]:
                if "[ERROR]" in line or "[CRITICAL]" in line:
                    error_count += 1
                    recent.append(redact_secrets(line.strip()))
                elif "[WARNING]" in line:
                    warning_count += 1
                    recent.append(redact_secrets(line.strip()))
        except OSError:
            pass

    return {
        **health,
        "error_count": error_count,
        "warning_count": warning_count,
        "recent": recent[-max(1, int(max_lines)) :],
    }
