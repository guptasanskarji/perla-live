"""Lightweight JSONL latency profiler for Perla voice turns (Six Clocks inspired)."""

from __future__ import annotations

import json
import logging
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_LATENCY_LOG = Path.home() / ".cache" / "perla" / "latency.jsonl"


class LatencyProfiler:
    """
    Records per-turn millisecond timings (`stt_ms`, `llm_ms`, `tts_first_ms`, `total_ms`)
    to a small bounded local JSONL file so bottlenecks can be inspected anytime.
    """

    def __init__(
        self,
        log_path: Optional[Path] = None,
        max_entries: int = 500,
    ) -> None:
        self.log_path = log_path or DEFAULT_LATENCY_LOG
        self.max_entries = max_entries
        self._lock = threading.Lock()

    def record(
        self,
        *,
        mode: str = "llm",
        backend: str = "agy",
        stt_ms: Optional[float] = None,
        llm_ms: Optional[float] = None,
        tts_first_ms: Optional[float] = None,
        total_ms: Optional[float] = None,
        action: Optional[str] = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "mode": mode,
            "backend": backend,
        }
        if stt_ms is not None:
            entry["stt_ms"] = round(stt_ms, 1)
        if llm_ms is not None:
            entry["llm_ms"] = round(llm_ms, 1)
        if tts_first_ms is not None:
            entry["tts_first_ms"] = round(tts_first_ms, 1)
        if total_ms is not None:
            entry["total_ms"] = round(total_ms, 1)
        if action:
            entry["action"] = action

        with self._lock:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
                self._trim_if_needed()
            except OSError as e:
                logger.debug("Latency log write failed: %s", e)
        return entry

    def _trim_if_needed(self) -> None:
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
            if len(lines) > self.max_entries:
                self.log_path.write_text(
                    "\n".join(lines[-self.max_entries :]) + "\n",
                    encoding="utf-8",
                )
        except OSError:
            pass

    def read_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        try:
            for line in self.log_path.read_text(encoding="utf-8").splitlines()[-limit:]:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except OSError:
            return []
        return entries

    def summarize(self, limit: int = 20) -> dict[str, Any]:
        entries = self.read_recent(limit=limit)
        summary: dict[str, Any] = {"count": len(entries)}
        for metric in ("stt_ms", "llm_ms", "tts_first_ms", "total_ms"):
            vals = [float(e[metric]) for e in entries if metric in e]
            if vals:
                summary[metric] = {
                    "avg": round(statistics.mean(vals), 1),
                    "median": round(statistics.median(vals), 1),
                    "max": round(max(vals), 1),
                }
        return summary
