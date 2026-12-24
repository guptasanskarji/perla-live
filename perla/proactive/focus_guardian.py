"""Focus Guardian: nudge the owner off distracting sites/apps and keep a daily local focus score."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_DISTRACTIONS: tuple[str, ...] = (
    "youtube",
    "instagram",
    "netflix",
    "reddit",
    "facebook",
    "twitter",
    "x.com",
    "tiktok",
    "snapchat",
    "hotstar",
    "primevideo",
    "prime video",
)

# Ticks further apart than this (sleep, lid closed, paused scheduler) are not counted
_MAX_TICK_GAP_SECONDS = 120.0
_KEEP_DAYS = 14


def _fmt_minutes(seconds: float) -> str:
    mins = int(round(seconds / 60.0))
    if mins < 60:
        return f"{mins} min"
    return f"{mins // 60} ghanta {mins % 60} min"


class FocusGuardian:
    """
    Tracks focused vs distracted time from the frontmost app / browser tab title and
    returns a short Hinglish nudge once a distraction streak crosses `nudge_after_seconds`.

    Stats live in a small local JSON file (`~/.perla/focus_stats.json`, 0600), one entry per day.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        distracting_sites: Optional[list[str]] = None,
        nudge_after_seconds: float = 60.0,
        nudge_cooldown_seconds: float = 300.0,
        stats_path: str | Path = "~/.perla/focus_stats.json",
    ) -> None:
        self.enabled = bool(enabled)
        sites = distracting_sites if distracting_sites else list(DEFAULT_DISTRACTIONS)
        self.distracting_sites: tuple[str, ...] = tuple(
            s.strip().lower() for s in sites if isinstance(s, str) and s.strip()
        )
        self.nudge_after_seconds = max(0.0, float(nudge_after_seconds))
        self.nudge_cooldown_seconds = max(0.0, float(nudge_cooldown_seconds))
        self.stats_path = Path(stats_path).expanduser()
        self._lock = threading.Lock()
        self._last_tick: Optional[float] = None
        self._streak_site: str = ""
        self._streak_seconds: float = 0.0
        self._last_nudge: Optional[float] = None
        self._stats: dict[str, dict[str, Any]] = self._load()

    # ---------- persistence ----------
    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self.stats_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        keep = sorted(self._stats)[-_KEEP_DAYS:]
        self._stats = {k: self._stats[k] for k in keep}
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._stats, indent=1), encoding="utf-8")
            os.chmod(tmp, 0o600)
            tmp.replace(self.stats_path)
        except OSError as exc:
            logger.debug("Focus stats save failed: %s", exc)

    def _day(self, day: str) -> dict[str, Any]:
        entry = self._stats.setdefault(day, {})
        entry.setdefault("focused", 0.0)
        entry.setdefault("distracted", 0.0)
        entry.setdefault("nudges", 0)
        entry.setdefault("sites", {})
        return entry

    # ---------- core ----------
    def match_distraction(self, active_app: str, active_title: str) -> str:
        """Return the matched distracting site keyword, or "" when the owner looks focused."""
        haystack = f"{active_app or ''} {active_title or ''}".lower()
        for site in self.distracting_sites:
            if site in haystack:
                return site
        return ""

    def tick(
        self,
        active_app: str,
        active_title: str,
        *,
        now: Optional[float] = None,
        today: Optional[str] = None,
    ) -> Optional[str]:
        """Account time since the previous tick; return a nudge message when one is due."""
        if not self.enabled:
            return None
        ts = time.time() if now is None else float(now)
        day = today or date.fromtimestamp(ts).isoformat()
        with self._lock:
            prev, self._last_tick = self._last_tick, ts
            if prev is None:
                return None
            elapsed = ts - prev
            if elapsed <= 0 or elapsed > _MAX_TICK_GAP_SECONDS:
                self._streak_site, self._streak_seconds = "", 0.0
                return None

            entry = self._day(day)
            site = self.match_distraction(active_app, active_title)
            if not site:
                entry["focused"] += elapsed
                self._streak_site, self._streak_seconds = "", 0.0
                self._save()
                return None

            entry["distracted"] += elapsed
            entry["sites"][site] = entry["sites"].get(site, 0.0) + elapsed
            self._streak_seconds = self._streak_seconds + elapsed if site == self._streak_site else elapsed
            self._streak_site = site

            due = self._streak_seconds >= self.nudge_after_seconds and (
                self._last_nudge is None or ts - self._last_nudge >= self.nudge_cooldown_seconds
            )
            if due:
                self._last_nudge = ts
                entry["nudges"] += 1
            self._save()
            if not due:
                return None
            name = site.replace(".com", "").title()
            return (
                f"Bhai, {_fmt_minutes(self._streak_seconds)} se {name} chal raha hai. "
                "Chalo wapas kaam pe, focus karo!"
            )

    def score(self, today: Optional[str] = None) -> Optional[int]:
        """Return today's focus score (0-100), or None when nothing has been tracked yet."""
        day = today or date.today().isoformat()
        with self._lock:
            entry = self._stats.get(day) or {}
            focused = float(entry.get("focused", 0.0))
            distracted = float(entry.get("distracted", 0.0))
        total = focused + distracted
        if total < 60.0:
            return None
        return int(round(100.0 * focused / total))

    def report(self, today: Optional[str] = None) -> str:
        """Short spoken Hinglish summary of today's focus."""
        if not self.enabled:
            return "Focus Guardian abhi band hai. config.yaml mein focus_guardian enabled true kar do."
        day = today or date.today().isoformat()
        sc = self.score(day)
        if sc is None:
            return "Aaj ka focus data abhi kam hai, thodi der kaam karo phir poochna."
        with self._lock:
            entry = dict(self._stats.get(day) or {})
        msg = (
            f"Aaj ka focus score {sc} percent hai. Focus time {_fmt_minutes(entry.get('focused', 0.0))}, "
            f"distraction {_fmt_minutes(entry.get('distracted', 0.0))}."
        )
        sites = entry.get("sites") or {}
        if sites:
            top, secs = max(sites.items(), key=lambda kv: kv[1])
            msg += f" Sabse zyada time {top.replace('.com', '').title()} pe gaya, {_fmt_minutes(secs)}."
        nudges = int(entry.get("nudges", 0))
        if nudges:
            msg += f" Maine {nudges} baar toka."
        return msg
