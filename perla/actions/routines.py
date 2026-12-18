"""Composable voice routines (~1 ms local multi-step automation with optional ~/.perla/routines.yaml)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from perla.actions.commands import InstantCommandResult, get_battery_status

logger = logging.getLogger(__name__)

_LIST_ROUTINES_RE = re.compile(
    r"^(?:"
    r"(?:mere\s+|available\s+|my\s+)?routines?\s+(?:batao|dikhao|list)|"
    r"(?:list|show)\s+(?:my\s+|all\s+|available\s+)?routines?"
    r")$",
    re.IGNORECASE,
)


@dataclass
class RoutineSpec:
    name: str
    triggers: tuple[str, ...]
    steps: list[dict[str, Any]]
    description: str = ""
    summary: str = ""
    custom: bool = False


@dataclass
class RoutineResult:
    matched: bool
    routine_name: str = ""
    title: str = ""
    message: str = ""
    speak: bool = True
    executed_steps: list[str] = field(default_factory=list)


def _builtin_routines() -> dict[str, RoutineSpec]:
    return {
        "study": RoutineSpec(
            name="study",
            description="Study mode + 25-min Pomodoro timer",
            triggers=("study time", "padhai shuru karo", "start study session"),
            steps=[
                {"type": "mode", "value": "study"},
                {"type": "timer", "seconds": 25 * 60, "label": "Pomodoro break"},
            ],
            summary=(
                "Study routine shuru ho gayi! Study mode ON hai aur 25 minutes ka "
                "Pomodoro break timer laga diya hai. Focus se padhai karo!"
            ),
        ),
        "work": RoutineSpec(
            name="work",
            description="Brief mode + launch VS Code & Chrome + battery & todos report",
            triggers=("work start", "start my work", "kaam shuru karo"),
            steps=[
                {"type": "mode", "value": "brief"},
                {"type": "command", "value": "open vs code"},
                {"type": "command", "value": "open chrome"},
                {"type": "report_status"},
            ],
            summary="Work routine ready! Brief mode ON, VS Code aur Chrome launch kar diya.",
        ),
        "break": RoutineSpec(
            name="break",
            description="Normal mode + 5-min break timer",
            triggers=("break time", "relax mode", "take a break"),
            steps=[
                {"type": "mode", "value": "normal"},
                {
                    "type": "timer",
                    "seconds": 5 * 60,
                    "label": "Break khatam — wapas kaam shuru karein",
                },
            ],
            summary=(
                "Break routine shuru! Normal mode ON hai aur 5 minutes ka break timer "
                "laga diya hai. Thoda relax kar lo."
            ),
        ),
    }


class RoutineManager:
    """
    Loads built-in everyday voice routines merged with optional `~/.perla/routines.yaml`
    and dispatches multi-step local workflows (mode + commands + timers + status report).
    """

    def __init__(self, routines_path: Optional[Path] = None) -> None:
        self.routines_path = routines_path or (Path.home() / ".perla" / "routines.yaml")
        self._mtime_ns: int = -1
        self._routines: dict[str, RoutineSpec] = _builtin_routines()
        self._reload_if_changed()

    def _stat_mtime(self) -> int:
        try:
            return self.routines_path.stat().st_mtime_ns
        except OSError:
            return 0

    def _reload_if_changed(self) -> None:
        mtime = self._stat_mtime()
        if mtime == self._mtime_ns:
            return
        self._mtime_ns = mtime
        merged = _builtin_routines()
        if mtime == 0 or not self.routines_path.is_file():
            self._routines = merged
            return

        try:
            raw = yaml.safe_load(self.routines_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Failed to parse %s (%s); keeping built-in routines", self.routines_path, e)
            self._routines = merged
            return

        if not isinstance(raw, dict):
            self._routines = merged
            return

        entries = raw.get("routines") if isinstance(raw.get("routines"), dict) else raw
        for raw_name, spec in entries.items():
            if not isinstance(spec, dict):
                continue
            name = str(raw_name).strip().lower()
            if not name:
                continue
            raw_triggers = spec.get("triggers")
            if isinstance(raw_triggers, str):
                triggers = (raw_triggers.strip().lower(),)
            elif isinstance(raw_triggers, list):
                triggers = tuple(str(t).strip().lower() for t in raw_triggers if str(t).strip())
            else:
                triggers = (name,)
            if not triggers:
                continue
            steps = spec.get("steps")
            if not isinstance(steps, list):
                steps = []
            merged[name] = RoutineSpec(
                name=name,
                triggers=triggers,
                steps=[s for s in steps if isinstance(s, dict)],
                description=str(spec.get("description") or "").strip(),
                summary=str(spec.get("summary") or spec.get("message") or "").strip(),
                custom=True,
            )

        self._routines = merged

    def list_routines(self) -> list[RoutineSpec]:
        self._reload_if_changed()
        return list(self._routines.values())

    def match(self, text: str) -> Optional[RoutineSpec]:
        self._reload_if_changed()
        lower = re.sub(r"\s+", " ", (text or "").strip(" .,!?")).lower()
        if not lower:
            return None
        for spec in self._routines.values():
            if lower in spec.triggers:
                return spec
        return None

    def is_routine_command(self, text: str) -> bool:
        cleaned = (text or "").strip(" .,!?")
        if not cleaned:
            return False
        if _LIST_ROUTINES_RE.match(cleaned):
            return True
        return self.match(cleaned) is not None

    def handle(
        self,
        text: str,
        *,
        set_mode: Optional[Callable[[str, bool], None]] = None,
        run_command: Optional[Callable[[str], InstantCommandResult]] = None,
        set_timer: Optional[Callable[[float, str], Any]] = None,
        get_pending_todos: Optional[Callable[[], int]] = None,
        get_battery: Optional[Callable[[], tuple[bool, str]]] = None,
    ) -> RoutineResult:
        cleaned = (text or "").strip(" .,!?")
        if not cleaned:
            return RoutineResult(matched=False)

        self._reload_if_changed()

        if _LIST_ROUTINES_RE.match(cleaned):
            items = [
                f"{spec.name} ('{spec.triggers[0]}')"
                for spec in self._routines.values()
                if spec.triggers
            ]
            return RoutineResult(
                matched=True,
                routine_name="list",
                title=f"Perla · {len(items)} Routines",
                message=f"Available routines hain: {', '.join(items)}.",
                speak=True,
            )

        spec = self.match(cleaned)
        if spec is None:
            return RoutineResult(matched=False)

        executed_steps: list[str] = []
        extra_notes: list[str] = []
        any_dry_run = False

        for step in spec.steps:
            kind = str(step.get("type") or "").strip().lower()
            if kind == "mode":
                mode_val = str(step.get("value") or "").strip().lower()
                if mode_val and set_mode is not None:
                    set_mode(mode_val, False)
                    executed_steps.append(f"mode:{mode_val}")
            elif kind == "timer":
                secs: Optional[float] = None
                raw_secs = step.get("seconds")
                raw_mins = step.get("minutes")
                try:
                    if raw_secs is not None:
                        secs = float(raw_secs)
                    elif raw_mins is not None:
                        secs = float(raw_mins) * 60.0
                except (TypeError, ValueError):
                    logger.warning("Ignoring invalid non-numeric timer value in routine '%s': %r", spec.name, step)
                    secs = None
                label = str(step.get("label") or "").strip()
                if secs is not None and secs > 0 and set_timer is not None:
                    set_timer(secs, label)
                    executed_steps.append(f"timer:{int(secs)}s")
            elif kind == "wait":
                raw_wait = step.get("seconds", step.get("value"))
                try:
                    wait_s = max(0.0, min(10.0, float(raw_wait)))
                except (TypeError, ValueError):
                    logger.warning("Ignoring invalid non-numeric wait value in routine '%s': %r", spec.name, step)
                    wait_s = 0.0
                if wait_s > 0:
                    executed_steps.append(f"wait:{wait_s:g}s")
            elif kind == "command":
                cmd_val = str(step.get("value") or "").strip()
                if cmd_val and run_command is not None:
                    res = run_command(cmd_val)
                    if res.dry_run:
                        any_dry_run = True
                        executed_steps.append(f"command(dry_run):{cmd_val}")
                    else:
                        executed_steps.append(f"command:{cmd_val}")
                        if res.speak and res.message:
                            extra_notes.append(res.message)
            elif kind == "report_status":
                batt_fn = get_battery or get_battery_status
                try:
                    _, batt_msg = batt_fn()
                except Exception:
                    batt_msg = ""
                if batt_msg:
                    extra_notes.append(batt_msg)
                todo_count = get_pending_todos() if get_pending_todos is not None else 0
                if todo_count == 0:
                    extra_notes.append("Abhi koi pending task nahi hai.")
                elif todo_count == 1:
                    extra_notes.append("Tumhara 1 pending task hai.")
                else:
                    extra_notes.append(f"Tumhare {todo_count} pending tasks hain.")
                executed_steps.append("report_status")
            elif kind == "speak":
                val = str(step.get("value") or "").strip()
                if val:
                    extra_notes.append(val)
                    executed_steps.append("speak")

        if spec.summary:
            base_msg = spec.summary
            if any_dry_run:
                base_msg = base_msg.rstrip(".") + " (dry run active tha, apps launch preview mode mein rahe)."
        else:
            base_msg = f"{spec.name.title()} routine complete ho gayi."

        full_msg = " ".join([base_msg, *extra_notes]).strip()
        return RoutineResult(
            matched=True,
            routine_name=spec.name,
            title=f"Perla · Routine ({spec.name.title()})",
            message=full_msg,
            speak=True,
            executed_steps=executed_steps,
        )
