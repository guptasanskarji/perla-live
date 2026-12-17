"""Unit and integration tests for PR 2: Everyday ~1 ms OS Mastery, Persistent Alarms/Todos, and Voice Routines."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

from perla.actions import (
    InstantCommandEngine,
    RiskLevel,
    RoutineManager,
    SafetyGate,
)
from perla.actions.commands import (
    describe_wmo_code,
    format_weather_summary,
    parse_pmset_battery,
    search_local_files,
)
from perla.config import load_config
from perla.doctor import run_doctor
from perla.live_pty import PerlaLivePTY
from perla.utils.notes_timers import (
    NotesAndTimersManager,
    parse_clock_time_seconds,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. CLOCK-TIME ALARMS, RESTART-SAFE PERSISTENCE & PERSISTENT TODOS
# =============================================================================


class TestClockTimeAlarmsAndPersistence:
    """Tests English/Hinglish clock-time parsing, restart-safe persistence, and cancel_all."""

    def test_parse_clock_time_english_and_hinglish_variants(self):
        ref = datetime(2026, 12, 17, 15, 0, 0)  # 3:00 PM

        # "kal subah 8 baje yaad dilana" -> tomorrow 08:00 (17h = 61200s)
        secs, _ = parse_clock_time_seconds("kal subah 8 baje yaad dilana", now=ref)
        assert secs == 17 * 3600.0

        # "set an alarm for 7:30 am" -> 07:30 passed today, rolls to tomorrow 07:30 (16.5h)
        secs, _ = parse_clock_time_seconds("set an alarm for 7:30 am", now=ref)
        assert secs == 16.5 * 3600.0

        # "set an alarm for 7:30 am" before 07:30 -> today (1.5h)
        morning_ref = datetime(2026, 12, 17, 6, 0, 0)
        secs, _ = parse_clock_time_seconds("set an alarm for 7:30 am", now=morning_ref)
        assert secs == 1.5 * 3600.0

        # "shaam 6 baje reminder lagao gym jana hai" -> today 18:00 (3h)
        secs, _ = parse_clock_time_seconds("shaam 6 baje reminder lagao gym jana hai", now=ref)
        assert secs == 3 * 3600.0

        # "at 9 pm remind me to stretch" -> today 21:00 (6h)
        secs, _ = parse_clock_time_seconds("at 9 pm remind me to stretch", now=ref)
        assert secs == 6 * 3600.0

        # "aaj raat 11 baje" -> today 23:00 (8h)
        secs, _ = parse_clock_time_seconds("aaj raat 11 baje", now=ref)
        assert secs == 8 * 3600.0

        # Invalid or non-clock text
        assert parse_clock_time_seconds("set a timer for 10 minutes", now=ref)[0] is None
        assert parse_clock_time_seconds("port 8000 python 3", now=ref)[0] is None
        assert parse_clock_time_seconds("set alarm for 25:99", now=ref)[0] is None

    def test_clock_alarm_voice_routing_extracts_labels_cleanly(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("perla.utils.notes_timers.send_macos_notification", lambda t, m: None)
        state_file = tmp_path / "tasks_state.json"
        mgr = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=state_file)
        try:
            r1 = mgr.handle("shaam 6 baje reminder lagao gym jana hai")
            assert r1.matched is True
            assert "gym jana hai" in r1.message

            r2 = mgr.handle("at 9 pm remind me to stretch")
            assert r2.matched is True
            assert "stretch" in r2.message

            r3 = mgr.handle("set an alarm for 7:30 am")
            assert r3.matched is True
            assert "alarm" in r3.message.lower()
            assert mgr.active_timer_count == 3
        finally:
            mgr.shutdown()

    def test_restart_safe_shutdown_preserves_and_restore_pending_rearms(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr("perla.utils.notes_timers.send_macos_notification", lambda t, m: None)
        state_file = tmp_path / "tasks_state.json"

        fired_first: list[tuple[str, str]] = []
        mgr1 = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=state_file,
            on_timer_fired=lambda t, m: fired_first.append((t, m)),
        )
        # Set a short future timer (0.35s) and a long future timer (120s)
        mgr1.set_timer(0.35, label="tea break")
        mgr1.set_timer(120.0, label="standup")
        assert state_file.is_file()
        assert mgr1.active_timer_count == 2

        # Simulate process exit: shutdown cancels RAM handles WITHOUT wiping tasks_state.json
        mgr1.shutdown()
        assert mgr1.active_timer_count == 0
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert len(saved["timers"]) == 2

        # Inject an already-expired timer into disk state to verify pruning on restore
        saved["timers"].append(
            {
                "id": 99,
                "label": "expired ghost",
                "duration_seconds": 5.0,
                "fire_at_epoch": time.time() - 30.0,
            }
        )
        state_file.write_text(json.dumps(saved), encoding="utf-8")

        # Start new process instance and restore pending timers
        fired_second: list[tuple[str, str]] = []
        mgr2 = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=state_file,
            on_timer_fired=lambda t, m: fired_second.append((t, m)),
        )
        try:
            restored = mgr2.restore_pending()
            assert restored == 2
            assert mgr2.active_timer_count == 2

            # Wait for the short restored timer ("tea break") to fire on mgr2
            time.sleep(0.55)
            assert len(fired_first) == 0
            assert len(fired_second) == 1
            assert "tea break" in fired_second[0][1]
            assert mgr2.active_timer_count == 1

            # Explicit user cancel_all clears BOTH RAM and persisted timers
            mgr2.add_todo("keep this todo")
            cn = mgr2.handle("cancel all timers")
            assert cn.matched is True
            assert mgr2.active_timer_count == 0
            after_cancel = json.loads(state_file.read_text(encoding="utf-8"))
            assert after_cancel["timers"] == []
            assert len(after_cancel["todos"]) == 1
        finally:
            mgr2.shutdown()


class TestPersistentTodos:
    """Tests adding, listing, completing by index/text, and reload persistence of todos."""

    def test_todo_add_list_complete_and_reload(self, tmp_path: Path):
        state_file = tmp_path / "tasks_state.json"
        mgr = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=state_file)

        # Empty list & empty add guard
        assert mgr.pending_todo_count() == 0
        empty_list = mgr.handle("mere tasks batao")
        assert empty_list.matched is True and "nahi hai" in empty_list.message
        empty_add = mgr.handle("todo add karo")
        assert empty_add.matched is True and "kya add" in empty_add.message

        # Add todos (Hinglish & English)
        assert mgr.handle("todo add karo review PR 2").matched is True
        assert mgr.handle("task add karo buy coffee beans").matched is True
        assert mgr.handle("add todo call dentist").matched is True
        assert mgr.handle("add task update README").matched is True
        assert mgr.pending_todo_count() == 4

        # List todos
        listed = mgr.handle("show my todos")
        assert listed.matched is True
        assert "1. review PR 2" in listed.message
        assert "2. buy coffee beans" in listed.message
        assert "3. call dentist" in listed.message

        # Mark done by 1-based index
        done1 = mgr.handle("todo done 1")
        assert done1.matched is True and "review PR 2" in done1.message
        assert mgr.pending_todo_count() == 3

        # Mark done by Hinglish task <num> complete kar do
        done2 = mgr.handle("task 2 complete kar do")
        assert done2.matched is True and "call dentist" in done2.message
        assert mgr.pending_todo_count() == 2

        # Mark done by substring text
        done3 = mgr.handle("mark coffee done")
        assert done3.matched is True and "buy coffee beans" in done3.message
        assert mgr.pending_todo_count() == 1

        # Survives fresh manager reload
        mgr_reloaded = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=state_file)
        assert mgr_reloaded.pending_todo_count() == 1
        r_list = mgr_reloaded.handle("pending tasks")
        assert r_list.matched is True and "update README" in r_list.message
        assert "review PR 2" not in r_list.message


# =============================================================================
# 2. EVERYDAY ~1 MS OS MASTERY (InstantCommandEngine + SafetyGate)
# =============================================================================


class TestEverydayOSMastery:
    """Tests time/date, battery, Spotlight finder, media, toggles, tiling, lock screen, and weather."""

    def test_instant_time_and_date(self):
        eng = InstantCommandEngine(SafetyGate(dry_run=False))

        for phrase in ("kitne baje hain", "what time is it", "time kya hua hai"):
            assert eng.is_instant_command(phrase) is True
            res = eng.handle(phrase)
            assert res.matched is True and res.executed is True and res.speak is True
            assert "Abhi " in res.message and ("AM" in res.message or "PM" in res.message)

        for phrase in ("aaj kya date hai", "what's today's date", "date batao"):
            assert eng.is_instant_command(phrase) is True
            res = eng.handle(phrase)
            assert res.matched is True and res.executed is True and res.speak is True
            assert "Aaj " in res.message and str(datetime.now().year) in res.message

    def test_battery_pmset_parser_and_command(self, monkeypatch):
        sample_discharging = (
            "Now drawing from 'Battery Power'\n"
            " -InternalBattery-0 (id=12345678)\t82%; discharging; 4:20 remaining present: true\n"
        )
        parsed = parse_pmset_battery(sample_discharging)
        assert "82%" in parsed and "discharging" in parsed and "4 hours 20 minutes" in parsed

        sample_charging = (
            "Now drawing from 'AC Power'\n"
            " -InternalBattery-0 (id=12345678)\t95%; charging; 0:18 remaining present: true\n"
        )
        parsed_c = parse_pmset_battery(sample_charging)
        assert "95%" in parsed_c and "charging" in parsed_c and "18 minutes" in parsed_c

        sample_full = (
            "Now drawing from 'AC Power'\n"
            " -InternalBattery-0 (id=12345678)\t100%; charged; 0:00 remaining present: true\n"
        )
        assert "100%" in parse_pmset_battery(sample_full) and "charged" in parse_pmset_battery(sample_full)

        monkeypatch.setattr("perla.actions.commands.sys.platform", "darwin")
        monkeypatch.setattr(
            "perla.actions.commands.subprocess.run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=sample_discharging, stderr=""),
        )
        eng = InstantCommandEngine(SafetyGate(dry_run=False))
        assert eng.is_instant_command("battery kitni bachi hai") is True
        res = eng.handle("battery kitni bachi hai")
        assert res.matched is True and res.executed is True and res.speak is True
        assert "82%" in res.message

    def test_voice_file_finder_spotlight_mock_and_open_suffix(self, tmp_path: Path, monkeypatch):
        docs = tmp_path / "Documents"
        desk = tmp_path / "Desktop"
        docs.mkdir()
        desk.mkdir()
        f1 = docs / "resume.pdf"
        f2 = desk / "resume_old.pdf"
        f3 = docs / "resume_notes.txt"
        for f in (f1, f2, f3):
            f.write_text("hi", encoding="utf-8")

        monkeypatch.setattr("perla.actions.commands.sys.platform", "darwin")
        opened_paths: list[list[str]] = []

        def fake_run(cmd, **kw):
            if cmd[0] == "mdfind":
                stdout = "\n".join([str(f2), str(f1), str(f3), str(docs / ".git" / "resume.idx")])
                return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
            opened_paths.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr("perla.actions.commands.subprocess.run", fake_run)
        found = search_local_files("resume", roots=[desk, docs], limit=3)
        assert len(found) == 3
        assert found[0].name == "resume.pdf"  # exact stem ranked first, .git excluded

        monkeypatch.setattr(
            "perla.actions.commands.search_local_files",
            lambda q, roots=None, limit=3: [f1, f2, f3][:limit],
        )
        eng = InstantCommandEngine(SafetyGate(dry_run=False))
        assert eng.is_instant_command("mera resume dhundo") is True
        res_list = eng.handle("mera resume dhundo")
        assert res_list.matched is True and res_list.executed is True and res_list.speak is True
        assert "resume.pdf" in res_list.message and "3 matching" in res_list.message
        assert opened_paths == []

        # With "kholo" / "open" suffix -> opens top match
        assert eng.is_instant_command("find file resume open") is True
        res_open = eng.handle("find file resume open")
        assert res_open.matched is True and res_open.executed is True
        assert opened_paths == [["open", str(f1)]]

        # Respects dry_run when opening
        eng.safety.dry_run = True
        opened_paths.clear()
        res_dry = eng.handle("resume file dhundo kholo")
        assert res_dry.matched is True and res_dry.dry_run is True
        assert opened_paths == []

    def test_media_control_spotify_and_music_mock(self, monkeypatch):
        monkeypatch.setattr("perla.actions.commands.sys.platform", "darwin")
        scripts_run: list[str] = []

        def fake_osascript(self, script: str):
            scripts_run.append(script)
            if "name of current track" in script:
                return True, "Spotify::Kesariya by Arijit Singh"
            return True, "Spotify"

        monkeypatch.setattr(InstantCommandEngine, "_run_osascript", fake_osascript)
        eng = InstantCommandEngine(SafetyGate(dry_run=False))

        for phrase in ("play music", "gaana chalao", "pause music", "next song", "agla gaana", "pichla gaana"):
            assert eng.is_instant_command(phrase) is True
            res = eng.handle(phrase)
            assert res.matched is True and res.executed is True

        assert eng.is_instant_command("kaunsa gaana chal raha hai") is True
        now_res = eng.handle("kaunsa gaana chal raha hai")
        assert now_res.matched is True and now_res.executed is True and now_res.speak is True
        assert "Kesariya" in now_res.message and "Spotify" in now_res.message

    def test_system_toggles_window_tiling_and_lock_screen_safety_gate(self, monkeypatch):
        monkeypatch.setattr("perla.actions.commands.sys.platform", "darwin")
        monkeypatch.setattr("perla.actions.commands.has_accessibility_permission", lambda: True)
        scripts_run: list[str] = []
        monkeypatch.setattr(
            InstantCommandEngine,
            "_run_osascript",
            lambda self, s: (scripts_run.append(s) or True, ""),
        )

        # SafetyGate must classify lock_screen as RISKY
        gate = SafetyGate(dry_run=False)
        decision = gate.evaluate("lock_screen", "")
        assert decision.risk == RiskLevel.RISKY and decision.needs_confirmation is True

        eng = InstantCommandEngine(gate)

        # Dark / Light mode
        assert eng.is_instant_command("dark mode on") is True
        assert eng.handle("dark mode on").executed is True
        assert "set dark mode to true" in scripts_run[-1]
        assert eng.handle("light mode").executed is True
        assert "set dark mode to false" in scripts_run[-1]

        # Brightness + repeat ("again")
        assert eng.handle("brightness badhao").executed is True
        assert "key code 144" in scripts_run[-1]
        assert eng.handle("again").executed is True
        assert "key code 144" in scripts_run[-1]
        assert eng.handle("brightness down").executed is True
        assert "key code 145" in scripts_run[-1]

        # Do Not Disturb when shortcuts CLI missing -> helpful hint
        monkeypatch.setattr("perla.actions.commands.shutil.which", lambda name: None)
        dnd_res = eng.handle("do not disturb on")
        assert dnd_res.matched is True and dnd_res.executed is False
        assert "Shortcuts" in dnd_res.message or "Control Center" in dnd_res.message

        # Window tiling (left / right / maximize)
        for phrase in ("window left half", "right half mein karo", "maximize window"):
            assert eng.is_instant_command(phrase) is True
            r = eng.handle(phrase)
            assert r.matched is True and r.executed is True
            assert "position of window 1" in scripts_run[-1]

        # Lock Screen requires explicit SafetyGate confirmation
        scripts_run.clear()
        lock_req = eng.handle("lock screen")
        assert lock_req.matched is True
        assert lock_req.needs_confirmation is True
        assert lock_req.executed is False
        assert eng.has_pending_confirmation is True
        assert scripts_run == []

        # Cancel skips execution
        cancel_res = eng.handle("cancel")
        assert cancel_res.matched is True and cancel_res.executed is False
        assert eng.has_pending_confirmation is False

        # Re-request and confirm -> locks screen
        assert eng.handle("screen lock karo").needs_confirmation is True
        confirm_res = eng.handle("confirm")
        assert confirm_res.matched is True and confirm_res.executed is True
        assert len(scripts_run) == 1

    def test_open_meteo_weather_mock_and_offline_fallback(self, monkeypatch):
        assert describe_wmo_code(0) == "clear sky"
        assert describe_wmo_code(63) == "moderate rain"
        summary = format_weather_summary(
            "Bengaluru",
            {
                "temperature_2m": 26.4,
                "apparent_temperature": 28.2,
                "relative_humidity_2m": 62,
                "weather_code": 2,
                "wind_speed_10m": 11.4,
            },
        )
        assert "Bengaluru" in summary and "26°C" in summary and "partly cloudy" in summary

        def fake_fetch_json(url: str, timeout: float = 2.5):
            if "geocoding-api.open-meteo.com" in url:
                return {"results": [{"name": "Mumbai", "latitude": 19.07, "longitude": 72.87}]}
            return {
                "current": {
                    "temperature_2m": 30.2,
                    "apparent_temperature": 33.1,
                    "relative_humidity_2m": 74,
                    "weather_code": 1,
                    "wind_speed_10m": 14.0,
                }
            }

        monkeypatch.setattr("perla.actions.commands._fetch_json", fake_fetch_json)
        eng = InstantCommandEngine(SafetyGate(dry_run=False), default_city="Bengaluru")

        assert eng.is_instant_command("weather batao") is True
        assert eng.is_instant_command("Mumbai ka weather batao") is True
        assert eng.is_instant_command("weather in Mumbai") is True

        res = eng.handle("Mumbai ka weather batao")
        assert res.matched is True and res.executed is True and res.speak is True
        assert "Mumbai" in res.message and "30°C" in res.message and "mainly clear" in res.message

        # Offline graceful fallback
        def offline_fetch(url: str, timeout: float = 2.5):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr("perla.actions.commands._fetch_json", offline_fetch)
        off_res = eng.handle("aaj ka weather")
        assert off_res.matched is True and off_res.executed is False and off_res.speak is True
        assert "Internet" in off_res.message and "Bengaluru" in off_res.message


# =============================================================================
# 3. COMPOSABLE VOICE ROUTINES & PERLA LIVE PTY INTEGRATION
# =============================================================================


class TestVoiceRoutinesAndLivePTYIntegration:
    """Tests built-in + custom YAML routines and end-to-end PerlaLivePTY dispatch."""

    def test_builtin_and_custom_yaml_routines(self, tmp_path: Path):
        yaml_path = tmp_path / "routines.yaml"
        rm = RoutineManager(routines_path=yaml_path)

        # List routines
        list_res = rm.handle("routines batao")
        assert list_res.matched is True
        assert "study" in list_res.message and "work" in list_res.message and "break" in list_res.message

        modes_set: list[tuple[str, bool]] = []
        timers_set: list[tuple[float, str]] = []
        cmds_run: list[str] = []

        # Study routine
        s_res = rm.handle(
            "padhai shuru karo",
            set_mode=lambda m, ann: modes_set.append((m, ann)),
            set_timer=lambda s, lbl: timers_set.append((s, lbl)),
        )
        assert s_res.matched is True and s_res.routine_name == "study"
        assert modes_set == [("study", False)]
        assert timers_set == [(1500.0, "Pomodoro break")]

        # Work routine (respects dry_run via InstantCommandEngine)
        dry_engine = InstantCommandEngine(SafetyGate(dry_run=True))
        w_res = rm.handle(
            "work start",
            set_mode=lambda m, ann: modes_set.append((m, ann)),
            run_command=lambda c: (cmds_run.append(c) or dry_engine.handle(c)),
            get_pending_todos=lambda: 2,
            get_battery=lambda: (True, "Battery 80% hai, discharging."),
        )
        assert w_res.matched is True and w_res.routine_name == "work"
        assert ("brief", False) in modes_set
        assert cmds_run == ["open vs code", "open chrome"]
        assert "80%" in w_res.message and "2 pending tasks" in w_res.message
        assert "dry run" in w_res.message.lower()

        # Break routine
        b_res = rm.handle(
            "relax mode",
            set_mode=lambda m, ann: modes_set.append((m, ann)),
            set_timer=lambda s, lbl: timers_set.append((s, lbl)),
        )
        assert b_res.matched is True and b_res.routine_name == "break"
        assert ("normal", False) in modes_set
        assert (300.0, "Break khatam — wapas kaam shuru karein") in timers_set

        # Custom YAML routine merges cleanly over defaults
        yaml_path.write_text(
            "routines:\n"
            "  evening:\n"
            "    description: Evening wind down\n"
            "    triggers:\n"
            "      - evening chill\n"
            "      - shaam ka routine\n"
            "    steps:\n"
            "      - type: mode\n"
            "        value: focus\n"
            "      - type: timer\n"
            "        minutes: 10\n"
            "        label: stretch\n"
            "    summary: Evening chill routine ready!\n",
            encoding="utf-8",
        )
        c_res = rm.handle(
            "evening chill",
            set_mode=lambda m, ann: modes_set.append((m, ann)),
            set_timer=lambda s, lbl: timers_set.append((s, lbl)),
        )
        assert c_res.matched is True and c_res.routine_name == "evening"
        assert "Evening chill routine ready!" in c_res.message
        assert ("focus", False) in modes_set
        assert (600.0, "stretch") in timers_set

        # Malformed YAML falls back cleanly to built-ins
        yaml_path.write_text(":::invalid: [yaml", encoding="utf-8")
        assert rm.match("study time") is not None

    def test_live_pty_dispatches_routines_and_speaks_instant_info(self, tmp_path: Path, monkeypatch):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n", encoding="utf-8")
        cfg = load_config(str(cfg_path))
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.notes_timers.notes_path = tmp_path / "notes.md"
        app.notes_timers.state_path = tmp_path / "tasks_state.json"
        app.routines = RoutineManager(routines_path=tmp_path / "routines.yaml")
        monkeypatch.setattr("perla.utils.notes_timers.send_macos_notification", lambda t, m: None)
        try:
            # Routine via _handle_quick_command -> switches mode, arms 25m timer, queues speech
            assert app._handle_quick_command("study time") is True
            assert app.modes.name == "study"
            assert app.notes_timers.active_timer_count == 1
            spoken_routine = app._speak_queue.get_nowait()
            assert "Pomodoro" in spoken_routine

            # Instant spoken info command via _dispatch_user_query -> speaks aloud & never injects PTY
            injected: list[str] = []
            app._inject_prompt = lambda txt: injected.append(txt)  # type: ignore[method-assign]
            app._dispatch_user_query("kitne baje hain")
            assert injected == []
            spoken_time = app._speak_queue.get_nowait()
            assert "Abhi " in spoken_time
        finally:
            app.notes_timers.shutdown()

    def test_doctor_reports_tasks_alarms_and_routines(self):
        report = run_doctor(REPO_ROOT / "config.yaml", check_screen=False)
        names = {c["name"]: c for c in report["checks"]}
        assert "Tasks, Alarms & Routines" in names
        assert names["Tasks, Alarms & Routines"]["ok"] is True
        assert "routines" in names["Tasks, Alarms & Routines"]["detail"]


# =============================================================================
# 4. NON-HIJACK GUARDRAILS FOR CODING / GENERAL PROMPTS
# =============================================================================


class TestNonHijackCodingPrompts:
    """Ensures normal coding/technical prompts are NEVER intercepted by local routers."""

    def test_coding_prompts_are_never_hijacked(self, tmp_path: Path):
        nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
        eng = InstantCommandEngine(SafetyGate(dry_run=True))
        rm = RoutineManager(routines_path=tmp_path / "routines.yaml")

        coding_prompts = (
            "what is a file descriptor",
            "how does battery optimization work in Android",
            "create a task queue in Python",
            "how does setTimeout timer work in JavaScript",
            "what is a weather API in Python",
            "build a todo list app in React",
            "explain dark mode CSS variables",
            "how do I lock a mutex in Python",
            "what time complexity is quicksort",
            "how to search a file recursively in bash",
            "explain background tasks in FastAPI",
        )
        for prompt in coding_prompts:
            assert nt.handle(prompt).matched is False, f"NotesAndTimers hijacked: {prompt!r}"
            assert eng.is_instant_command(prompt) is False, f"is_instant_command hijacked: {prompt!r}"
            assert eng.handle(prompt).matched is False, f"InstantCommandEngine hijacked: {prompt!r}"
            assert rm.is_routine_command(prompt) is False, f"RoutineManager hijacked: {prompt!r}"
