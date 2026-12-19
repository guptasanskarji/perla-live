"""Regression tests for Option 6A: Respectful Proactive Companion."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

from perla.actions.calendar_sync import CalendarEvent
from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.proactive import (
    SILENT_PILL,
    SPEAK,
    SUPPRESS,
    ProactiveNotification,
    ProactiveScheduler,
    evaluate_proactive_gate,
    is_in_active_call,
)
from perla.utils.notes_timers import NotesAndTimersManager


class TestProactiveSilenceGates:
    def test_gate_suppresses_muted_and_silences_calls_dnd_focus_mic(self):
        # Normal clean state speaks aloud
        assert evaluate_proactive_gate(
            is_muted=False,
            mode="normal",
            dnd_active=False,
            active_app="Visual Studio Code",
            active_title="main.py",
            mic_busy=False,
        ) == SPEAK

        # Muted strictly suppresses
        assert evaluate_proactive_gate(is_muted=True, mode="normal") == SUPPRESS

        # Focus / Sleep mode -> quiet HUD pill only
        assert evaluate_proactive_gate(mode="focus") == SILENT_PILL
        assert evaluate_proactive_gate(mode="sleep") == SILENT_PILL

        # OS DND / Focus Assist -> quiet HUD pill only
        assert evaluate_proactive_gate(dnd_active=True) == SILENT_PILL

        # Active mic -> quiet HUD pill only
        assert evaluate_proactive_gate(mic_busy=True) == SILENT_PILL

        # Video/audio call apps and browser tabs -> quiet HUD pill only
        for app_name in ("zoom.us", "Microsoft Teams", "FaceTime", "Discord", "Webex"):
            assert is_in_active_call(active_app=app_name) is True
            assert evaluate_proactive_gate(active_app=app_name) == SILENT_PILL

        for win_title in ("Meet - abc-defg-hij", "Google Meet", "Slack Huddle - Engineering"):
            assert is_in_active_call(active_app="Google Chrome", active_title=win_title) is True
            assert (
                evaluate_proactive_gate(active_app="Google Chrome", active_title=win_title)
                == SILENT_PILL
            )


class TestProactiveSchedulerFeatures:
    def test_morning_briefing_composition_and_once_per_day_dedup(self, tmp_path: Path):
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        try:
            nt.add_todo("Review PR #42")
            nt.add_todo("Ship Perla Option 6A")
            nt.set_timer(1800, label="Standup prep")

            morning = datetime(2026, 12, 18, 8, 30, tzinfo=timezone.utc)
            gcal_events = [
                CalendarEvent(
                    uid="evt-1",
                    summary="Architecture Sync",
                    start=morning + timedelta(hours=2),
                    location="Google Meet",
                )
            ]

            delivered: list[ProactiveNotification] = []
            sched = ProactiveScheduler(
                morning_start_hour=7,
                state_path=tmp_path / "proactive_state.json",
                notes_timers=nt,
                on_notify=delivered.append,
                weather_fetcher=lambda city: (True, f"{city}: 24°C, Clear sky"),
                calendar_fetcher=lambda hrs, now: (True, gcal_events, ""),
                gate_context_fn=lambda: {"is_muted": False, "mode": "normal", "dnd_active": False},
                clock_fn=lambda: morning,
            )

            # Before morning_start_hour -> skipped
            early = datetime(2026, 12, 18, 6, 15, tzinfo=timezone.utc)
            assert sched.trigger_morning_briefing(force=False, now=early) is None

            # At 8:30 AM -> fires once with weather + todos + alarms + Google Calendar
            note = sched.record_user_activity(now=morning)
            assert note is not None
            assert note.kind == "morning_briefing"
            assert note.delivery == SPEAK
            assert "24°C" in note.message
            assert "Review PR #42" in note.message
            assert "Standup prep" in note.message
            assert "Architecture Sync" in note.message

            # Second call same day -> deduped
            assert sched.record_user_activity(now=morning + timedelta(hours=1)) is None
            assert len(delivered) == 1

            # Next day -> eligible again
            next_day = datetime(2026, 12, 19, 8, 0, tzinfo=timezone.utc)
            note2 = sched.record_user_activity(now=next_day)
            assert note2 is not None
            assert len(delivered) == 2
        finally:
            nt.shutdown()

    def test_pre_meeting_5min_nudge_google_calendar_and_local_alarm_dedup(self, tmp_path: Path):
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        try:
            # Local reminder due in 4.5 minutes
            nt.set_timer(270, label="Deploy release")
            ref_now = datetime(2026, 12, 18, 10, 55, tzinfo=timezone.utc)
            cal_event = CalendarEvent(
                uid="gcal-standup-1",
                summary="Engineering Standup",
                start=ref_now + timedelta(minutes=5),
            )

            delivered: list[ProactiveNotification] = []
            sched = ProactiveScheduler(
                pre_meeting_minutes=5,
                state_path=tmp_path / "proactive_state.json",
                notes_timers=nt,
                on_notify=delivered.append,
                calendar_fetcher=lambda hrs, now: (True, [cal_event], ""),
                gate_context_fn=lambda: {
                    "is_muted": False,
                    "mode": "normal",
                    "dnd_active": False,
                    "active_app": "Zoom",  # In a call -> must degrade to silent_pill!
                },
                clock_fn=lambda: ref_now,
            )

            emitted = sched.check_pre_meeting_nudges(now=ref_now)
            assert len(emitted) == 2
            texts = " ".join(n.message for n in emitted)
            assert "Deploy release" in texts
            assert "Engineering Standup" in texts
            assert all(n.delivery == SILENT_PILL for n in emitted)

            # Re-running tick must NOT duplicate nudges
            assert sched.check_pre_meeting_nudges(now=ref_now + timedelta(seconds=30)) == []

            # Dedup survives restart (persisted in proactive_state.json)
            sched2 = ProactiveScheduler(
                pre_meeting_minutes=5,
                state_path=tmp_path / "proactive_state.json",
                notes_timers=nt,
                calendar_fetcher=lambda hrs, now: (True, [cal_event], ""),
                gate_context_fn=lambda: {"is_muted": False, "mode": "normal"},
                clock_fn=lambda: ref_now,
            )
            assert sched2.check_pre_meeting_nudges(now=ref_now) == []
        finally:
            nt.shutdown()

    def test_deep_work_break_coach_and_cooldown(self, tmp_path: Path):
        t0 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        delivered: list[ProactiveNotification] = []
        sched = ProactiveScheduler(
            morning_briefing=False,
            break_interval_minutes=90,
            state_path=tmp_path / "proactive_state.json",
            on_notify=delivered.append,
            calendar_fetcher=lambda hrs, now: (True, [], ""),
            gate_context_fn=lambda: {"is_muted": False, "mode": "normal", "dnd_active": False},
            clock_fn=lambda: t0,
        )

        # Simulate active user work every 15 minutes during the stretch
        for m in (0, 15, 30, 45, 60):
            sched.record_user_activity(now=t0 + timedelta(minutes=m))

        # At 60 minutes -> too early
        assert sched.check_break_coach(now=t0 + timedelta(minutes=60)) is None

        for m in (75, 85):
            sched.record_user_activity(now=t0 + timedelta(minutes=m))

        # At 91 minutes (user active 6 min ago) -> fires once
        note = sched.check_break_coach(now=t0 + timedelta(minutes=91))
        assert note is not None
        assert note.kind == "break_coach"
        assert note.delivery == SPEAK

        for m in (105, 118):
            sched.record_user_activity(now=t0 + timedelta(minutes=m))

        # At 120 minutes (only 29 min since last nudge) -> cooldown prevents spam
        assert sched.check_break_coach(now=t0 + timedelta(minutes=120)) is None

        for m in (135, 150, 165, 180):
            sched.record_user_activity(now=t0 + timedelta(minutes=m))

        # At 185 minutes (94 min after last nudge, user still active) -> fires again
        note2 = sched.check_break_coach(now=t0 + timedelta(minutes=185))
        assert note2 is not None

    def test_follow_ups_persistence_delivery_and_voice_routing(self, tmp_path: Path):
        ref_now = datetime(2026, 12, 18, 14, 0, tzinfo=timezone.utc)
        state_file = tmp_path / "proactive_state.json"
        delivered: list[ProactiveNotification] = []
        sched = ProactiveScheduler(
            state_path=state_file,
            on_notify=delivered.append,
            weather_fetcher=lambda city: (True, "Delhi: 22°C"),
            calendar_fetcher=lambda hrs, now: (True, [], ""),
            gate_context_fn=lambda: {"is_muted": False, "mode": "normal"},
            clock_fn=lambda: ref_now,
        )

        # Voice command: morning briefing
        mb = sched.handle_voice_command("aaj ka plan batao", now=ref_now)
        assert mb.matched is True
        assert mb.action == "morning_briefing"
        assert "Delhi: 22°C" in mb.message

        # Voice command: shaam ko yaad dilana ...
        fu = sched.handle_voice_command("shaam ko yaad dilana mom ko call karna", now=ref_now)
        assert fu.matched is True
        assert fu.action == "follow_up"
        assert "mom ko call karna" in fu.message

        # Exact clock time must NOT be hijacked (left to NotesAndTimersManager)
        clock_res = sched.handle_voice_command("shaam ko 6 baje yaad dilana gym jana", now=ref_now)
        assert clock_res.matched is False

        # Persisted on disk
        raw = json.loads(state_file.read_text(encoding="utf-8"))
        assert len(raw["follow_ups"]) == 1
        assert raw["follow_ups"][0]["text"] == "mom ko call karna"

        # Not due at 17:00
        assert sched.check_follow_ups(now=datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc)) == []

        # Delivered once at 18:05
        fired = sched.check_follow_ups(now=datetime(2026, 12, 18, 18, 5, tzinfo=timezone.utc))
        assert len(fired) == 1
        assert "mom ko call karna" in fired[0].message

        # Never repeated after delivery
        assert sched.check_follow_ups(now=datetime(2026, 12, 18, 18, 10, tzinfo=timezone.utc)) == []

        # Background thread start/stop clean lifecycle
        sched.start()
        assert sched.is_running is True
        sched.stop()
        assert sched.is_running is False

    def test_live_pty_proactive_config_and_voice_commands(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nlogging:\n  enabled: false\n"
            "proactive:\n  enabled: true\n  morning_start_hour: 7\n  pre_meeting_minutes: 5\n"
            "  break_interval_minutes: 90\n  tick_seconds: 30\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        assert cfg.proactive.enabled is True
        assert cfg.proactive.pre_meeting_minutes == 5
        assert cfg.proactive.break_interval_minutes == 90

        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.proactive.state_path = tmp_path / "p_state.json"
        app.proactive._weather_fetcher = lambda city: (True, f"{city}: 26°C")
        app.proactive._calendar_fetcher = lambda hrs, now: (True, [], "")

        assert app._handle_quick_command("morning briefing") is True
        msg = app._speak_queue.get_nowait()
        assert "26°C" in msg

        assert app._handle_quick_command("follow up later send invoice") is True
        fu_msg = app._speak_queue.get_nowait()
        assert "send invoice" in fu_msg

    def test_morning_briefing_important_gmail_filter_and_integration(self, tmp_path: Path):
        from perla.proactive.scheduler import (
            _parse_and_filter_important_gmail,
            fetch_important_gmail_summary,
        )

        # 1. Missing/unconfigured MCP config returns "" immediately (zero subprocesses)
        assert fetch_important_gmail_summary(tmp_path / "missing_mcp.json") == ""

        # 2. Metadata filter keeps real alerts/statements/personal mails and drops promos/digests
        sample_meta = (
            "Message ID: aaa111\n"
            "Subject: New Developer Job Matches\n"
            "From: JobBoard <noreply@builtin.com>\n"
            "List-Unsubscribe: <https://example.com/unsub>\n"
            "---\n"
            "Message ID: bbb222\n"
            "Subject: [acme/tracker] Run failed: Nightly CI\n"
            "From: Dev Bot <notifications@github.com>\n"
            "---\n"
            "Message ID: ccc333\n"
            "Subject: Monthly Holding Statement\n"
            "From: Broker <noreply@broker.example>\n"
            "---\n"
            "Message ID: ddd444\n"
            "Subject: Get funds instantly in one simple step!\n"
            "From: Bank Promo <services@custcomm.bank.example>\n"
            "List-Unsubscribe: <https://bank.example/unsub>\n"
        )
        items = _parse_and_filter_important_gmail(sample_meta, max_items=3)
        assert items == [
            ("GitHub", "[acme/tracker] Run failed: Nightly CI"),
            ("Broker", "Monthly Holding Statement"),
        ]

        # 3. Morning Briefing includes important mail summary when callback returns one
        sched = ProactiveScheduler(
            state_path=tmp_path / "mail_briefing_state.json",
            weather_fetcher=lambda city: (True, f"{city}: 24°C"),
            calendar_fetcher=lambda hrs, now: (True, [], ""),
            mcp_mail_summary_fn=lambda: "Important mails: GitHub: Nightly CI failed.",
        )
        briefing = sched.build_morning_briefing(
            now=datetime(2026, 12, 20, 8, 30, tzinfo=timezone.utc)
        )
        assert "Good morning!" in briefing
        assert "Important mails: GitHub: Nightly CI failed." in briefing
