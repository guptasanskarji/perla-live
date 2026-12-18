"""Regression tests for Option 6B: Consent-First Local Meeting Copilot."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.meetings import (
    MeetingCopilot,
    detect_meeting_app,
    extract_meeting_summary_local,
    summarize_meeting_transcript,
)
from perla.utils.notes_timers import NotesAndTimersManager


class TestMeetingAppDetectionAndConsent:
    def test_detect_meeting_app_never_auto_records(self, tmp_path: Path):
        assert detect_meeting_app("zoom.us", "Zoom Meeting") == "Zoom"
        assert detect_meeting_app("Google Chrome", "Meet - abc-defg-hij") == "Google Meet"
        assert detect_meeting_app("Microsoft Teams", "Daily Standup") == "Microsoft Teams"
        assert detect_meeting_app("Slack", "Slack Huddle - Core") == "Slack Huddle"
        assert detect_meeting_app("Visual Studio Code", "app.py") is None

        copilot = MeetingCopilot(meetings_dir=tmp_path / "meetings")
        suggestion = copilot.suggest_recording_if_meeting("Google Chrome", "Meet - xyz-123")
        assert suggestion is not None
        assert "meeting record karo" in suggestion
        # Strict Consent Rule: detection MUST NEVER start recording automatically
        assert copilot.is_recording is False
        assert list((tmp_path / "meetings").glob("*.md")) == []
        # Deduped per app so it doesn't nag repeatedly
        assert copilot.suggest_recording_if_meeting("Google Chrome", "Meet - xyz-123") is None


class TestMeetingCopilotLifecycleAndSummarization:
    def test_explicit_start_chunked_stt_markdown_and_todo_sync(self, tmp_path: Path):
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        chunks_seen = {"n": 0}
        scripted_lines = [
            "We decided to ship Perla v2 on Friday morning.",
            "Action item: Rahul will send the release checklist by tomorrow.",
            "Priya will update the onboarding docs before launch.",
        ]

        def fake_stt(audio: np.ndarray) -> str:
            idx = chunks_seen["n"]
            chunks_seen["n"] += 1
            return scripted_lines[idx] if idx < len(scripted_lines) else ""

        copilot = MeetingCopilot(
            meetings_dir=tmp_path / "meetings",
            transcriber=fake_stt,
            notes_timers=nt,
        )
        try:
            ref_dt = datetime(2026, 12, 18, 11, 0, 0)
            start_res = copilot.start_recording(
                title="Sprint Planning",
                start_audio_capture=False,
                now=ref_dt,
            )
            assert start_res.matched is True
            assert copilot.is_recording is True
            assert start_res.transcript_path is not None
            assert start_res.transcript_path.name == "2026-12-18-sprint-planning.md"

            # Silent audio chunk must be skipped (never triggers STT)
            silent = np.zeros(1600, dtype=np.float32)
            assert copilot.ingest_audio_chunk(silent) == ""
            assert chunks_seen["n"] == 0

            # Non-silent chunks get transcribed and written with timestamps
            tone = (0.05 * np.sin(np.linspace(0, 20, 1600))).astype(np.float32)
            for _ in range(3):
                assert copilot.ingest_audio_chunk(tone, timestamp=ref_dt) != ""

            stop_res, summary = copilot.stop_and_summarize()
            assert stop_res.matched is True
            assert copilot.is_recording is False
            assert summary is not None
            assert summary.source == "local"
            assert any("ship Perla v2" in d for d in summary.decisions)
            assert len(summary.action_items) >= 2
            assert any("release checklist" in a for a in summary.action_items)

            # Verify saved Markdown structure
            md = start_res.transcript_path.read_text(encoding="utf-8")
            assert "## Transcript" in md
            assert "## Summary" in md
            assert "## Decisions" in md
            assert "## Action Items" in md
            assert "- [ ] " in md

            # Sync extracted action items into NotesAndTimersManager todos
            add_res = copilot.add_latest_action_items_to_todos()
            assert add_res.matched is True
            assert nt.pending_todo_count() == len(summary.action_items)

            # Calling again does not duplicate existing todos
            add_res2 = copilot.add_latest_action_items_to_todos()
            assert "pehle se" in add_res2.message
            assert nt.pending_todo_count() == len(summary.action_items)
        finally:
            copilot.shutdown()
            nt.shutdown()

    def test_brain_llm_summarizer_and_local_fallback(self):
        lines = [
            "- [10:00:00] Agreed to migrate staging DB to Postgres 16.",
            "- [10:01:00] Aman will share the migration script by Friday.",
        ]

        class MockBrain:
            def get_provider_chain(self):
                return [SimpleNamespace(name="groq")]

            def respond(self, prompt, **kwargs):
                payload = {
                    "summary": "Team agreed to migrate staging DB to Postgres 16.",
                    "decisions": ["Migrate staging DB to Postgres 16"],
                    "action_items": ["Aman to share migration script by Friday"],
                }
                return SimpleNamespace(text=json.dumps(payload))

        summary, decisions, actions, source = summarize_meeting_transcript(lines, brain=MockBrain())
        assert source == "brain"
        assert "Postgres 16" in summary
        assert decisions == ["Migrate staging DB to Postgres 16"]
        assert actions == ["Aman to share migration script by Friday"]

        # Local fallback works offline when brain has no provider
        s_loc, d_loc, a_loc = extract_meeting_summary_local(lines)
        assert "Postgres 16" in s_loc
        assert len(d_loc) == 1
        assert len(a_loc) == 1

    def test_live_pty_meeting_voice_commands_and_config(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nlogging:\n  enabled: false\n"
            f"meetings:\n  enabled: true\n  dir: {tmp_path / 'mtgs'}\n  chunk_seconds: 15\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        assert cfg.meetings.enabled is True
        assert cfg.meetings.chunk_seconds == 15

        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.notes_timers = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        app.meetings.notes_timers = app.notes_timers
        # Avoid touching live mic hardware during unit test
        app.meetings._audio.start = lambda: "mock-audio"  # type: ignore[method-assign]
        app.meetings._audio.stop = lambda: None  # type: ignore[method-assign]

        try:
            assert app._handle_quick_command("meeting record karo") is True
            assert app.meetings.is_recording is True
            assert "start kar di" in app._speak_queue.get_nowait()

            app.meetings.append_transcript_line("Action item: Send Q4 deck to client by Friday.")
            assert app._handle_quick_command("meeting stop karo") is True
            assert app.meetings.is_recording is False
            assert "Meeting save ho gayi" in app._speak_queue.get_nowait()

            assert app._handle_quick_command("action items add karo") is True
            assert "add kar diye" in app._speak_queue.get_nowait()
            assert app.notes_timers.pending_todo_count() == 1
        finally:
            app.meetings.shutdown()
            app.notes_timers.shutdown()

    def test_macos_meeting_audio_helper_check_smoke(self):
        helper = Path(__file__).resolve().parent.parent / "ui" / "perla-meeting-audio"
        if sys.platform != "darwin" or os.environ.get("CI") or not helper.is_file():
            return
        proc = subprocess.run(
            [str(helper), "--check"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        # Either 0 (granted) or 2 (denied on headless CI) is valid structured JSON
        assert proc.returncode in (0, 2)
        payload = json.loads(proc.stdout.strip())
        assert "available" in payload and "permission" in payload
