"""Regression tests for Option 5: Built-in MCP stdio client + Hybrid Hinglish-English Semantic Memory."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock

from perla.actions.calendar_sync import (
    clear_calendar_cache,
    fetch_upcoming_google_calendar_events,
    format_calendar_events_speech,
    is_calendar_query,
    parse_ics_events,
)
from perla.brain.session import build_system_prompt
from perla.brain.tools import BrainToolRegistry
from perla.config import load_config
from perla.live_pty import PerlaLivePTY
from perla.mcp import (
    MCPManager,
    SafetyGate,
    classify_mcp_tool,
    expand_mcp_presets,
    list_mcp_presets,
    setup_mcp_config,
)
from perla.memory import (
    PersonalMemoryManager,
    reciprocal_rank_fusion,
)
from perla.utils.logging_manager import redact_secrets
from perla.utils.notes_timers import NotesAndTimersManager

_MOCK_MCP_SERVER_SCRIPT = dedent(
    """
    import json
    import sys

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "mock-calendar", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "list_events",
                            "description": "List today's calendar events",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"date": {"type": "string"}},
                            },
                        },
                        {
                            "name": "delete_event",
                            "description": "Delete a calendar event permanently",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"event_id": {"type": "string"}},
                                "required": ["event_id"],
                            },
                        },
                        {
                            "name": "send_invite",
                            "description": "Send a calendar invite email",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"to": {"type": "string"}},
                            },
                        },
                    ]
                },
            })
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "list_events":
                date_val = args.get("date", "today")
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": f"Events for {date_val}: 11:00 Product Sync"}
                        ]
                    },
                })
            elif name == "delete_event":
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": f"Deleted event {args.get('event_id')}"}
                        ]
                    },
                })
            else:
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                })
    """
).strip()


class TestMCPSafetyAndStdioClient:
    def test_safety_gate_read_vs_write_classification(self):
        for read_tool in ("list_events", "get_note", "search_issues", "read_file", "find_notes", "fetch_url"):
            dec = classify_mcp_tool("cal", read_tool)
            assert dec.allowed is True
            assert dec.requires_confirmation is False
            assert dec.risk_level == "read"

        for write_tool in ("send_email", "delete_event", "remove_file", "create_issue", "update_note", "write_file", "post_message"):
            dec = classify_mcp_tool("cal", write_tool)
            assert dec.allowed is False
            assert dec.requires_confirmation is True
            assert dec.risk_level == "write"

        # Unknown tool fails closed unless allowlisted
        unknown_dec = classify_mcp_tool("cal", "mystery_action")
        assert unknown_dec.allowed is False
        assert unknown_dec.requires_confirmation is True

        # Explicit allowlist unlocks specific write tool
        gate = SafetyGate(allowlist=["cal/delete_event"])
        assert gate.check("cal", "delete_event").allowed is True
        assert gate.check("cal", "send_email").allowed is False

    def test_real_mock_mcp_stdio_subprocess_roundtrip_and_brain_tools(self, tmp_path: Path):
        server_script = tmp_path / "mock_mcp_server.py"
        server_script.write_text(_MOCK_MCP_SERVER_SCRIPT, encoding="utf-8")

        mcp_cfg = tmp_path / "mcp_servers.json"
        mcp_cfg.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "calendar": {
                            "command": sys.executable,
                            "args": [str(server_script)],
                            "env": {},
                            "disabled": False,
                        },
                        "disabled_srv": {
                            "command": sys.executable,
                            "args": ["-c", "import sys; sys.exit(1)"],
                            "disabled": True,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        mgr = MCPManager(config_path=mcp_cfg)
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        try:
            assert len(mgr.enabled_servers()) == 1
            schemas = mgr.get_openai_tool_schemas()
            tool_names = [s["function"]["name"] for s in schemas]
            assert "mcp__calendar__list_events" in tool_names
            assert "mcp__calendar__delete_event" in tool_names
            assert "mcp__calendar__send_invite" in tool_names

            # Hands-free read tool executes over live JSON-RPC 2.0 stdio
            read_out = mgr.call_openai_tool("mcp__calendar__list_events", {"date": "2026-12-18"})
            assert "11:00 Product Sync" in read_out
            assert "2026-12-18" in read_out

            # Write tool refused by SafetyGate write-lock without explicit confirmation
            blocked = mgr.call_openai_tool("mcp__calendar__delete_event", {"event_id": "evt-42"})
            assert "Write-lock active" in blocked
            assert "Deleted event" not in blocked

            # Explicit confirmation allows execution
            confirmed_out = mgr.call_openai_tool(
                "mcp__calendar__delete_event",
                {"event_id": "evt-42"},
                confirmed=True,
            )
            assert "Deleted event evt-42" in confirmed_out

            # BrainToolRegistry exposes MCP tools and enforces write-locks automatically
            registry = BrainToolRegistry(
                memory=PersonalMemoryManager(tmp_path / "mem"),
                notes_timers=nt,
                mcp_manager=mgr,
            )
            reg_names = [s["function"]["name"] for s in registry.schemas()]
            assert "mcp__calendar__list_events" in reg_names
            assert "11:00 Product Sync" in registry.execute("mcp__calendar__list_events", {"date": "today"})
            assert "Write-lock active" in registry.execute("mcp__calendar__send_invite", {"to": "a@b.com"})
        finally:
            nt.shutdown()
            mgr.close()

        # Verify subprocess terminated cleanly
        assert mgr._clients == {}

    def test_setup_mcp_config_and_doctor_cli_preserves_existing_servers(self, tmp_path: Path):
        cfg_file = tmp_path / "mcp_servers.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "custom_local": {
                            "command": "python3",
                            "args": ["my_server.py"],
                            "disabled": False,
                        },
                        "github": {
                            "command": "custom-gh-mcp",
                            "args": [],
                            "disabled": False,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        assert "duckduckgo" in list_mcp_presets()
        assert "obsidian" in list_mcp_presets()

        ok, target, msg = setup_mcp_config(["github", "duckduckgo", "obsidian"], config_path=cfg_file)
        assert ok is True
        assert target == cfg_file
        assert "Preserved existing: github" in msg

        loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
        servers = loaded["mcpServers"]
        # Existing entries untouched
        assert servers["custom_local"]["command"] == "python3"
        assert servers["github"]["command"] == "custom-gh-mcp"
        # New presets added
        assert "duckduckgo" in servers
        assert "obsidian" in servers

        # Unknown preset fails gracefully
        bad_ok, _, bad_msg = setup_mcp_config(["nonexistent-server"], config_path=cfg_file)
        assert bad_ok is False
        assert "Unknown MCP preset" in bad_msg

        # Test doctor CLI `--setup-mcp` in tmp_path
        cli_target = tmp_path / "doctor_mcp.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "perla.doctor",
                "--setup-mcp",
                "duckduckgo",
                "google-calendar",
                "--mcp-config",
                str(cli_target),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert cli_target.is_file()
        cli_data = json.loads(cli_target.read_text(encoding="utf-8"))
        assert "duckduckgo" in cli_data["mcpServers"]
        assert "google-calendar" in cli_data["mcpServers"]

    def test_google_and_mac_preset_groups_expand_cleanly(self, tmp_path: Path):
        expanded, unknown = expand_mcp_presets(["google", "mac"])
        assert unknown == []
        assert expanded == [
            "google-calendar",
            "gmail",
            "google-drive",
            "apple-calendar",
            "apple-reminders",
            "apple-notes",
            "apple-mail",
        ]

        cfg_file = tmp_path / "google_mac_mcp.json"
        ok, _, msg = setup_mcp_config(["google", "mac"], config_path=cfg_file)
        assert ok is True
        assert "Added:" in msg
        loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
        for key in expanded:
            assert key in loaded["mcpServers"]
            assert loaded["mcpServers"][key]["disabled"] is True


class TestGoogleCalendarSync:
    def test_ics_parser_upcoming_filter_redaction_and_voice_commands(self, tmp_path: Path, monkeypatch):
        clear_calendar_cache()
        sample_ics = (
            "BEGIN:VCALENDAR\r\n"
            "VERSION:2.0\r\n"
            "BEGIN:VEVENT\r\n"
            "UID:evt-utc-1\r\n"
            "SUMMARY:Design Review\\, Q4\r\n"
            "DTSTART:20261218T100000Z\r\n"
            "DTEND:20261218T103000Z\r\n"
            "LOCATION:Google Meet\r\n"
            "END:VEVENT\r\n"
            "BEGIN:VEVENT\r\n"
            "UID:evt-allday-1\r\n"
            "SUMMARY:Release Day\r\n"
            "DTSTART;VALUE=DATE:20261218\r\n"
            "END:VEVENT\r\n"
            "BEGIN:VEVENT\r\n"
            "UID:evt-cancelled\r\n"
            "SUMMARY:Cancelled Sync\r\n"
            "DTSTART:20261218T110000Z\r\n"
            "STATUS:CANCELLED\r\n"
            "END:VEVENT\r\n"
            "BEGIN:VEVENT\r\n"
            "UID:evt-far-future\r\n"
            "SUMMARY:Next Month Planning\r\n"
            "DTSTART:20270120T100000Z\r\n"
            "END:VEVENT\r\n"
            "END:VCALENDAR\r\n"
        )

        ref_now = datetime(2026, 12, 18, 9, 30, tzinfo=timezone.utc)
        parsed = parse_ics_events(sample_ics, local_tz=timezone.utc)
        summaries = [e.summary for e in parsed]
        assert "Design Review, Q4" in summaries
        assert "Release Day" in summaries
        assert "Cancelled Sync" not in summaries

        # Private ICS URL resolved from secrets.env (never config.yaml)
        secrets_file = tmp_path / "secrets.env"
        fake_url = "https://calendar.google.com/calendar/ical/user%40gmail.com/private-abc123SecretToken99/basic.ics"
        secrets_file.write_text(f"GOOGLE_CALENDAR_ICS_URL={fake_url}\n", encoding="utf-8")

        ok, upcoming, err = fetch_upcoming_google_calendar_events(
            hours_ahead=12.0,
            now=ref_now,
            secrets_path=secrets_file,
            environ={},
            fetcher=lambda url, timeout: sample_ics,
        )
        assert ok is True
        assert err == ""
        up_titles = [e.summary for e in upcoming]
        assert "Design Review, Q4" in up_titles
        assert "Release Day" in up_titles
        assert "Next Month Planning" not in up_titles

        speech = format_calendar_events_speech(upcoming)
        assert "Design Review, Q4" in speech
        assert "Release Day" in speech

        # Secret redaction scrubs private ICS token & env key
        redacted_url = redact_secrets(f"Failed fetching {fake_url}")
        assert "abc123SecretToken99" not in redacted_url
        assert "private-[REDACTED]" in redacted_url

        # Voice command recognition & Brain tool
        assert is_calendar_query("aaj ki meetings batao") is True
        assert is_calendar_query("google calendar check karo") is True
        assert is_calendar_query("today's meetings") is True
        assert is_calendar_query("how does Python asyncio work") is False

        monkeypatch.setattr(
            "perla.live_pty.fetch_upcoming_google_calendar_events",
            lambda **kwargs: (True, upcoming, ""),
        )
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nlogging:\n  enabled: false\n", encoding="utf-8")
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        assert app._handle_quick_command("aaj ki meetings batao") is True
        spoken = app._speak_queue.get_nowait()
        assert "Design Review, Q4" in spoken

        # Brain tool registry exposes list_google_calendar_events
        nt = NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json")
        try:
            reg = BrainToolRegistry(memory=PersonalMemoryManager(tmp_path / "m"), notes_timers=nt)
            assert any(s["function"]["name"] == "list_google_calendar_events" for s in reg.schemas())
        finally:
            nt.shutdown()


class TestHybridSemanticMemoryAndUserProfile:
    def test_user_md_empty_template_ignored_and_filled_auto_injected(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "memory")
        mem.remember("My favorite editor is Neovim")

        # Untouched default template USER.md must yield empty profile summary
        assert mem.get_user_profile_summary() == ""
        assert "[Perla User:" not in mem.format_memory_context("Neovim setup")

        # Partially filled template with blank fields ignores empty keys
        mem.user_path.write_text(
            "# Perla User Profile\n"
            "- **Name**:\n"
            "- **Preferred Language**: Hinglish / English\n"
            "- **Primary Tools**:\n",
            encoding="utf-8",
        )
        assert mem.get_user_profile_summary() == ""

        # Filled USER.md auto-injects into both format_memory_context() and build_system_prompt()
        mem.user_path.write_text(
            "# Perla User Profile\n"
            "- **Name**: Rewati\n"
            "- **Role**: AI Engineer\n"
            "- **Primary Tools**:\n",
            encoding="utf-8",
        )
        summary = mem.get_user_profile_summary(max_chars=200)
        assert "Name: Rewati" in summary
        assert "Role: AI Engineer" in summary
        assert "Primary Tools" not in summary

        ctx = mem.format_memory_context("How do I configure Neovim?")
        assert "[Perla User: Name: Rewati | Role: AI Engineer]" in ctx
        assert "[Perla Memory: My favorite editor is Neovim]" in ctx

        sys_prompt = build_system_prompt(user_query="Neovim", memory=mem)
        assert "Name: Rewati" in sys_prompt
        assert "Neovim" in sys_prompt

    def test_cross_lingual_hinglish_english_rrf_semantic_recall(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "memory")
        res = mem.handle("Yaad rakhna mujhe subah 10 baje se pehle meetings pasand nahi")
        assert res.matched is True and res.action == "remember"
        mem.handle("remember that I deploy containers on Fly.io in Singapore")
        mem.handle("remember that I prefer dark mode in VS Code")

        # Verify memory_vectors persisted in SQLite
        with sqlite3.connect(str(mem.db_path)) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0]
        assert cnt == 3

        # Cross-lingual English query with ZERO lexical token overlap with "subah 10 baje se pehle meetings pasand nahi"
        hits = mem.search_facts("Schedule a 9am call", limit=3)
        assert len(hits) >= 1
        assert "subah 10 baje se pehle meetings pasand nahi" in hits[0].fact

        # Relevant context also surfaces it cleanly
        ctx = mem.relevant_context("Schedule a 9am call")
        assert "subah 10 baje se pehle meetings pasand nahi" in ctx

        # Unrelated query still produces zero false-positive noise
        assert mem.relevant_context("What is the capital of Japan?") == ""

        # Direct RRF formula verification
        fused = reciprocal_rank_fusion([10, 20], [20, 30], k=60, limit=3)
        # Doc 20 appears in both lists so must rank #1
        assert fused[0][0] == 20

    def test_distill_daily_summary_blocks_secrets(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "memory")
        turns = [
            {"role": "user", "content": "I prefer concise Hinglish replies during coding"},
            {"role": "user", "content": "My password is superSecretPassword123"},
            {"role": "user", "content": "Here is my API key sk-1234567890abcdef1234"},
            {"role": "user", "content": "Bot token 123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789"},
            {"role": "assistant", "content": "Got it!"},
        ]
        out = mem.distill_daily_summary(turns, save_to_daily=True, save_facts=True)
        assert out["skipped_secrets"] == 3
        assert len(out["bullets"]) == 1
        assert "concise Hinglish" in out["summary"]
        assert "superSecretPassword123" not in out["summary"]
        assert "sk-1234567890" not in out["summary"]
        assert Path(out["daily_path"]).is_file()
        daily_txt = Path(out["daily_path"]).read_text(encoding="utf-8")
        assert "concise Hinglish" in daily_txt
        assert "superSecretPassword123" not in daily_txt
        assert len(out["saved_facts"]) == 1
