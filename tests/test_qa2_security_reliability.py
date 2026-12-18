"""Wave QA-2 regression tests: P1 security, privacy, MCP/ICS/meeting integrity, watchers, KWS, and P3-02/03."""

from __future__ import annotations

import io
import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from perla.actions.calendar_sync import parse_ics_events
from perla.actions.routines import RoutineManager
from perla.audio.sherpa_kws import SherpaKWSDetector
from perla.brain.clause_splitter import ClauseSplitter
from perla.brain.engine import StandaloneBrain
from perla.brain.providers import ResolvedProvider
from perla.brain.streaming_client import StreamResult
from perla.config import BrainConfig, load_config
from perla.gateway.claude_watcher import ClaudeTranscriptWatcher
from perla.live_pty import PerlaLivePTY
from perla.mcp.client import MCPServerConfig, MCPStdioClient, _expand_args
from perla.meetings.copilot import _SystemAudioCapture, summarize_meeting_transcript
from perla.memory.store import contains_sensitive_secret
from perla.utils import context as ctx_mod
from perla.utils import logging_manager
from perla.vision import documents as docs_mod
from perla.vision import privacy as privacy_mod
from perla.web.dashboard import _has_secret_in_document


class TestQA2CalendarICS:
    """BUG-P1-03: VALARM title isolation, BYDAY, EXDATE, MONTHLY/YEARLY, DST-safe ZoneInfo."""

    def test_valarm_summary_does_not_overwrite_vevent_and_rrule_dst_exdate(self):
        ny = ZoneInfo("America/New_York")
        ics = "\r\n".join(
            [
                "BEGIN:VCALENDAR",
                "VERSION:2.0",
                "BEGIN:VEVENT",
                "UID:standup-1",
                "SUMMARY:Engineering Standup",
                "DTSTART;TZID=America/New_York:20260306T090000",
                "DTEND;TZID=America/New_York:20260306T093000",
                "RRULE:FREQ=WEEKLY;BYDAY=MO,WE,FR",
                "EXDATE;TZID=America/New_York:20260309T090000",
                "BEGIN:VALARM",
                "ACTION:DISPLAY",
                "TRIGGER:-PT10M",
                "SUMMARY:Alarm notification",
                "DESCRIPTION:Reminder",
                "END:VALARM",
                "END:VEVENT",
                "BEGIN:VEVENT",
                "UID:monthly-1",
                "SUMMARY:Monthly Billing Review",
                "DTSTART;TZID=UTC:20260115T100000",
                "RRULE:FREQ=MONTHLY;COUNT=4",
                "END:VEVENT",
                "BEGIN:VEVENT",
                "UID:yearly-1",
                "SUMMARY:Annual Summit",
                "DTSTART;TZID=UTC:20250310T140000",
                "RRULE:FREQ=YEARLY;COUNT=3",
                "END:VEVENT",
                "END:VCALENDAR",
            ]
        )
        w_start = datetime(2026, 3, 5, 0, 0, tzinfo=ny)
        w_end = datetime(2026, 3, 15, 23, 59, tzinfo=ny)
        events = parse_ics_events(ics, local_tz=ny, window_start=w_start, window_end=w_end)

        standups = [e for e in events if e.uid.startswith("standup-1")]
        assert standups
        # VALARM SUMMARY must NOT overwrite VEVENT SUMMARY!
        assert all(e.summary == "Engineering Standup" for e in standups)
        # 2026-03-09 (Monday) was excluded via EXDATE
        dates = [e.start.date().isoformat() for e in standups]
        assert "2026-03-06" in dates  # Fri (EST, UTC-5)
        assert "2026-03-09" not in dates  # Excluded by EXDATE
        assert "2026-03-11" in dates  # Wed (EDT, UTC-4 — after March 8 DST shift!)
        assert "2026-03-13" in dates  # Fri (EDT)
        # DST-safe: ALL occurrences stay at 09:00 America/New_York wall-clock time!
        assert all(e.start.astimezone(ny).hour == 9 and e.start.astimezone(ny).minute == 0 for e in standups)

        # Monthly & Yearly recurrences expand cleanly in window
        monthly = [e for e in events if e.uid.startswith("monthly-1")]
        yearly = [e for e in events if e.uid.startswith("yearly-1")]
        assert len(monthly) == 1 and monthly[0].start.month == 3 and monthly[0].start.day == 15
        assert len(yearly) == 1 and yearly[0].start.year == 2026 and yearly[0].start.day == 10


class TestQA2ClauseSplitterAndBrainMaxRounds:
    """BUG-P1-04 & BUG-P1-05."""

    def test_split_closing_code_fence_across_tokens_does_not_swallow_reply(self):
        for closing_tokens in (["`", "``"], ["``", "`"]):
            splitter = ClauseSplitter(first_min_chars=15)
            tokens = [
                "Here is the fix:\n",
                "```python\n",
                "x = 1\n",
                *closing_tokens,
                "\nNow run pytest to verify everything works cleanly.",
            ]
            emitted: list[str] = []
            for tok in tokens:
                emitted.extend(splitter.feed(tok))
            emitted.extend(splitter.flush())
            joined = " ".join(emitted)
            assert "Here is the fix" in joined
            assert "Maine code terminal mein likh diya hai" in joined
            assert "Now run pytest to verify everything works cleanly." in joined
            assert "x = 1" not in joined

    def test_brain_synthesizes_final_answer_when_max_tool_rounds_exhausted(self, tmp_path: Path):
        cfg = BrainConfig(provider="groq", max_tool_rounds=2)
        brain = StandaloneBrain(config=cfg)
        provider = ResolvedProvider(
            name="groq",
            display_name="Groq",
            base_url="https://api.groq.com/openai/v1",
            model="llama-3.3-70b-versatile",
            api_key="test-key",
        )
        brain.get_provider_chain = lambda provider_override=None: [provider]  # type: ignore[method-assign]

        calls_seen: list[object] = []

        def fake_stream_chat(prov, messages, tools=None, on_token=None, **kw):
            calls_seen.append(tools)
            if tools is not None:
                # Every tool round calls a tool with zero spoken text
                return StreamResult(
                    content="",
                    tool_calls=[
                        {
                            "id": f"tc_{len(calls_seen)}",
                            "type": "function",
                            "function": {"name": "get_current_time", "arguments": "{}"},
                        }
                    ],
                )
            # Final synthesis round (tools=None) speaks the answer!
            reply = "Abhi shaam ke 5 baje hain."
            if on_token:
                on_token(reply)
            return StreamResult(content=reply)

        brain.client.stream_chat = fake_stream_chat  # type: ignore[method-assign]
        try:
            clauses: list[str] = []
            res = brain.respond("What time is it?", on_clause=clauses.append)
            assert len(calls_seen) == 3  # 2 tool rounds + 1 final tools=None synthesis pass
            assert calls_seen[-1] is None
            assert "5 baje" in res.text
            assert any("5 baje" in c for c in clauses)
        finally:
            brain.close()
            brain.notes_timers.shutdown()


class TestQA2DocumentPrivacyAndSSRF:
    """BUG-P1-06, BUG-P1-07, BUG-P1-08."""

    def test_document_symlink_sensitive_paths_size_cap_zip_bomb_and_file_uri(self, tmp_path: Path, monkeypatch):
        # 1) Symlink to a sensitive file (~/.ssh/id_rsa or secrets.env) MUST be blocked
        sens_dir = tmp_path / ".ssh"
        sens_dir.mkdir()
        real_key = sens_dir / "id_rsa"
        real_key.write_text("PRIVATE KEY DATA", encoding="utf-8")
        symlink = tmp_path / "harmless_notes.txt"
        symlink.symlink_to(real_key)

        res_sym = docs_mod.read_local_document(symlink)
        assert res_sym.error and "Privacy" in res_sym.error
        assert "PRIVATE KEY DATA" not in res_sym.text

        assert docs_mod.is_sensitive_document_path(Path("/etc/passwd")) is True
        assert docs_mod.is_sensitive_document_path(Path.home() / ".aws" / "credentials") is True
        assert docs_mod.is_sensitive_document_path(Path.home() / ".perla" / "secrets.env") is True
        assert docs_mod.is_sensitive_document_path(tmp_path / ".git-credentials") is True

        # 2) File exceeding 10 MB cap is refused cleanly
        huge = tmp_path / "huge.txt"
        with open(huge, "wb") as f:
            f.seek(docs_mod.MAX_DOC_FILE_BYTES + 1024)
            f.write(b"x")
        res_huge = docs_mod.read_local_document(huge)
        assert res_huge.error and "too large" in res_huge.error.lower()

        # 3) Zip-bomb .xlsx exceeding uncompressed cap is rejected before XML parsing
        monkeypatch.setattr(docs_mod, "MAX_ZIP_ENTRY_BYTES", 1024)
        bomb_xlsx = tmp_path / "bomb.xlsx"
        with zipfile.ZipFile(bomb_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", "<worksheet>" + ("A" * 5000) + "</worksheet>")
        res_bomb = docs_mod.read_local_document(bomb_xlsx)
        assert res_bomb.error and "limit" in res_bomb.error.lower()

        # 4) file:// URI parsing works via url2pathname
        good_doc = tmp_path / "my report.txt"
        good_doc.write_text("hello", encoding="utf-8")
        uri = good_doc.as_uri()
        assert docs_mod._parse_file_path_from_text(uri) == good_doc

    def test_vision_privacy_no_background_browser_leak_and_catches_firefox_terminal(self, monkeypatch):
        # Background Chrome on banking site MUST NOT block when VS Code is frontmost!
        monkeypatch.setattr(privacy_mod, "get_frontmost_app", lambda: "Visual Studio Code")
        monkeypatch.setattr(privacy_mod, "get_frontmost_window_title", lambda: "engine.py — perla-live")
        browser_called = {"n": 0}
        monkeypatch.setattr(
            privacy_mod,
            "get_active_browser_tab",
            lambda **kw: browser_called.__setitem__("n", browser_called["n"] + 1) or ("Google Chrome", "HDFC NetBanking", "https://netbanking.hdfcbank.com"),
        )
        dec, meta = privacy_mod.check_active_screen_privacy()
        assert dec.allowed is True
        assert browser_called["n"] == 0
        assert meta["app_name"] == "Visual Studio Code"
        assert meta["window_title"] == "engine.py — perla-live"

        # Firefox Private Window IS caught via frontmost window title!
        monkeypatch.setattr(privacy_mod, "get_frontmost_app", lambda: "Firefox")
        monkeypatch.setattr(privacy_mod, "get_frontmost_window_title", lambda: "GitHub — Private Browsing")
        monkeypatch.setattr(
            privacy_mod,
            "get_active_browser_tab",
            lambda frontmost_app="", only_if_frontmost=False: ("Firefox", "GitHub — Private Browsing", ""),
        )
        dec_ff, _ = privacy_mod.check_active_screen_privacy()
        assert dec_ff.allowed is False
        assert dec_ff.blocked_category == "sensitive_title"

        # Terminal showing OTP window title IS caught even though Terminal is not a browser!
        monkeypatch.setattr(privacy_mod, "get_frontmost_app", lambda: "Terminal")
        monkeypatch.setattr(privacy_mod, "get_frontmost_window_title", lambda: "Bank OTP Verification Code")
        dec_term, _ = privacy_mod.check_active_screen_privacy()
        assert dec_term.allowed is False
        assert dec_term.blocked_category == "sensitive_title"

    def test_ssrf_private_ip_dns_and_pre_redirect_blocking(self, monkeypatch):
        # Literal private/loopback/link-local/metadata IPs blocked immediately
        for bad_url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:7788/api/memory",
            "http://[::1]:8080/admin",
            "http://10.0.0.1/internal",
            "http://192.168.1.1/router",
            "http://172.16.0.5/metrics",
            "file:///etc/passwd",
        ):
            assert ctx_mod.is_sensitive_url(bad_url) is True, bad_url

        # DNS resolving a public-looking domain to loopback is blocked when resolve_dns=True
        monkeypatch.setattr(
            ctx_mod.socket,
            "getaddrinfo",
            lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))],
        )
        assert ctx_mod.is_sensitive_url("https://rebind.attacker.example/secret", resolve_dns=True) is True

        # _SafeRedirectHandler rejects redirect to internal IP BEFORE opening target!
        handler = ctx_mod._SafeRedirectHandler()
        req = urllib.request.Request("https://safe.example.com/start")
        with pytest.raises(urllib.error.URLError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/")


class TestQA2MCPAndLoggingAndQuit:
    """BUG-P1-09, BUG-P1-10, BUG-P1-11, BUG-P1-12."""

    def test_mcp_args_expansion_string_id_and_short_read_content_length(self, tmp_path: Path):
        sec_file = tmp_path / "secrets.env"
        sec_file.write_text("OBSIDIAN_VAULT_PATH=/Users/test/Vault\n", encoding="utf-8")
        expanded = _expand_args(
            ["-y", "mcp-obsidian", "${OBSIDIAN_VAULT_PATH}"],
            secrets_path=sec_file,
        )
        assert expanded == ["-y", "mcp-obsidian", "/Users/test/Vault"]

        # Test _stdout_loop with string JSON-RPC id + chunked Content-Length short reads
        body_str_id = json.dumps({"jsonrpc": "2.0", "id": "req-abc", "result": {"ok": True}}).encode("utf-8")
        body_int_id = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"val": 42}}).encode("utf-8")
        frame1 = f"Content-Length: {len(body_str_id)}\r\n\r\n".encode("utf-8") + body_str_id
        frame2 = f"Content-Length: {len(body_int_id)}\r\n\r\n".encode("utf-8") + body_int_id
        stream_data = frame1 + frame2

        class ShortReadPipe:
            """Simulates unbuffered raw pipe returning only 5 bytes per read()."""

            def __init__(self, raw: bytes) -> None:
                self._buf = io.BytesIO(raw)

            def readline(self) -> bytes:
                return self._buf.readline()

            def read(self, n: int) -> bytes:
                return self._buf.read(min(5, n))

        client = MCPStdioClient(MCPServerConfig(name="test", command="echo"))
        client._proc = SimpleNamespace(stdout=ShortReadPipe(stream_data))  # type: ignore[assignment]
        q_str: __import__("queue").Queue = __import__("queue").Queue()
        q_int: __import__("queue").Queue = __import__("queue").Queue()
        client._pending["req-abc"] = q_str  # type: ignore[index]
        client._pending[7] = q_int
        client._stdout_loop()

        assert q_str.get_nowait()["result"] == {"ok": True}
        assert q_int.get_nowait()["result"] == {"val": 42}

    def test_log_maintainer_never_orphans_active_perla_log(self, tmp_path: Path):
        log_dir = tmp_path / "live_logs"
        logging_manager.init_logging(log_dir=log_dir, level="INFO", max_file_mb=1.0, backup_count=2)
        try:
            test_logger = logging.getLogger("perla.qa2.test")
            test_logger.info("before-maintenance " + ("X" * 20000))
            logging_manager.flush_logging(timeout=2.0)

            perla_log = log_dir / "perla.log"
            assert perla_log.is_file()
            # Backdate mtime to trigger TTL check AND use tiny max_total_mb to trigger size cap
            old_ts = time.time() - (15 * 86400)
            os.utime(perla_log, (old_ts, old_ts))

            maint = logging_manager.LogMaintainer(
                log_dir=log_dir,
                retention_days=7,
                max_total_mb=0.01,
                temp_dirs=[],
                latency_log_path=tmp_path / "lat.jsonl",
            )
            maint.run_once()

            # Active handler must still write cleanly to perla.log (NOT orphaned!)
            test_logger.info("after-maintenance-marker")
            logging_manager.flush_logging(timeout=2.0)
            assert perla_log.is_file()
            assert "after-maintenance-marker" in perla_log.read_text(encoding="utf-8")
        finally:
            logging_manager.shutdown_logging()

    def test_standalone_interactive_and_windows_pty_exit_cleanly_on_stop_event(self, tmp_path: Path, monkeypatch):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nlogging:\n  enabled: false\n", encoding="utf-8")
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="groq", config_path=cfg_path, headless=False)
        app.hud = MagicMock()
        monkeypatch.setattr(app, "_start_voice_stack", lambda: None)
        monkeypatch.setattr("perla.live_pty.sys.stdin.isatty", lambda: True)
        monkeypatch.setattr("perla.live_pty.select.select", lambda r, w, x, t: ([], [], []))

        def _trigger_quit():
            time.sleep(0.08)
            app._stop_event.set()

        t = threading.Thread(target=_trigger_quit, daemon=True)
        t.start()
        t0 = time.monotonic()
        rc = app._run_standalone()
        t.join(timeout=1.0)
        assert rc == 0
        assert (time.monotonic() - t0) < 2.0

    def test_telegram_bridge_default_config_points_to_repo_root(self):
        import perla.bridge.telegram as tg_mod

        expected = Path(tg_mod.__file__).resolve().parent.parent.parent / "config.yaml"
        assert expected.is_file()


class TestQA2MeetingWatchersKWSAndP3:
    """BUG-P1-13, BUG-P1-14, BUG-P1-15, BUG-P3-02, BUG-P3-03."""

    def test_meeting_odd_byte_pcm_carry_and_no_session_pollution(self):
        # 1) Odd-byte chunk alignment preserved cleanly across reads
        # 4 samples of int16 = 8 bytes, split across 3 + 3 + 2 bytes!
        orig = np.array([1000, -2000, 3000, -4000], dtype=np.int16)
        raw = orig.tobytes()
        chunks = [raw[:3], raw[3:6], raw[6:], b""]

        class OddPipe:
            def __init__(self):
                self._i = 0
                self.closed = False

            def read(self, n):
                if self._i >= len(chunks):
                    return b""
                out = chunks[self._i]
                self._i += 1
                return out

            def close(self):
                self.closed = True

        cap = _SystemAudioCapture()
        pipe = OddPipe()
        fake_proc = SimpleNamespace(stdout=pipe)
        cap._proc_reader_loop(fake_proc)  # type: ignore[arg-type]
        drained = cap.drain_audio()
        expected = orig.astype(np.float32) / 32768.0
        assert drained.shape == expected.shape
        assert np.allclose(drained, expected, atol=1e-5)
        assert pipe.closed is True

        # 2) summarize_meeting_transcript passes save_to_session=False
        seen_kwargs: dict = {}

        class FakeBrain:
            def get_provider_chain(self):
                return ["prov"]

            def respond(self, prompt, **kw):
                seen_kwargs.update(kw)
                return SimpleNamespace(
                    text='{"summary": "Shipped QA-2.", "decisions": ["Go live"], "action_items": ["Run tests"]}'
                )

        summary, decisions, actions, src = summarize_meeting_transcript(["We decided to go live."], brain=FakeBrain())
        assert src == "brain"
        assert summary == "Shipped QA-2."
        assert seen_kwargs.get("save_to_session") is False

    def test_claude_and_agy_watchers_survive_partial_line_writes(self, tmp_path: Path):
        # Claude watcher partial line test
        proj_dir = tmp_path / "projects"
        proj_dir.mkdir()
        watcher = ClaudeTranscriptWatcher(projects_dir=proj_dir)

        session_file = proj_dir / "session.jsonl"
        full_line = json.dumps(
            {
                "type": "assistant",
                "uuid": "u-partial-1",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "Partial write survived!"}]},
            }
        )
        half = len(full_line) // 2
        session_file.write_text(full_line[:half], encoding="utf-8")
        # First poll sees incomplete line (no trailing \n) -> must NOT drop or advance past it
        assert watcher.poll() == []

        with open(session_file, "a", encoding="utf-8") as f:
            f.write(full_line[half:] + "\n")
        assert watcher.poll() == ["Partial write survived!"]
        # Subsequent poll does not duplicate
        assert watcher.poll() == []

    def test_sherpa_kws_sanitizes_comments_and_action_suffixes(self, tmp_path: Path):
        model_dir = tmp_path / "sherpa-model"
        model_dir.mkdir()
        for fn in ("tokens.txt", "encoder-epoch-12.int8.onnx", "decoder-epoch-12.int8.onnx", "joiner-epoch-12.int8.onnx"):
            (model_dir / fn).write_bytes(b"stub")

        kw_file = tmp_path / "keywords.txt"
        kw_file.write_text(
            "# User comment line\n\nHey Perla | wake\nPerla sleep | sleep\nStop Perla | stop\n",
            encoding="utf-8",
        )
        passed_kw_path: dict[str, str] = {}

        def fake_factory(**kw):
            passed_kw_path["path"] = kw["keywords_file"]
            return SimpleNamespace(create_stream=lambda: object())

        det = SherpaKWSDetector(
            model_dir=model_dir,
            keywords_file=kw_file,
            spotter_factory=fake_factory,
        )
        assert det.load() is True
        sanitized_path = Path(passed_kw_path["path"])
        assert sanitized_path != kw_file
        sanitized_lines = sanitized_path.read_text(encoding="utf-8").splitlines()
        assert sanitized_lines == ["Hey Perla", "Perla sleep", "Stop Perla"]
        assert all("#" not in ln and "|" not in ln for ln in sanitized_lines)

    def test_canonical_secret_patterns_kws_hot_reload_and_routine_wait_guard(self, tmp_path: Path):
        # BUG-P3-02: Canonical SECRET_PATTERNS catches GitHub, Slack, Google, AWS keys everywhere
        samples = [
            "ghp_1234567890abcdef1234567890abcdef",
            "github_pat_11ABCDEF0123456789_xyz",
            "xoxb-1234567890-abcdefghijkl",
            "xoxp-1234567890-abcdefghijkl",
            "AIzaSyD1234567890abcdefGHIJKL",
            "AKIAIOSFODNN7EXAMPLE",
        ]
        for token in samples:
            assert token not in logging_manager.redact_secrets(f"leaked {token}")
            assert contains_sensitive_secret(f"my token is {token}") is True
            assert _has_secret_in_document(f"- saved {token}") is True

        # BUG-P3-03a: reload_config calls self.kws.load() when KWS config changes
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nlogging:\n  enabled: false\nwake:\n  kws_engine: auto\n  kws_threshold: 0.4\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        kws_loads = {"n": 0}
        app.kws.load = lambda: kws_loads.__setitem__("n", kws_loads["n"] + 1) or True  # type: ignore[method-assign]
        cfg_path.write_text(
            "ui:\n  enabled: false\nlogging:\n  enabled: false\nwake:\n  kws_engine: auto\n  kws_threshold: 0.65\n",
            encoding="utf-8",
        )
        assert app.reload_config() is True
        assert kws_loads["n"] == 1

        # BUG-P3-03b: RoutineManager ignores non-numeric timer/wait values gracefully
        routines_yaml = tmp_path / "routines.yaml"
        routines_yaml.write_text(
            "routines:\n"
            "  badnums:\n"
            "    triggers:\n"
            "      - test bad numbers\n"
            "    steps:\n"
            "      - type: timer\n"
            "        seconds: not-a-number\n"
            "      - type: wait\n"
            "        seconds: bogus\n"
            "      - type: speak\n"
            "        value: Survived invalid YAML.\n",
            encoding="utf-8",
        )
        rm = RoutineManager(routines_path=routines_yaml)
        res = rm.handle("test bad numbers")
        assert res.matched is True
        assert "Survived invalid YAML." in res.message
