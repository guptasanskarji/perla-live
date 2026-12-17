"""Tests for Option 1: Standalone Streaming Brain, Zero-Disk Streaming TTS, Backchannels, Claude Watcher & Auto-Maintaining Logs."""

from __future__ import annotations

import http.server
import io
import json
import logging
import os
import queue
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

from perla.audio.playback import AudioPlayback
from perla.brain import (
    AuthError,
    BrainSession,
    BrainToolRegistry,
    ClauseSplitter,
    OpenAICompatStreamingClient,
    ProviderUnavailableError,
    RateLimitError,
    ResolvedProvider,
    StandaloneBrain,
    StreamResult,
    build_system_prompt,
    is_standalone_backend,
    load_secrets_env,
    parse_sse_stream,
    resolve_api_key,
    resolve_provider_chain,
)
from perla.config import BrainConfig, LoggingConfig, load_config
from perla.doctor import run_doctor
from perla.gateway.claude_watcher import ClaudeTranscriptWatcher, extract_claude_assistant_text
from perla.live_pty import PerlaLivePTY
from perla.memory.store import PersonalMemoryManager
from perla.tts.backchannels import BackchannelBank, BackchannelTimer
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.utils.logging_manager import (
    LogMaintainer,
    SecretRedactionFilter,
    _AsyncEventWriter,
    _NonBlockingQueueHandler,
    flush_logging,
    get_log_health,
    init_logging,
    log_event,
    redact_secrets,
    shutdown_logging,
    summarize_recent_issues,
    trim_jsonl_file,
)
from perla.utils.notes_timers import NotesAndTimersManager

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Diagnostic Logging, Secret Redaction & Background Auto-Cleanup
# ---------------------------------------------------------------------------


class TestLoggingManagerAndAutoCleanup:
    def test_secret_redaction_scrubs_all_key_formats(self):
        raw = (
            "keys: gsk_abc1234567890 nvapi-XYZ987654321 AIzaSyD1234567890 "
            "sk-liveSecretToken1234 Authorization: Bearer eyJhbGciOi.payload.sig "
            "api_key=myTopSecretVal password='superSecretPassword'"
        )
        redacted = redact_secrets(raw)
        for leaked in (
            "abc1234567890",
            "XYZ987654321",
            "SyD1234567890",
            "liveSecretToken1234",
            "eyJhbGciOi",
            "myTopSecretVal",
            "superSecretPassword",
        ):
            assert leaked not in redacted
        assert "gsk_[REDACTED]" in redacted
        assert "nvapi-[REDACTED]" in redacted
        assert "AIza[REDACTED]" in redacted
        assert "sk-[REDACTED]" in redacted
        assert "Bearer [REDACTED]" in redacted

    def test_init_logging_filter_and_events_redaction(self, tmp_path: Path):
        log_dir = tmp_path / "logs"
        cfg = LoggingConfig(enabled=True, dir=str(log_dir), level="INFO", max_file_mb=1.0, backup_count=2)
        out_dir = init_logging(cfg)
        assert out_dir == log_dir

        test_logger = logging.getLogger("perla.test_redaction")
        test_logger.warning("Failed with token gsk_secretKey999999 and Bearer secretToken12345")
        log_event(
            "llm_error",
            level="ERROR",
            log_dir=log_dir,
            error="nvapi-superSecret98765 failed",
            api_key="sk-shouldNeverAppear12345",
        )

        # Flush async background writers cleanly before reading files on disk
        flush_logging(timeout=2.0)

        try:
            log_text = (log_dir / "perla.log").read_text(encoding="utf-8")
            assert "gsk_secretKey999999" not in log_text
            assert "secretToken12345" not in log_text
            assert "gsk_[REDACTED]" in log_text

            ev_text = (log_dir / "events.jsonl").read_text(encoding="utf-8")
            assert "nvapi-superSecret98765" not in ev_text
            assert "sk-shouldNeverAppear12345" not in ev_text
            assert '"api_key": "[REDACTED]"' in ev_text

            summary = summarize_recent_issues(log_dir=log_dir, max_lines=10)
            assert summary["error_count"] >= 1
            assert summary["warning_count"] >= 1
            assert len(summary["recent"]) >= 2

            health = get_log_health(log_dir=log_dir)
            assert health["exists"] is True
            assert health["file_count"] >= 2
        finally:
            shutdown_logging()

        # Direct filter test with exc_text
        flt = SecretRedactionFilter()
        rec = logging.LogRecord("x", logging.ERROR, __file__, 1, "key=%s", ("AIzaSecretKey123456",), None)
        rec.exc_text = "Traceback: Bearer myToken999999"
        assert flt.filter(rec) is True
        assert "AIzaSecretKey123456" not in str(rec.msg)
        assert "myToken999999" not in (rec.exc_text or "")

    def test_async_nonblocking_queue_writes_drop_on_full_and_flush_on_shutdown(self, tmp_path: Path):
        # 1) Bounded _NonBlockingQueueHandler silently drops when full instead of blocking
        tiny_q: queue.Queue[Any] = queue.Queue(maxsize=2)
        qh = _NonBlockingQueueHandler(tiny_q)
        for i in range(5):
            qh.enqueue(logging.LogRecord("t", logging.INFO, __file__, 1, f"msg-{i}", (), None))
        assert tiny_q.qsize() == 2
        assert qh.dropped_count == 3

        # 2) Bounded _AsyncEventWriter writes asynchronously and flushes cleanly on shutdown()
        ev_file = tmp_path / "async_events.jsonl"
        writer = _AsyncEventWriter(maxsize=64)
        writer.start()
        for i in range(25):
            assert writer.enqueue(ev_file, json.dumps({"seq": i, "event": "async_test"})) is True
        writer.shutdown(timeout=2.0)
        lines = ev_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 25
        assert json.loads(lines[0])["seq"] == 0
        assert json.loads(lines[-1])["seq"] == 24

        # 3) Full init_logging + async log_event + shutdown_logging flushes both perla.log & events.jsonl
        log_dir = tmp_path / "async_dir"
        init_logging(LoggingConfig(enabled=True, dir=str(log_dir), level="INFO"))
        logging.getLogger("perla.async_test").info("Async queue record ok")
        log_event("async_ping", log_dir=log_dir, seq=1)
        shutdown_logging(timeout=2.0)

        assert "Async queue record ok" in (log_dir / "perla.log").read_text(encoding="utf-8")
        assert '"event": "async_ping"' in (log_dir / "events.jsonl").read_text(encoding="utf-8")

    def test_log_maintainer_retention_temp_trim_and_size_cap(self, tmp_path: Path):
        log_dir = tmp_path / "logs"
        temp_dir = tmp_path / "tmp_cap"
        latency_file = tmp_path / "latency.jsonl"
        log_dir.mkdir()
        temp_dir.mkdir()

        now = time.time()
        old_ts = now - (10 * 86400)  # 10 days old (> 7d retention)
        fresh_ts = now - 60

        # Expired rotated log & fresh log
        expired_log = log_dir / "perla.log.3"
        expired_log.write_text("old rotated log\n", encoding="utf-8")
        os.utime(expired_log, (old_ts, old_ts))

        fresh_rot1 = log_dir / "perla.log.1"
        fresh_rot1.write_bytes(b"A" * (60 * 1024))
        os.utime(fresh_rot1, (fresh_ts - 30, fresh_ts - 30))

        fresh_rot2 = log_dir / "perla.log.2"
        fresh_rot2.write_bytes(b"B" * (60 * 1024))
        os.utime(fresh_rot2, (fresh_ts - 120, fresh_ts - 120))  # older than rot1

        # Stale vs fresh temp captures
        stale_png = temp_dir / "perla_screen_old.png"
        stale_png.write_bytes(b"PNG")
        os.utime(stale_png, (old_ts, old_ts))

        stale_tts = temp_dir / "perla_tts_old.wav"
        stale_tts.write_bytes(b"WAV")
        os.utime(stale_tts, (old_ts, old_ts))

        fresh_png = temp_dir / "perla_screen_new.png"
        fresh_png.write_bytes(b"PNG")
        os.utime(fresh_png, (fresh_ts, fresh_ts))

        # Oversized events.jsonl & latency.jsonl (> max_events_lines=20)
        events_file = log_dir / "events.jsonl"
        events_file.write_text(
            "\n".join(json.dumps({"i": i, "event": "tick"}) for i in range(45)) + "\n",
            encoding="utf-8",
        )
        latency_file.write_text(
            "\n".join(json.dumps({"i": i, "total_ms": i}) for i in range(35)) + "\n",
            encoding="utf-8",
        )

        # Cap max_total_mb to ~0.08 MB (~80 KB) so oldest rotated log (perla.log.2) gets pruned first
        maintainer = LogMaintainer(
            log_dir=log_dir,
            retention_days=7,
            max_total_mb=0.08,
            cleanup_interval_minutes=60,
            max_events_lines=20,
            latency_log_path=latency_file,
            temp_dirs=[temp_dir],
        )
        stats = maintainer.run_once(now=now)

        assert stats["deleted_expired"] == 1
        assert not expired_log.exists()
        assert stats["deleted_temp"] == 2
        assert not stale_png.exists()
        assert not stale_tts.exists()
        assert fresh_png.exists()

        # JSONL files trimmed atomically keeping newest 20 lines
        assert stats["trimmed_files"] >= 2
        ev_lines = events_file.read_text(encoding="utf-8").splitlines()
        assert len(ev_lines) == 20
        assert json.loads(ev_lines[-1])["i"] == 44
        lat_lines = latency_file.read_text(encoding="utf-8").splitlines()
        assert len(lat_lines) == 20
        assert json.loads(lat_lines[-1])["i"] == 34

        # Oldest rotated log deleted by size cap before newer rotated log
        assert stats["deleted_size_cap"] >= 1
        assert not fresh_rot2.exists()
        assert fresh_rot1.exists()

    def test_log_maintainer_background_daemon_start_and_stop(self, tmp_path: Path):
        log_dir = tmp_path / "bg_logs"
        log_dir.mkdir()
        stale = log_dir / "perla.log.9"
        stale.write_text("stale", encoding="utf-8")
        old_ts = time.time() - (15 * 86400)
        os.utime(stale, (old_ts, old_ts))

        maintainer = LogMaintainer(
            log_dir=log_dir,
            retention_days=7,
            cleanup_interval_minutes=60,
            temp_dirs=[],
        )
        maintainer.start()
        deadline = time.monotonic() + 2.0
        while stale.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not stale.exists()
        maintainer.stop(timeout=2.0)
        assert not maintainer.is_running

    def test_trim_jsonl_atomic_helper_and_doctor_check(self, tmp_path: Path):
        p = tmp_path / "sample.jsonl"
        p.write_text("\n".join(f'{{"n": {i}}}' for i in range(50)) + "\n", encoding="utf-8")
        assert trim_jsonl_file(p, max_lines=10) is True
        assert len(p.read_text(encoding="utf-8").splitlines()) == 10
        assert trim_jsonl_file(p, max_lines=10) is False

        report = run_doctor(REPO_ROOT / "config.yaml", check_screen=False)
        names = [c["name"] for c in report["checks"]]
        assert "Logging & Auto-Cleanup" in names


# ---------------------------------------------------------------------------
# 2. Provider Registry, secrets.env & Auto-Failover Cascade
# ---------------------------------------------------------------------------


class TestProviderRegistryAndFailover:
    def test_secrets_env_loader_and_precedence(self, tmp_path: Path):
        sec = tmp_path / "secrets.env"
        sec.write_text(
            "# comment line\n"
            'GROQ_API_KEY="gsk_from_file_123456"\n'
            "export GEMINI_API_KEY='AIzaFromFile123456'\n"
            "NVIDIA_API_KEY=nvapi-fromFile123456\n",
            encoding="utf-8",
        )
        loaded = load_secrets_env(sec)
        assert loaded["GROQ_API_KEY"] == "gsk_from_file_123456"
        assert loaded["GEMINI_API_KEY"] == "AIzaFromFile123456"
        assert loaded["NVIDIA_API_KEY"] == "nvapi-fromFile123456"

        # Env var takes precedence over secrets.env
        assert resolve_api_key("GROQ_API_KEY", secrets_path=sec, environ={"GROQ_API_KEY": "gsk_from_env_999"}) == "gsk_from_env_999"
        assert resolve_api_key("GEMINI_API_KEY", secrets_path=sec, environ={}) == "AIzaFromFile123456"

    def test_auto_provider_chain_and_failover_on_429_and_connection_error(self, tmp_path: Path):
        sec = tmp_path / "secrets.env"
        sec.write_text(
            "GROQ_API_KEY=gsk_test_key_123456\n"
            "GEMINI_API_KEY=AIza_test_key_123456\n"
            "NVIDIA_API_KEY=nvapi-test_key_123456\n",
            encoding="utf-8",
        )
        cfg = BrainConfig(
            provider="auto",
            fallback_order=["groq", "gemini", "nvidia", "ollama"],
            secrets_file=str(sec),
            sessions_dir=str(tmp_path / "sessions"),
        )
        chain = resolve_provider_chain(cfg, environ={}, ollama_probe=lambda _url: True)
        assert [p.name for p in chain] == ["groq", "gemini", "nvidia", "ollama"]

        # Simulate: groq -> 429 RateLimitError, gemini -> ProviderUnavailableError, nvidia -> success!
        tried: list[str] = []

        class MockClient:
            def stream_chat(self, provider, messages, *, on_token=None, **kwargs):
                tried.append(provider.name)
                if provider.name == "groq":
                    raise RateLimitError("rate limited", provider="groq", status_code=429)
                if provider.name == "gemini":
                    raise ProviderUnavailableError("timeout", provider="gemini", status_code=503)
                reply = "NVIDIA se fast reply aa gaya hai."
                if on_token:
                    on_token(reply)
                return StreamResult(content=reply, finish_reason="stop", ttft_ms=42.0, total_ms=90.0)

        brain = StandaloneBrain(
            config=cfg,
            client=MockClient(),  # type: ignore[arg-type]
            memory=PersonalMemoryManager(tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "state.json"),
            environ={},
            ollama_probe=lambda _url: False,
        )
        clauses: list[str] = []
        res = brain.respond("Hello Perla", on_clause=clauses.append)
        assert tried == ["groq", "gemini", "nvidia"]
        assert res.provider == "nvidia"
        assert "NVIDIA" in res.text
        assert len(clauses) >= 1

    def test_zero_providers_configured_returns_friendly_fallback(self, tmp_path: Path):
        cfg = BrainConfig(
            provider="auto",
            secrets_file=str(tmp_path / "nonexistent.env"),
            sessions_dir=str(tmp_path / "sessions"),
        )
        brain = StandaloneBrain(
            config=cfg,
            memory=PersonalMemoryManager(tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "state.json"),
            environ={},
            ollama_probe=lambda _url: False,
        )
        clauses: list[str] = []
        res = brain.respond("Hi", on_clause=clauses.append)
        assert res.error == "no_provider_configured"
        assert "secrets.env" in res.text
        assert clauses == [res.text]
        assert is_standalone_backend("auto") is True
        assert is_standalone_backend("groq") is True
        assert is_standalone_backend("agy") is False
        assert is_standalone_backend("claude") is False


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib SSE Streaming Client (Tokens, Tool Calls, Barge-In, Errors)
# ---------------------------------------------------------------------------


class TestSSEStreamingClient:
    def test_parse_sse_stream_content_tool_calls_and_barge_in_cancel(self):
        sse_lines = [
            b": keepalive\n",
            b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"world!"}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_42","type":"function","function":{"name":"get_wea","arguments":"{\\"city\\":"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"ther","arguments":"\\"Delhi\\"}"}}]}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n',
            b"data: [DONE]\n",
        ]
        tokens: list[str] = []
        res = parse_sse_stream(sse_lines, on_token=tokens.append)
        assert res.content == "Hello world!"
        assert tokens == ["Hello ", "world!"]
        assert res.cancelled is False
        assert res.finish_reason == "tool_calls"
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0]["id"] == "call_42"
        assert res.tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(res.tool_calls[0]["function"]["arguments"]) == {"city": "Delhi"}

        # Instant barge-in cancellation mid-stream
        cancel = threading.Event()
        seen: list[str] = []

        def _on_tok(t: str) -> None:
            seen.append(t)
            cancel.set()

        res2 = parse_sse_stream(sse_lines, on_token=_on_tok, cancel_event=cancel)
        assert res2.cancelled is True
        assert seen == ["Hello "]

    def test_live_local_http_sse_streaming_and_status_errors(self):
        mode = {"status": 200}

        class MockSSEHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                st = mode["status"]
                if st != 200:
                    self.send_response(st)
                    self.end_headers()
                    self.wfile.write(b'{"error":"bad_request gsk_leakAttempt99999"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    b'data: {"choices":[{"delta":{"content":"Namaste "}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"dost!"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for c in chunks:
                    self.wfile.write(c)
                    self.wfile.flush()

        server = http.server.HTTPServer(("127.0.0.1", 0), MockSSEHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            provider = ResolvedProvider(
                name="groq",
                display_name="Groq",
                base_url=f"http://127.0.0.1:{port}/v1",
                model="test-model",
                api_key="gsk_superSecretKey12345",
            )
            client = OpenAICompatStreamingClient()

            # 200 OK SSE stream
            got_tokens: list[str] = []
            res = client.stream_chat(
                provider,
                [{"role": "user", "content": "hi"}],
                on_token=got_tokens.append,
                timeout=5.0,
            )
            assert res.content == "Namaste dost!"
            assert got_tokens == ["Namaste ", "dost!"]

            # 429 -> RateLimitError (and secret redacted)
            mode["status"] = 429
            try:
                client.stream_chat(provider, [{"role": "user", "content": "hi"}], timeout=5.0)
                raise AssertionError("Expected RateLimitError")
            except RateLimitError as exc:
                assert exc.status_code == 429
                assert "leakAttempt99999" not in str(exc)

            # 401 -> AuthError
            mode["status"] = 401
            try:
                client.stream_chat(provider, [{"role": "user", "content": "hi"}], timeout=5.0)
                raise AssertionError("Expected AuthError")
            except AuthError as exc:
                assert exc.status_code == 401

            # 503 -> ProviderUnavailableError
            mode["status"] = 503
            try:
                client.stream_chat(provider, [{"role": "user", "content": "hi"}], timeout=5.0)
                raise AssertionError("Expected ProviderUnavailableError")
            except ProviderUnavailableError as exc:
                assert exc.status_code == 503
        finally:
            server.shutdown()
            server.server_close()


# ---------------------------------------------------------------------------
# 4. ClauseSplitter (Aggressive First Clause, Hinglish ।, Markdown & Code)
# ---------------------------------------------------------------------------


class TestClauseSplitter:
    def test_aggressive_first_clause_flush_and_markdown_stripping(self):
        splitter = ClauseSplitter(first_min_chars=30, first_max_chars=75, max_clause_chars=180)
        stream = (
            "## Quick Answer\n"
            "**Python** mein `asyncio` bahut fast hota hai, "
            "kyunki yeh single-threaded event loop use karta hai! "
            "Aur [docs](https://docs.python.org) mein sab examples hain."
        )
        emitted: list[str] = []
        # Feed 8-char incremental tokens
        for i in range(0, len(stream), 8):
            emitted.extend(splitter.feed(stream[i : i + 8]))
        emitted.extend(splitter.flush())

        assert len(emitted) >= 2
        joined = " ".join(emitted)
        assert "**" not in joined
        assert "`" not in joined
        assert "##" not in joined
        assert "https://" not in joined
        assert "Python" in joined
        assert "docs" in joined
        # First clause should have flushed aggressively well before full text ended
        assert len(emitted[0]) <= 80

    def test_hinglish_devanagari_danda_and_code_block_summary(self):
        splitter = ClauseSplitter()
        tokens = [
            "Yeh pehla vakya kaafi lamba aur clear hai। ",
            "Ab code dekho:\n```python\nfor i in range(10):\n    print(i)\n```\n",
            "Bas itna hi karna tha!",
        ]
        emitted: list[str] = []
        for tok in tokens:
            emitted.extend(splitter.feed(tok))
        emitted.extend(splitter.flush())

        joined = " ".join(emitted)
        assert "for i in range(10)" not in joined
        assert "terminal mein likh diya hai" in joined
        assert "Bas itna hi karna tha!" in joined
        assert any("।" in c for c in emitted)


# ---------------------------------------------------------------------------
# 5. StandaloneBrain End-to-End Tool Calls, Session & USER.md Memory
# ---------------------------------------------------------------------------


class TestStandaloneBrainEndToEnd:
    def test_tool_roundtrip_session_history_and_user_md_injection(self, tmp_path: Path):
        mem = PersonalMemoryManager(tmp_path / "memory")
        mem.remember("I prefer dark mode and Python 3.12")
        mem.user_path.write_text(
            "# Perla User Profile\n- **Name**: Rewati\n- **Preferred Language**: Hinglish\n",
            encoding="utf-8",
        )
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks_state.json",
        )
        try:
            # Verify privacy blocklist on read_webpage_or_youtube tool
            registry = BrainToolRegistry(memory=mem, notes_timers=nt, default_city="Bengaluru")
            blocked = registry.execute("read_webpage_or_youtube", {"url": "https://netbanking.hdfcbank.com/login"})
            assert "Blocked for privacy" in blocked

            sec = tmp_path / "secrets.env"
            sec.write_text("GROQ_API_KEY=gsk_validKey123456789\n", encoding="utf-8")
            cfg = BrainConfig(
                provider="groq",
                secrets_file=str(sec),
                sessions_dir=str(tmp_path / "sessions"),
                max_history_turns=3,
            )

            captured_messages: list[list[dict[str, Any]]] = []
            round_idx = {"n": 0}

            class ToolLoopClient:
                def stream_chat(self, provider, messages, *, on_token=None, **kwargs):
                    captured_messages.append([dict(m) for m in messages])
                    round_idx["n"] += 1
                    if round_idx["n"] == 1:
                        return StreamResult(
                            content="",
                            tool_calls=[
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "add_todo",
                                        "arguments": json.dumps({"text": "Finish Perla streaming tests"}),
                                    },
                                }
                            ],
                            finish_reason="tool_calls",
                        )
                    reply = "Done Rewati! Maine tumhara todo add kar diya hai."
                    if on_token:
                        on_token(reply)
                    return StreamResult(content=reply, finish_reason="stop", ttft_ms=30.0, total_ms=65.0)

            session = BrainSession(sessions_dir=tmp_path / "sessions", session_id="test-sess", max_history_turns=3)
            brain = StandaloneBrain(
                config=cfg,
                client=ToolLoopClient(),  # type: ignore[arg-type]
                tools=registry,
                session=session,
                memory=mem,
                notes_timers=nt,
                environ={},
            )

            clauses: list[str] = []
            res = brain.respond(
                "Add a todo for Python tests please",
                on_clause=clauses.append,
                app_name="Visual Studio Code",
                auto_persona=True,
            )
            assert res.tool_calls_used == ["add_todo"]
            assert "todo add kar diya" in res.text
            assert nt.pending_todo_count() == 1
            assert session.turn_count == 1
            assert session.session_path.is_file()

            # Verify system prompt had USER.md, FTS5 memory, and Coding app persona
            sys_prompt = captured_messages[0][0]["content"]
            assert "Rewati" in sys_prompt
            assert "Python 3.12" in sys_prompt
            assert "Coding" in sys_prompt

            # Verify tool output was fed back in round 2
            tool_msgs = [m for m in captured_messages[1] if m["role"] == "tool"]
            assert len(tool_msgs) == 1
            assert tool_msgs[0]["name"] == "add_todo"

            # Verify standalone PerlaLivePTY initializes cleanly & barge-in cancels brain stream
            cfg_file = tmp_path / "config.yaml"
            cfg_file.write_text("ui:\n  enabled: false\nlogging:\n  enabled: false\n", encoding="utf-8")
            live_cfg = load_config(cfg_file)
            app = PerlaLivePTY(live_cfg, tmp_path, backend="auto", config_path=cfg_file)
            assert app.is_standalone is True
            assert app.brain is not None
            app._brain_cancel_event.clear()
            app.trigger_barge_in()
            assert app._brain_cancel_event.is_set()
        finally:
            nt.shutdown()

    def test_build_system_prompt_respects_mode_over_auto_persona(self, tmp_path: Path):
        mem = PersonalMemoryManager(tmp_path / "mem")
        prompt = build_system_prompt(
            user_query="test",
            memory=mem,
            mode_prefix="[Brief Mode: 1 line max]",
            app_name="Visual Studio Code",
            auto_persona=True,
        )
        assert "Brief Mode" in prompt
        assert "Active App Persona" not in prompt


# ---------------------------------------------------------------------------
# 6. Zero-Disk Streaming EdgeTTSEngine, OutputStream Playback & Backchannels
# ---------------------------------------------------------------------------


class TestZeroDiskStreamingTTSAndBackchannels:
    def test_edge_tts_persistent_loop_and_zero_disk_streaming(self, monkeypatch):
        stream_calls: list[dict[str, str]] = []

        class FakeStreamCommunicate:
            def __init__(self, text: str, voice: str, rate: str) -> None:
                stream_calls.append({"text": text, "voice": voice, "rate": rate})

            async def stream(self):
                yield {"type": "audio", "data": b"MP3_CHUNK_1"}
                yield {"type": "WordBoundary", "text": "hello"}
                yield {"type": "audio", "data": b"MP3_CHUNK_2"}

        fake_edge = types.SimpleNamespace(Communicate=FakeStreamCommunicate)
        monkeypatch.setitem(sys.modules, "edge_tts", fake_edge)
        monkeypatch.setattr("perla.tts.edge_tts_engine.shutil.which", lambda name: "/usr/bin/ffmpeg")

        expected_pcm = np.linspace(-0.2, 0.2, 4800, dtype=np.float32)
        pcm_bytes = expected_pcm.tobytes()
        stdin_received = bytearray()
        popen_cmds: list[list[str]] = []

        class FakeStdin:
            def write(self, data: bytes) -> int:
                stdin_received.extend(data)
                return len(data)

            def flush(self) -> None:
                return

            def close(self) -> None:
                return

        class FakeProc:
            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                popen_cmds.append(cmd)
                self.stdin = FakeStdin()
                self.stdout = io.BytesIO(pcm_bytes)
                self.stderr = io.BytesIO(b"")
                self._rc = 0

            def poll(self):
                return self._rc

            def wait(self, timeout=None):
                return self._rc

            def terminate(self):
                return

            def kill(self):
                return

        monkeypatch.setattr("perla.tts.edge_tts_engine.subprocess.Popen", FakeProc)
        # Ensure tempfile is NEVER called during zero-disk streaming!
        monkeypatch.setattr(
            "perla.tts.edge_tts_engine.tempfile.TemporaryDirectory",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Temp dir should not be created!")),
        )

        eng = EdgeTTSEngine(voice="en-IN-NeerjaExpressiveNeural", rate="+2%")
        try:
            eng.load()
            loop1 = eng._ensure_loop()
            chunks = list(eng.synthesize_stream("Accha, thoda samajh aaya.", chunk_bytes=4096))
            loop2 = eng._ensure_loop()
            # Same persistent background asyncio event loop reused!
            assert loop1 is loop2
            assert len(chunks) >= 2
            combined = np.concatenate([c[0] for c in chunks])
            assert combined.shape == expected_pcm.shape
            assert np.allclose(combined, expected_pcm)
            assert chunks[0][1] == 24000
            assert bytes(stdin_received) == b"MP3_CHUNK_1MP3_CHUNK_2"
            assert "pipe:0" in popen_cmds[0]
            assert "pipe:1" in popen_cmds[0]
            assert stream_calls[0]["voice"] == "en-IN-NeerjaExpressiveNeural"
            assert "Achha" in stream_calls[0]["text"]
        finally:
            eng.close()
            assert eng._loop is None

    def test_playback_play_pcm_stream_zero_disk_and_instant_cancel(self, monkeypatch):
        written_blocks: list[int] = []
        aborted = {"count": 0, "closed": 0}

        class FakeOutputStream:
            def __init__(self, samplerate: int, channels: int, dtype: str) -> None:
                self.sr = samplerate
                self.channels = channels
                self.dtype = dtype

            def start(self) -> None:
                return

            def write(self, data: np.ndarray) -> None:
                written_blocks.append(int(data.shape[0]))

            def stop(self) -> None:
                return

            def abort(self) -> None:
                aborted["count"] += 1

            def close(self) -> None:
                aborted["closed"] += 1

        fake_sd = types.ModuleType("sounddevice")
        fake_sd.OutputStream = FakeOutputStream  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

        pb = AudioPlayback()
        levels: list[float] = []
        ok = pb.play_pcm_stream(
            [np.ones(2400, dtype=np.float32) * 0.25, np.ones(2400, dtype=np.float32) * 0.5],
            sample_rate=24000,
            on_level=levels.append,
        )
        assert ok is True
        assert sum(written_blocks) == 4800
        assert any(lvl > 0.2 for lvl in levels)
        assert levels[-1] == 0.0

        # Cancel mid-stream
        cancel = threading.Event()
        written_blocks.clear()

        def _gen():
            yield np.ones(2400, dtype=np.float32) * 0.3
            cancel.set()
            yield np.ones(2400, dtype=np.float32) * 0.3

        ok2 = pb.play_pcm_stream(_gen(), sample_rate=24000, cancel_event=cancel)
        assert ok2 is False
        assert aborted["count"] >= 1

    def test_backchannel_bank_rotation_and_timer_trigger_vs_suppression(self, tmp_path: Path):
        bank = BackchannelBank(cache_dir=tmp_path / "bc", voice_key="test-voice")

        class FakeTTS:
            voice = "test-voice"

            def synthesize(self, text: str):
                # Distinct length per phrase so we can verify rotation
                return np.ones(100 + len(text), dtype=np.float32) * 0.1, 24000

        count = bank.warm_sync(FakeTTS())
        assert count == 3
        c1 = bank.next_clip()
        c2 = bank.next_clip()
        c3 = bank.next_clip()
        c4 = bank.next_clip()
        assert c1 is not None and c2 is not None and c3 is not None and c4 is not None
        assert len(c1[0]) != len(c2[0])
        assert len(c1[0]) == len(c4[0])  # Rotates back around

        # 1) Triggers when delay expires before first clause
        played: list[int] = []
        done_ev = threading.Event()

        def _play(samples: np.ndarray, sr: int) -> None:
            played.append(len(samples))
            done_ev.set()

        t1 = BackchannelTimer(bank=bank, play_fn=_play, delay_ms=60, should_suppress=lambda: False)
        t1.start()
        assert done_ev.wait(timeout=1.0)
        assert t1.fired is True
        assert len(played) == 1

        # 2) Suppressed when first clause arrives before delay
        played.clear()
        t2 = BackchannelTimer(bank=bank, play_fn=_play, delay_ms=120, should_suppress=lambda: False)
        t2.start()
        t2.mark_first_clause()
        time.sleep(0.18)
        assert t2.fired is False
        assert played == []

        # 3) Suppressed when muted/focus (`should_suppress() == True`)
        t3 = BackchannelTimer(bank=bank, play_fn=_play, delay_ms=50, should_suppress=lambda: True)
        t3.start()
        time.sleep(0.12)
        assert t3.fired is False
        assert played == []


# ---------------------------------------------------------------------------
# 7. Claude Code Native Session JSONL Watcher & Deduplication
# ---------------------------------------------------------------------------


class TestClaudeCodeJSONLWatcher:
    def test_extract_claude_assistant_text_filters_non_speech_records(self):
        # User record -> ignored
        assert extract_claude_assistant_text({"type": "user", "message": {"role": "user", "content": "hi"}}) == ("", "")
        # Sidechain -> ignored
        assert extract_claude_assistant_text(
            {"type": "assistant", "isSidechain": True, "message": {"role": "assistant", "content": [{"type": "text", "text": "sub"}]}}
        ) == ("", "")
        # Thinking + tool_use only -> ignored
        assert extract_claude_assistant_text(
            {
                "type": "assistant",
                "message": {
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "internal"},
                        {"type": "tool_use", "name": "Read", "input": {}},
                    ],
                },
            }
        ) == ("", "")
        # Assistant text + tool_use -> extracts ONLY text
        did, txt = extract_claude_assistant_text(
            {
                "type": "assistant",
                "uuid": "u1",
                "message": {
                    "id": "msg_2",
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "secret"},
                        {"type": "text", "text": "Maine file check kar li hai."},
                        {"type": "tool_use", "name": "Bash", "input": {}},
                    ],
                },
            }
        )
        assert did.startswith("msg:msg_2:")
        assert txt == "Maine file check kar li hai."

    def test_watcher_skips_history_picks_up_new_sessions_and_deduplicates(self, tmp_path: Path):
        proj = tmp_path / "projects" / "demo-project"
        proj.mkdir(parents=True)
        existing = proj / "session-old.jsonl"
        existing.write_text(
            json.dumps(
                {
                    "type": "assistant",
                    "uuid": "old-1",
                    "message": {"id": "msg_old", "role": "assistant", "content": [{"type": "text", "text": "Old history reply"}]},
                }
            )
            + "\n",
            encoding="utf-8",
        )

        watcher = ClaudeTranscriptWatcher(projects_dir=tmp_path / "projects")
        # Old history must NOT be replayed
        assert watcher.poll() == []

        # Append a new assistant reply + duplicate replay of the same line
        rec = {
            "type": "assistant",
            "uuid": "new-1",
            "message": {"id": "msg_new", "role": "assistant", "content": [{"type": "text", "text": "Fresh Claude reply!"}]},
        }
        with open(existing, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.write(json.dumps(rec) + "\n")  # Duplicate line

        got = watcher.poll()
        assert got == ["Fresh Claude reply!"]
        assert watcher.poll() == []

        # Brand-new session file created AFTER startup must be read from byte 0
        brand_new = proj / "session-brand-new.jsonl"
        brand_new.write_text(
            json.dumps(
                {
                    "type": "assistant",
                    "uuid": "bn-1",
                    "message": {"id": "msg_bn", "role": "assistant", "content": "New session started!"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        assert watcher.poll() == ["New session started!"]
        assert watcher.poll() == []
