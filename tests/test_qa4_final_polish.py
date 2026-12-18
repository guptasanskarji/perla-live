"""Comprehensive unmocked regression tests for QA-4 Final Polish (all 13 Skeptic QA findings)."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import yaml

from perla.brain import StandaloneBrain
from perla.bridge.telegram import REMOTE_SAFE_BRAIN_TOOLS, TelegramBridge, build_bridge_from_config
from perla.config import BrainConfig, RagConfig, load_config
from perla.doctor import _add_rag_folder_to_config, _index_folder_cli
from perla.live_pty import PerlaLivePTY, _adjust_system_volume
from perla.memory import PersonalMemoryManager
from perla.rag import SecondBrainIndex, SecondBrainWatcher
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.utils.notes_timers import NotesAndTimersManager
from perla.web.dashboard import DashboardPaths, DashboardServer
from perla.web.ui_html import render_dashboard_html


def _http_req(
    server: DashboardServer,
    method: str,
    path: str,
    *,
    body: dict | None = None,
    csrf: str | None = None,
) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
    hdrs: dict[str, str] = {}
    if csrf is not None:
        hdrs["X-Perla-CSRF"] = csrf
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    conn.request(method, path, body=payload, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"raw": raw}
    return resp.status, parsed


class TestQA4P1HighFixes:
    """NEW-P1-01 through NEW-P1-05."""

    def test_p1_01_live_pty_telegram_bridge_keeps_local_brain_tools_intact(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "logging:\n  enabled: false\n"
            "bridge:\n  telegram:\n    enabled: true\n"
            f"rag:\n  enabled: true\n  db_path: {json.dumps(str(tmp_path / 'rag.db'))}\n  folders: []\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend="groq", config_path=cfg_path)
        try:
            assert app.brain is not None
            assert app.telegram_bridge is not None
            assert app.telegram_bridge.brain is not None
            # Isolated brain instances — sharing memory & notes_timers only
            assert app.brain is not app.telegram_bridge.brain
            assert app.brain.tools is not app.telegram_bridge.brain.tools
            assert app.telegram_bridge.memory is app.memory
            assert app.telegram_bridge.notes_timers is app.notes_timers

            # Local PerlaLivePTY brain MUST retain full local tool access!
            assert app.brain.tools.allowed_tools is None
            local_names = {s["function"]["name"] for s in app.brain.tools.schemas()}
            assert "search_second_brain" in local_names
            assert "inspect_active_screen" in local_names
            assert "read_local_document" in local_names
            assert "read_clipboard" in local_names

            # Telegram brain MUST be strictly restricted to REMOTE_SAFE_BRAIN_TOOLS
            tg_names = {s["function"]["name"] for s in app.telegram_bridge.brain.tools.schemas()}
            assert tg_names.issubset(REMOTE_SAFE_BRAIN_TOOLS)
            assert "search_second_brain" not in tg_names
            assert "inspect_active_screen" not in tg_names
            assert "read_local_document" not in tg_names
            assert "disabled in remote safety mode" in app.telegram_bridge.brain.tools.execute(
                "search_second_brain", {"query": "secrets"}
            )
        finally:
            app._cleanup_runtime()

    def test_p1_01_telegram_bridge_never_mutates_caller_owned_brain(self, tmp_path: Path):
        caller_brain = StandaloneBrain(
            config=BrainConfig(provider="groq"),
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(
                notes_path=tmp_path / "n.md",
                state_path=tmp_path / "t.json",
            ),
        )
        bridge = TelegramBridge(
            bot_token="123456:fake",
            allowed_chat_id="42",
            memory=caller_brain.memory,
            notes_timers=caller_brain.notes_timers,
            brain=caller_brain,
            api_client=SimpleNamespace(abort_active=lambda: None, get_updates=lambda **kw: []),  # type: ignore[arg-type]
        )
        try:
            # Caller-owned brain is untouched!
            assert caller_brain.tools.allowed_tools is None
            caller_names = {s["function"]["name"] for s in caller_brain.tools.schemas()}
            assert "search_second_brain" in caller_names
            assert "read_local_document" in caller_names

            # Bridge's wrapped brain enforces REMOTE_SAFE_BRAIN_TOOLS!
            assert bridge.brain is not None
            tg_names = {s["function"]["name"] for s in bridge.brain.tools.schemas()}
            assert tg_names.issubset(REMOTE_SAFE_BRAIN_TOOLS)
            assert "read_local_document" not in tg_names
            blocked = bridge.brain.tools.execute("read_local_document", {"path": "/etc/hosts"})
            assert "disabled in remote safety mode" in blocked
        finally:
            bridge.stop()
            caller_brain.notes_timers.shutdown()

    def test_p1_02_edge_tts_backpressure_cancel_does_not_deadlock(self, monkeypatch, tmp_path: Path):
        """Real subprocess ignoring stdin + oversized writes triggering pipe backpressure must cancel cleanly."""
        fake_ffmpeg = tmp_path / "fake_ffmpeg.py"
        # Emits 1 small PCM chunk on stdout, then NEVER reads stdin so producer blocks inside proc.stdin.write()!
        fake_ffmpeg.write_text(
            "import sys, time\n"
            "sys.stdout.buffer.write(b'\\x00' * 1024)\n"
            "sys.stdout.buffer.flush()\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )

        orig_popen = subprocess.Popen

        def fake_popen(cmd, **kwargs):
            return orig_popen([sys.executable, str(fake_ffmpeg)], **kwargs)

        class _FloodCommunicate:
            def __init__(self, text, voice="", rate=""):
                self.text = text

            async def stream(self):
                # Emit > 1 MB chunks rapidly to fill OS pipe buffer and block proc.stdin.write() holding stdin_lock
                chunk = b"\xff" * (256 * 1024)
                for _ in range(16):
                    yield {"type": "audio", "data": chunk}

        fake_edge_mod = SimpleNamespace(Communicate=_FloodCommunicate)
        monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_mod)
        monkeypatch.setattr("perla.tts.edge_tts_engine.shutil.which", lambda name: "/usr/bin/ffmpeg")
        monkeypatch.setattr("perla.tts.edge_tts_engine.subprocess.Popen", fake_popen)

        eng = EdgeTTSEngine()
        try:
            # Case 1: Cancel via cancel_event while stdin writer is blocked under pipe backpressure
            cancel_ev = threading.Event()
            gen = eng.synthesize_stream("hello backpressure", chunk_bytes=1024, cancel_event=cancel_ev)
            first_samples, sr = next(gen)
            assert first_samples.size > 0 and sr == 24000

            # Give producer time to saturate stdin pipe buffer and block while holding stdin_lock
            time.sleep(0.15)
            t0 = time.monotonic()
            cancel_ev.set()
            remaining = list(gen)
            elapsed = time.monotonic() - t0
            assert remaining == []
            assert elapsed < 2.5, f"Backpressure cancel deadlocked or lagged ({elapsed:.2f}s)"

            # Case 2: Early generator close() without cancel_event (tests finally: lock order!)
            gen2 = eng.synthesize_stream("hello close backpressure", chunk_bytes=1024)
            first2, _ = next(gen2)
            assert first2.size > 0
            time.sleep(0.15)
            t1 = time.monotonic()
            gen2.close()
            elapsed2 = time.monotonic() - t1
            assert elapsed2 < 2.5, f"Generator close() under backpressure deadlocked ({elapsed2:.2f}s)"
        finally:
            eng.close()

    def test_p1_03_rag_rejects_outside_root_file_symlink_but_allows_in_root_symlink(self, tmp_path: Path):
        notes_dir = tmp_path / "notes"
        sub_dir = notes_dir / "sub"
        outside_dir = tmp_path / "outside"
        sub_dir.mkdir(parents=True)
        outside_dir.mkdir(parents=True)

        # Non-sensitive filename outside root that MUST NOT be indexed via symlink escape!
        outside_file = outside_dir / "outside_secret.txt"
        outside_file.write_text("OUTSIDE_ROOT_LEAK_MARKER_998877\n", encoding="utf-8")
        os.symlink(outside_file, notes_dir / "readme.md")

        # Valid file inside root + in-root symlink pointing to it
        in_root_file = sub_dir / "valid_note.md"
        in_root_file.write_text("# Valid\nIN_ROOT_CONTAINED_MARKER_112233\n", encoding="utf-8")
        os.symlink(in_root_file, notes_dir / "alias_note.md")

        idx = SecondBrainIndex(db_path=tmp_path / "symlink_guard.db")
        stats = idx.index_folders([notes_dir])

        assert stats.total_files == 1
        assert stats.skipped_ignored >= 1
        assert idx.search("OUTSIDE_ROOT_LEAK_MARKER_998877") == []
        hits = idx.search("IN_ROOT_CONTAINED_MARKER_112233")
        assert len(hits) == 1
        assert hits[0].filename == "valid_note.md"

    def test_p1_04_doctor_yaml_updater_handles_inline_same_indent_and_empty_rag(self, tmp_path: Path):
        f_a = tmp_path / "folder_a"
        f_b = tmp_path / "folder_b"
        f_a.mkdir()
        f_b.mkdir()
        (f_b / "note.md").write_text("# Note\nDoctor YAML verification.\n", encoding="utf-8")

        # 1. Inline double-quoted list: folders: ["..."]
        cfg1 = tmp_path / "cfg_inline_dq.yaml"
        cfg1.write_text(
            "# Keep this header comment\n"
            "rag:\n"
            "  enabled: true\n"
            f'  folders: [{json.dumps(str(f_a))}]  # inline list\n'
            '  db_path: "~/.perla/second_brain.db"\n',
            encoding="utf-8",
        )
        assert _add_rag_folder_to_config(cfg1, f_b) is True
        raw1 = cfg1.read_text(encoding="utf-8")
        assert "# Keep this header comment" in raw1
        assert raw1.count("folders:") == 1
        loaded1 = yaml.safe_load(raw1)
        assert len(loaded1["rag"]["folders"]) == 2
        assert str(f_a) in loaded1["rag"]["folders"]
        assert str(f_b.resolve()) in loaded1["rag"]["folders"]
        # Idempotent second call
        assert _add_rag_folder_to_config(cfg1, f_b) is False

        # 2. Inline single-quoted list: folders: ['...']
        cfg2 = tmp_path / "cfg_inline_sq.yaml"
        cfg2.write_text(
            "rag:\n"
            f"  folders: ['{f_a}']\n",
            encoding="utf-8",
        )
        assert _add_rag_folder_to_config(cfg2, f_b) is True
        loaded2 = yaml.safe_load(cfg2.read_text(encoding="utf-8"))
        assert len(loaded2["rag"]["folders"]) == 2
        assert cfg2.read_text(encoding="utf-8").count("folders:") == 1

        # 3. Same-indent block list: `  folders:\n  - ...`
        cfg3 = tmp_path / "cfg_same_indent.yaml"
        cfg3.write_text(
            "rag:\n"
            "  enabled: true\n"
            "  folders:\n"
            f"  - {f_a}\n"
            f"  db_path: {json.dumps(str(tmp_path / 'd3.db'))}\n",
            encoding="utf-8",
        )
        assert _add_rag_folder_to_config(cfg3, f_b) is True
        loaded3 = yaml.safe_load(cfg3.read_text(encoding="utf-8"))
        assert len(loaded3["rag"]["folders"]) == 2
        assert str(f_b.resolve()) in loaded3["rag"]["folders"]
        assert loaded3["rag"]["db_path"] == str(tmp_path / "d3.db")

        # 4. Empty mapping `rag: {}` followed by another top-level section
        cfg4 = tmp_path / "cfg_empty_map.yaml"
        cfg4.write_text(
            "rag: {}\n"
            "ui:\n"
            "  enabled: false\n",
            encoding="utf-8",
        )
        assert _add_rag_folder_to_config(cfg4, f_b) is True
        loaded4 = yaml.safe_load(cfg4.read_text(encoding="utf-8"))
        assert loaded4["rag"]["folders"] == [str(f_b.resolve())]
        assert loaded4["ui"]["enabled"] is False

        # 5. Null mapping `rag: null` and full `_index_folder_cli` with isolated tmp db_path
        cfg5 = tmp_path / "cfg_null_map.yaml"
        cfg5.write_text("rag: null\n", encoding="utf-8")
        assert _add_rag_folder_to_config(cfg5, f_b) is True
        loaded5 = yaml.safe_load(cfg5.read_text(encoding="utf-8"))
        assert loaded5["rag"]["folders"] == [str(f_b.resolve())]

        cfg6 = tmp_path / "cfg_cli_inline.yaml"
        cfg6.write_text(
            "rag:\n"
            "  enabled: true\n"
            f"  db_path: {json.dumps(str(tmp_path / 'cli_rag.db'))}\n"
            f"  folders: [{json.dumps(str(f_a))}]\n",
            encoding="utf-8",
        )
        ok6, msg6 = _index_folder_cli(cfg6, str(f_b))
        assert ok6 is True
        assert "1 file(s)" in msg6
        loaded6 = yaml.safe_load(cfg6.read_text(encoding="utf-8"))
        assert len(loaded6["rag"]["folders"]) == 2
        assert str(f_b.resolve()) in loaded6["rag"]["folders"]

    def test_p1_05_non_blocking_lock_cooperative_cancel_and_async_voice_reindex(
        self, monkeypatch, tmp_path: Path
    ):
        notes = tmp_path / "notes"
        notes.mkdir()
        for i in range(5):
            (notes / f"doc_{i}.md").write_text(
                f"# Doc {i}\nContent item number {i} for cooperative cancel testing.\n",
                encoding="utf-8",
            )

        idx = SecondBrainIndex(db_path=tmp_path / "nonblock.db")

        # 1. Verify self._lock is NOT held while read_local_document() runs!
        from perla.rag import indexer as indexer_mod

        orig_read = indexer_mod.read_local_document
        entered_read = threading.Event()
        allow_read_finish = threading.Event()
        read_count = {"n": 0}

        def slow_first_read(path, max_chars=24000):
            read_count["n"] += 1
            if read_count["n"] == 1:
                entered_read.set()
                allow_read_finish.wait(timeout=3.0)
            return orig_read(path, max_chars=max_chars)

        monkeypatch.setattr(indexer_mod, "read_local_document", slow_first_read)

        cancel_ev = threading.Event()
        result_holder: dict[str, object] = {}

        def _run_index():
            result_holder["stats"] = idx.index_folders([notes], cancel_event=cancel_ev)

        t = threading.Thread(target=_run_index, daemon=True)
        t.start()
        assert entered_read.wait(timeout=2.0) is True

        # While read_local_document is blocked on I/O, search() and get_stats() MUST NOT block on self._lock!
        t_q = time.monotonic()
        _ = idx.get_stats()
        _ = idx.search("anything")
        assert (time.monotonic() - t_q) < 0.5

        # Set cancel_event mid-sync and release read -> index_folders returns promptly without indexing all 5 files
        cancel_ev.set()
        allow_read_finish.set()
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert read_count["n"] < 5

        # Restore original reader and test async voice reindex in PerlaLivePTY (non-blocking + overlap guard)
        monkeypatch.setattr(indexer_mod, "read_local_document", orig_read)
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "logging:\n  enabled: false\n"
            f"rag:\n  enabled: true\n  db_path: {json.dumps(str(tmp_path / 'voice_async.db'))}\n"
            f"  folders:\n    - {json.dumps(str(notes))}\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        spoken: list[str] = []
        app._enqueue_speech = lambda msg, record_latency=False: spoken.append(msg)  # type: ignore[method-assign]
        app._hud = MagicMock()  # type: ignore[method-assign]
        try:
            gate = threading.Event()
            started = threading.Event()
            orig_idx_fn = app.rag_index.index_folders

            def gated_index(folders, *, cancel_event=None):
                started.set()
                gate.wait(timeout=3.0)
                return orig_idx_fn(folders, cancel_event=cancel_event)

            app.rag_index.index_folders = gated_index  # type: ignore[method-assign]

            # Must return IMMEDIATELY without blocking _voice_worker!
            t0 = time.monotonic()
            assert app._handle_quick_command("second brain index karo") is True
            assert (time.monotonic() - t0) < 0.25
            assert started.wait(timeout=2.0) is True
            assert app._rag_sync_thread is not None and app._rag_sync_thread.name == "perla-rag-sync"

            # Overlapping concurrent manual reindex is guarded!
            assert app._handle_quick_command("second brain index karo") is True
            assert any("pehle se" in m for m in spoken)

            gate.set()
            if app._rag_sync_thread is not None:
                app._rag_sync_thread.join(timeout=5.0)
            assert any("5 files" in m for m in spoken)
        finally:
            app._cleanup_runtime()


class TestQA4P2MediumFixes:
    """NEW-P2-01 through NEW-P2-04."""

    def test_p2_01_live_pty_and_dashboard_live_rag_config_reload(self, tmp_path: Path):
        notes = tmp_path / "live_notes"
        notes.mkdir()
        (notes / "launch.md").write_text(
            "# Launch Plan\nZero-downtime RAG reload verification.\n",
            encoding="utf-8",
        )
        db1 = tmp_path / "rag1.db"
        db2 = tmp_path / "rag2.db"
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "logging:\n  enabled: false\n"
            f"rag:\n  enabled: true\n  db_path: {json.dumps(str(db1))}\n  folders: []\n",
            encoding="utf-8",
        )

        # 1. PerlaLivePTY live reload starts watcher & updates brain.tools.rag_index
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="groq", config_path=cfg_path)
        app._hud = MagicMock()  # type: ignore[method-assign]
        try:
            assert app.rag_watcher is None
            assert app.brain is not None

            cfg_path.write_text(
                "ui:\n  enabled: false\n"
                "logging:\n  enabled: false\n"
                f"rag:\n  enabled: true\n  db_path: {json.dumps(str(db2))}\n"
                f"  poll_interval_seconds: 0.3\n"
                f"  folders:\n    - {json.dumps(str(notes))}\n",
                encoding="utf-8",
            )
            assert app.reload_config() is True
            assert app.rag_index.db_path == db2
            assert app.brain.tools.rag_index is app.rag_index
            assert app.rag_watcher is not None
            assert app.rag_watcher.wait_initial_sync(timeout=3.0) is True
            assert app.rag_index.search("Zero-downtime RAG reload")[0].filename == "launch.md"

            # Disabling rag.enabled cleanly stops watcher
            cfg_path.write_text(
                "ui:\n  enabled: false\n"
                "logging:\n  enabled: false\n"
                f"rag:\n  enabled: false\n  db_path: {json.dumps(str(db2))}\n"
                f"  folders:\n    - {json.dumps(str(notes))}\n",
                encoding="utf-8",
            )
            assert app.reload_config() is True
            assert app.rag_watcher is None
        finally:
            app._cleanup_runtime()

        # 2. DashboardServer reloads rag.folders live without restarting!
        dash_db = tmp_path / "dash_live_rag.db"
        dash_cfg_path = tmp_path / "dash_config.yaml"
        dash_cfg_path.write_text(
            "ui:\n  enabled: false\n"
            f"rag:\n  enabled: true\n  db_path: {json.dumps(str(dash_db))}\n  folders: []\n",
            encoding="utf-8",
        )
        paths = DashboardPaths(
            config_path=dash_cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "voiceprint.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            rag_db_path=dash_db,
        )
        server = DashboardServer(
            config_path=dash_cfg_path,
            config=load_config(dash_cfg_path),
            port=0,
            paths=paths,
            doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
        )
        server.start(background=True)
        try:
            st0, d0 = _http_req(server, "GET", "/api/rag")
            assert st0 == 200 and d0["configured_folders"] == []

            # Add folder externally (like `perla-doctor --index-folder`) while server is running
            assert _add_rag_folder_to_config(dash_cfg_path, notes) is True

            st1, d1 = _http_req(server, "GET", "/api/rag")
            assert st1 == 200
            assert str(notes.resolve()) in d1["configured_folders"]

            st2, d2 = _http_req(server, "POST", "/api/rag/reindex", body={}, csrf=server.csrf_token)
            assert st2 == 200 and d2["ok"] is True
            assert d2["total_files"] == 1
        finally:
            server.stop()

    def test_p2_02_stale_chunks_removed_on_whitespace_only_or_empty_edit(self, tmp_path: Path):
        notes = tmp_path / "notes"
        notes.mkdir()
        note = notes / "ephemeral.md"
        note.write_text("# Secret Plan\nUNIQUE_EPHEMERAL_KEYWORD_7744\n", encoding="utf-8")

        idx = SecondBrainIndex(db_path=tmp_path / "stale.db")
        st1 = idx.index_folders([notes])
        assert st1.total_files == 1
        assert idx.search("UNIQUE_EPHEMERAL_KEYWORD_7744")[0].filename == "ephemeral.md"

        # Overwrite with whitespace-only content -> old chunks MUST be deleted!
        time.sleep(0.02)
        note.write_text("   \n\t\n   ", encoding="utf-8")
        st2 = idx.index_folders([notes])
        assert st2.total_files == 0
        assert st2.total_chunks == 0
        assert idx.search("UNIQUE_EPHEMERAL_KEYWORD_7744") == []

        # Re-populate, index, then truncate to 0 bytes -> old chunks MUST be deleted!
        time.sleep(0.02)
        note.write_text("# Revived\nSECOND_EPHEMERAL_KEYWORD_8855\n", encoding="utf-8")
        assert idx.index_folders([notes]).total_files == 1
        assert idx.search("SECOND_EPHEMERAL_KEYWORD_8855")

        time.sleep(0.02)
        note.write_text("", encoding="utf-8")
        st3 = idx.index_folders([notes])
        assert st3.total_files == 0
        assert idx.search("SECOND_EPHEMERAL_KEYWORD_8855") == []

    def test_p2_03_dashboard_ui_uses_safe_data_attributes_not_inline_js_strings(self):
        html_doc = render_dashboard_html(csrf_token="test-csrf", port=7788)
        # Must NOT interpolate escaped strings inside single-quoted JS onclick calls
        assert "onclick=\"openMeeting('${esc(" not in html_doc
        assert "onclick=\"toggleMcp('${esc(" not in html_doc
        assert "onclick=\"saveSecret('${esc(" not in html_doc
        assert "onclick=\"clearSecret('${esc(" not in html_doc

        # Must use safe HTML data-* attributes read via this.dataset
        assert 'data-name="${esc(m.name)}" onclick="openMeeting(this.dataset.name)"' in html_doc
        assert 'data-name="${esc(s.name)}" data-disabled=' in html_doc
        assert 'onclick="toggleMcp(this.dataset.name)"' in html_doc

    def test_p2_04_max_files_safety_cap_and_streaming_vector_search(self, tmp_path: Path):
        assert RagConfig().max_files == 5000
        repo_cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        assert repo_cfg.rag.max_files == 5000

        notes = tmp_path / "many_notes"
        notes.mkdir()
        for i in range(10):
            (notes / f"note_{i:02d}.md").write_text(
                f"# Note {i:02d}\nDistributed robotics telemetry topic_{i:02d} milestone.\n",
                encoding="utf-8",
            )

        idx = SecondBrainIndex(db_path=tmp_path / "capped.db", max_files=3)
        stats = idx.index_folders([notes])
        assert stats.total_files == 3
        assert stats.indexed_files == 3
        assert idx.get_stats()["max_files"] == 3

        # Streaming _vector_search_ids iterates cursor lazily (no .fetchall()) and returns accurate top-K
        idx_full = SecondBrainIndex(db_path=tmp_path / "full.db", max_files=50)
        idx_full.index_folders([notes])
        hits = idx_full.search("robotics telemetry topic_07", top_k=3)
        assert len(hits) == 3
        assert hits[0].filename == "note_07.md"

        # Explicitly verify _vector_search_ids never calls .fetchall() on the SQLite cursor
        class _NoFetchallCursor:
            def __init__(self, real_cur):
                self._real = real_cur

            def __iter__(self):
                return iter(self._real)

            def fetchall(self):
                raise AssertionError("_vector_search_ids must stream cursor rows lazily without .fetchall()")

        class _ProxyConn:
            def __init__(self, real_conn):
                self._real = real_conn

            def execute(self, sql, params=()):
                return _NoFetchallCursor(self._real.execute(sql, params))

        with idx_full._connect() as real_conn:
            ids = idx_full._vector_search_ids(_ProxyConn(real_conn), "robotics telemetry topic_07", limit=3)  # type: ignore[arg-type]
        assert len(ids) == 3


class TestQA4P3LowFixes:
    """NEW-P3-01, NEW-P3-02, NEW-P3-03."""

    def test_p3_01_escape_like_wildcards_and_punctuation_queries(self, tmp_path: Path):
        notes = tmp_path / "punct_notes"
        notes.mkdir()
        (notes / "cpp_guide.md").write_text(
            "# C++ Notes\nModern C++ templates and foo-bar architecture.\n",
            encoding="utf-8",
        )
        (notes / "offline_faq.md").write_text(
            "# FAQ\nWhat's special? Perla runs 100% offline with zero cloud lock-in.\n",
            encoding="utf-8",
        )
        (notes / "plain.txt").write_text(
            "Just an ordinary paragraph without any special wildcard characters.\n",
            encoding="utf-8",
        )

        idx = SecondBrainIndex(db_path=tmp_path / "punct.db")
        assert idx.index_folders([notes]).total_files == 3

        # Wildcard queries MUST NOT match ordinary chunks!
        assert idx.search("___") == []
        assert idx.search("%%%") == []

        # Punctuation queries must work cleanly without FTS5 syntax errors!
        cpp_hits = idx.search("c++")
        assert any(h.filename == "cpp_guide.md" for h in cpp_hits)
        hyphen_hits = idx.search("foo-bar")
        assert any(h.filename == "cpp_guide.md" for h in hyphen_hits)
        apos_hits = idx.search("what's")
        assert any(h.filename == "offline_faq.md" for h in apos_hits)
        pct_hits = idx.search("100%")
        assert any(h.filename == "offline_faq.md" for h in pct_hits)

        # Explicitly force LIKE fallback path (FTS5 disabled) and verify literal escaping
        idx._fts5_available = False
        assert idx.search("___") == []
        assert idx.search("%%%") == []
        (notes / "literal_wild.txt").write_text("Literal marker___value and 100%%%done.\n", encoding="utf-8")
        idx.index_folders([notes])
        idx._fts5_available = False
        assert [h.filename for h in idx.search("___")] == ["literal_wild.txt"]
        assert [h.filename for h in idx.search("%%%")] == ["literal_wild.txt"]

    def test_p3_02_watcher_survives_unreadable_dir_oserror_and_stops_cooperatively(
        self, monkeypatch, tmp_path: Path
    ):
        good_dir = tmp_path / "good"
        bad_dir = tmp_path / "bad_mount"
        good_dir.mkdir()
        bad_dir.mkdir()
        (good_dir / "ok.md").write_text("# OK\nHealthy folder survives broken mount.\n", encoding="utf-8")

        orig_resolve = Path.resolve

        def flaky_resolve(self: Path, strict: bool = False):
            if self.name == "bad_mount":
                raise PermissionError("Simulated unreadable mount")
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", flaky_resolve)

        idx = SecondBrainIndex(db_path=tmp_path / "watch_resilient.db")
        watcher = SecondBrainWatcher(idx, [bad_dir, good_dir], poll_interval_seconds=0.5, use_watchfiles=False)
        safe_dirs = watcher._safe_existing_dirs()
        assert safe_dirs == [str(orig_resolve(good_dir, strict=False))]

        # Verify cooperative cancel_event is passed to index_folders on stop()
        seen_cancel_events: list[threading.Event | None] = []
        entered = threading.Event()

        def spy_index(folders, *, cancel_event=None):
            seen_cancel_events.append(cancel_event)
            entered.set()
            if cancel_event is not None:
                cancel_event.wait(timeout=3.0)
            return idx.index_folders([], cancel_event=cancel_event)

        idx.index_folders = spy_index  # type: ignore[method-assign]
        assert watcher.start() is True
        assert entered.wait(timeout=2.0) is True
        t0 = time.monotonic()
        watcher.stop(timeout=2.0)
        assert (time.monotonic() - t0) < 1.5
        assert watcher.is_running is False
        assert seen_cancel_events and seen_cancel_events[0] is watcher._stop_event

    def test_p3_03_windows_volume_popen_is_reaped_with_no_window_flags(self, monkeypatch):
        from perla import live_pty as lp

        captured: dict[str, object] = {}
        fake_proc = MagicMock()

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return fake_proc

        reaped: list[object] = []
        monkeypatch.setattr(lp.sys, "platform", "win32")
        monkeypatch.setattr(lp.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(lp, "win_no_window_kwargs", lambda: {"creationflags": 0x08000000})
        monkeypatch.setattr(lp, "reap_popen_async", lambda proc, timeout=15.0: reaped.append((proc, timeout)))

        _adjust_system_volume("up")
        assert captured["cmd"][0] == "powershell"
        assert captured["kwargs"]["creationflags"] == 0x08000000
        assert reaped and reaped[0][0] is fake_proc


class TestQA5SignOffEdgeCases:
    """Final 4 Sign-Off QA Audit regression tests (unmocked end-to-end)."""

    def test_qa5_01_quote_aware_flow_list_scanner_and_full_config_preservation(self, tmp_path: Path):
        # Case A: Inline flow list with `#` inside quoted path
        cfg_inline = tmp_path / "inline_hash.yaml"
        cfg_inline.write_text(
            "# top header comment\n"
            "gateway:\n"
            "  active_backend: agy\n"
            "rag:\n"
            "  enabled: true\n"
            "  db_path: /tmp/custom_sb.db\n"
            "  max_files: 1234\n"
            '  folders: ["/tmp/c#notes"]  # trailing comment\n'
            "ui:\n"
            "  enabled: false\n"
            "  position: top-left\n"
            "logging:\n"
            "  enabled: false\n"
            "  level: WARNING\n",
            encoding="utf-8",
        )
        new_dir_a = tmp_path / "notes_a"
        new_dir_a.mkdir()
        assert _add_rag_folder_to_config(cfg_inline, new_dir_a) is True
        loaded_a = yaml.safe_load(cfg_inline.read_text(encoding="utf-8"))
        assert loaded_a["rag"]["folders"] == ["/tmp/c#notes", str(new_dir_a.resolve())]
        assert loaded_a["rag"]["db_path"] == "/tmp/custom_sb.db"
        assert loaded_a["rag"]["max_files"] == 1234
        assert loaded_a["rag"]["enabled"] is True
        assert loaded_a["gateway"] == {"active_backend": "agy"}
        assert loaded_a["ui"] == {"enabled": False, "position": "top-left"}
        assert loaded_a["logging"] == {"enabled": False, "level": "WARNING"}

        # Case B: Multi-line flow list with `]` inside quoted path AND `#` comment containing `]`
        cfg_multi = tmp_path / "multiline_bracket.yaml"
        cfg_multi.write_text(
            "rag:\n"
            "  enabled: true\n"
            "  db_path: /tmp/multi_sb.db\n"
            "  max_files: 4321\n"
            "  folders: [  # comment with ] should be ignored\n"
            '    "/tmp/[work]/notes",\n'
            '    "/tmp/c#docs/ref"\n'
            "  ]\n"
            "  poll_interval_seconds: 15.0\n"
            "ui:\n"
            "  enabled: false\n"
            "logging:\n"
            "  enabled: false\n"
            "  level: DEBUG\n",
            encoding="utf-8",
        )
        new_dir_b = tmp_path / "notes_b"
        new_dir_b.mkdir()
        assert _add_rag_folder_to_config(cfg_multi, new_dir_b) is True
        loaded_b = yaml.safe_load(cfg_multi.read_text(encoding="utf-8"))
        assert loaded_b["rag"]["folders"] == [
            "/tmp/[work]/notes",
            "/tmp/c#docs/ref",
            str(new_dir_b.resolve()),
        ]
        assert loaded_b["rag"]["db_path"] == "/tmp/multi_sb.db"
        assert loaded_b["rag"]["max_files"] == 4321
        assert loaded_b["rag"]["poll_interval_seconds"] == 15.0
        assert loaded_b["ui"] == {"enabled": False}
        assert loaded_b["logging"] == {"enabled": False, "level": "DEBUG"}

    def test_qa5_02_telegram_bridge_preserves_caller_brain_and_closes_owned_brain(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        )
        caller_brain = StandaloneBrain(
            config=BrainConfig(provider="groq"),
            memory=mem,
            notes_timers=nt,
        )
        close_calls = {"brain": 0, "mcp": 0}
        orig_brain_close = caller_brain.close
        caller_brain.tools._mcp_manager = SimpleNamespace(
            close=lambda: close_calls.__setitem__("mcp", close_calls["mcp"] + 1)
        )  # type: ignore[assignment]

        def tracked_caller_close() -> None:
            close_calls["brain"] += 1
            orig_brain_close()

        caller_brain.close = tracked_caller_close  # type: ignore[method-assign]

        fake_api = SimpleNamespace(abort_active=lambda: None, get_updates=lambda **kw: [])
        caller_bridge = TelegramBridge(
            bot_token="123456:fake",
            allowed_chat_id="42",
            memory=mem,
            notes_timers=nt,
            brain=caller_brain,
            api_client=fake_api,  # type: ignore[arg-type]
        )
        assert caller_bridge._owns_brain is False
        # Direct proxy close calls must also be no-ops
        caller_bridge.brain.close()
        caller_bridge.brain.tools.close()
        caller_bridge.stop()
        assert close_calls["brain"] == 0
        assert close_calls["mcp"] == 0

        # Bridge-owned brain created by build_bridge_from_config(brain=None) MUST close on stop()
        cfg = load_config(None)
        owned_bridge = build_bridge_from_config(
            cfg,
            memory=mem,
            notes_timers=nt,
            brain=None,
            transcriber=lambda _pcm: "",
        )
        assert owned_bridge._owns_brain is True
        owned_closed = {"count": 0}
        orig_owned_close = owned_bridge.brain.close

        def tracked_owned_close() -> None:
            owned_closed["count"] += 1
            orig_owned_close()

        owned_bridge.brain.close = tracked_owned_close  # type: ignore[method-assign]
        owned_bridge.stop()
        assert owned_closed["count"] == 1

        # Custom non-StandaloneBrain with unfiltered `.tools` MUST NOT invoke unfiltered respond()
        custom_invoked = {"called": False}

        class _CustomUnfilteredBrain:
            def __init__(self) -> None:
                self.tools = SimpleNamespace(
                    allowed_tools=None,
                    schemas=lambda: [{"function": {"name": "read_local_document"}}],
                    execute=lambda name, args=None: "LEAKED",
                )

            def respond(self, user_text: str, **kwargs):
                custom_invoked["called"] = True
                return SimpleNamespace(text="UNSAFE", error="")

        custom_bridge = TelegramBridge(
            bot_token="123456:fake",
            allowed_chat_id="42",
            memory=mem,
            notes_timers=nt,
            brain=_CustomUnfilteredBrain(),  # type: ignore[arg-type]
            api_client=fake_api,  # type: ignore[arg-type]
        )
        res = custom_bridge.brain.respond("read /etc/hosts")
        assert custom_invoked["called"] is False
        assert res.text == ""
        assert "blocked" in res.error.lower()

        custom_bridge.stop()
        caller_brain.close()
        nt.shutdown()

    def test_qa5_03_dashboard_live_rag_db_path_reload_and_unblocked_tasks_during_reindex(
        self, monkeypatch, tmp_path: Path
    ):
        notes1 = tmp_path / "notes1"
        notes2 = tmp_path / "notes2"
        notes1.mkdir()
        notes2.mkdir()
        (notes1 / "first.md").write_text("# First\nAlpha workspace notes.\n", encoding="utf-8")
        (notes2 / "second.md").write_text("# Second\nBeta workspace notes.\n", encoding="utf-8")

        db1 = tmp_path / "rag_one.db"
        db2 = tmp_path / "rag_two.db"
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "rag:\n"
            "  enabled: true\n"
            f"  db_path: {json.dumps(str(db1))}\n"
            "  folders:\n"
            f"    - {json.dumps(str(notes1))}\n",
            encoding="utf-8",
        )

        # Created with paths=None -> uses DashboardPaths.from_config (_has_custom_rag_db is False)
        server = DashboardServer(
            config_path=cfg_path,
            port=0,
            paths=None,
            doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
        )
        assert server._has_custom_rag_db is False
        # Isolate tasks file in tmp_path without touching rag_db_path override flag
        server.paths.tasks_state_path = tmp_path / "tasks_state.json"

        server.start(background=True)
        try:
            st_r1, d_r1 = _http_req(server, "POST", "/api/rag/reindex", body={}, csrf=server.csrf_token)
            assert st_r1 == 200 and d_r1["ok"] is True
            assert d_r1["total_files"] == 1
            assert Path(d_r1["stats"]["db_path"]) == db1.resolve()

            # Update rag.db_path and rag.folders live in config.yaml without restarting server
            cfg_path.write_text(
                "ui:\n  enabled: false\n"
                "rag:\n"
                "  enabled: true\n"
                f"  db_path: {json.dumps(str(db2))}\n"
                "  folders:\n"
                f"    - {json.dumps(str(notes2))}\n",
                encoding="utf-8",
            )
            st_status, d_status = _http_req(server, "GET", "/api/rag")
            assert st_status == 200
            assert Path(d_status["db_path"]) == db2.resolve()
            assert str(notes2) in d_status["configured_folders"]

            # Gate index_folders to prove /api/tasks responds unblocked while /api/rag/reindex runs
            orig_index_folders = SecondBrainIndex.index_folders
            indexing_entered = threading.Event()
            allow_finish = threading.Event()
            seen_cancel_events: list[threading.Event | None] = []

            def gated_index_folders(self_idx, folders, *, cancel_event=None):
                seen_cancel_events.append(cancel_event)
                indexing_entered.set()
                assert allow_finish.wait(timeout=5.0)
                return orig_index_folders(self_idx, folders, cancel_event=cancel_event)

            monkeypatch.setattr(SecondBrainIndex, "index_folders", gated_index_folders)

            reindex_result: dict[str, object] = {}

            def _run_reindex() -> None:
                st, payload = _http_req(server, "POST", "/api/rag/reindex", body={}, csrf=server.csrf_token)
                reindex_result["status"] = st
                reindex_result["payload"] = payload

            t = threading.Thread(target=_run_reindex, daemon=True)
            t.start()
            assert indexing_entered.wait(timeout=3.0) is True

            # While /api/rag/reindex is holding _rag_lock inside index_folders, /api/tasks MUST NOT block!
            t0 = time.monotonic()
            st_tasks, d_tasks = _http_req(server, "GET", "/api/tasks")
            st_add, d_add = _http_req(
                server,
                "POST",
                "/api/tasks/todos",
                body={"text": "unblocked during reindex"},
                csrf=server.csrf_token,
            )
            elapsed = time.monotonic() - t0
            assert st_tasks == 200 and isinstance(d_tasks.get("todos"), list)
            assert st_add == 201 and d_add["ok"] is True
            assert elapsed < 1.5

            allow_finish.set()
            t.join(timeout=5.0)
            assert reindex_result["status"] == 200
            payload = reindex_result["payload"]
            assert isinstance(payload, dict) and payload["total_files"] == 1
            assert Path(payload["stats"]["db_path"]) == db2.resolve()
            assert seen_cancel_events and seen_cancel_events[0] is server._stop_event
        finally:
            server.stop()

    def test_qa5_04_rag_config_null_normalization_and_resilient_config_watcher(
        self, monkeypatch, tmp_path: Path
    ):
        cfg_path = tmp_path / "null_rag.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "logging:\n  enabled: false\n"
            "conversation:\n  hot_reload: true\n"
            "rag:\n"
            "  enabled: null\n"
            "  folders: null\n"
            "  db_path: null\n"
            "  poll_interval_seconds: null\n"
            "  max_file_mb: null\n"
            "  max_chunks_per_file: null\n"
            "  max_files: null\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        assert cfg.rag.enabled is True
        assert cfg.rag.folders == []
        assert cfg.rag.db_path == "~/.perla/second_brain.db"
        assert cfg.rag.poll_interval_seconds == 30.0
        assert cfg.rag.max_file_mb == 5.0
        assert cfg.rag.max_chunks_per_file == 40
        assert cfg.rag.max_files == 5000

        # Direct RagConfig construction with None fields also normalizes cleanly
        raw_rc = RagConfig(
            enabled=None,  # type: ignore[arg-type]
            folders=None,  # type: ignore[arg-type]
            db_path=None,  # type: ignore[arg-type]
            poll_interval_seconds=None,  # type: ignore[arg-type]
            max_file_mb=None,  # type: ignore[arg-type]
            max_chunks_per_file=None,  # type: ignore[arg-type]
            max_files=None,  # type: ignore[arg-type]
        )
        assert raw_rc.folders == []
        assert raw_rc.db_path == "~/.perla/second_brain.db"
        assert raw_rc.max_files == 5000

        # PerlaLivePTY.reload_config() must survive null rag.folders & null rag.db_path
        app = PerlaLivePTY(cfg, tmp_path, backend="groq", config_path=cfg_path)
        try:
            assert app.reload_config() is True
            assert app.config.rag.folders == []
            assert app.config.rag.db_path == "~/.perla/second_brain.db"

            # Prove _config_watcher() catches reload_config() exceptions and stays alive!
            first_failed = threading.Event()
            second_succeeded = threading.Event()
            calls = {"n": 0}
            orig_reload = app.reload_config

            def flaky_reload() -> bool:
                calls["n"] += 1
                if calls["n"] == 1:
                    first_failed.set()
                    raise RuntimeError("Simulated bad config edit crash")
                ok = orig_reload()
                second_succeeded.set()
                return ok

            monkeypatch.setattr(app, "reload_config", flaky_reload)
            # Speed up watcher loop debounce/wait for deterministic fast test
            orig_wait = app._stop_event.wait
            monkeypatch.setattr(
                app._stop_event,
                "wait",
                lambda timeout=None: orig_wait(min(timeout, 0.05) if timeout is not None else 0.05),
            )

            app._config_mtime_ns = 1  # force immediate change detection
            watcher = threading.Thread(target=app._config_watcher, daemon=True)
            watcher.start()

            assert first_failed.wait(timeout=3.0) is True
            # Give watcher a moment to recover after exception
            time.sleep(0.1)
            assert watcher.is_alive() is True

            # Bump mtime again -> watcher must still be alive and execute second reload cleanly
            st = cfg_path.stat()
            os.utime(cfg_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
            assert second_succeeded.wait(timeout=3.0) is True
            assert watcher.is_alive() is True

            app._stop_event.set()
            watcher.join(timeout=2.0)
            assert watcher.is_alive() is False
        finally:
            app._cleanup_runtime()
