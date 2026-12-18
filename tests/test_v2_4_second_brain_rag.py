"""Comprehensive unmocked tests for V2-4: Local 'Second Brain' Folder RAG."""

from __future__ import annotations

import http.client
import json
import os
import sqlite3
import threading
import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

from perla.brain.tools import BrainToolRegistry
from perla.config import load_config
from perla.doctor import _check_second_brain_rag, _index_folder_cli
from perla.live_pty import PerlaLivePTY
from perla.rag import (
    SecondBrainIndex,
    SecondBrainWatcher,
    chunk_document_text,
    format_citations,
    parse_rag_voice_command,
)
from perla.web.dashboard import DashboardPaths, DashboardServer


def _create_minimal_xlsx(dest: Path) -> Path:
    """Create a valid minimal OOXML .xlsx file using pure stdlib zipfile."""
    shared_strings = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="4" uniqueCount="4">'
        "<si><t>Category</t></si>"
        "<si><t>BudgetINR</t></si>"
        "<si><t>Groceries</t></si>"
        "<si><t>Rent</t></si>"
        "</sst>"
    )
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>8500</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><v>22000</v></c></row>'
        "</sheetData>"
        "</worksheet>"
    )
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", shared_strings)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)
    return dest


def _create_minimal_pptx(dest: Path) -> Path:
    """Create a valid minimal OOXML .pptx file with 2 slides using pure stdlib zipfile."""
    slide1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:p>"
        "<a:r><a:t>Architecture Deck</a:t></a:r><a:r><a:t>Offline Voice Assistant</a:t></a:r>"
        "</a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    slide2 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:p>"
        "<a:r><a:t>Python Pipeline</a:t></a:r><a:r><a:t>Async FastAPI microservice deployment</a:t></a:r>"
        "</a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", slide1)
        zf.writestr("ppt/slides/slide2.xml", slide2)
    return dest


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


class TestSecondBrainIndexerAndPrivacy:
    def test_indexes_multiformat_docs_and_cross_lingual_hinglish_rrf_search(self, tmp_path: Path):
        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()

        # Real .md, .txt, .csv, .xlsx, .pptx files
        (notes_dir / "resume.md").write_text(
            "# Arnav Sharma Resume\n\n"
            "## Projects\n"
            "Built a real-time Python voice assistant using FastAPI, SQLite FTS5, and Silero VAD.\n\n"
            "## Education\n"
            "B.Tech Computer Science, 2024.\n",
            encoding="utf-8",
        )
        (notes_dir / "study_notes.txt").write_text(
            "Distributed Systems Exam Notes\n"
            "Raft consensus guarantees leader election and log replication across nodes.\n",
            encoding="utf-8",
        )
        (notes_dir / "monthly_expenses.csv").write_text(
            "Item,Category,Cost\nMetro Pass,Commute,1200\nElectricity Bill,Utilities,3400\n",
            encoding="utf-8",
        )
        _create_minimal_xlsx(notes_dir / "budget_2026.xlsx")
        _create_minimal_pptx(notes_dir / "launch_deck.pptx")

        db_path = tmp_path / "second_brain.db"
        idx = SecondBrainIndex(db_path=db_path, max_file_mb=5, max_chunks_per_file=40)
        stats = idx.index_folders([notes_dir])

        assert stats.indexed_files == 5
        assert stats.total_files == 5
        assert stats.total_chunks >= 5
        assert stats.errors == 0

        # WAL mode verification
        conn = sqlite3.connect(str(db_path))
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert str(mode).lower() == "wal"

        # 1. Cross-lingual Hinglish query matching English Markdown resume with exact heading citation
        hits = idx.search("mere resume mein Python project", top_k=5)
        assert hits, "Expected cross-lingual Hinglish query to find resume.md"
        assert hits[0].filename == "resume.md"
        assert "Projects" in hits[0].heading
        assert "Python" in hits[0].snippet
        citation = format_citations(hits)
        assert "resume.md (Projects)" in citation

        # 2. Slide citation from .pptx
        pptx_hits = idx.search("FastAPI microservice deployment", top_k=5)
        assert any(h.filename == "launch_deck.pptx" and "Slide 2" in h.heading for h in pptx_hits)

        # 3. Excel (.xlsx) and CSV indexing + Hinglish money/budget concept search
        budget_hits = idx.search("mere kharche aur rent budget", top_k=5)
        budget_files = {h.filename for h in budget_hits}
        assert "budget_2026.xlsx" in budget_files or "monthly_expenses.csv" in budget_files

        # 4. get_stats metadata
        meta = idx.get_stats()
        assert meta["file_count"] == 5
        assert meta["chunk_count"] == stats.total_chunks
        assert meta["db_exists"] is True
        assert str(notes_dir.resolve()) in meta["indexed_folders"]

    def test_strictly_excludes_secrets_junk_dirs_oversized_and_sensitive_symlinks(self, tmp_path: Path):
        workspace = tmp_path / "vault"
        workspace.mkdir()

        # Legitimate note
        (workspace / "architecture.md").write_text(
            "# Architecture\nPerla uses pure stdlib SQLite WAL for offline search.\n",
            encoding="utf-8",
        )

        # Sensitive files directly inside folder
        (workspace / ".env").write_text("GROQ_API_KEY=gsk_supersecret1234567890\n", encoding="utf-8")
        (workspace / "secrets.env").write_text("TELEGRAM_BOT_TOKEN=123456:SECRETTOKEN\n", encoding="utf-8")
        (workspace / "server.pem").write_text("-----BEGIN PRIVATE KEY-----\nSECRETKEYDATA\n", encoding="utf-8")
        (workspace / ".netrc").write_text("machine api.example.com password ultra_secret_pw\n", encoding="utf-8")
        (workspace / ".git-credentials").write_text("https://user:ghp_secretpat@github.com\n", encoding="utf-8")

        # Sensitive directory (.ssh)
        ssh_dir = workspace / ".ssh"
        ssh_dir.mkdir()
        (ssh_dir / "id_rsa").write_text("PRIVATE_SSH_KEY_MARKER\n", encoding="utf-8")
        (ssh_dir / "config.txt").write_text("Host prod IdentityFile ssh_secret_marker\n", encoding="utf-8")

        # Heavy/junk directories (.git, node_modules, .venv, __pycache__)
        for junk in (".git", "node_modules", ".venv", "__pycache__", "dist", "build"):
            d = workspace / junk
            d.mkdir()
            (d / "junk_note.md").write_text(f"Should never index junk_marker_{junk}\n", encoding="utf-8")

        # Symlink disguised as .md pointing to a sensitive secrets.env file OUTSIDE workspace
        outside = tmp_path / "outside"
        outside.mkdir()
        outside_secret = outside / "secrets.env"
        outside_secret.write_text("SYMLINK_SECRET_MARKER_DO_NOT_INDEX=99999\n", encoding="utf-8")
        symlink_note = workspace / "innocent_link.md"
        os.symlink(outside_secret, symlink_note)

        # Oversized file (> max_file_mb cap; we set max_file_mb=0.1 -> ~102 KB cap)
        (workspace / "huge_dump.txt").write_text("OVERSIZED_MARKER " * 15000, encoding="utf-8")

        db_path = tmp_path / "rag_sec.db"
        idx = SecondBrainIndex(db_path=db_path, max_file_mb=0.1, max_chunks_per_file=5)
        stats = idx.index_folders([workspace])

        # ONLY architecture.md should be indexed!
        assert stats.total_files == 1
        assert stats.indexed_files == 1

        for forbidden_query in (
            "gsk_supersecret1234567890",
            "SECRETTOKEN",
            "SECRETKEYDATA",
            "ultra_secret_pw",
            "ghp_secretpat",
            "PRIVATE_SSH_KEY_MARKER",
            "ssh_secret_marker",
            "junk_marker_node_modules",
            "junk_marker_.git",
            "SYMLINK_SECRET_MARKER_DO_NOT_INDEX",
            "OVERSIZED_MARKER",
        ):
            assert idx.search(forbidden_query) == [], f"Sensitive/excluded content leaked for {forbidden_query}"

        assert idx.search("offline SQLite WAL")[0].filename == "architecture.md"

    def test_incremental_updates_deleted_file_pruning_and_chunk_cap(self, tmp_path: Path):
        folder_a = tmp_path / "folder_a"
        folder_b = tmp_path / "folder_b"
        folder_a.mkdir()
        folder_b.mkdir()

        f1 = folder_a / "alpha.md"
        f1.write_text("# Alpha\nOriginal quantum compiler note.\n", encoding="utf-8")
        f2 = folder_b / "beta.md"
        # Big multi-paragraph document to test max_chunks_per_file cap
        f2.write_text("\n\n".join(f"Paragraph {i}: Beta robotics telemetry log entry." for i in range(60)), encoding="utf-8")

        idx = SecondBrainIndex(db_path=tmp_path / "inc.db", max_chunks_per_file=4)
        st1 = idx.index_folders([folder_a, folder_b])
        assert st1.indexed_files == 2
        assert st1.total_files == 2
        # alpha.md (1 chunk) + beta.md (capped at 4 chunks) == 5 chunks
        assert st1.total_chunks == 5

        # Second pass with no changes -> 0 re-indexed, 2 skipped_unchanged
        st2 = idx.index_folders([folder_a, folder_b])
        assert st2.indexed_files == 0
        assert st2.skipped_unchanged == 2
        assert st2.pruned_files == 0

        # Modify alpha.md -> re-indexed with updated content
        time.sleep(0.02)
        f1.write_text("# Alpha\nUpdated graphene battery breakthrough note.\n", encoding="utf-8")
        st3 = idx.index_folders([folder_a, folder_b])
        assert st3.indexed_files == 1
        assert st3.skipped_unchanged == 1
        assert idx.search("quantum compiler") == []
        assert idx.search("graphene battery")[0].filename == "alpha.md"

        # Delete alpha.md + remove folder_b -> both pruned cleanly!
        f1.unlink()
        st4 = idx.index_folders([folder_a])
        assert st4.pruned_files == 2
        assert st4.total_files == 0
        assert st4.total_chunks == 0
        assert idx.search("graphene battery") == []
        assert idx.search("robotics telemetry") == []

    def test_chunker_respects_overlap_and_max_chunks(self):
        long_md = "# Intro\n" + ("word " * 400) + "\n\n## Details\n" + ("detail " * 400)
        chunks = chunk_document_text(long_md, chunk_size=700, overlap=100, max_chunks=3, file_ext=".md")
        assert len(chunks) == 3
        assert chunks[0][0] == "Intro"

    def test_transient_sqlite_lock_never_permanently_disables_fts5(self):
        from perla.rag.indexer import _is_missing_fts5_error

        assert _is_missing_fts5_error(sqlite3.OperationalError("database is locked")) is False
        assert _is_missing_fts5_error(sqlite3.OperationalError("database table is locked")) is False
        assert _is_missing_fts5_error(sqlite3.OperationalError("no such module: fts5")) is True
        assert _is_missing_fts5_error(sqlite3.OperationalError("no such table: rag_chunks_fts")) is True


class TestSecondBrainToolWatcherDashboardAndVoice:
    def test_unmocked_brain_tool_search_second_brain(self, tmp_path: Path):
        notes = tmp_path / "docs"
        notes.mkdir()
        (notes / "interview_prep.md").write_text(
            "# System Design\nUse consistent hashing for distributed cache sharding.\n",
            encoding="utf-8",
        )
        idx = SecondBrainIndex(db_path=tmp_path / "brain_rag.db")
        reg = BrainToolRegistry(rag_index=idx)

        # Schema registered
        names = [s["function"]["name"] for s in reg.schemas()]
        assert "search_second_brain" in names

        # Empty index returns helpful guidance
        empty_res = reg.execute("search_second_brain", {"query": "consistent hashing"})
        assert "empty" in empty_res.lower() or "--index-folder" in empty_res

        # Index and run unmocked search
        idx.index_folders([notes])
        res = reg.execute("search_second_brain", {"query": "distributed cache sharding", "top_k": 3})
        assert "interview_prep.md" in res
        assert "System Design" in res
        assert "consistent hashing" in res

    def test_watcher_start_stop_lifecycle_without_thread_leaks(self, tmp_path: Path):
        notes = tmp_path / "watched"
        notes.mkdir()
        (notes / "day1.md").write_text("# Day 1\nInitial watcher indexing verification.\n", encoding="utf-8")

        idx = SecondBrainIndex(db_path=tmp_path / "watch.db")
        watcher = SecondBrainWatcher(idx, [notes], poll_interval_seconds=0.2, use_watchfiles=False)

        before_rag_threads = [t for t in threading.enumerate() if t.name == "perla-rag-watcher"]
        assert watcher.start() is True
        assert watcher.wait_initial_sync(timeout=3.0) is True
        assert watcher.is_running is True
        assert idx.search("watcher indexing verification")[0].filename == "day1.md"

        # Add a new file and verify polling picks it up automatically
        (notes / "day2.md").write_text("# Day 2\nIncremental polling detected new markdown.\n", encoding="utf-8")
        deadline = time.monotonic() + 3.0
        found = []
        while time.monotonic() < deadline:
            found = idx.search("Incremental polling detected")
            if found:
                break
            time.sleep(0.1)
        assert found and found[0].filename == "day2.md"

        watcher.stop(timeout=2.0)
        assert watcher.is_running is False
        after_rag_threads = [t for t in threading.enumerate() if t.name == "perla-rag-watcher" and t.is_alive()]
        assert len(after_rag_threads) == len(before_rag_threads)

    def test_dashboard_rag_endpoints_and_csrf_protection(self, tmp_path: Path):
        notes = tmp_path / "my_notes"
        notes.mkdir()
        (notes / "roadmap.md").write_text(
            "# Q3 Goals\nShip Local Second Brain RAG with offline bilingual search.\n",
            encoding="utf-8",
        )

        rag_db = tmp_path / "dash_rag.db"
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            f"rag:\n  enabled: true\n  db_path: {json.dumps(str(rag_db))}\n"
            f"  folders:\n    - {json.dumps(str(notes))}\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        paths = DashboardPaths(
            config_path=cfg_path,
            memory_dir=tmp_path / "memory",
            tasks_state_path=tmp_path / "tasks_state.json",
            mcp_config_path=tmp_path / "mcp_servers.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "voiceprint.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            rag_db_path=rag_db,
        )
        server = DashboardServer(
            config_path=cfg_path,
            config=cfg,
            port=0,
            paths=paths,
            doctor_fn=lambda p, cs: {"ok": True, "checks": [], "latency": {}},
        )
        server.start(background=True)
        try:
            # GET /api/rag (unindexed initially)
            st, data = _http_req(server, "GET", "/api/rag")
            assert st == 200
            assert data["enabled"] is True
            assert data["file_count"] == 0

            # POST /api/rag/reindex without CSRF -> 403
            st_no_csrf, _ = _http_req(server, "POST", "/api/rag/reindex", body={})
            assert st_no_csrf == 403

            # POST /api/rag/search without CSRF -> 403
            st_search_no_csrf, _ = _http_req(server, "POST", "/api/rag/search", body={"query": "roadmap"})
            assert st_search_no_csrf == 403

            # POST /api/rag/reindex with CSRF -> 200 and indexes roadmap.md
            st_reidx, reidx_data = _http_req(server, "POST", "/api/rag/reindex", body={}, csrf=server.csrf_token)
            assert st_reidx == 200
            assert reidx_data["ok"] is True
            assert reidx_data["total_files"] == 1

            # POST /api/rag/search with CSRF -> 200 and returns cited hit
            st_srch, srch_data = _http_req(
                server,
                "POST",
                "/api/rag/search",
                body={"query": "offline bilingual search", "top_k": 3},
                csrf=server.csrf_token,
            )
            assert st_srch == 200
            assert srch_data["ok"] is True
            assert srch_data["count"] >= 1
            assert srch_data["hits"][0]["filename"] == "roadmap.md"
            assert "Q3 Goals" in srch_data["hits"][0]["heading"]
        finally:
            server.stop()

    def test_voice_triggers_in_live_pty_and_doctor_cli(self, tmp_path: Path):
        # Voice command parser checks
        assert parse_rag_voice_command("mere notes mein Python project") == ("search", "Python project")
        assert parse_rag_voice_command("mere files mein invoice") == ("search", "invoice")
        assert parse_rag_voice_command("mere documents mein resume") == ("search", "resume")
        assert parse_rag_voice_command("search my notes for Kubernetes") == ("search", "Kubernetes")
        assert parse_rag_voice_command("second brain search FastAPI") == ("search", "FastAPI")
        assert parse_rag_voice_command("second brain index karo") == ("reindex", "")
        assert parse_rag_voice_command("notes reindex karo") == ("reindex", "")
        assert parse_rag_voice_command("index my notes") == ("reindex", "")
        assert parse_rag_voice_command("what is the weather today") == (None, "")

        # Wire PerlaLivePTY with unconfigured folders -> helpful tip
        notes = tmp_path / "voice_notes"
        notes.mkdir()
        (notes / "career_resume.md").write_text(
            "# Experience\nLed a Python machine learning pipeline in Bengaluru.\n",
            encoding="utf-8",
        )
        db_path = tmp_path / "voice_rag.db"
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "logging:\n  enabled: false\n"
            f"rag:\n  enabled: true\n  db_path: {json.dumps(str(db_path))}\n  folders: []\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        spoken: list[str] = []
        app._enqueue_speech = lambda msg, record_latency=False: spoken.append(msg)  # type: ignore[method-assign]
        app._hud = MagicMock()  # type: ignore[method-assign]

        # Watcher should NOT be created when folders is empty
        assert app.rag_watcher is None

        assert app._handle_quick_command("mere notes mein Python pipeline") is True
        assert spoken and "--index-folder" in spoken[-1]

        # Doctor --index-folder refuses sensitive directories
        ssh_fake = tmp_path / ".ssh"
        ssh_fake.mkdir()
        ok_sens, msg_sens = _index_folder_cli(cfg_path, str(ssh_fake))
        assert ok_sens is False
        assert "privacy" in msg_sens.lower()

        # Now use doctor --index-folder CLI helper to add & index folder
        ok, msg = _index_folder_cli(cfg_path, str(notes))
        assert ok is True
        assert "1 file(s)" in msg

        # Doctor metadata check reports [OK] Ready
        cfg_updated = load_config(cfg_path)
        assert str(notes.resolve()) in cfg_updated.rag.folders
        doc_chk = _check_second_brain_rag(cfg_updated)
        assert doc_chk["ok"] is True
        assert "1 file(s)" in doc_chk["detail"]

        # Re-instantiate PerlaLivePTY with configured folder & test voice search + reindex
        app2 = PerlaLivePTY(cfg_updated, tmp_path, backend="agy", config_path=cfg_path)
        spoken2: list[str] = []
        app2._enqueue_speech = lambda msg, record_latency=False: spoken2.append(msg)  # type: ignore[method-assign]
        app2._hud = MagicMock()  # type: ignore[method-assign]
        assert app2.rag_watcher is not None

        assert app2._handle_quick_command("mere notes mein Python pipeline") is True
        assert spoken2 and "career_resume.md" in spoken2[-1]

        assert app2._handle_quick_command("second brain index karo") is True
        if app2._rag_sync_thread is not None:
            app2._rag_sync_thread.join(timeout=5.0)
        assert any("1 files" in m for m in spoken2)
