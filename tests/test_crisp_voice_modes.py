"""Unmocked tests for Dual-Channel Crisp Voice vs Detailed Text (Study-Mode-Only Detailed Speech)."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

from perla.bridge.telegram import TelegramBridge, run_agy_headless_query
from perla.config import load_config
from perla.gateway.session_watcher import MultiSessionManager, SessionCommandResult
from perla.live_pty import PerlaLivePTY
from perla.memory import PersonalMemoryManager
from perla.proactive.automations import PersonalAutomationManager
from perla.tts.text_cleaner import clean_for_speech, condense_for_speech
from perla.utils.modes import VOICE_MODES, VoiceModeManager, parse_mode_command
from perla.utils.notes_timers import NotesAndTimersManager


def _make_summaries_db(
    agy_root: Path,
    rows: list[tuple[str, str, str, int, str]],
) -> Path:
    db_path = agy_root / "conversation_summaries.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                parent_conversation_id TEXT NOT NULL DEFAULT '',
                nesting_depth INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.executemany(
            "INSERT OR REPLACE INTO conversation_summaries "
            "(conversation_id, title, parent_conversation_id, nesting_depth, status) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _make_agy_session(
    brain_dir: Path,
    session_id: str,
    records: list[dict[str, Any]],
    *,
    mtime: float | None = None,
) -> Path:
    transcript = brain_dir / session_id / ".system_generated" / "logs" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    transcript.write_text(body, encoding="utf-8")
    if mtime is not None:
        os.utime(transcript, (mtime, mtime))
    return transcript


class _RecordingTelegramAPI:
    def __init__(self) -> None:
        self.sent_messages: list[tuple[str, str]] = []
        self.sent_voices: list[tuple[str, Path]] = []

    def send_message(self, chat_id: Any, text: str) -> dict[str, Any]:
        self.sent_messages.append((str(chat_id), text))
        return {"ok": True}

    def send_voice(self, chat_id: Any, ogg_path: Path, *, caption: str = "") -> dict[str, Any]:
        self.sent_voices.append((str(chat_id), Path(ogg_path)))
        return {"ok": True}

    def get_file(self, file_id: str) -> dict[str, Any]:
        return {"file_path": f"voice/{file_id}.ogg"}

    def download_file(self, remote_path: str, dest: Path, **_kwargs: Any) -> Path:
        dest.write_bytes(b"OggS-test-input")
        return dest


class _FakePlayback:
    """Minimal deterministic playback stub recording synthesized spoken text via TTS."""

    def __init__(self) -> None:
        self.is_playing = False

    def play_pcm_stream(
        self,
        chunks: Any,
        *,
        sample_rate: int = 24000,
        on_level: Any = None,
        cancel_event: Any = None,
        on_audio_start: Any = None,
    ) -> bool:
        for _samples, _sr in chunks:
            if on_audio_start is not None:
                on_audio_start()
        return True

    def stop(self) -> None:
        self.is_playing = False


class _RecordingTTSEngine:
    def __init__(self) -> None:
        self.spoken_chunks: list[str] = []

    def synthesize_stream(self, text: str, cancel_event: Any = None):
        import numpy as np

        self.spoken_chunks.append(text)
        yield (np.zeros(160, dtype=np.float32), 24000)


class TestCondenseForSpeech:
    def test_short_plain_text_untouched_in_normal_and_study_and_trimmed_in_brief(self) -> None:
        plain = "All unit tests passed cleanly. Ready to deploy whenever you want!"
        assert condense_for_speech(plain, mode="normal") == plain
        assert condense_for_speech(plain, mode="study") == plain

        brief = condense_for_speech(plain, mode="brief")
        assert brief == "All unit tests passed cleanly."
        assert len(brief) <= 160

    def test_strips_commit_hashes_parenthetical_metadata_timestamps_paths_uuids_in_normal_but_preserves_in_study(
        self,
    ) -> None:
        rich = (
            "Session watcher upgraded (local commit 06b97e4, 516 unit + 2 live tests pass, "
            "19/19 perla-doctor OK) by (worker-alpha) at 11:56 IST. "
            "Build check (11:56 IST, IDLE, build-server 0 jobs, 12 GiB free) finished on "
            "commit b82ef2d in /Users/apple/Desktop/innovate/perla-live/perla/live_pty.py "
            "for session 11111111-2222-3333-4444-555555555555. "
            "See https://example.com/report for raw logs."
        )

        normal = condense_for_speech(rich, mode="normal")
        assert normal
        assert "06b97e4" not in normal
        assert "b82ef2d" not in normal
        assert "worker-alpha" not in normal
        assert "11:56 IST" not in normal
        assert "build-server 0 jobs" not in normal
        assert "perla-doctor OK" not in normal
        assert "/Users/apple/" not in normal
        assert "11111111-2222-3333-4444-555555555555" not in normal
        assert "https://" not in normal
        assert "(" not in normal and ")" not in normal
        assert "Session watcher upgraded" in normal
        assert len(normal) <= 260

        brief = condense_for_speech(rich, mode="brief")
        assert brief
        assert "06b97e4" not in brief
        assert "worker-alpha" not in brief
        assert len(brief) <= 160

        study = condense_for_speech(rich, mode="study")
        assert study == clean_for_speech(rich)
        assert "06b97e4" in study
        assert "worker-alpha" in study
        assert "11:56 IST" in study
        assert "build-server 0 jobs" in study
        assert "516 unit + 2 live tests pass" in study
        # UUIDs and URLs still never spoken aloud even in study mode
        assert "11111111-2222-3333-4444-555555555555" not in study
        assert "https://" not in study

    def test_general_structured_status_list_condensed_in_normal_brief_and_full_in_study(self) -> None:
        report = (
            "## Deployment Pipeline Status (11:56 IST, IDLE, build-server 0 jobs)\n"
            "1. API gateway (commit 06b97e4): PASSED and archived — latency 14ms.\n"
            "2. Auth worker (worker-alpha): PASSED and archived — zero errors.\n"
            "3. Billing sync: FAILED — timeout connecting to upstream webhook.\n"
            "4. Search indexer: PENDING — waiting on billing retry.\n\n"
            "Remaining disk space: 12 GiB free."
        )

        normal = condense_for_speech(report, mode="normal")
        assert normal
        assert len(normal) <= 260
        assert "06b97e4" not in normal
        assert "worker-alpha" not in normal
        assert "11:56 IST" not in normal
        assert "**" not in normal and "##" not in normal
        # Crisp takeaway captures passed + needs work + remaining metric without bullet recitation
        assert "API gateway" in normal
        assert "Auth worker" in normal
        assert "Billing sync" in normal
        assert "12 GiB free" in normal
        assert "latency 14ms" not in normal
        assert "1." not in normal and "2." not in normal and "3." not in normal and "4." not in normal

        brief = condense_for_speech(report, mode="brief")
        assert brief
        assert len(brief) <= 160
        assert "06b97e4" not in brief
        assert "1." not in brief

        study = condense_for_speech(report, mode="study")
        assert "API gateway" in study
        assert "latency 14ms" in study
        assert "Billing sync" in study
        assert "timeout connecting to upstream webhook" in study
        assert "Search indexer" in study
        assert "12 GiB free" in study
        assert "06b97e4" in study

    def test_general_non_status_list_and_long_prose_respect_caps_without_midword_truncation(self) -> None:
        tips = (
            "Here are five practical ways to speed up your Python data loader:\n"
            "1. Use generators instead of building giant lists in memory.\n"
            "2. Vectorize numeric transforms with NumPy arrays.\n"
            "3. Cache repeated disk reads using functools lru_cache.\n"
            "4. Profile hot loops with cProfile before optimizing.\n"
            "5. Batch database writes inside a single transaction."
        )
        normal_tips = condense_for_speech(tips, mode="normal")
        assert normal_tips
        assert len(normal_tips) <= 260
        assert "speed up your Python data loader" in normal_tips
        # Never recites items 3, 4, 5 aloud in normal mode
        assert "cProfile" not in normal_tips
        assert "single transaction" not in normal_tips

        study_tips = condense_for_speech(tips, mode="study")
        assert "cProfile" in study_tips
        assert "single transaction" in study_tips

        prose = (
            "The worker lifecycle leak happens because the queue listener stays open during shutdown. "
            "Moving cleanup into the finally block fixes the leak cleanly across restarts. "
            "Internally, the descriptor table previously retained orphaned pipes for thirty seconds. "
            "Benchmark variance also dropped by twelve percent under sustained load. "
            "Optional follow-ups include adding structured telemetry counters later."
        )
        normal_prose = condense_for_speech(prose, mode="normal")
        assert "Moving cleanup into the finally block" in normal_prose
        assert "Benchmark variance" in normal_prose
        assert "Optional follow-ups" not in normal_prose
        assert len(normal_prose) <= 520

        brief_prose = condense_for_speech(prose, mode="brief")
        assert "queue listener stays open" in brief_prose
        assert "Moving cleanup" not in brief_prose
        assert len(brief_prose) <= 160

        # Non-empty guarantee even for metadata-only text
        meta_only = "(local commit 06b97e4)"
        assert condense_for_speech(meta_only, mode="normal") != ""


class TestVoiceModesStudyFocus:
    def test_study_focus_mode_switches_to_study_and_exposes_speech_capabilities(self) -> None:
        assert parse_mode_command("study focus mode") == ("study", False)
        assert parse_mode_command("study focus mode on") == ("study", False)
        assert parse_mode_command("study focus mode chalu karo") == ("study", False)
        assert parse_mode_command("focus study mode on") == ("study", False)
        assert parse_mode_command("study focus mode off") == ("normal", False)
        assert parse_mode_command("study focus mode band karo") == ("normal", False)
        assert parse_mode_command("focus mode on") == ("focus", False)

        mgr = VoiceModeManager(initial_mode="normal")
        assert mgr.allows_detailed_speech is False
        assert mgr.speech_max_sentences == 4
        assert mgr.speech_max_chars == 520
        assert mgr.format_prompt("Hi") == "Hi"

        mgr.set_mode("brief")
        assert mgr.allows_detailed_speech is False
        assert mgr.speech_max_sentences == 1
        assert mgr.speech_max_chars == 160
        assert mgr.format_prompt("Check status").startswith("[Brief Mode:")

        mgr.set_mode("study")
        assert mgr.allows_detailed_speech is True
        assert mgr.speech_max_sentences is None
        assert mgr.speech_max_chars is None
        assert mgr.format_prompt("Explain attention").startswith("[Study Mode:")

        mgr.set_mode("focus")
        assert mgr.allows_detailed_speech is False
        assert mgr.allow_follow_up is False
        assert VOICE_MODES["study"].allows_detailed_speech is True
        assert VOICE_MODES["normal"].allows_detailed_speech is False


class TestSessionWatcherDualChannelAndAgyPrintFix:
    def test_session_watcher_returns_rich_written_message_and_crisp_spoken_summary(
        self,
        tmp_path: Path,
    ) -> None:
        agy_root = tmp_path / "antigravity-cli"
        agy_dir = agy_root / "brain"
        pinned_path = tmp_path / "pinned.json"
        now = time.time()

        detailed_reply = (
            "Latest verification run (11:56 IST, IDLE, build-server 0 jobs, 12 GiB free):\n"
            "1. Core pipeline (local commit 06b97e4): PASSED and archived (99.4%).\n"
            "2. Audio capture (worker-alpha): PASSED and archived.\n"
            "3. Sync worker: FAILED — needs retry fix on reconnect.\n"
            "4. Final audit: PENDING — waiting on sync worker.\n\n"
            "Remaining disk space: 12 GiB free."
        )
        _make_agy_session(
            agy_dir,
            "11111111-2222-3333-4444-555555555555",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nCheck status\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": detailed_reply},
            ],
            mtime=now - 20,
        )
        for idx in range(2, 6):
            _make_agy_session(
                agy_dir,
                f"aaaaaaaa-0000-0000-0000-00000000000{idx}",
                [
                    {"step_index": 0, "type": "USER_INPUT", "content": f"<USER_REQUEST>\nTask {idx}\n</USER_REQUEST>"},
                    {"step_index": 1, "type": "PLANNER_RESPONSE", "content": f"Task {idx} complete."},
                ],
                mtime=now - (idx * 60),
            )
        _make_summaries_db(
            agy_root,
            [
                ("11111111-2222-3333-4444-555555555555", "project_alpha_guide", "", 0, "running"),
                ("aaaaaaaa-0000-0000-0000-000000000002", "perla_voice_core", "", 0, "idle"),
                ("aaaaaaaa-0000-0000-0000-000000000003", "invoice_parser", "", 0, "idle"),
                ("aaaaaaaa-0000-0000-0000-000000000004", "fourth_old_project", "", 0, "idle"),
                ("aaaaaaaa-0000-0000-0000-000000000005", "fifth_archived_job", "", 0, "idle"),
            ],
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=pinned_path,
            poll_interval=0.05,
        )
        try:
            # 1. Default backwards-compat field on SessionCommandResult
            assert SessionCommandResult(matched=False).spoken_summary == ""

            # 2. List sessions: rich written list of all 5 vs crisp top-3 spoken summary
            res_list = mgr.handle("sessions batao", source="voice")
            assert res_list.matched is True
            assert "fourth_old_project" in res_list.message
            assert "fifth_archived_job" in res_list.message
            assert res_list.spoken_summary
            assert "5 recent sessions" in res_list.spoken_summary
            assert "project_alpha_guide" in res_list.spoken_summary
            assert "perla_voice_core" in res_list.spoken_summary
            assert "invoice_parser" in res_list.spoken_summary
            assert "fourth_old_project" not in res_list.spoken_summary
            assert "fifth_archived_job" not in res_list.spoken_summary
            assert "11111111-2222-3333-4444-555555555555" not in res_list.spoken_summary

            # 3. Pin & list pinned sessions
            mgr.pin_session("project alpha guide")
            res_pin_list = mgr.handle("pinned sessions batao", source="voice")
            assert res_pin_list.matched is True
            assert "★ [agy] project_alpha_guide" in res_pin_list.message
            assert "1 pinned session" in res_pin_list.spoken_summary
            assert "project_alpha_guide" in res_pin_list.spoken_summary

            # 4. Status command: rich structured written message vs crisp spoken headline
            res_st = mgr.handle("project alpha guide ka last status batao", source="voice")
            assert res_st.matched is True
            assert "1. Core pipeline (local commit 06b97e4)" in res_st.message
            assert "2. Audio capture (worker-alpha)" in res_st.message
            assert "3. Sync worker: FAILED" in res_st.message
            assert "4. Final audit: PENDING" in res_st.message
            assert "Remaining disk space: 12 GiB free." in res_st.message

            spoken = res_st.spoken_summary
            assert spoken
            assert len(spoken) <= 260
            assert "06b97e4" not in spoken
            assert "worker-alpha" not in spoken
            assert "11:56 IST" not in spoken
            assert "11111111-2222-3333-4444-555555555555" not in spoken
            assert "1." not in spoken and "3." not in spoken
            assert "project_alpha_guide" in spoken

            # 5. Watch session also provides crisp spoken_summary + full written message
            res_w = mgr.handle("watch session project alpha guide", source="voice")
            assert res_w.matched is True
            assert "1. Core pipeline (local commit 06b97e4)" in res_w.message
            assert res_w.spoken_summary
            assert "06b97e4" not in res_w.spoken_summary
            assert "worker-alpha" not in res_w.spoken_summary
            assert len(res_w.spoken_summary) <= 260
        finally:
            mgr.stop()

    def test_agy_print_flag_attached_after_output_format_in_session_watcher_and_telegram(
        self,
        tmp_path: Path,
    ) -> None:
        agy_dir = tmp_path / "agy_brain"
        _make_agy_session(
            agy_dir,
            "target-agy-session-1",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\ninit\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "ready"},
            ],
        )

        # Real executable script that strictly enforces agy's real CLI rule:
        # `--print` must be attached as `--print=<prompt>` and `--output-format` must come before it.
        argv_log = tmp_path / "agy_argv.json"
        fake_agy = tmp_path / "fake_agy_strict"
        fake_agy.write_text(
            f"#!{sys.executable}\n"
            "import json, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            f"pathlib.Path({str(argv_log)!r}).write_text(json.dumps(args), encoding='utf-8')\n"
            "if '--print' in args:\n"
            "    sys.stderr.write('Error: --print must attach prompt via --print=<prompt>\\n')\n"
            "    sys.exit(2)\n"
            "print_idx = next((i for i, a in enumerate(args) if a.startswith('--print=')), -1)\n"
            "fmt_idx = args.index('--output-format') if '--output-format' in args else -1\n"
            "if print_idx < 0 or fmt_idx < 0 or fmt_idx > print_idx:\n"
            "    sys.stderr.write('Error: --output-format must precede --print=<prompt>\\n')\n"
            "    sys.exit(2)\n"
            "print('Strict agy print OK')\n",
            encoding="utf-8",
        )
        fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            agy_binary=str(fake_agy),
        )
        ok, reply = mgr.send_prompt("summarize latest diff", ref="1", timeout=20.0)
        assert ok is True
        assert reply == "Strict agy print OK"
        logged = json.loads(argv_log.read_text(encoding="utf-8"))
        assert logged == [
            "--conversation",
            "target-agy-session-1",
            "--output-format",
            "text",
            "--disable-slash-commands",
            "--print-timeout",
            "20s",
            "--print=summarize latest diff",
        ]

        # Also verify telegram.py run_agy_headless_query obeys the same strict CLI contract
        ok_tg, reply_tg = run_agy_headless_query(
            "check status",
            timeout=15.0,
            binary=str(fake_agy),
        )
        assert ok_tg is True
        assert reply_tg == "Strict agy print OK"
        tg_logged = json.loads(argv_log.read_text(encoding="utf-8"))
        assert "--print=check status" in tg_logged
        assert tg_logged.index("--output-format") < tg_logged.index("--print=check status")


class TestTelegramBridgeAlwaysFullDetails:
    def test_telegram_delivers_full_detailed_written_message_and_crisp_voice_note(
        self,
        tmp_path: Path,
    ) -> None:
        agy_root = tmp_path / "antigravity-cli"
        agy_dir = agy_root / "brain"
        now = time.time()

        detailed_reply = (
            "Release checklist (11:56 IST, local commit 06b97e4):\n"
            "1. Auth migration (worker-alpha): PASSED and archived.\n"
            "2. Billing webhook: FAILED — timeout retry needed.\n"
            "3. Smoke suite: PASSED (516 unit + 2 live tests pass).\n"
            "Remaining disk space: 12 GiB free."
        )
        _make_agy_session(
            agy_dir,
            "tg-session-001",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nstatus\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": detailed_reply},
            ],
            mtime=now - 10,
        )
        _make_summaries_db(
            agy_root,
            [("tg-session-001", "release_check", "", 0, "running")],
        )

        mgr = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=tmp_path / "pinned.json",
        )
        api = _RecordingTelegramAPI()
        synthesized_texts: list[str] = []

        def fake_synth(text: str) -> Path:
            synthesized_texts.append(text)
            p = tmp_path / f"voice_{len(synthesized_texts)}.ogg"
            p.write_bytes(b"OggS-out")
            return p

        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(state_path=tmp_path / "tasks.json")
        auto = PersonalAutomationManager(path=tmp_path / "auto.json")
        bridge = TelegramBridge(
            bot_token="123456:TESTTOKEN",
            allowed_chat_id="999001",
            memory=mem,
            notes_timers=nt,
            automations=auto,
            session_watcher=mgr,
            chat_log_path=tmp_path / "tg_chat.jsonl",
            api_client=api,  # type: ignore[arg-type]
            transcriber=lambda _pcm: "release check ka last status batao",
            ogg_decoder=lambda _p: __import__("numpy").ones(1600, dtype=__import__("numpy").float32),
            voice_synthesizer=fake_synth,
            voice_replies=True,
        )
        try:
            # Text update -> Telegram receives FULL structured details
            bridge.handle_update(
                {
                    "update_id": 1,
                    "message": {"chat": {"id": 999001}, "text": "release check ka last status batao"},
                }
            )
            assert len(api.sent_messages) == 1
            tg_text = api.sent_messages[0][1]
            assert "1. Auth migration (worker-alpha): PASSED and archived." in tg_text
            assert "2. Billing webhook: FAILED" in tg_text
            assert "3. Smoke suite: PASSED (516 unit + 2 live tests pass)." in tg_text
            assert "local commit 06b97e4" in tg_text
            assert "Remaining disk space: 12 GiB free." in tg_text

            # Voice-note update -> Telegram text STILL gets FULL details, while voice note is crisp
            bridge.handle_update(
                {
                    "update_id": 2,
                    "message": {"chat": {"id": 999001}, "voice": {"file_id": "v1"}},
                }
            )
            assert len(api.sent_messages) == 2
            assert "1. Auth migration (worker-alpha): PASSED and archived." in api.sent_messages[1][1]
            assert "local commit 06b97e4" in api.sent_messages[1][1]
            assert len(synthesized_texts) == 1
            assert "06b97e4" not in synthesized_texts[0]
            assert "worker-alpha" not in synthesized_texts[0]
            assert len(synthesized_texts[0]) <= 260
        finally:
            bridge.stop()
            mgr.stop()
            nt.shutdown()


class TestLivePTYDualChannelAndHITLProtection:
    def _make_app(self, tmp_path: Path, *, backend: str = "agy") -> PerlaLivePTY:
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\n"
            "dashboard:\n  enabled: false\n"
            "proactive:\n  enabled: false\n"
            "rag:\n  enabled: false\n"
            "conversation:\n  vad_enabled: false\n"
            "bridge:\n  telegram:\n    enabled: false\n",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        app = PerlaLivePTY(cfg, tmp_path, backend=backend, config_path=cfg_path)
        app._hud = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
        return app

    def test_live_pty_session_command_crisp_in_normal_full_in_study_and_prints_full_chat(
        self,
        tmp_path: Path,
        monkeypatch: Any,
    ) -> None:
        agy_root = tmp_path / "antigravity-cli"
        agy_dir = agy_root / "brain"
        now = time.time()

        detailed_reply = (
            "Pipeline update (11:56 IST, IDLE, local commit 06b97e4):\n"
            "1. Ingestion service (worker-alpha): PASSED and archived.\n"
            "2. Feature builder: PASSED and archived.\n"
            "3. Ranking eval: FAILED — needs threshold adjustment.\n"
            "Remaining disk space: 12 GiB free."
        )
        _make_agy_session(
            agy_dir,
            "pty-dual-001",
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nstatus\n</USER_REQUEST>"},
                {"step_index": 1, "type": "PLANNER_RESPONSE", "content": detailed_reply},
            ],
            mtime=now - 10,
        )
        _make_summaries_db(agy_root, [("pty-dual-001", "ranking_pipeline", "", 0, "running")])

        app = self._make_app(tmp_path, backend="agy")
        app.session_watcher = MultiSessionManager(
            agy_brain_dir=agy_dir,
            claude_projects_dir=tmp_path / "claude",
            pinned_sessions_path=tmp_path / "pinned.json",
        )
        spoken_queue: list[str] = []
        app._enqueue_speech = lambda txt, record_latency=False: spoken_queue.append(str(txt))  # type: ignore[method-assign]

        stdout_buf = io.StringIO()
        monkeypatch.setattr(sys, "stdout", stdout_buf)

        try:
            # Normal mode: terminal prints FULL details, TTS gets crisp spoken summary
            assert app.modes.name == "normal"
            assert app._handle_quick_command("ranking pipeline ka last status batao") is True
            printed = stdout_buf.getvalue()
            assert "1. Ingestion service (worker-alpha): PASSED and archived." in printed
            assert "3. Ranking eval: FAILED — needs threshold adjustment." in printed
            assert "local commit 06b97e4" in printed
            assert len(spoken_queue) == 1
            assert "06b97e4" not in spoken_queue[0]
            assert "worker-alpha" not in spoken_queue[0]
            assert "11:56 IST" not in spoken_queue[0]
            assert "1." not in spoken_queue[0]
            assert len(spoken_queue[0]) <= 260

            # Switch to Study mode via "study focus mode on" -> speaks FULL details aloud!
            spoken_queue.clear()
            assert app._handle_quick_command("study focus mode on") is True
            assert app.modes.name == "study"
            assert app.modes.allows_detailed_speech is True

            spoken_queue.clear()
            assert app._handle_quick_command("ranking pipeline ka last status batao") is True
            assert len(spoken_queue) == 1
            assert "Ingestion service" in spoken_queue[0]
            assert "needs threshold adjustment" in spoken_queue[0]
            assert "06b97e4" in spoken_queue[0]
            assert "worker-alpha" in spoken_queue[0]
            assert "12 GiB free" in spoken_queue[0]
        finally:
            app.session_watcher.stop()
            app.notes_timers.shutdown()

    def test_streaming_brain_prints_full_text_while_capping_speech_in_normal_and_full_in_study(
        self,
        tmp_path: Path,
        monkeypatch: Any,
    ) -> None:
        app = self._make_app(tmp_path, backend="auto")
        app.config.brain.backchannels_enabled = False

        streamed_text = (
            "Two services passed and one needs a quick fix (local commit 06b97e4, 11:56 IST).\n"
            "1. API gateway: PASSED cleanly.\n"
            "2. Worker queue: PASSED cleanly.\n"
            "3. Billing webhook: FAILED on retry timeout.\n"
        )
        streamed_clauses = [
            "Two services passed and one needs a quick fix (local commit 06b97e4, 11:56 IST).",
            "1. API gateway: PASSED cleanly.",
            "2. Worker queue: PASSED cleanly.",
            "3. Billing webhook: FAILED on retry timeout.",
        ]

        class _FakeStreamingBrain:
            def respond(
                self,
                _user_text: str,
                *,
                on_token: Any = None,
                on_clause: Any = None,
                **_kwargs: Any,
            ) -> Any:
                done = threading.Event()
                # Emit tokens and clauses interleaved like a real SSE stream
                lines = streamed_text.splitlines(keepends=True)
                for ln, cl in zip(lines, streamed_clauses):
                    if on_token is not None:
                        on_token(ln)
                    if on_clause is not None:
                        on_clause(cl)
                done.set()
                return type("Res", (), {"text": streamed_text, "error": ""})()

        app.brain = _FakeStreamingBrain()  # type: ignore[assignment]

        try:
            # 1. Normal mode: stdout gets 100% of tokens, spoken queue stops before numbered bullets
            stdout_normal = io.StringIO()
            monkeypatch.setattr(sys, "stdout", stdout_normal)
            app.modes.set_mode("normal")
            app._start_standalone_turn("Check services")

            # Wait for background turn worker to finish
            deadline = time.monotonic() + 3.0
            while app._stream_turn_active.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)

            printed_normal = stdout_normal.getvalue()
            assert "1. API gateway: PASSED cleanly." in printed_normal
            assert "3. Billing webhook: FAILED on retry timeout." in printed_normal
            assert "06b97e4" in printed_normal

            normal_clauses: list[str] = []
            while not app._speak_queue.empty():
                item = app._speak_queue.get_nowait()
                if isinstance(item, tuple) and item[0] == "__clause__":
                    normal_clauses.append(item[1])
            assert len(normal_clauses) == 1
            assert "Two services passed and one needs a quick fix" in normal_clauses[0]
            assert "06b97e4" not in normal_clauses[0]
            assert "11:56 IST" not in normal_clauses[0]
            assert all("Billing webhook" not in c for c in normal_clauses)

            # 2. Study mode: ALL 4 clauses spoken aloud in full detail!
            stdout_study = io.StringIO()
            monkeypatch.setattr(sys, "stdout", stdout_study)
            app.modes.set_mode("study")
            app._start_standalone_turn("Explain all service statuses")

            deadline = time.monotonic() + 3.0
            while app._stream_turn_active.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)

            study_clauses: list[str] = []
            while not app._speak_queue.empty():
                item = app._speak_queue.get_nowait()
                if isinstance(item, tuple) and item[0] == "__clause__":
                    study_clauses.append(item[1])
            assert len(study_clauses) == 4
            assert any("Billing webhook: FAILED on retry timeout." in c for c in study_clauses)
        finally:
            app._stop_event.set()
            app.notes_timers.shutdown()

    def test_hitl_browser_and_safety_confirmations_are_never_clipped_even_in_brief_mode(
        self,
        tmp_path: Path,
    ) -> None:
        app = self._make_app(tmp_path, backend="agy")
        tts = _RecordingTTSEngine()
        app.tts = tts
        app.playback = _FakePlayback()  # type: ignore[assignment]
        app._finish_speaking_state = lambda interrupted=False: app._is_speaking.clear()  # type: ignore[method-assign]

        try:
            app.modes.set_mode("brief")
            assert app.modes.speech_max_sentences == 1

            hitl_prompt = (
                "Confirm browser action: click 'Submit Order' on checkout page. "
                "Say 'confirm' or 'cancel' within 15 seconds."
            )
            app._speak_text(hitl_prompt, record_latency=False)
            spoken_hitl = " ".join(tts.spoken_chunks)
            assert "Submit Order" in spoken_hitl
            assert "Say 'confirm' or 'cancel' within 15 seconds." in spoken_hitl

            tts.spoken_chunks.clear()
            safety_prompt = (
                "Safety check: close all apps risky lag raha hai — "
                "confirm karne ke liye 'confirm' bolo ya 'cancel'."
            )
            app._speak_text(safety_prompt, record_latency=False)
            spoken_safety = " ".join(tts.spoken_chunks)
            assert "Safety check:" in spoken_safety
            assert "confirm karne ke liye 'confirm' bolo ya 'cancel'." in spoken_safety
        finally:
            app.notes_timers.shutdown()
