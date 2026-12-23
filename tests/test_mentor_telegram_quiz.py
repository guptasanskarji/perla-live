"""Comprehensive unmocked tests for Senior SWE Mentor Phase 2:
- Telegram 60s Inline Micro-Quizzes (/quiz, /radar, Hint 1/2, Reveal, Grade, Double-Tap Guard, Snooze 4h, Explain Async)
- Fail-closed unauthorized callback_query rejection on mentor callbacks
- Obsidian Markdown Vault Sync (0700/0600 perms, YAML frontmatter, blind spots, secret redaction, path traversal)
- ProactiveScheduler (Morning Briefing Revision Radar, Daily Quiz dedup, Weekly Radar + Vault Sync dedup)
- V4-4 Real-Work Friction Bridge (WorkFrictionWatcher, <3 silent, 3rd hit consent card, Accept/Dismiss, secret scrubbing)
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perla.actions.shell_hook import ShellEvent, ShellEventWatcher
from perla.bridge import (
    RemoteApprovalBroker,
    TelegramBridge,
    TelegramHTTPClient,
)
from perla.memory import PersonalMemoryManager
from perla.mentor import (
    PILLARS,
    MentorManager,
    MentorVaultSync,
    TelegramQuizSession,
    WorkFrictionWatcher,
    build_friction_suggestion_card,
    build_reveal_and_grade_message,
    evaluate_quiz_reply,
    pillar_slug,
)
from perla.proactive import LocalEventTriggerBus, ProactiveScheduler
from perla.utils.notes_timers import NotesAndTimersManager


class _LocalTelegramAPIServer:
    """Real loopback HTTP server recording Telegram Bot API requests & serving canned JSON responses."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._msg_counter = 200
        self._lock = threading.Lock()
        self.download_bytes: bytes = b"fake-ogg-audio"

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(outer.download_bytes)))
                self.end_headers()
                self.wfile.write(outer.download_bytes)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
                try:
                    payload = json.loads(raw_body)
                except json.JSONDecodeError:
                    payload = {}
                method = self.path.rsplit("/", 1)[-1]
                with outer._lock:
                    outer.calls.append((method, payload))
                    if method == "sendMessage":
                        outer._msg_counter += 1
                        result: Any = {
                            "message_id": outer._msg_counter,
                            "chat": {"id": payload.get("chat_id")},
                            "text": payload.get("text", ""),
                        }
                    elif method == "getFile":
                        result = {"file_id": payload.get("file_id", ""), "file_path": "voice/note.ogg"}
                    elif method in ("answerCallbackQuery", "editMessageReplyMarkup", "editMessageText"):
                        result = True
                    else:
                        result = {}

                resp_bytes = json.dumps({"ok": True, "result": result}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def calls_for(self, method: str) -> list[dict[str, Any]]:
        with self._lock:
            return [payload for m, payload in self.calls if m == method]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _make_bridge(
    tmp_path: Path,
    server: _LocalTelegramAPIServer,
    *,
    mentor: MentorManager,
    vault_sync: MentorVaultSync | None = None,
    transcriber: Any = None,
    brain: Any = None,
) -> TelegramBridge:
    client = TelegramHTTPClient("123456:TESTTOKEN", base_url=server.base_url)
    return TelegramBridge(
        bot_token="123456:TESTTOKEN",
        allowed_chat_id="999001",
        memory=PersonalMemoryManager(memory_dir=tmp_path / "memory"),
        notes_timers=NotesAndTimersManager(
            notes_path=tmp_path / "notes.md",
            state_path=tmp_path / "tasks.json",
        ),
        chat_log_path=tmp_path / "tg_chat.jsonl",
        vault_dir=tmp_path / "vault",
        api_client=client,
        mentor_manager=mentor,
        vault_sync=vault_sync,
        transcriber=transcriber,
        ogg_decoder=lambda _p: np.ones(1600, dtype=np.float32) * 0.1,
        voice_replies=False,
        brain=brain,
        route_to_agy=False,
    )


def _flatten_buttons(reply_markup: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in reply_markup.get("inline_keyboard", []):
        for btn in row:
            out.append(btn)
    return out


def _find_button(reply_markup: dict[str, Any], substring: str) -> dict[str, str]:
    for btn in _flatten_buttons(reply_markup):
        if substring.lower() in btn.get("text", "").lower():
            return btn
    raise AssertionError(f"Button containing {substring!r} not found in {reply_markup!r}")


def _make_callback_update(
    cb_data: str,
    *,
    from_id: int = 999001,
    chat_id: int = 999001,
    message_id: int = 201,
    cb_id: str = "cb-1",
) -> dict[str, Any]:
    return {
        "update_id": 1001,
        "callback_query": {
            "id": cb_id,
            "from": {"id": from_id},
            "data": cb_data,
            "message": {
                "message_id": message_id,
                "chat": {"id": chat_id},
                "text": "Quiz Card",
            },
        },
    }


def _count_review_logs(db_path: Path) -> int:
    with closing(sqlite3.connect(str(db_path))) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM review_logs").fetchone()[0])


class TestTelegramQuizAndRadarCommands:
    def test_quiz_and_radar_commands_with_vault_sync(self, tmp_path: Path) -> None:
        server = _LocalTelegramAPIServer()
        try:
            mentor = MentorManager(db_path=tmp_path / "mentor.db")
            vault_sync = MentorVaultSync(mentor, vault_dir=tmp_path / "vault")
            bridge = _make_bridge(tmp_path, server, mentor=mentor, vault_sync=vault_sync)
            try:
                # /quiz serves a micro-quiz card with 4 opaque <=64B buttons
                reply = bridge.handle_update(
                    {"update_id": 1, "message": {"chat": {"id": 999001}, "text": "/quiz"}}
                )
                assert reply is not None
                assert "Micro-Quiz" in reply
                assert "Elo:" in reply

                sent_msgs = server.calls_for("sendMessage")
                assert len(sent_msgs) == 1
                markup = sent_msgs[0]["reply_markup"]
                btns = _flatten_buttons(markup)
                assert len(btns) == 4
                for btn in btns:
                    cb = btn["callback_data"]
                    assert cb.startswith("cb:")
                    assert len(cb.encode("utf-8")) <= 64

                # Natural aliases work too ("daily drill", "/radar", "mere weak points")
                reply_drill = bridge.handle_update(
                    {"update_id": 2, "message": {"chat": {"id": 999001}, "text": "daily drill"}}
                )
                assert reply_drill is not None and "Micro-Quiz" in reply_drill

                reply_radar = bridge.handle_update(
                    {"update_id": 3, "message": {"chat": {"id": 999001}, "text": "/radar"}}
                )
                assert reply_radar is not None
                assert "Weakness Radar" in reply_radar
                assert "Obsidian vault synced" in reply_radar
                radar_file = tmp_path / "vault" / "mentor" / "weakness_radar.md"
                deadline = time.monotonic() + 3.0
                while not radar_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert radar_file.is_file()

                reply_hinglish_radar = bridge.handle_update(
                    {"update_id": 4, "message": {"chat": {"id": 999001}, "text": "mere weak points"}}
                )
                assert reply_hinglish_radar is not None and "Weakness Radar" in reply_hinglish_radar
            finally:
                bridge.stop()
        finally:
            server.close()

    def test_full_inline_flow_hint_reveal_grade_and_double_tap_guard(self, tmp_path: Path) -> None:
        server = _LocalTelegramAPIServer()
        try:
            mentor = MentorManager(db_path=tmp_path / "mentor.db")
            bridge = _make_bridge(tmp_path, server, mentor=mentor)
            try:
                bridge.handle_update(
                    {"update_id": 10, "message": {"chat": {"id": 999001}, "text": "/quiz"}}
                )
                quiz_msg = server.calls_for("sendMessage")[-1]
                quiz_markup = quiz_msg["reply_markup"]
                active = bridge.quiz_session.get_active("999001")
                assert active is not None
                card_id = int(active.card["id"])
                concept_id = str(active.card["concept_id"])
                elo_before = mentor.store.get_concept(concept_id)["elo_mastery"]

                # Tap Hint 1/2 -> Hint 1
                hint_btn = _find_button(quiz_markup, "Hint")
                res_h1 = bridge.handle_update(_make_callback_update(hint_btn["callback_data"], cb_id="h1"))
                assert res_h1 is not None and "Hint (1/2" in res_h1

                # Tap Hint again -> Hint 2
                res_h2 = bridge.handle_update(_make_callback_update(hint_btn["callback_data"], cb_id="h2"))
                assert res_h2 is not None and "Hint (2/2" in res_h2
                assert bridge.quiz_session.get_active("999001").hints_used == 2

                # Tap Reveal Answer -> sends model answer + Yaad Rakhne Ka Trick + 4 FSRS rating buttons
                reveal_btn = _find_button(quiz_markup, "Reveal Answer")
                res_rev = bridge.handle_update(
                    _make_callback_update(reveal_btn["callback_data"], message_id=201, cb_id="rev")
                )
                assert res_rev is not None
                assert "Yaad Rakhne Ka Trick" in res_rev
                assert "Senior Mental Model" in res_rev

                reveal_msg = server.calls_for("sendMessage")[-1]
                grade_markup = reveal_msg["reply_markup"]
                good_btn = _find_button(grade_markup, "3 Good")
                easy_btn = _find_button(grade_markup, "4 Easy")
                again_btn = _find_button(grade_markup, "1 Again")
                hard_btn = _find_button(grade_markup, "2 Hard")
                assert "(" in again_btn["text"] and "(" in hard_btn["text"]
                assert "(" in good_btn["text"] and "(" in easy_btn["text"]

                # Tap [3 Good] -> logs 1 review with channel='telegram_quiz', hints_used=2, updates Elo, clears buttons
                res_grade = bridge.handle_update(
                    _make_callback_update(good_btn["callback_data"], message_id=204, cb_id="g1")
                )
                assert res_grade is not None
                assert "Logged 3 Good" in res_grade
                assert _count_review_logs(tmp_path / "mentor.db") == 1

                # Verify review_log telemetry & Elo change persisted in SQLite
                with closing(sqlite3.connect(str(tmp_path / "mentor.db"))) as conn:
                    conn.row_factory = sqlite3.Row
                    rlog = conn.execute("SELECT * FROM review_logs LIMIT 1").fetchone()
                    assert rlog["card_id"] == card_id
                    assert rlog["channel"] == "telegram_quiz"
                    assert rlog["rating"] == 3
                    assert rlog["hints_used"] == 2
                elo_after = mentor.store.get_concept(concept_id)["elo_mastery"]
                assert elo_after != elo_before

                # Verify inline buttons were cleared via editMessageReplyMarkup
                edits = server.calls_for("editMessageReplyMarkup")
                assert any(e.get("reply_markup") == {"inline_keyboard": []} for e in edits)

                # Double-tap replay guard: tapping [4 Easy] on the SAME quiz card MUST NOT log a 2nd review!
                res_replay = bridge.handle_update(
                    _make_callback_update(easy_btn["callback_data"], message_id=204, cb_id="g2")
                )
                assert res_replay is not None
                assert "pehle hi grade" in res_replay.lower() or "already" in res_replay.lower()
                assert _count_review_logs(tmp_path / "mentor.db") == 1
            finally:
                bridge.stop()
        finally:
            server.close()

    def test_root_gap_hint_on_low_rating_when_prereq_below_950(self, tmp_path: Path) -> None:
        server = _LocalTelegramAPIServer()
        try:
            mentor = MentorManager(db_path=tmp_path / "mentor.db")
            # Drop prerequisite async.event_loop Elo below 950, pick child card async.cancellation
            with closing(sqlite3.connect(str(tmp_path / "mentor.db"))) as conn:
                conn.execute("UPDATE concepts SET elo_mastery = 820.0 WHERE id = 'async.event_loop'")
                conn.commit()
            child_cards = mentor.store.list_cards(concept_id="async.cancellation")
            assert child_cards
            card = child_cards[0]

            bridge = _make_bridge(tmp_path, server, mentor=mentor)
            try:
                tok = bridge.quiz_session.start_card("999001", card).quiz_token
                _txt, markup = build_reveal_and_grade_message(
                    card,
                    mentor,
                    bridge.approval_broker,
                    quiz_token=tok,
                )
                again_btn = _find_button(markup, "1 Again")
                res = bridge.handle_update(_make_callback_update(again_btn["callback_data"], cb_id="rg"))
                assert res is not None
                assert "Root-Gap Hint" in res
                assert "Event Loop" in res
            finally:
                bridge.stop()
        finally:
            server.close()

    def test_unauthorized_callback_fail_closed_dropped(self, tmp_path: Path) -> None:
        server = _LocalTelegramAPIServer()
        try:
            mentor = MentorManager(db_path=tmp_path / "mentor.db")
            bridge = _make_bridge(tmp_path, server, mentor=mentor)
            try:
                card = mentor.store.get_due_cards(limit=1)[0]
                tok = bridge.quiz_session.start_card("999001", card).quiz_token
                _txt, markup = build_reveal_and_grade_message(
                    card,
                    mentor,
                    bridge.approval_broker,
                    quiz_token=tok,
                )
                good_btn = _find_button(markup, "3 Good")

                # Spoofed from.id (attacker user in allowed chat) -> MUST drop silently
                r1 = bridge.handle_update(
                    _make_callback_update(good_btn["callback_data"], from_id=777777, chat_id=999001, cb_id="bad1")
                )
                assert r1 is None
                # Spoofed chat.id (owner user in group chat) -> MUST drop silently
                r2 = bridge.handle_update(
                    _make_callback_update(good_btn["callback_data"], from_id=999001, chat_id=888888, cb_id="bad2")
                )
                assert r2 is None
                assert _count_review_logs(tmp_path / "mentor.db") == 0
                assert server.calls_for("answerCallbackQuery") == []
            finally:
                bridge.stop()
        finally:
            server.close()

    def test_snooze_4h_shifts_due_at_forward(self, tmp_path: Path) -> None:
        server = _LocalTelegramAPIServer()
        try:
            mentor = MentorManager(db_path=tmp_path / "mentor.db")
            bridge = _make_bridge(tmp_path, server, mentor=mentor)
            try:
                bridge.handle_update(
                    {"update_id": 20, "message": {"chat": {"id": 999001}, "text": "/quiz"}}
                )
                active = bridge.quiz_session.get_active("999001")
                assert active is not None
                card_id = int(active.card["id"])
                quiz_markup = server.calls_for("sendMessage")[-1]["reply_markup"]
                snooze_btn = _find_button(quiz_markup, "Snooze 4h")

                before_utc = datetime.now(timezone.utc)
                res = bridge.handle_update(_make_callback_update(snooze_btn["callback_data"], cb_id="snz"))
                assert res is not None and "snooze" in res.lower()

                updated = mentor.store.get_card(card_id)
                assert updated is not None
                due_dt = datetime.fromisoformat(updated["due_at"].replace("Z", "+00:00"))
                delta_hours = (due_dt - before_utc).total_seconds() / 3600.0
                assert 3.9 <= delta_hours <= 4.2
            finally:
                bridge.stop()
        finally:
            server.close()

    def test_explain_mode_voice_and_text_evaluated_asynchronously_off_poll_loop(self, tmp_path: Path) -> None:
        server = _LocalTelegramAPIServer()
        try:
            mentor = MentorManager(db_path=tmp_path / "mentor.db")
            card = mentor.store.get_due_cards(limit=1)[0]
            expected_answer = " ".join(card["expected_points"])

            # Fake slow brain to prove handle_update returns immediately without blocking _poll_loop
            eval_started = threading.Event()

            class _SlowFakeBrain:
                def respond(self, prompt: str, **_kwargs: Any) -> Any:
                    eval_started.set()
                    time.sleep(0.20)
                    return type(
                        "_Res",
                        (),
                        {
                            "text": (
                                "Badhiya 5 YoE explanation diya! Saare core edge cases cover hue. "
                                '[MENTOR_EVAL: {"rating": 4, "missing": [], "weak_pattern": ""}]'
                            ),
                            "error": "",
                            "cancelled": False,
                        },
                    )()

            bridge = _make_bridge(
                tmp_path,
                server,
                mentor=mentor,
                transcriber=lambda _pcm: expected_answer,
                brain=_SlowFakeBrain(),
            )
            try:
                # 1. Start quiz and tap [Explain (Voice/Text)]
                bridge.handle_update(
                    {"update_id": 30, "message": {"chat": {"id": 999001}, "text": "/quiz"}}
                )
                quiz_markup = server.calls_for("sendMessage")[-1]["reply_markup"]
                explain_btn = _find_button(quiz_markup, "Explain")
                res_arm = bridge.handle_update(_make_callback_update(explain_btn["callback_data"], cb_id="exp1"))
                assert res_arm is not None and "evaluate" in res_arm.lower()
                assert bridge.quiz_session.is_awaiting_explanation("999001") is True

                # 2. Send a voice note -> MUST return ack immediately (< 0.12s) while Brain evaluates async!
                t0 = time.monotonic()
                ack = bridge.handle_update(
                    {
                        "update_id": 31,
                        "message": {"chat": {"id": 999001}, "voice": {"file_id": "voice-abc"}},
                    }
                )
                elapsed = time.monotonic() - t0
                assert ack is not None and "evaluate" in ack.lower()
                assert elapsed < 0.15, f"handle_update blocked poll loop for {elapsed:.3f}s"
                assert bridge.quiz_session.is_awaiting_explanation("999001") is False

                # Wait for background async worker to push evaluated feedback + rating buttons
                deadline = time.monotonic() + 3.0
                eval_msg = None
                while time.monotonic() < deadline:
                    for m in server.calls_for("sendMessage"):
                        if "Model Answer" in m.get("text", ""):
                            eval_msg = m
                            break
                    if eval_msg is not None:
                        break
                    time.sleep(0.03)

                assert eval_started.is_set()
                assert eval_msg is not None
                assert "[MENTOR_EVAL" not in eval_msg["text"]
                assert "Badhiya 5 YoE explanation" in eval_msg["text"]
                # Suggested rating 4 has star prefix
                star_btn = _find_button(eval_msg["reply_markup"], "⭐ 4 Easy")
                assert star_btn["callback_data"].startswith("cb:")

                # 3. Also test deterministic offline keyword-overlap fallback directly
                broker = RemoteApprovalBroker()
                off_res = evaluate_quiz_reply(expected_answer, card, mentor, broker, brain_fn=None)
                assert off_res["suggested_rating"] in (3, 4)
                assert "⭐" in str(off_res["reply_markup"])
                weak_res = evaluate_quiz_reply("pata nahi", card, mentor, broker, brain_fn=None)
                assert weak_res["suggested_rating"] == 1
            finally:
                bridge.stop()
        finally:
            server.close()


class TestMentorVaultSync:
    def test_sync_all_creates_radar_and_all_pillars_with_perms_and_redaction(self, tmp_path: Path) -> None:
        mentor = MentorManager(db_path=tmp_path / "mentor.db")
        # Create an overconfident blind spot (self_confidence=4, rating=1 -> positive confidence_bias)
        card = mentor.store.list_cards(concept_id="db.mvcc_isolation")[0]
        mentor.store.record_review(
            int(card["id"]),
            1,
            self_confidence=4,
            error_pattern="Confused Snapshot Isolation with Serializable",
            channel="telegram_quiz",
        )
        # Inject a secret directly in DB to verify vault_sync redacts defensively
        with closing(sqlite3.connect(str(tmp_path / "mentor.db"))) as conn:
            conn.execute(
                "UPDATE concepts SET summary = ? WHERE id = 'sec.authn_oauth_pkce'",
                ("Never leak sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 in logs",),
            )
            conn.commit()

        vault_dir = tmp_path / "vault"
        sync = MentorVaultSync(mentor, vault_dir=vault_dir)
        out = sync.sync_all()

        radar_path = out["radar_path"]
        assert radar_path == vault_dir / "mentor" / "weakness_radar.md"
        assert radar_path.is_file()
        assert out["pillar_count"] == len(PILLARS)

        radar_text = radar_path.read_text(encoding="utf-8")
        assert radar_text.startswith("---\n")
        assert "tags: [perla-mentor, weakness-radar]" in radar_text
        assert "## Top Weak Points" in radar_text
        assert "## Overconfident Blind Spots" in radar_text
        assert "db.mvcc_isolation" in radar_text
        assert "## 8-Pillar Elo & Retention" in radar_text
        assert "## 15-Min/Day Study Plan" in radar_text

        # Check all 8 pillar files & secret scrubbing
        for p in PILLARS:
            p_path = vault_dir / "mentor" / "pillars" / f"{pillar_slug(p)}.md"
            assert p_path.is_file()
            p_text = p_path.read_text(encoding="utf-8")
            assert "Yaad Rakhne Ka Trick" in p_text
            assert "Senior Mental Model" in p_text
            assert "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in p_text

        # Verify POSIX 0700 dirs and 0600 files
        if os.name == "posix":
            assert stat.S_IMODE((vault_dir / "mentor").stat().st_mode) == 0o700
            assert stat.S_IMODE((vault_dir / "mentor" / "pillars").stat().st_mode) == 0o700
            assert stat.S_IMODE(radar_path.stat().st_mode) == 0o600

        # Path traversal safety
        for bad in ("../../etc/passwd", "../evil", "foo/bar", "a\\b", "", "..."):
            with pytest.raises(ValueError):
                pillar_slug(bad)
            with pytest.raises(ValueError):
                sync.sync_pillar(bad)


class TestProactiveSchedulerMentorHooks:
    def test_morning_briefing_daily_quiz_and_weekly_radar_dedup(self, tmp_path: Path) -> None:
        mentor = MentorManager(db_path=tmp_path / "mentor.db")
        vault_sync = MentorVaultSync(mentor, vault_dir=tmp_path / "vault")
        broker = RemoteApprovalBroker()
        quiz_session = TelegramQuizSession()
        pushes: list[tuple[str, dict[str, Any] | None]] = []

        def _capture_push(text: str, markup: dict[str, Any] | None = None) -> bool:
            pushes.append((text, markup))
            return True

        scheduler = ProactiveScheduler(
            enabled=True,
            morning_briefing=True,
            state_path=tmp_path / "proactive_state.json",
            weather_fetcher=lambda _city: (True, "Delhi 24C sunny"),
            calendar_fetcher=lambda _h, _n: (True, [], ""),
            gate_context_fn=lambda: {
                "is_muted": False,
                "mode": "normal",
                "dnd_active": False,
                "active_app": "Terminal",
                "active_title": "",
                "mic_busy": False,
            },
            mentor_manager=mentor,
            on_mentor_telegram_push=_capture_push,
            mentor_vault_sync=vault_sync,
            mentor_daily_quiz_time="09:30",
            mentor_weekly_report_day="sun",
            mentor_weekly_report_hour=10,
            mentor_broker=broker,
            mentor_quiz_session=quiz_session,
        )

        # 1. Morning Briefing appends crisp Revision Radar line when due > 0
        # Use dates after seeded due_at (e.g. next week: Wed 2026-12-30, Thu 2026-12-31, Sun 2027-01-03)
        briefing = scheduler.build_morning_briefing(
            now=datetime(2026, 12, 30, 8, 0, tzinfo=timezone.utc)
        )
        assert "Revision Radar:" in briefing
        assert "/quiz" in briefing

        # 2. Before 09:30 on Wednesday -> daily quiz does NOT fire
        scheduler.tick(now=datetime(2026, 12, 30, 9, 0, tzinfo=timezone.utc))
        assert len(pushes) == 0

        # 3. At 09:35 on Wednesday -> daily quiz fires ONCE with inline buttons
        scheduler.tick(now=datetime(2026, 12, 30, 9, 35, tzinfo=timezone.utc))
        assert len(pushes) == 1
        assert "Micro-Quiz" in pushes[0][0]
        assert pushes[0][1] is not None and "inline_keyboard" in pushes[0][1]

        # 4. Second tick same day -> deduped (does NOT fire again)
        scheduler.tick(now=datetime(2026, 12, 30, 14, 0, tzinfo=timezone.utc))
        assert len(pushes) == 1

        # 5. Next day (Thursday 09:40) -> daily quiz fires again
        scheduler.tick(now=datetime(2026, 12, 31, 9, 40, tzinfo=timezone.utc))
        assert len(pushes) == 2

        # 6. Sunday 10:15 -> fires daily quiz AND weekly radar + syncs vault
        # (2027-01-03 is a Sunday)
        scheduler.tick(now=datetime(2027, 1, 3, 10, 15, tzinfo=timezone.utc))
        assert len(pushes) == 4
        weekly_texts = [t for t, _m in pushes if "Weekly Senior SWE Weakness Radar" in t]
        assert len(weekly_texts) == 1
        assert (tmp_path / "vault" / "mentor" / "weakness_radar.md").is_file()

        # 7. Second tick same Sunday -> weekly radar deduped!
        scheduler.tick(now=datetime(2027, 1, 3, 15, 0, tzinfo=timezone.utc))
        weekly_texts_after = [t for t, _m in pushes if "Weekly Senior SWE Weakness Radar" in t]
        assert len(weekly_texts_after) == 1


class TestWorkFrictionWatcherAndBridge:
    def test_threshold_3_consent_card_accept_dismiss_and_secret_scrubbing(self, tmp_path: Path) -> None:
        server = _LocalTelegramAPIServer()
        try:
            mentor = MentorManager(db_path=tmp_path / "mentor.db")
            watcher = WorkFrictionWatcher(mentor.store, threshold=3, window_days=7)
            bridge = _make_bridge(tmp_path, server, mentor=mentor)
            try:
                t0 = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)

                # Exit 0 and interactive interrupts 130/141/143 are ignored
                assert watcher.observe_event(
                    ShellEvent(ts=1.0, cmd="pytest", exit_code=0, duration_s=1.2, stderr_tail="CancelledError"),
                    now=t0,
                ) is None
                for code in (130, 141, 143):
                    assert watcher.observe_event(
                        ShellEvent(ts=1.0, cmd="pytest", exit_code=code, duration_s=1.2, stderr_tail="CancelledError"),
                        now=t0,
                    ) is None

                # Failure with secret embedded in stderr -> hits 1 & 2 stay silent, 3rd triggers 1 consent card!
                bad_ev = ShellEvent(
                    ts=10.0,
                    cmd="pytest tests/test_auth.py",
                    exit_code=1,
                    duration_s=2.1,
                    stderr_tail=(
                        "HTTP 401 Unauthorized: JWT InvalidSignatureError\n"
                        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig\n"
                        "api_key=sk-proj-SECRETVALUE1234567890ABCDEF"
                    ),
                )
                assert watcher.observe_event(bad_ev, now=t0) is None
                assert watcher.observe_event(bad_ev, now=t0 + timedelta(hours=2)) is None
                sug = watcher.observe_event(bad_ev, now=t0 + timedelta(days=1))
                assert sug is not None
                assert sug.concept_id == "sec.authn_oauth_pkce"
                assert sug.hit_count == 3
                # Secrets scrubbed!
                assert "SECRETVALUE1234567890ABCDEF" not in sug.summary
                assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in sug.summary

                # Before delivery ack, suggestion remains retryable; once marked prompted, 4th hit stays silent!
                assert mentor.store.mark_friction_prompted(sug.suggestion_id) is True
                assert watcher.observe_event(bad_ev, now=t0 + timedelta(days=2)) is None

                # Build Telegram consent card & tap [✅ Add Revision Card]
                card_text, markup = build_friction_suggestion_card(sug, bridge.approval_broker)
                assert "SECRETVALUE1234567890ABCDEF" not in card_text
                add_btn = _find_button(markup, "Add Revision Card")
                assert add_btn["callback_data"].startswith("cb:")
                assert len(add_btn["callback_data"].encode("utf-8")) <= 64

                cards_before = len(mentor.store.list_cards(concept_id="sec.authn_oauth_pkce"))
                res_add = bridge.handle_update(_make_callback_update(add_btn["callback_data"], cb_id="fr1"))
                assert res_add is not None and "revision card add" in res_add.lower()
                cards_after = mentor.store.list_cards(concept_id="sec.authn_oauth_pkce")
                assert len(cards_after) == cards_before + 1
                assert any(c["source"] == "friction" for c in cards_after)

                # Test Dismiss flow on another concept (db.mvcc_isolation)
                db_ev = ShellEvent(
                    ts=20.0,
                    cmd="pytest tests/test_tx.py",
                    exit_code=1,
                    duration_s=1.5,
                    stderr_tail="psycopg2.errors.SerializationFailure: could not serialize access due to concurrent update",
                )
                watcher.observe_event(db_ev, now=t0)
                watcher.observe_event(db_ev, now=t0 + timedelta(hours=1))
                sug2 = watcher.observe_event(db_ev, now=t0 + timedelta(hours=2))
                assert sug2 is not None and sug2.concept_id == "db.mvcc_isolation"
                _txt2, markup2 = build_friction_suggestion_card(sug2, bridge.approval_broker)
                ign_btn = _find_button(markup2, "Ignore")
                res_ign = bridge.handle_update(_make_callback_update(ign_btn["callback_data"], cb_id="fr2"))
                assert res_ign is not None and "ignore" in res_ign.lower()
                # Accepting a dismissed suggestion returns None
                assert mentor.store.accept_friction_suggestion(sug2.suggestion_id) is None
            finally:
                bridge.stop()
        finally:
            server.close()

    def test_proactive_scheduler_shares_shell_events_with_friction_watcher(self, tmp_path: Path) -> None:
        events_file = tmp_path / "shell_events.jsonl"
        mentor = MentorManager(db_path=tmp_path / "mentor.db")
        broker = RemoteApprovalBroker()
        shell_watcher = ShellEventWatcher(events_file, start_at_end=False)
        event_triggers = LocalEventTriggerBus(cooldown_s=0.0)
        mentor_pushes: list[tuple[str, dict[str, Any] | None]] = []

        scheduler = ProactiveScheduler(
            enabled=True,
            morning_briefing=False,
            state_path=tmp_path / "proactive_state.json",
            shell_watcher=shell_watcher,
            event_triggers=event_triggers,
            mentor_manager=mentor,
            on_mentor_telegram_push=lambda txt, mk=None: (mentor_pushes.append((txt, mk)), True)[1],
            mentor_daily_quiz_time="23:59",
            mentor_weekly_report_day="sun",
            mentor_passive_friction_enabled=True,
            mentor_broker=broker,
            gate_context_fn=lambda: {
                "is_muted": False,
                "mode": "normal",
                "dnd_active": False,
                "active_app": "Terminal",
                "active_title": "",
                "mic_busy": False,
            },
        )

        # Write 3 failed ShellEvents (TimeoutError -> test.flaky_async) to JSONL
        lines = [
            json.dumps(
                {
                    "ts": 100.0 + i,
                    "cmd": "pytest tests/test_async_worker.py",
                    "exit_code": 1,
                    "duration_s": 3.0,
                    "stderr_tail": "asyncio.TimeoutError: task timed out waiting for event",
                }
            )
            for i in range(3)
        ]
        events_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        emitted = scheduler.tick(now=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc))
        # BOTH LocalEventTriggerBus AND WorkFrictionWatcher saw the events!
        assert any(n.kind == "on_build_fail" for n in emitted)
        assert any(n.kind == "mentor_friction_suggestion" for n in emitted)
        assert len(mentor_pushes) == 1
        assert "Work-Friction Pattern Detected" in mentor_pushes[0][0]
        assert mentor_pushes[0][1] is not None
