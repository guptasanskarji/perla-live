"""Unmocked tests for Senior SWE Mentor prompts, Voice Modes, [MENTOR_EVAL] strip, Drill & Brain tools."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from perla.brain.session import build_system_prompt
from perla.brain.tools import BrainToolRegistry
from perla.bridge.telegram import REMOTE_SAFE_BRAIN_TOOLS
from perla.config import MentorConfig, load_config
from perla.memory.store import PersonalMemoryManager
from perla.mentor import (
    DRILL_MODE_PREFIX,
    STUDY_MODE_PREFIX,
    MentorManager,
    MentorStore,
    build_code_roast_prompt,
    build_drill_system_prompt,
    build_study_system_prompt,
    parse_and_strip_mentor_eval,
)
from perla.tts.text_cleaner import clean_for_speech, condense_for_speech
from perla.utils.modes import VOICE_MODES, VoiceModeManager, parse_mode_command
from perla.utils.notes_timers import NotesAndTimersManager

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


class TestLockedTeachingStyleAndVoiceModes:
    def test_prompts_embed_locked_5_yoe_hinglish_memory_trick_contract(self) -> None:
        study = build_study_system_prompt(experience_years=5, include_eval_trailer=True)
        drill = build_drill_system_prompt(experience_years=5, include_eval_trailer=True)
        roast = build_code_roast_prompt(experience_years=5)

        for blob in (STUDY_MODE_PREFIX, DRILL_MODE_PREFIX, study, drill, roast):
            assert not _DEVANAGARI_RE.search(blob), "Prompts must stay Roman Hinglish (zero Devanagari)"
            assert "5 YoE" in blob
            assert "Hinglish" in blob
            assert "Yaad Rakhne Ka Trick" in blob

        # Detailed contract clauses on full prompts
        assert "NEVER skip core fundamentals/basics" in study
        assert "short Hinglish inline comments" in study
        assert "Junior vs 5-YoE" in study
        assert "3-Level Hint Ladder" in study
        assert "Feynman" in study
        assert "[MENTOR_EVAL:" in study
        assert "[MENTOR_EVAL:" in drill
        assert "Code Review Roast" in roast

    def test_voice_modes_study_and_drill_contract(self) -> None:
        assert VOICE_MODES["study"].prompt_prefix.startswith("[Study Mode:")
        assert VOICE_MODES["study"].allows_detailed_speech is True
        assert VOICE_MODES["study"].tts_rate == "-4%"
        assert VOICE_MODES["study"].tts_pitch == "-1Hz"

        assert "drill" in VOICE_MODES
        assert VOICE_MODES["drill"].prompt_prefix.startswith("[Drill Mode:")
        assert VOICE_MODES["drill"].allows_detailed_speech is True
        assert VOICE_MODES["drill"].allow_follow_up is True
        assert VOICE_MODES["drill"].tts_rate == "-4%"
        assert VOICE_MODES["drill"].tts_pitch == "-1Hz"

        assert parse_mode_command("drill mode on") == ("drill", False)
        assert parse_mode_command("revision mode chalu karo") == ("drill", False)
        assert parse_mode_command("quiz mode") == ("drill", False)
        assert parse_mode_command("drill mode band karo") == ("normal", False)
        assert parse_mode_command("revision mode off") == ("normal", False)

        mgr = VoiceModeManager()
        mgr.set_mode("drill")
        assert mgr.name == "drill"
        assert mgr.allows_detailed_speech is True
        assert mgr.get_tts_prosody() == ("-4%", "-1Hz")

    def test_mentor_config_loads_from_repo_config_yaml(self) -> None:
        repo_cfg = Path(__file__).resolve().parents[1] / "config.yaml"
        cfg = load_config(repo_cfg)
        assert isinstance(cfg.mentor, MentorConfig)
        assert cfg.mentor.enabled is True
        assert cfg.mentor.desired_retention == 0.90
        assert cfg.mentor.experience_years == 5
        assert cfg.mentor.daily_quiz_time == "09:30"
        assert cfg.mentor.weekly_report_day == "sun"
        assert cfg.mentor.passive_friction_enabled is True


class TestMentorEvalStripAndTTSDefense:
    def test_parse_and_strip_mentor_eval_and_tts_never_speaks_it(self) -> None:
        raw = (
            "Bahut badhiya! Core mechanism bilkul sahi tha, par `asyncio.shield` miss hua. "
            "Yaad rakhne ka trick: Cancel = Fire Alarm.\n"
            '[MENTOR_EVAL: {"rating": 2, "hints_used": 1, "missing": ["asyncio.shield"], "weak_pattern": "Missed shield cleanup"}]'
        )
        cleaned, ev = parse_and_strip_mentor_eval(raw)
        assert ev is not None
        assert ev["rating"] == 2
        assert ev["hints_used"] == 1
        assert ev["missing"] == ["asyncio.shield"]
        assert "MENTOR_EVAL" not in cleaned
        assert "Yaad rakhne ka trick" in cleaned

        # Defensive TTS stripping in both clean_for_speech and condense_for_speech (study/drill/normal)
        for spoken in (
            clean_for_speech(raw),
            condense_for_speech(raw, mode="study"),
            condense_for_speech(raw, mode="drill"),
            condense_for_speech(raw, mode="normal"),
        ):
            assert "MENTOR_EVAL" not in spoken
            assert '"rating"' not in spoken
            assert "weak_pattern" not in spoken

        # Truncated/malformed trailing tag must also never leak to TTS
        truncated = 'Solid answer! [MENTOR_EVAL: {"rating": 3, "missing": ["broken'
        clean_trunc, ev_trunc = parse_and_strip_mentor_eval(truncated)
        assert ev_trunc is None
        assert clean_trunc == "Solid answer!"
        assert "MENTOR_EVAL" not in clean_for_speech(truncated)


class TestVoiceDrillStateMachineAndReflexes:
    def test_three_card_voice_drill_hints_and_fsrs_persistence(self, tmp_path: Path) -> None:
        store = MentorStore(db_path=tmp_path / "mentor.db")
        mgr = MentorManager(store=store, experience_years=5)
        now = datetime.now(timezone.utc) + timedelta(minutes=1)

        started = mgr.start_drill(limit=3, now=now)
        assert started["started"] is True
        assert started["total_cards"] == 3
        assert mgr.is_drill_active is True
        assert "Card 1 of 3" in started["message"]

        card1 = mgr.current_drill_card()
        assert card1 is not None and card1["hints_used"] == 0

        # Step through 3-level Hint Ladder
        h1 = mgr.request_hint()
        h2 = mgr.request_hint()
        h3 = mgr.request_hint()
        assert h1["hint_level"] == 1 and "Hint 1" in h1["message"]
        assert h2["hint_level"] == 2 and "Hint 2" in h2["message"]
        assert h3["hint_level"] == 3 and "Hint 3" in h3["message"]
        assert mgr.current_drill_card()["hints_used"] == 3

        # Grade Card 1 (Hard) -> moves to Card 2
        t1 = mgr.evaluate_drill_turn(2, error_pattern="Missed prod edge case", now=now)
        assert t1["ok"] is True and t1["completed"] is False
        assert "Card 2 of 3" in t1["message"]
        persisted_c1 = store.get_card(card1["id"])
        assert persisted_c1 is not None and persisted_c1["reps"] == 1

        # Grade Card 2 via local-model [MENTOR_EVAL] trailer
        card2 = mgr.current_drill_card()
        assert card2 is not None
        cleaned_reply, eval_obj = mgr.apply_eval_trailer_if_active(
            'Shabaash! Sahi explain kiya. [MENTOR_EVAL: {"rating": 3, "missing": []}]'
        )
        assert eval_obj is not None and eval_obj["rating"] == 3
        assert "MENTOR_EVAL" not in cleaned_reply
        assert store.get_card(card2["id"])["reps"] == 1

        # Grade Card 3 (Easy) -> completes drill cleanly
        card3 = mgr.current_drill_card()
        assert card3 is not None and card3["drill_index"] == 2
        t3 = mgr.evaluate_drill_turn(4, now=now)
        assert t3["ok"] is True and t3["completed"] is True
        assert mgr.is_drill_active is False
        assert len(t3["results"]) == 3
        assert "Solid 5-min drill complete!" in t3["message"]
        assert store.get_card(card3["id"])["reps"] == 1
        assert store.get_stats(now=now)["reviews_7d"] == 3

    def test_local_voice_reflexes_and_weekly_radar(self, tmp_path: Path) -> None:
        mgr = MentorManager(db_path=tmp_path / "mentor.db")
        now = datetime.now(timezone.utc) + timedelta(minutes=1)

        # 1. Weak points query
        matched, reply, mode = mgr.handle_mentor_reflex("mere weak points kya hain", now=now)
        assert matched is True and mode is None
        assert "weak points" in reply.lower()

        matched_en, _, _ = mgr.handle_mentor_reflex("weakness radar", now=now)
        assert matched_en is True

        # 2. Study plan query
        matched_plan, plan_reply, mode_plan = mgr.handle_mentor_reflex("aaj ka study plan", now=now)
        assert matched_plan is True and mode_plan is None
        assert "15-min" in plan_reply

        # 3. Log weak point reflex + secret refusal
        matched_log, log_reply, _ = mgr.handle_mentor_reflex(
            "ye weak point note kar lo: MVCC Repeatable Read allows write skew",
            now=now,
        )
        assert matched_log is True
        assert "db.mvcc_isolation" in log_reply

        matched_sec, sec_reply, _ = mgr.handle_mentor_reflex(
            "log weak point: my api_key=sk-verysecret123456",
            now=now,
        )
        assert matched_sec is True
        assert "security" in sec_reply.lower() or "store nahi" in sec_reply.lower()

        # 4. Start drill -> Hint -> Stop drill reflexes
        m_start, r_start, target_start = mgr.handle_mentor_reflex("5 minute revision karao", now=now)
        assert m_start is True and target_start == "drill"
        assert "Card 1 of 3" in r_start
        assert mgr.is_drill_active is True

        m_hint, r_hint, target_hint = mgr.handle_mentor_reflex("hint do", now=now)
        assert m_hint is True and target_hint is None
        assert "Hint 1" in r_hint

        m_stop, r_stop, target_stop = mgr.handle_mentor_reflex("drill band karo", now=now)
        assert m_stop is True and target_stop == "normal"
        assert mgr.is_drill_active is False
        assert "band" in r_stop.lower()

        # 5. Compact mentor context (< 260 chars) & system prompt injection
        snippet = mgr.build_mentor_context_snippet(query="write skew mvcc", limit=2)
        assert snippet.startswith("[Mentor Context:")
        assert len(snippet) < 260
        sys_prompt = build_system_prompt(
            user_query="Explain MVCC write skew",
            memory_enabled=False,
            mode_prefix=STUDY_MODE_PREFIX,
            mentor_context=snippet,
        )
        assert snippet in sys_prompt
        assert STUDY_MODE_PREFIX.strip() in sys_prompt

        # 6. Weekly radar covers all 8 pillars
        radar = mgr.build_weekly_radar(now=now)
        assert len(radar["pillars"]) == 8
        assert radar["study_plan_15m"]
        assert "Weekly Senior SWE Radar" in radar["summary_text"]


class TestMentorBrainToolsAndRemoteSafety:
    def test_all_five_mentor_tools_registered_remote_safe_and_functional(self, tmp_path: Path) -> None:
        mentor_tools = {
            "mentor_get_weak_points",
            "mentor_log_weak_point",
            "mentor_get_due_cards",
            "mentor_record_review",
            "mentor_create_card",
        }
        assert mentor_tools.issubset(REMOTE_SAFE_BRAIN_TOOLS)

        mgr = MentorManager(db_path=tmp_path / "mentor.db")
        registry = BrainToolRegistry(
            memory=PersonalMemoryManager(tmp_path / "memory"),
            notes_timers=NotesAndTimersManager(tmp_path / "notes"),
            mentor=mgr,
            allowed_tools=REMOTE_SAFE_BRAIN_TOOLS,
        )
        schema_names = {s["function"]["name"] for s in registry.schemas()}
        assert mentor_tools.issubset(schema_names)

        # 1. mentor_get_weak_points
        out_wp = registry.execute("mentor_get_weak_points", {"limit": 3})
        assert "WeaknessRank" in out_wp

        # 2. mentor_log_weak_point (+ secret refusal)
        out_log = registry.execute(
            "mentor_log_weak_point",
            {
                "concept_id": "async.cancellation",
                "pattern": "Swallowed CancelledError in broad except",
                "severity": 3,
                "create_card": True,
            },
        )
        assert "async.cancellation" in out_log
        out_secret = registry.execute(
            "mentor_log_weak_point",
            {
                "concept_id": "sec.authn_oauth_pkce",
                "pattern": "my password is secretpassword123",
            },
        )
        assert "store nahi" in out_secret.lower()

        # 3. mentor_create_card
        out_create = registry.execute(
            "mentor_create_card",
            {
                "concept_id": "dist.idempotency",
                "prompt": "Webhook retry pe duplicate charge kaise rokoge?",
                "expected_points": ["Unique constraint in same DB txn", "Handle concurrent in-flight"],
                "mental_model": "Commit idempotency key atomically with domain write.",
                "memory_trick": "Ek ticket pe ek hi seat!",
                "hint_1": "Redis aur DB alag-alag likhne mein kya gap hai?",
                "card_type": "scenario",
                "bloom_level": 4,
            },
        )
        assert "Created FSRS-6 card#" in out_create

        # 4. mentor_get_due_cards
        out_due = registry.execute("mentor_get_due_cards", {"limit": 3})
        assert "Due FSRS-6 cards" in out_due

        # 5. mentor_record_review
        first_card_id = mgr.store.get_due_cards(limit=1)[0]["id"]
        out_rev = registry.execute(
            "mentor_record_review",
            {
                "card_id": first_card_id,
                "rating": 3,
                "hints_used": 0,
                "self_confidence": 3,
                "channel": "voice_study",
            },
        )
        assert f"card#{first_card_id}" in out_rev
        assert "rating=3" in out_rev
