"""Unmocked unit & property tests for FSRS-6 math, MentorStore SQLite WAL+FTS5, Elo+DAG & privacy."""

from __future__ import annotations

import os
import re
import sqlite3
import stat
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from perla.mentor.curriculum import CONCEPT_EDGES, CONCEPT_SEEDS, PILLARS, STARTER_CARDS
from perla.mentor.fsrs import (
    FSRS6_DEFAULT_W,
    RATING_AGAIN,
    RATING_EASY,
    RATING_GOOD,
    RATING_HARD,
    FSRS6Scheduler,
    FSRSState,
    next_interval_days,
    preview_intervals,
    retrievability,
    schedule_review,
)
from perla.mentor.store import MentorStore

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


class TestFSRS6Math:
    def test_default_weights_and_retrievability_anchor(self) -> None:
        assert len(FSRS6_DEFAULT_W) == 21
        for stability in (0.25, 1.0, 2.3065, 10.0, 45.5, 365.0):
            r_at_s = retrievability(stability, stability)
            assert r_at_s == pytest.approx(0.90, abs=1e-9)
            assert next_interval_days(stability, desired_retention=0.90) == pytest.approx(
                stability, rel=1e-9
            )

        assert retrievability(0.0, 5.0) == pytest.approx(1.0, abs=1e-12)
        assert retrievability(5.0, 0.0) == 0.0
        assert retrievability(10.0, 5.0) < retrievability(5.0, 5.0)
        # Higher desired retention demands shorter review interval
        assert next_interval_days(10.0, 0.95) < next_interval_days(10.0, 0.90) < next_interval_days(10.0, 0.80)

    def test_first_review_monotonic_intervals_and_bounds(self) -> None:
        now = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
        fresh = FSRSState()
        intervals: list[float] = []
        stabilities: list[float] = []
        for rating in (RATING_AGAIN, RATING_HARD, RATING_GOOD, RATING_EASY):
            nxt, ivl = schedule_review(fresh, rating, now=now, desired_retention=0.90)
            assert 1.0 <= nxt.difficulty <= 10.0
            assert nxt.stability >= 0.1
            assert nxt.reps == 1
            assert nxt.last_review_at == now
            assert nxt.due_at == now + timedelta(days=ivl)
            intervals.append(ivl)
            stabilities.append(nxt.stability)

        assert intervals[0] < intervals[1] < intervals[2] < intervals[3]
        assert stabilities[0] < stabilities[1] < stabilities[2] < stabilities[3]

    def test_long_term_recall_lapse_cap_and_monotonicity(self) -> None:
        t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
        reviewed, _ = schedule_review(FSRSState(), RATING_GOOD, now=t0)
        # Review 5 days later (long-term: elapsed >= 1.0)
        t1 = t0 + timedelta(days=5)

        res_by_rating = {
            r: schedule_review(reviewed, r, now=t1, desired_retention=0.90)
            for r in (RATING_AGAIN, RATING_HARD, RATING_GOOD, RATING_EASY)
        }
        # Monotonic intervals & stabilities across 1..4
        ivls = [res_by_rating[r][1] for r in (1, 2, 3, 4)]
        stabs = [res_by_rating[r][0].stability for r in (1, 2, 3, 4)]
        assert ivls[0] < ivls[1] < ivls[2] < ivls[3]
        assert stabs[0] < stabs[1] < stabs[2] < stabs[3]

        # Lapse upper cap: S_next <= S / exp(w17 * w18) and >= 0.1
        import math

        cap = reviewed.stability / math.exp(FSRS6_DEFAULT_W[17] * FSRS6_DEFAULT_W[18])
        lapse_state = res_by_rating[RATING_AGAIN][0]
        assert 0.1 <= lapse_state.stability <= cap + 1e-12
        assert lapse_state.lapses == 1
        assert lapse_state.state == "relearning"

    def test_same_day_review_invariants(self) -> None:
        t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
        reviewed, _ = schedule_review(FSRSState(), RATING_GOOD, now=t0)
        # Same-day review 3 hours later (elapsed < 1.0)
        t_same = t0 + timedelta(hours=3)

        s_again, _ = schedule_review(reviewed, RATING_AGAIN, now=t_same)
        s_hard, _ = schedule_review(reviewed, RATING_HARD, now=t_same)
        s_good, _ = schedule_review(reviewed, RATING_GOOD, now=t_same)
        s_easy, _ = schedule_review(reviewed, RATING_EASY, now=t_same)

        assert s_good.stability >= reviewed.stability
        assert s_easy.stability >= reviewed.stability
        assert s_easy.stability >= s_good.stability
        assert s_again.stability >= 0.1
        assert s_hard.stability >= 0.1
        assert s_again.stability < s_good.stability

    def test_difficulty_clamped_under_repeated_extremes(self) -> None:
        now = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
        st_hard = FSRSState()
        st_easy = FSRSState()
        for day in range(25):
            ts = now + timedelta(days=day * 2)
            st_hard, _ = schedule_review(st_hard, RATING_AGAIN, now=ts)
            st_easy, _ = schedule_review(st_easy, RATING_EASY, now=ts)
            assert 1.0 <= st_hard.difficulty <= 10.0
            assert 1.0 <= st_easy.difficulty <= 10.0

    def test_validation_and_preview_intervals(self) -> None:
        fresh = FSRSState()
        with pytest.raises(ValueError):
            schedule_review(fresh, 0)
        with pytest.raises(ValueError):
            schedule_review(fresh, 5)
        with pytest.raises(ValueError):
            schedule_review(fresh, True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            schedule_review(fresh, RATING_GOOD, desired_retention=0.5)
        with pytest.raises(ValueError):
            schedule_review(fresh, RATING_GOOD, desired_retention=0.99)

        labels = preview_intervals(fresh)
        assert set(labels.keys()) == {1, 2, 3, 4}
        assert labels[1] == "10m"
        assert labels[2].endswith("d")
        assert labels[3].endswith("d")
        assert labels[4].endswith("d")

        sched = FSRS6Scheduler(desired_retention=0.90)
        assert sched.preview_intervals(fresh) == labels


class TestCurriculumAndMentorStore:
    def test_curriculum_dag_is_valid_acyclic_and_complete(self) -> None:
        assert len(PILLARS) == 8
        assert 40 <= len(CONCEPT_SEEDS) <= 48
        concept_ids = {c.id for c in CONCEPT_SEEDS}
        assert len(concept_ids) == len(CONCEPT_SEEDS)
        assert {c.pillar for c in CONCEPT_SEEDS} == set(PILLARS)

        # Verify all edges reference valid concepts and form a strict DAG (Kahn's topo sort)
        indeg: dict[str, int] = {cid: 0 for cid in concept_ids}
        adj: dict[str, list[str]] = defaultdict(list)
        for prereq, child, weight in CONCEPT_EDGES:
            assert prereq in concept_ids, f"Unknown prereq: {prereq}"
            assert child in concept_ids, f"Unknown child: {child}"
            assert prereq != child
            assert 0.0 < weight <= 1.0
            adj[prereq].append(child)
            indeg[child] += 1

        q = deque(cid for cid, deg in indeg.items() if deg == 0)
        visited = 0
        while q:
            node = q.popleft()
            visited += 1
            for nxt in adj[node]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        assert visited == len(concept_ids), "Concept prerequisite graph contains a cycle!"

        # Every starter card has valid concept, non-empty memory_trick, hints, expected_points, and zero Devanagari
        assert len(STARTER_CARDS) == len(CONCEPT_SEEDS)
        for card in STARTER_CARDS:
            assert card.concept_id in concept_ids
            assert card.memory_trick.strip()
            assert card.hint_1.strip()
            assert card.hint_2.strip()
            assert len(card.expected_points) >= 3
            assert not _DEVANAGARI_RE.search(card.prompt)
            assert not _DEVANAGARI_RE.search(card.memory_trick)
            assert not _DEVANAGARI_RE.search(card.hint_1)

    def test_store_permissions_wal_and_idempotent_seed(self, tmp_path: Path) -> None:
        db_path = tmp_path / "secure_dir" / "mentor.db"
        store1 = MentorStore(db_path=db_path)
        stats1 = store1.get_stats()
        assert stats1["concepts"] == len(CONCEPT_SEEDS)
        assert stats1["edges"] == len(CONCEPT_EDGES)
        assert stats1["cards"] == len(STARTER_CARDS)

        if os.name == "posix":
            dir_mode = stat.S_IMODE(db_path.parent.stat().st_mode)
            file_mode = stat.S_IMODE(db_path.stat().st_mode)
            assert dir_mode == 0o700
            assert file_mode == 0o600

        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()

        # Re-initializing on same DB must be 100% idempotent (zero duplicate cards)
        store2 = MentorStore(db_path=db_path)
        stats2 = store2.get_stats()
        assert stats2["concepts"] == stats1["concepts"]
        assert stats2["edges"] == stats1["edges"]
        assert stats2["cards"] == stats1["cards"]

    def test_elo_upstream_dag_propagation_and_root_gap_detection(self, tmp_path: Path) -> None:
        store = MentorStore(db_path=tmp_path / "mentor.db")
        now = datetime.now(timezone.utc) + timedelta(minutes=1)

        # Find starter card for dist.outbox_saga (prereqs include dist.idempotency, db.mvcc_isolation)
        due = store.get_due_cards(limit=50, now=now)
        outbox_card = next(c for c in due if c["concept_id"] == "dist.outbox_saga")
        idem_card = next(c for c in due if c["concept_id"] == "dist.idempotency")

        idem_before = store.get_concept("dist.idempotency")["elo_mastery"]
        assert idem_before == pytest.approx(1000.0)

        # 1. Strong pass on child concept propagates +0.20 * delta upstream to prerequisites
        pass_res = store.record_review(
            outbox_card["id"],
            RATING_EASY,
            hints_used=0,
            channel="voice_drill",
            now=now,
        )
        assert pass_res["elo_delta"] > 0
        idem_after_pass = store.get_concept("dist.idempotency")["elo_mastery"]
        assert idem_after_pass > idem_before
        assert idem_after_pass == pytest.approx(
            idem_before + 0.20 * pass_res["elo_delta"], abs=0.2
        )

        # 2. Drive prerequisite dist.idempotency Elo below 950 via repeated lapses
        t = now + timedelta(days=1)
        for step in range(9):
            store.record_review(
                idem_card["id"],
                RATING_AGAIN,
                hints_used=2,
                error_pattern="Forgot DB unique constraint with Redis TTL",
                now=t + timedelta(hours=step),
            )
        assert store.get_concept("dist.idempotency")["elo_mastery"] < 950.0

        # 3. Now fail child concept dist.outbox_saga -> must detect dist.idempotency as root_gap!
        fail_res = store.record_review(
            outbox_card["id"],
            RATING_AGAIN,
            hints_used=2,
            error_pattern="Dual write without outbox",
            now=t + timedelta(days=2),
        )
        assert fail_res["root_gap_concept_id"] == "dist.idempotency"
        assert fail_res["root_gap_title"]

    def test_weakness_rank_ordering_drill_diversity_and_fts5_search(self, tmp_path: Path) -> None:
        store = MentorStore(db_path=tmp_path / "mentor.db")
        now = datetime.now(timezone.utc) + timedelta(minutes=1)

        due = store.get_due_cards(limit=50, now=now)
        mvcc_card = next(c for c in due if c["concept_id"] == "db.mvcc_isolation")

        # Make db.mvcc_isolation clearly weakest: overconfident lapse + high-severity weak point
        store.record_review(
            mvcc_card["id"],
            RATING_AGAIN,
            hints_used=2,
            self_confidence=4,
            error_pattern="Assumed Postgres Repeatable Read blocks write skew",
            now=now,
        )
        store.log_weak_point(
            "db.mvcc_isolation",
            "Assumed Postgres Repeatable Read blocks write skew",
            severity=3,
            create_card=True,
            now=now,
        )

        weak_top = store.get_weak_points(limit=5, now=now + timedelta(days=2))
        assert weak_top[0]["concept_id"] == "db.mvcc_isolation"
        assert weak_top[0]["confidence_bias"] > 0
        assert weak_top[0]["weakness_rank"] > weak_top[1]["weakness_rank"]

        # Drill queue picks 3 distinct concepts prioritizing top weakness
        queue = store.pick_drill_queue(limit=3, now=now + timedelta(days=2))
        assert len(queue) == 3
        assert len({c["concept_id"] for c in queue}) == 3
        assert queue[0]["concept_id"] == "db.mvcc_isolation"

        # FTS5 lookup finds concept via logged weak-point pattern and Hinglish/English keywords
        hits = store.search_concepts("write skew repeatable read", limit=3)
        assert any(h["id"] == "db.mvcc_isolation" for h in hits)

    def test_privacy_guard_rejects_secrets_everywhere(self, tmp_path: Path) -> None:
        store = MentorStore(db_path=tmp_path / "mentor.db")
        card = store.get_due_cards(limit=1)[0]

        secret_samples = [
            "my api_key=sk-supersecret1234567890",
            "production password is hunter2",
            "OTP 482910 failed on login",
            "token gsk_1234567890abcdef1234 leaked",
        ]
        for secret in secret_samples:
            with pytest.raises(ValueError):
                store.log_weak_point("sec.authn_oauth_pkce", secret)
            with pytest.raises(ValueError):
                store.create_card(
                    "sec.authn_oauth_pkce",
                    prompt=secret,
                    expected_points=["Check auth"],
                    mental_model="Auth model",
                )
            with pytest.raises(ValueError):
                store.record_review(
                    card["id"],
                    RATING_HARD,
                    error_pattern=secret,
                )

        # Ensure zero secret rows leaked into DB
        conn = sqlite3.connect(str(tmp_path / "mentor.db"))
        try:
            assert conn.execute("SELECT COUNT(*) FROM weak_points").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM review_logs").fetchone()[0] == 0
        finally:
            conn.close()
