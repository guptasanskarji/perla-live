"""High-level Senior SWE Mentor manager: compact context, hands-free Voice Drill, and ~1ms reflexes."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from perla.mentor.prompts import (
    build_code_roast_prompt,
    build_drill_system_prompt,
    build_study_system_prompt,
    parse_and_strip_mentor_eval,
)
from perla.mentor.store import MentorStore

logger = logging.getLogger(__name__)

# Local ~1ms voice reflex patterns (Hinglish + English)
_WEAK_POINTS_RE = re.compile(
    r"^(?:hey\s+perla\s*,?\s*|perla\s*,?\s*)?"
    r"(?:"
    r"(?:mere|meri|my)\s+(?:weak\s+points?|weak\s+areas?|weaknesses?|kamzor(?:i|iyan|iyaan)?)(?:\s+(?:kya\s+hain|batao|bata\s+do|dikhao|show\s+karo))?"
    r"|weakness\s+radar(?:\s+(?:batao|dikhao|show\s+karo))?"
    r"|(?:what\s+are\s+my\s+weak\s+(?:points?|areas?|spots?)|show\s+(?:my\s+)?weak\s+(?:points?|areas?))"
    r")$",
    re.IGNORECASE,
)

_START_DRILL_RE = re.compile(
    r"^(?:hey\s+perla\s*,?\s*|perla\s*,?\s*)?"
    r"(?:"
    r"(?:5|five|paanch|panch)\s*(?:min|minute|minutes)?\s*(?:ka\s+)?(?:revision|drill|quiz)(?:\s+(?:karao|karwao|shuru\s+karo|start\s+karo|chalu\s+karo))?"
    r"|(?:revision|voice\s+drill|drill)\s+(?:shuru\s+karo|start\s+karo|chalu\s+karo|karao)"
    r"|(?:start|begin|run)\s+(?:a\s+)?(?:5\s*(?:min|minute)\s+)?(?:voice\s+)?(?:drill|revision|quiz)"
    r"|quick\s+(?:revision|drill)"
    r")$",
    re.IGNORECASE,
)

_STOP_DRILL_RE = re.compile(
    r"^(?:hey\s+perla\s*,?\s*|perla\s*,?\s*)?"
    r"(?:"
    r"(?:drill|revision|quiz)\s+(?:band\s+karo|band\s+kar\s+do|roko|rok\s+do|khatam\s+karo|stop)"
    r"|(?:stop|end|exit|quit)\s+(?:the\s+)?(?:voice\s+)?(?:drill|revision|quiz)"
    r")$",
    re.IGNORECASE,
)

_STUDY_PLAN_RE = re.compile(
    r"^(?:hey\s+perla\s*,?\s*|perla\s*,?\s*)?"
    r"(?:"
    r"(?:aaj\s+ka|today'?s?)\s+(?:study|revision)\s+plan(?:\s+(?:kya\s+hai|batao|bata\s+do))?"
    r"|what\s+should\s+i\s+(?:revise|study)(?:\s+today)?"
    r"|(?:aaj\s+)?kya\s+(?:revise|padh(?:u|un|na))\s+(?:karun|karu|chahiye)"
    r"|study\s+plan\s+(?:batao|dikhao|do)"
    r")$",
    re.IGNORECASE,
)

_LOG_WEAK_POINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:hey\s+perla\s*,?\s*|perla\s*,?\s*)?"
        r"(?:ye|yeh)?\s*weak\s+point\s+(?:note|add|log|save)\s+(?:kar\s+lo|karo|kar\s+do)\s*[:,-]?\s*(?P<body>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:hey\s+perla\s*,?\s*|perla\s*,?\s*)?"
        r"(?:log|add|note|save)\s+(?:a\s+|my\s+)?weak\s+point\s*[:,-]?\s*(?P<body>.+)$",
        re.IGNORECASE,
    ),
)

_HINT_REQUEST_RE = re.compile(
    r"^(?:please\s+|perla\s*,?\s*)?"
    r"(?:(?:ek\s+|thoda\s+)?hint\s+(?:do|de\s+do|please|chahiye)|give\s+me\s+a\s+hint|hint)$",
    re.IGNORECASE,
)

_SKIP_DRILL_CARD_RE = re.compile(
    r"^(?:hey\s+perla\s*,?\s*|perla\s*,?\s*|please\s+)?"
    r"(?:"
    r"skip(?:\s+(?:this\s+)?(?:card|question|sawal))?"
    r"|(?:next|agla)\s+(?:card|question|sawal)"
    r"|(?:card|sawal)\s+skip(?:\s+karo|\s+kar\s+do)?"
    r")$",
    re.IGNORECASE,
)

_MENTOR_QUERY_CUES_RE = re.compile(
    r"\b(?:weak\s+point|weakness|revise|revision|drill|fsrs|interview|5\s*yoe|senior\s+swe|"
    r"system\s+design|mvcc|idempotency|deadlock|outbox|backpressure|raft|fencing|btree|wal|"
    r"stampede|rate\s+limit|kafka|pkce|ssrf|circuit\s+breaker|graceful\s+shutdown|slo|sli)\b",
    re.IGNORECASE,
)


@dataclass
class DrillSession:
    """Active hands-free voice drill session state."""

    cards: list[dict[str, Any]]
    index: int = 0
    hints_used: int = 0
    card_started_mono: float = field(default_factory=time.monotonic)
    results: list[dict[str, Any]] = field(default_factory=list)
    active: bool = True

    @property
    def total_cards(self) -> int:
        return len(self.cards)

    @property
    def current_card(self) -> Optional[dict[str, Any]]:
        if not self.active or self.index < 0 or self.index >= len(self.cards):
            return None
        return self.cards[self.index]


class MentorManager:
    """Orchestrates Senior SWE Mentor persistence, compact prompts, reflexes, and Voice Drill."""

    def __init__(
        self,
        store: Optional[MentorStore] = None,
        *,
        db_path: Optional[str | Path] = None,
        desired_retention: float = 0.90,
        experience_years: int = 5,
    ) -> None:
        self.store = store or MentorStore(
            db_path=db_path,
            desired_retention=desired_retention,
        )
        self.experience_years = max(1, int(experience_years))
        self._lock = threading.RLock()
        self._drill: Optional[DrillSession] = None
        self._pending_drill_followup: Optional[tuple[str, bool]] = None

    @property
    def is_drill_active(self) -> bool:
        with self._lock:
            return self._drill is not None and self._drill.active and self._drill.current_card is not None

    # ------------------------------------------------------------------
    # Compact Prompt Context (< 260 chars) & System Prompt Helpers
    # ------------------------------------------------------------------

    def should_inject_context(self, *, mode: str = "normal", query: str = "") -> bool:
        mode_key = (mode or "normal").strip().lower()
        if mode_key in ("study", "drill"):
            return True
        if self.is_drill_active:
            return True
        return bool(_MENTOR_QUERY_CUES_RE.search(query or ""))

    def build_mentor_context_snippet(
        self,
        query: str = "",
        limit: int = 2,
        *,
        max_chars: int = 250,
    ) -> str:
        """Build a compact ``[Mentor Context: ...]`` snippet strictly under 260 chars."""
        cap = max(60, min(255, int(max_chars)))
        eff_limit = max(1, min(4, int(limit)))

        snippets: list[str] = []
        seen_ids: set[str] = set()

        with self._lock:
            active_card = self._drill.current_card if (self._drill and self._drill.active) else None
            if active_card is not None:
                cid = str(active_card["concept_id"])
                seen_ids.add(cid)
                snippets.append(
                    f"active_drill={cid} (card#{active_card['id']}, hints={self._drill.hints_used})"
                )

        if query and query.strip():
            matched_concepts = self.store.search_concepts(query, limit=eff_limit)
            for c in matched_concepts:
                cid = str(c["id"])
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                snippets.append(f"{cid} Elo {round(float(c['elo_mastery']))}")
                if len(snippets) >= eff_limit:
                    break

        if len(snippets) < eff_limit:
            weak = self.store.get_weak_points(limit=eff_limit + 2)
            for item in weak:
                cid = str(item["concept_id"])
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                wp_list = item.get("weak_points") or []
                if wp_list:
                    pat = str(wp_list[0]["pattern"])[:48]
                    snippets.append(f"{cid} Elo {round(item['elo_mastery'])} ({pat})")
                else:
                    snippets.append(f"{cid} Elo {round(item['elo_mastery'])}")
                if len(snippets) >= eff_limit:
                    break

        if not snippets:
            return ""

        prefix = "[Mentor Context: "
        suffix = "]"
        budget = cap - len(prefix) - len(suffix)
        chosen: list[str] = []
        used = 0
        for part in snippets:
            clean = " ".join(part.split())
            sep = "; " if chosen else ""
            if used + len(sep) + len(clean) <= budget:
                chosen.append(clean)
                used += len(sep) + len(clean)
            elif not chosen:
                chosen.append(clean[: max(1, budget - 3)].rstrip(" ,;:-") + "...")
                break
            else:
                break
        if not chosen:
            return ""
        return f"{prefix}{'; '.join(chosen)}{suffix}"

    def build_study_prompt(self, query: str = "", *, include_eval_trailer: bool = False) -> str:
        ctx = self.build_mentor_context_snippet(query=query, limit=2)
        return build_study_system_prompt(
            experience_years=self.experience_years,
            mentor_context=ctx,
            include_eval_trailer=include_eval_trailer,
        )

    def build_drill_prompt(self, *, include_eval_trailer: bool = True) -> str:
        with self._lock:
            card = self._drill.current_card if (self._drill and self._drill.active) else None
            hints_used = self._drill.hints_used if (self._drill and self._drill.active) else 0
        ctx = self.build_mentor_context_snippet(
            query=str(card["concept_id"]) if card else "",
            limit=2,
        )
        return build_drill_system_prompt(
            card=card,
            experience_years=self.experience_years,
            hints_used=hints_used,
            mentor_context=ctx,
            include_eval_trailer=include_eval_trailer,
        )

    def build_code_roast_prompt(self, query: str = "") -> str:
        ctx = self.build_mentor_context_snippet(query=query, limit=2)
        return build_code_roast_prompt(
            experience_years=self.experience_years,
            mentor_context=ctx,
        )

    # ------------------------------------------------------------------
    # Hands-Free Voice Drill State Machine
    # ------------------------------------------------------------------

    @staticmethod
    def _format_drill_card_prompt(card: dict[str, Any], index: int, total: int) -> str:
        title = card.get("concept_title") or card.get("concept_id")
        return (
            f"Card {index + 1} of {total} — {title}: "
            f"{card['prompt']} "
            "Apne words mein batao (stuck ho toh bolo 'hint do')."
        )

    def start_drill(
        self,
        limit: int = 3,
        pillar: Optional[str] = None,
        *,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Start a hands-free Voice Drill session with top WeaknessRank cards."""
        cards = self.store.pick_drill_queue(limit=limit, pillar=pillar, now=now)
        if not cards:
            return {
                "started": False,
                "message": "Abhi koi revision card available nahi hai.",
                "card": None,
                "total_cards": 0,
            }
        with self._lock:
            self._drill = DrillSession(cards=cards, index=0, hints_used=0)
            self._pending_drill_followup = None
            first = self._drill.current_card
            assert first is not None
            msg = (
                f"Chalo 5-minute Senior SWE drill shuru karte hain ({len(cards)} cards)! "
                + self._format_drill_card_prompt(first, 0, len(cards))
            )
            return {
                "started": True,
                "message": msg,
                "card": dict(first),
                "total_cards": len(cards),
                "index": 0,
            }

    def current_drill_card(self) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._drill is None or not self._drill.active:
                return None
            card = self._drill.current_card
            if card is None:
                return None
            out = dict(card)
            out["drill_index"] = self._drill.index
            out["drill_total"] = self._drill.total_cards
            out["hints_used"] = self._drill.hints_used
            return out

    def request_hint(self) -> dict[str, Any]:
        """Step one rung up the 3-level Hint Ladder for the active drill card."""
        with self._lock:
            if self._drill is None or not self._drill.active or self._drill.current_card is None:
                return {
                    "ok": False,
                    "hint_level": 0,
                    "message": "Abhi koi active drill nahi chal rahi. '5 minute revision karao' bol ke shuru karo.",
                }
            card = self._drill.current_card
            self._drill.hints_used = min(3, self._drill.hints_used + 1)
            level = self._drill.hints_used
            if level == 1:
                hint_body = card.get("hint_1") or card.get("mental_model") or "Core invariant socho!"
                msg = f"Hint 1 (Nudge): {hint_body}"
            elif level == 2:
                hint_body = card.get("hint_2") or card.get("mental_model") or "Underlying mechanism trace karo."
                msg = f"Hint 2 (Mechanism): {hint_body}"
            else:
                trick = card.get("memory_trick") or ""
                model = card.get("mental_model") or ""
                msg = (
                    f"Hint 3 (Skeleton + Trick): {model}"
                    + (f" Yaad rakhne ka trick: {trick}" if trick else "")
                    + " Ab apne words mein wrap up karo!"
                )
            return {
                "ok": True,
                "card_id": card["id"],
                "hint_level": level,
                "hints_used": self._drill.hints_used,
                "message": msg,
            }

    def skip_drill_card(self) -> dict[str, Any]:
        """Skip the active drill card without grading and advance to the next card or summary."""
        with self._lock:
            if self._drill is None or not self._drill.active or self._drill.current_card is None:
                return {
                    "ok": False,
                    "completed": False,
                    "message": "Abhi koi active drill card nahi hai.",
                }
            self._drill.index += 1
            self._drill.hints_used = 0
            self._drill.card_started_mono = time.monotonic()
            self._pending_drill_followup = None
            if self._drill.index < self._drill.total_cards:
                next_card = self._drill.current_card
                assert next_card is not None
                msg = "Card skip kar diya. " + self._format_drill_card_prompt(
                    next_card, self._drill.index, self._drill.total_cards
                )
                return {
                    "ok": True,
                    "completed": False,
                    "next_card": dict(next_card),
                    "message": msg,
                }
            results = list(self._drill.results)
            self._drill.active = False
            self._drill = None
            summary_msg = (
                "Last card skip kar diya. "
                + self._build_drill_summary(results)
                if results
                else "Sab cards skip ho gaye — drill band kar di hai, wapas Normal mode pe aa gaye."
            )
            return {
                "ok": True,
                "completed": True,
                "next_card": None,
                "results": results,
                "message": summary_msg,
            }

    def consume_pending_drill_turn(self) -> tuple[str, bool]:
        """Atomically consume and clear any pending drill follow-up (Card 2 prompt or summary)."""
        with self._lock:
            pending = self._pending_drill_followup
            self._pending_drill_followup = None
        if pending is None:
            return "", False
        return pending

    def evaluate_drill_turn(
        self,
        rating: int,
        *,
        self_confidence: Optional[int] = None,
        missing_points: Optional[list[str]] = None,
        error_pattern: str = "",
        user_answer_brief: str = "",
        channel: str = "voice_drill",
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Grade the active drill card, persist FSRS-6 + Elo update, and advance or finish."""
        if isinstance(rating, bool) or not isinstance(rating, int) or rating not in (1, 2, 3, 4):
            raise ValueError(f"rating must be an integer 1..4, got {rating!r}")
        if isinstance(self_confidence, bool):
            raise ValueError(f"self_confidence must be an integer 1..4, got {self_confidence!r}")
        with self._lock:
            if self._drill is None or not self._drill.active or self._drill.current_card is None:
                return {
                    "ok": False,
                    "completed": False,
                    "message": "Koi active drill card nahi hai.",
                }
            card = self._drill.current_card
            hints_used = self._drill.hints_used
            latency_sec = max(0.0, time.monotonic() - self._drill.card_started_mono)

            review_res = self.store.record_review(
                int(card["id"]),
                int(rating),
                hints_used=hints_used,
                self_confidence=self_confidence,
                latency_sec=latency_sec,
                missing_points=missing_points,
                error_pattern=error_pattern,
                user_answer_brief=user_answer_brief,
                channel=channel,
                now=now,
            )
            self._drill.results.append(review_res)

            rating_labels = {1: "Again", 2: "Hard", 3: "Good", 4: "Easy"}
            label = rating_labels.get(int(rating), "Good")
            trick = str(card.get("memory_trick") or "").strip()
            root_gap_note = ""
            if review_res.get("root_gap_concept_id"):
                root_gap_note = (
                    f" Root gap spot hua: pehle '{review_res.get('root_gap_title') or review_res['root_gap_concept_id']}' "
                    "tight karenge."
                )

            self._drill.index += 1
            self._drill.hints_used = 0
            self._drill.card_started_mono = time.monotonic()

            if self._drill.index < self._drill.total_cards:
                next_card = self._drill.current_card
                assert next_card is not None
                msg = (
                    f"Logged {label} — agla review {review_res['next_review_label']} baad."
                    + (f" Yaad rakhne ka trick: {trick}" if trick else "")
                    + root_gap_note
                    + " "
                    + self._format_drill_card_prompt(
                        next_card, self._drill.index, self._drill.total_cards
                    )
                )
                self._pending_drill_followup = (msg, False)
                return {
                    "ok": True,
                    "completed": False,
                    "review": review_res,
                    "next_card": dict(next_card),
                    "message": msg,
                }

            # Drill completed!
            results = list(self._drill.results)
            self._drill.active = False
            self._drill = None
            summary_msg = self._build_drill_summary(results, last_trick=trick, root_gap_note=root_gap_note)
            self._pending_drill_followup = (summary_msg, True)
            return {
                "ok": True,
                "completed": True,
                "review": review_res,
                "next_card": None,
                "results": results,
                "message": summary_msg,
            }

    @staticmethod
    def _build_drill_summary(
        results: list[dict[str, Any]],
        *,
        last_trick: str = "",
        root_gap_note: str = "",
    ) -> str:
        counts = {1: 0, 2: 0, 3: 0, 4: 0}
        total_delta = 0.0
        for r in results:
            rt = int(r.get("rating", 3))
            if rt in counts:
                counts[rt] += 1
            total_delta += float(r.get("elo_delta", 0.0))
        parts: list[str] = []
        if counts[4]:
            parts.append(f"{counts[4]} Easy")
        if counts[3]:
            parts.append(f"{counts[3]} Good")
        if counts[2]:
            parts.append(f"{counts[2]} Hard")
        if counts[1]:
            parts.append(f"{counts[1]} Again")
        breakdown = ", ".join(parts) if parts else "0 cards"
        sign = "+" if total_delta >= 0 else ""
        return (
            f"Solid 5-min drill complete! Score: {breakdown}. "
            f"Net Elo shift: {sign}{total_delta:.1f}."
            + (f" Yaad rakhne ka trick: {last_trick}" if last_trick else "")
            + root_gap_note
        )

    def stop_drill(self) -> dict[str, Any]:
        with self._lock:
            if self._drill is None or not self._drill.active:
                return {
                    "stopped": False,
                    "completed_count": 0,
                    "message": "Abhi koi active drill nahi chal rahi thi.",
                }
            done = list(self._drill.results)
            self._drill.active = False
            self._drill = None
            self._pending_drill_followup = None
            if done:
                msg = f"Drill band kar di hai. {len(done)} card(s) ka FSRS progress save ho gaya hai."
            else:
                msg = "Drill band kar di hai, wapas Normal mode pe aa gaye."
            return {
                "stopped": True,
                "completed_count": len(done),
                "results": done,
                "message": msg,
            }

    def apply_eval_trailer_if_active(self, raw_reply: str) -> tuple[str, Optional[dict[str, Any]]]:
        """Strip ``[MENTOR_EVAL: ...]`` from a model reply and apply it to any active drill card."""
        cleaned, eval_obj = parse_and_strip_mentor_eval(raw_reply)
        if not eval_obj:
            return cleaned, None

        rating_raw = eval_obj.get("rating")
        if isinstance(rating_raw, bool):
            rating = 0
        else:
            try:
                rating = int(rating_raw)
            except (TypeError, ValueError):
                rating = 0

        conf_raw = eval_obj.get("self_confidence")
        self_conf: Optional[int] = None
        if conf_raw is not None and not isinstance(conf_raw, bool):
            try:
                c_int = int(conf_raw)
                if 1 <= c_int <= 4:
                    self_conf = c_int
            except (TypeError, ValueError):
                self_conf = None

        if self.is_drill_active and rating in (1, 2, 3, 4):
            missing = eval_obj.get("missing") or eval_obj.get("missing_points") or []
            if isinstance(missing, str):
                missing = [missing]
            weak_pat = str(eval_obj.get("weak_pattern") or eval_obj.get("error_pattern") or "").strip()
            turn_res = self.evaluate_drill_turn(
                rating,
                self_confidence=self_conf,
                missing_points=[str(x) for x in missing if str(x).strip()],
                error_pattern=weak_pat,
                channel="voice_drill",
            )
            if turn_res.get("ok"):
                eval_obj["drill_followup"] = str(turn_res.get("message") or "")
                eval_obj["drill_completed"] = bool(turn_res.get("completed", False))
        return cleaned, eval_obj

    # ------------------------------------------------------------------
    # Study Plan, Weekly Radar & ~1ms Local Voice Reflex Matcher
    # ------------------------------------------------------------------

    def build_study_plan(self, minutes: int = 15, *, now: Optional[datetime] = None) -> str:
        """Build a concise, actionable Roman Hinglish study plan grounded in FSRS due cards."""
        eff_min = max(5, min(90, int(minutes)))
        card_count = 2 if eff_min <= 10 else (3 if eff_min <= 20 else 5)
        queue = self.store.pick_drill_queue(limit=card_count, now=now)
        weak_top = self.store.get_weak_points(limit=3, now=now)

        if not queue and not weak_top:
            return "Sab concepts fresh hain! Aaj koi naya system design topic explore kar sakte ho."

        items: list[str] = []
        for idx, card in enumerate(queue, start=1):
            title = card.get("concept_title") or card.get("concept_id")
            pillar = card.get("pillar") or "Core"
            items.append(f"{idx}) {title} [{pillar}]")

        weak_focus = ""
        if weak_top and weak_top[0].get("weak_points"):
            pat = weak_top[0]["weak_points"][0]["pattern"]
            weak_focus = f" Top weak spot fix: {weak_top[0]['title']} ({pat})."

        return (
            f"Aaj ka {eff_min}-min Senior SWE study plan: "
            + ", ".join(items)
            + "."
            + weak_focus
            + " Shuru karne ke liye bolo '5 minute revision karao'."
        )

    def build_weekly_radar(self, *, now: Optional[datetime] = None) -> dict[str, Any]:
        """Build the structured Weekly Weakness Radar payload (Voice + Telegram + Dashboard)."""
        stats = self.store.get_stats(now=now)
        pillars = self.store.get_pillar_radar(now=now)
        top_weak = self.store.get_weak_points(limit=3, now=now)
        plan = self.build_study_plan(minutes=15, now=now)

        weakest_pillars = sorted(pillars, key=lambda p: (p["avg_elo"], -p["unresolved_weak_points"]))[:2]
        pillar_line = ", ".join(
            f"{p['pillar']} (Elo {round(p['avg_elo'])}, due {p['due_cards']})"
            for p in weakest_pillars
        )
        top_names = ", ".join(
            f"{w['title']} (Elo {round(w['elo_mastery'])})" for w in top_weak
        )
        summary_text = (
            f"Weekly Senior SWE Radar: Avg Elo {round(stats['avg_elo'])}, "
            f"{stats['due_cards']} cards due, {stats['reviews_7d']} reviews is hafte. "
            f"Priority pillars: {pillar_line}. Top weak concepts: {top_names}."
        )
        return {
            "stats": stats,
            "pillars": pillars,
            "top_weak_points": top_weak,
            "study_plan_15m": plan,
            "summary_text": summary_text,
        }

    def handle_mentor_reflex(
        self,
        text: str,
        *,
        now: Optional[datetime] = None,
    ) -> tuple[bool, str, Optional[str]]:
        """Local ~1ms voice reflex matcher returning ``(matched, response_text, target_mode)``."""
        cleaned = (text or "").strip(" .,!?")
        if not cleaned:
            return False, "", None

        # 1. Stop active drill
        if _STOP_DRILL_RE.match(cleaned):
            res = self.stop_drill()
            return True, res["message"], "normal"

        # 2. Active-drill hint request
        if self.is_drill_active and _HINT_REQUEST_RE.match(cleaned):
            res = self.request_hint()
            return True, res["message"], None

        # 2b. Active-drill skip card reflex ("skip", "agla card", "next card")
        if self.is_drill_active and _SKIP_DRILL_CARD_RE.match(cleaned):
            res = self.skip_drill_card()
            return True, res["message"], ("normal" if res.get("completed") else None)

        # 3. Start 5-minute voice drill
        if _START_DRILL_RE.match(cleaned):
            res = self.start_drill(limit=3, now=now)
            return True, res["message"], "drill" if res["started"] else None

        # 4. Weak points / weakness radar
        if _WEAK_POINTS_RE.match(cleaned):
            top = self.store.get_weak_points(limit=3, now=now)
            if not top:
                return True, "Abhi koi weak point logged nahi hai — sab fresh hai!", None
            lines: list[str] = []
            for idx, item in enumerate(top, start=1):
                wp_list = item.get("weak_points") or []
                detail = f" — {wp_list[0]['pattern']}" if wp_list else ""
                lines.append(
                    f"{idx}) {item['title']} (Elo {round(item['elo_mastery'])}, R={int(round(item['retrievability'] * 100))}%){detail}"
                )
            msg = (
                "Tumhare top weak points yeh hain: "
                + "; ".join(lines)
                + ". Revision shuru karne ke liye bolo '5 minute revision karao'."
            )
            return True, msg, None

        # 5. Today's study plan
        if _STUDY_PLAN_RE.match(cleaned):
            return True, self.build_study_plan(minutes=15, now=now), None

        # 6. Log weak point directly by voice
        for pat in _LOG_WEAK_POINT_PATTERNS:
            m = pat.match(cleaned)
            if not m:
                continue
            body = (m.group("body") or "").strip(" :,-.")
            if not body:
                return (
                    True,
                    "Kaunsa weak point note karna hai? Jaise bolo: ye weak point note kar lo: MVCC write skew.",
                    None,
                )
            matched_concepts = self.store.search_concepts(body, limit=1)
            concept_id = (
                str(matched_concepts[0]["id"])
                if matched_concepts
                else "ops.root_cause_5whys"
            )
            try:
                logged = self.store.log_weak_point(
                    concept_id=concept_id,
                    pattern=body,
                    evidence="Logged via voice reflex",
                    severity=2,
                    create_card=True,
                    now=now,
                )
            except ValueError as exc:
                return True, str(exc), None
            return (
                True,
                f"Weak point note kar liya ({logged['concept_id']}): {logged['pattern']}. "
                "Kal ke FSRS revision ke liye targeted card bhi add kar diya hai.",
                None,
            )

        return False, "", None
