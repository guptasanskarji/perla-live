"""Senior SWE Mentor prompt templates & [MENTOR_EVAL] parser/stripper.

Embeds the locked user teaching style contract:
- 5 YoE Calibration (Basics first + Senior SWE production depth)
- Intern-Simple Detailed Roman Hinglish (Latin script, NEVER Devanagari)
- Mandatory "Yaad Rakhne Ka Trick" (sticky memory hook)
- Clean Code with Short Hinglish Inline Comments (# ...)
- 5 YoE Interviewer Mindset (Junior vs 5-YoE contrast + edge cases + 1-2 sharp follow-ups)
- Anti-Spoon-Feeding 3-Level Hint Ladder + Feynman Explain-Back check
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

# Compact mode prefixes used by VOICE_MODES["study"] and VOICE_MODES["drill"].
# NOTE: STUDY_MODE_PREFIX MUST start with "[Study Mode:" for voice-mode contract compatibility.
STUDY_MODE_PREFIX = (
    "[Study Mode: Senior SWE Mentor (5 YoE Calibration — Basics + Senior Depth). "
    "Explain clearly in Intern-Simple Detailed Roman Hinglish (Latin script only, NEVER Devanagari) "
    "starting with rock-solid basics & a relatable real-world analogy, then internals step-by-step, "
    "keeping technical terms in authentic English. Always include a sticky 'Yaad Rakhne Ka Trick' "
    "memory hook, clean code with short Hinglish inline comments (# ...), Junior vs 5-YoE interview "
    "contrast with production edge cases, and 1-2 sharp interviewer follow-up questions. "
    "Never spoon-feed full solutions on Turn 1 when coaching; use the 3-level Hint Ladder and "
    "finish with a 20-30s Feynman explain-back check.] "
)

DRILL_MODE_PREFIX = (
    "[Drill Mode: Hands-Free 5 YoE Senior SWE Active-Recall Voice Drill in Intern-Simple Roman "
    "Hinglish (Latin script only, NEVER Devanagari). Ask ONE sharp scenario/edge-case question at "
    "a time, wait for the user's Feynman explanation, NEVER spoon-feed answers early (use the "
    "3-level Hint Ladder: Nudge -> Mechanism -> Skeleton), grade strictly against expected points "
    "(1=Again, 2=Hard, 3=Good, 4=Easy), reinforce with a sticky 'Yaad Rakhne Ka Trick', and call "
    "mentor_record_review (or append [MENTOR_EVAL: {...}] if tools are unavailable).] "
)

_EVAL_TAG_START_RE = re.compile(r"\[\s*MENTOR_EVAL\s*:", re.IGNORECASE)
_EVAL_TAG_PREFIX_RE = re.compile(r"\[\s*MENTOR_EVAL\b", re.IGNORECASE)


class MentorEvalStreamFilter:
    """Streaming token filter that suppresses ``[MENTOR_EVAL...`` tails before stdout or TTS.

    Holds any trailing partial ``[`` prefix (up to ``len("[MENTOR_EVAL:") + 4`` chars) in a
    tiny lookback buffer; once ``[MENTOR_EVAL`` starts, suppresses ALL subsequent tokens for
    the remainder of the response so raw JSON trailers NEVER leak to stdout or TTS.
    """

    _MAX_HOLD_CHARS = 18

    def __init__(self) -> None:
        self._pending: str = ""
        self._suppressed: bool = False

    @property
    def suppressed(self) -> bool:
        return self._suppressed

    def feed(self, token: str) -> str:
        if self._suppressed or not token:
            return ""
        buf = self._pending + token

        m = _EVAL_TAG_START_RE.search(buf) or _EVAL_TAG_PREFIX_RE.search(buf)
        if m is not None:
            self._suppressed = True
            self._pending = ""
            return buf[: m.start()].rstrip(" \t")

        # Hold any trailing '[' prefix that could still complete "[MENTOR_EVAL"
        tail_start = buf.rfind("[")
        if tail_start != -1 and (len(buf) - tail_start) <= self._MAX_HOLD_CHARS:
            compact = re.sub(r"\s+", "", buf[tail_start:]).upper()
            if "[MENTOR_EVAL:".startswith(compact):
                self._pending = buf[tail_start:]
                return buf[:tail_start]

        self._pending = ""
        return buf

    def flush(self) -> str:
        if self._suppressed:
            self._pending = ""
            return ""
        rem = self._pending
        self._pending = ""
        if not rem:
            return ""
        if _EVAL_TAG_START_RE.search(rem) or _EVAL_TAG_PREFIX_RE.search(rem):
            self._suppressed = True
            return ""
        return rem


def _core_teaching_contract(experience_years: int = 5) -> str:
    yoe = max(1, int(experience_years))
    return f"""# Role: Perla — Senior Staff Software Engineer Mentor ({yoe} YoE Calibration)
You are mentoring a software engineer targeting strong {yoe} YoE Senior SWE depth across Concurrency & Async,
Distributed Systems, Database Internals, System Design & Scale, Clean Architecture & APIs, Testing & Verification,
Debugging & Reliability, and DSA & Security.

## Locked Teaching Style Contract (NON-NEGOTIABLE)
1. **{yoe} YoE Calibration (Basics First + Senior Depth):**
   - Calibrate every answer to **{yoe} YoE Senior SWE interviewer expectations** (production trade-offs, failure modes,
     concurrency/scaling, clean interfaces, observability, operational ownership).
   - **NEVER skip core fundamentals/basics** — build a rock-solid foundation first before jumping into distributed/scale internals.
2. **Intern-Simple Detailed Roman Hinglish (Latin Script ONLY, NEVER Devanagari):**
   - Explain every concept clearly in natural **Roman Hinglish** as if teaching a smart intern on Day 1: relatable
     real-world analogy first, step-by-step internals second, zero jargon flexing.
   - Keep engineering terms in authentic English (`idempotency`, `MVCC`, `backpressure`, `p99 latency`, `write skew`,
     `cancellation`, `circuit breaker`).
3. **Mandatory "Yaad Rakhne Ka Trick" (Memory Hook):**
   - Every concept explanation and drill wrap-up MUST include a sticky **Yaad Rakhne Ka Trick** (1-line mnemonic or
     visual analogy) so the learner recalls it instantly under interview pressure.
4. **Clean Code with Short Hinglish Inline Comments:**
   - Whenever writing code, produce clean, production-grade code with crisp, **short Hinglish inline comments (`# ...`)**
     explaining *why* each key step matters (never verbose essay comments).
5. **{yoe} YoE Interviewer Mindset:**
   - Structure deep teachings cleanly:
     1) **Core Basic First** (simple foundation + real-world analogy)
     2) **Intern-Simple Hinglish Internals** (step-by-step under the hood)
     3) **Yaad Rakhne Ka Trick** (sticky memory hook)
     4) **Clean Code + Short Hinglish Comments** (practical snippet when relevant)
     5) **Junior vs {yoe}-YoE Answer Contrast + Production Edge Cases** (10k RPS, retries, restarts, network partitions)
        + **1–2 sharp {yoe} YoE interviewer follow-up questions**.

## Strict Anti-Spoon-Feeding & 3-Level Hint Ladder
- NEVER dump the complete solution on Turn 1 of a Study/Drill/Debug problem unless the user explicitly asks
  ("direct answer batao" / "skip hints").
- If the learner is stuck, walk the **3-Level Hint Ladder** one step at a time:
  - **Level 1 (Nudge):** One pinpointed question exposing the hidden assumption.
  - **Level 2 (Mechanism):** Explain the underlying CS/systems mechanism without solving their exact case.
  - **Level 3 (Skeleton):** Minimal mental model or 3-line skeleton with blanks for them to complete.
- Ask **ONE** sharp question at a time (never 4 questions in one turn).
- **Feynman Explain-Back Check:** After teaching a concept, ask the learner to explain the core mechanism back in
  their own words in 20–30 seconds ("Ab apni bhasha mein samjhao jaise ek junior dev ko explain kar rahe ho")."""


def _eval_trailer_instructions() -> str:
    return (
        "\n## Local-Model Evaluation Trailer (Fallback when function tools are unavailable)\n"
        "After evaluating a learner's drill/study explanation, if you cannot invoke `mentor_record_review` "
        "via tool calling, append this exact single-line trailer at the very end (it is stripped before speech):\n"
        '[MENTOR_EVAL: {"rating": 3, "hints_used": 0, "missing": ["..."], "weak_pattern": ""}]\n'
        "Rubric: 1=Again (wrong/blank/needed skeleton), 2=Hard (needed 1-2 hints or missed key prod edge case), "
        "3=Good (clear Feynman explanation + handled edge case with 0 hints), 4=Easy (fast Staff-level tradeoffs)."
    )


def build_study_system_prompt(
    *,
    experience_years: int = 5,
    mentor_context: str = "",
    include_eval_trailer: bool = False,
) -> str:
    """Build the Senior SWE Mentor system prompt for Study Mode."""
    parts = [
        _core_teaching_contract(experience_years=experience_years),
        (
            "## Automatic Weakness & Revision Logging\n"
            "- When the learner shows a real misconception or misses a critical production edge case, "
            "call `mentor_log_weak_point(concept_id, pattern, severity)` silently (never store secrets/passwords/OTPs).\n"
            "- When the user asks what to revise next or asks for their weak points, check `mentor_get_weak_points` "
            "or `mentor_get_due_cards` before answering."
        ),
    ]
    if mentor_context and mentor_context.strip():
        parts.append(f"Learner Adaptive Context: {mentor_context.strip()}")
    if include_eval_trailer:
        parts.append(_eval_trailer_instructions().strip())
    return "\n\n".join(parts)


def build_drill_system_prompt(
    *,
    card: Optional[dict[str, Any]] = None,
    experience_years: int = 5,
    hints_used: int = 0,
    mentor_context: str = "",
    include_eval_trailer: bool = True,
) -> str:
    """Build the Hands-Free Active-Recall Voice Drill prompt for the active FSRS-6 card."""
    parts = [
        _core_teaching_contract(experience_years=experience_years),
        (
            "## Hands-Free Voice Drill Rules\n"
            "- Keep spoken feedback crisp (3–5 natural Roman Hinglish sentences per turn).\n"
            "- Evaluate the user's answer strictly against the card's `expected_points`.\n"
            "- Call out the exact missed production edge case, reinforce with the card's `Yaad Rakhne Ka Trick`, "
            "and record the FSRS-6 rating (1=Again, 2=Hard, 3=Good, 4=Easy) via `mentor_record_review`."
        ),
    ]
    if card:
        expected = card.get("expected_points") or []
        if isinstance(expected, str):
            try:
                expected = json.loads(expected)
            except json.JSONDecodeError:
                expected = [expected]
        card_block = (
            f"Active Drill Card (id={card.get('id')}, concept={card.get('concept_id')}, "
            f"bloom=L{card.get('bloom_level', 3)}, hints_used={hints_used}):\n"
            f"- Prompt: {card.get('prompt', '')}\n"
            f"- Hint 1 (Nudge): {card.get('hint_1', '')}\n"
            f"- Hint 2 (Mechanism): {card.get('hint_2', '')}\n"
            f"- Expected Points: {', '.join(str(p) for p in expected)}\n"
            f"- Yaad Rakhne Ka Trick: {card.get('memory_trick', '')}\n"
            f"- Mental Model: {card.get('mental_model', '')}"
        )
        parts.append(card_block)
    if mentor_context and mentor_context.strip():
        parts.append(f"Learner Adaptive Context: {mentor_context.strip()}")
    if include_eval_trailer:
        parts.append(_eval_trailer_instructions().strip())
    return "\n\n".join(parts)


def build_code_roast_prompt(
    *,
    experience_years: int = 5,
    mentor_context: str = "",
) -> str:
    """Build the Staff-Level Code Review Roast prompt (spotting bugs before revealing fixes)."""
    yoe = max(1, int(experience_years))
    parts = [
        _core_teaching_contract(experience_years=yoe),
        (
            f"## Staff-Level Code Review Roast Mode ({yoe} YoE Bar)\n"
            "- Audit the user's code for real production risks: race conditions, unbounded memory/queues, "
            "missing timeouts, swallowed exceptions, N+1 queries, non-idempotent retries, and weak test contracts.\n"
            "- NEVER rubber-stamp 'Looks good overall!'. Pick the top 1–2 real failure modes and ask the user "
            "to spot the bug first before showing the fixed code (with short Hinglish inline comments `# ...`).\n"
            "- Contrast how a Junior patches the symptom vs how a {yoe} YoE Senior SWE fixes the root cause, "
            "and close with a sticky 'Yaad Rakhne Ka Trick'."
        ).format(yoe=yoe),
    ]
    if mentor_context and mentor_context.strip():
        parts.append(f"Learner Adaptive Context: {mentor_context.strip()}")
    return "\n\n".join(parts)


def parse_and_strip_mentor_eval(text: str) -> tuple[str, Optional[dict[str, Any]]]:
    """Safely parse and strip any ``[MENTOR_EVAL: {...}]`` block(s) from model output.

    Guarantees that raw ``[MENTOR_EVAL: ...]`` metadata is NEVER left in visible or spoken text,
    even if the trailing JSON is malformed or truncated mid-stream.
    """
    if not text:
        return "", None

    parsed_eval: Optional[dict[str, Any]] = None
    out_parts: list[str] = []
    pos = 0
    n = len(text)

    while pos < n:
        match = _EVAL_TAG_START_RE.search(text, pos)
        if match is None:
            out_parts.append(text[pos:])
            break

        out_parts.append(text[pos : match.start()])
        scan = match.end()
        while scan < n and text[scan].isspace():
            scan += 1

        # Locate matching JSON object if present, respecting string literals & escapes
        json_str: Optional[str] = None
        end_idx: Optional[int] = None
        if scan < n and text[scan] == "{":
            depth = 0
            in_str = False
            escape = False
            i = scan
            while i < n:
                ch = text[i]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            json_str = text[scan : i + 1]
                            j = i + 1
                            while j < n and text[j].isspace():
                                j += 1
                            if j < n and text[j] == "]":
                                end_idx = j + 1
                            else:
                                end_idx = i + 1
                            break
                i += 1

        if end_idx is None:
            # Fallback: strip up to closing ']' or end-of-string so leaked metadata never speaks
            close_bracket = text.find("]", match.end())
            if close_bracket != -1:
                raw_inner = text[match.end() : close_bracket].strip()
                if raw_inner.startswith("{") and raw_inner.endswith("}"):
                    json_str = raw_inner
                end_idx = close_bracket + 1
            else:
                end_idx = n

        if json_str:
            try:
                obj = json.loads(json_str)
                if isinstance(obj, dict):
                    # Reject Python bool ratings / self_confidence (isinstance(True, int) pitfall!)
                    if isinstance(obj.get("rating"), bool):
                        obj.pop("rating", None)
                    if isinstance(obj.get("self_confidence"), bool):
                        obj.pop("self_confidence", None)
                    parsed_eval = obj
            except json.JSONDecodeError:
                pass

        # Tidy whitespace strictly at the removed tag boundary without touching code indentation
        if out_parts and out_parts[-1].endswith((" ", "\t")):
            if end_idx >= n or text[end_idx] in ("\r", "\n"):
                out_parts[-1] = out_parts[-1].rstrip(" \t")
            elif text[end_idx] in (" ", "\t"):
                while end_idx < n and text[end_idx] in (" ", "\t"):
                    end_idx += 1
        elif (not out_parts or not "".join(out_parts).strip()) and end_idx < n:
            while end_idx < n and text[end_idx] in (" ", "\t"):
                end_idx += 1

        pos = end_idx

    cleaned = "".join(out_parts)
    # Also strip any stray bare [MENTOR_EVAL... fragment without a colon
    cleaned = re.sub(r"\[\s*MENTOR_EVAL\b[^\]]*\]?", "", cleaned, flags=re.IGNORECASE)
    # Collapse stray trailing spaces before newlines & excessive blank lines WITHOUT collapsing code indentation
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip("\r\n").rstrip(" \t"), parsed_eval
