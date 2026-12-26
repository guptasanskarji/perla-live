"""Complexity-aware local-to-cloud routing, hedged-race failover, and cloud-savings telemetry.

Provides:
- Zero-LLM query complexity scoring (`ComplexityAssessment`, `score_query_complexity`,
  `order_providers_by_complexity`) to route simple turns to local models (`apple-fm`, `ollama`)
  and complex engineering/reasoning turns to cloud models first.
- Thread-safe hedged-race failover (`HedgedProviderRace`) that fires backup providers only when
  the primary exceeds `patience_ms` or fails fast, immediately cancels losers, and promotes winners.
- Atomic, `0600`-protected cloud-savings & latency telemetry (`SavingsTelemetry`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

LOCAL_PROVIDER_NAMES: frozenset[str] = frozenset({"apple-fm", "ollama"})
DEFAULT_SAVINGS_PATH = Path.home() / ".perla" / "savings_stats.json"

# Baseline frontier paid API pricing for USD savings estimation ($3 / 1M in, $15 / 1M out)
_BASELINE_INPUT_USD_PER_TOKEN = 3.0 / 1_000_000.0
_BASELINE_OUTPUT_USD_PER_TOKEN = 15.0 / 1_000_000.0

# ---------------------------------------------------------------------------
# Query Complexity Scoring & Provider Ordering
# ---------------------------------------------------------------------------

_GREETING_RE = re.compile(
    r"^(?:hi|hey|hello|yo|namaste|namaskar|hola|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you|kaise\s+ho|kya\s+haal|thanks?|thank\s+you|shukriya|ok(?:ay)?|bye|goodbye|"
    r"see\s+you|what'?s\s+up|sup)[!?. ]*$",
    re.IGNORECASE,
)

_SIMPLE_INTENT_RE = re.compile(
    r"^(?:define\b|meaning\s+of\b|what\s+is\s+(?:a|an|the)?\s*[\w\s-]{1,30}\??$|"
    r"who\s+is\s+[\w\s.-]{1,30}\??$|translate\b|how\s+do\s+you\s+say\b|"
    r"rewrite\b|fix\s+(?:the\s+)?grammar\b|make\s+(?:this|it)\s+(?:shorter|polite|formal)\b|"
    r"(?:what\s+is|calculate|compute|solve)?\s*[\d\s+\-*/().%^=]{3,32}\??$)",
    re.IGNORECASE,
)

_CODE_OR_STACKTRACE_RE = re.compile(
    r"```|traceback\s*\(most\s+recent\s+call\s+last\)|\bfile\s+\"[^\"]+\",\s+line\s+\d+|"
    r"\b(?:def|class|async\s+def|function|const|import|SELECT\s+.+\s+FROM)\b|"
    r"\b[A-Za-z_][A-Za-z0-9_]*Error:\s|\bException:\s",
    re.IGNORECASE,
)

_COMPLEX_KEYWORD_RE = re.compile(
    r"\b(?:debug|debugging|refactor|refactoring|stack\s*trace|stacktrace|deadlock|"
    r"race\s+condition|memory\s+leak|segfault|system\s+design|architecture|architect|"
    r"distributed|microservice|kubernetes|scalability|database\s+schema|trade[- ]?offs?|"
    r"pr\s+audit|code\s+review|pull\s+request|security\s+audit|vulnerability|exploit|"
    r"algorithm|time\s+complexity|space\s+complexity|big[- ]?o|dynamic\s+programming|"
    r"multi[- ]?step|root\s+cause|benchmark|optimize|optimization|concurrency|async(?:io)?|"
    r"prove\s+that|formal\s+proof|compare\s+and\s+contrast|deep\s+dive|end[- ]to[- ]end)\b",
    re.IGNORECASE,
)

_MEDIUM_CUE_RE = re.compile(
    r"\b(?:explain|summarize|compare|plan|outline|brainstorm|draft|write\s+an?\s+(?:email|essay|report|blog)|"
    r"pros\s+and\s+cons|how\s+does|why\s+does|difference\s+between|step\s+by\s+step)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ComplexityAssessment:
    """Result of deterministic zero-LLM query complexity classification."""

    score: float
    tier: Literal["simple", "medium", "complex"]
    reason: str


def score_query_complexity(text: str, *, has_tools: bool = False) -> ComplexityAssessment:
    """Classify a query into `simple` (<0.35), `medium` (0.35..0.65), or `complex` (>=0.65)."""
    clean = (text or "").strip()
    if not clean:
        return ComplexityAssessment(score=0.0, tier="simple", reason="empty_query")

    length = len(clean)
    word_count = len(clean.split())
    reasons: list[str] = []

    # Fast-path pure greetings / micro-acks
    if _GREETING_RE.match(clean):
        score = 0.08
        return ComplexityAssessment(score=score, tier="simple", reason="greeting")

    has_code = bool(_CODE_OR_STACKTRACE_RE.search(clean))
    complex_hits = len(_COMPLEX_KEYWORD_RE.findall(clean))
    is_long = length > 220

    # Fast-path genuinely simple short lookups / arithmetic / translations (no complex cues)
    if not has_code and complex_hits == 0 and length <= 90 and _SIMPLE_INTENT_RE.match(clean):
        score = 0.18 + (0.04 if has_tools else 0.0)
        return ComplexityAssessment(score=round(score, 3), tier="simple", reason="simple_intent")

    score = 0.15

    # Length contribution
    if is_long:
        score = max(score, 0.70)
        reasons.append("long_prompt")
    elif length > 140:
        score += 0.30
        reasons.append("medium_long_prompt")
    elif length > 70:
        score += 0.22
        reasons.append("moderate_length")
    elif word_count <= 7:
        score += 0.05
        reasons.append("short_query")
    else:
        score += 0.16

    # Code blocks / stacktraces strongly indicate complex engineering query
    if has_code:
        score = max(score + 0.45, 0.72)
        reasons.append("code_or_stacktrace")

    # Complex domain keywords (debugging, system design, PR audit, algorithms, etc.)
    if complex_hits >= 2:
        score = max(score + 0.45, 0.78)
        reasons.append("multi_complex_keywords")
    elif complex_hits == 1:
        score = max(score + 0.40, 0.68)
        reasons.append("complex_keyword")

    # Multi-question / multi-line structure
    line_count = len([ln for ln in clean.splitlines() if ln.strip()])
    if line_count >= 3:
        score += 0.15
        reasons.append("multi_line")
    if clean.count("?") >= 2:
        score += 0.12
        reasons.append("multi_question")

    # Medium analytical cues (only when not already complex)
    if score < 0.65 and _MEDIUM_CUE_RE.search(clean):
        score = max(score, 0.45)
        reasons.append("analytical_cue")

    # Modest tool-availability bump (never pushes trivial short queries past simple threshold)
    if has_tools and score >= 0.25:
        score += 0.06
        reasons.append("tools_enabled")

    score = round(min(1.0, max(0.0, score)), 3)
    if score < 0.35:
        tier: Literal["simple", "medium", "complex"] = "simple"
    elif score >= 0.65:
        tier = "complex"
    else:
        tier = "medium"

    return ComplexityAssessment(
        score=score,
        tier=tier,
        reason=",".join(reasons) if reasons else f"{tier}_query",
    )


def _provider_name(provider: Any) -> str:
    if isinstance(provider, str):
        return provider.strip().lower()
    if isinstance(provider, dict):
        return str(provider.get("name") or "").strip().lower()
    return str(getattr(provider, "name", "") or "").strip().lower()


def order_providers_by_complexity(
    providers: list[Any],
    assessment: ComplexityAssessment,
    *,
    local_first: bool = True,
    local_names: frozenset[str] = LOCAL_PROVIDER_NAMES,
) -> list[Any]:
    """Reorder providers based on query complexity while preserving relative order within tiers."""
    if not providers:
        return []

    if not local_first or assessment.tier == "medium":
        return list(providers)

    normalized_locals = frozenset(name.strip().lower() for name in local_names)
    local_list = [p for p in providers if _provider_name(p) in normalized_locals]
    cloud_list = [p for p in providers if _provider_name(p) not in normalized_locals]

    if assessment.tier == "simple":
        return local_list + cloud_list
    if assessment.tier == "complex":
        return cloud_list + local_list
    return list(providers)


# ---------------------------------------------------------------------------
# Hedged-Race Failover
# ---------------------------------------------------------------------------

class HedgedProviderRace:
    """Thread-safe hedged failover with sticky winner promotion and temporary error cooldowns."""

    def __init__(self, *, cooldown_seconds: float = 30.0) -> None:
        self._lock = threading.RLock()
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._preferred_name: Optional[str] = None
        self._cooldowns: dict[str, float] = {}
        self.last_was_hedged_win: bool = False

    @property
    def preferred_name(self) -> Optional[str]:
        with self._lock:
            return self._preferred_name

    def mark_success(self, provider: Any) -> None:
        name = _provider_name(provider)
        if not name:
            return
        with self._lock:
            self._preferred_name = name
            self._cooldowns.pop(name, None)

    def mark_failure(
        self,
        provider: Any,
        *,
        cooldown_seconds: Optional[float] = None,
    ) -> None:
        name = _provider_name(provider)
        if not name:
            return
        dur = self._cooldown_seconds if cooldown_seconds is None else max(0.0, float(cooldown_seconds))
        with self._lock:
            if dur > 0.0:
                self._cooldowns[name] = time.monotonic() + dur
            if self._preferred_name == name:
                self._preferred_name = None

    def is_in_cooldown(self, provider: Any) -> bool:
        name = _provider_name(provider)
        if not name:
            return False
        now = time.monotonic()
        with self._lock:
            expiry = self._cooldowns.get(name)
            if expiry is None:
                return False
            if now >= expiry:
                self._cooldowns.pop(name, None)
                return False
            return True

    def order_candidates(
        self,
        candidates: list[Any],
        *,
        promote_preferred: bool = True,
    ) -> list[Any]:
        """Promote sticky winner to slot 0 (if enabled) and move cooled-down providers to the tail."""
        if not candidates:
            return []
        now = time.monotonic()
        with self._lock:
            # Prune expired cooldowns
            expired = [k for k, exp in self._cooldowns.items() if now >= exp]
            for k in expired:
                self._cooldowns.pop(k, None)
            preferred = self._preferred_name
            cooled_names = set(self._cooldowns.keys())

        healthy = [c for c in candidates if _provider_name(c) not in cooled_names]
        cooled = [c for c in candidates if _provider_name(c) in cooled_names]

        if promote_preferred and preferred:
            pref_items = [c for c in healthy if _provider_name(c) == preferred]
            rest_items = [c for c in healthy if _provider_name(c) != preferred]
            healthy = pref_items + rest_items

        return healthy + cooled

    def reset(self) -> None:
        with self._lock:
            self._preferred_name = None
            self._cooldowns.clear()
            self.last_was_hedged_win = False

    def run_with_meta(
        self,
        candidates: list[Any],
        call_fn: Callable[[Any, threading.Event], T],
        *,
        patience_ms: int = 1500,
        cancel_event: Optional[threading.Event] = None,
        max_hedges: int = 2,
        promote_preferred: bool = True,
    ) -> tuple[Any, T, bool]:
        """Run candidate 0 and hedge backup candidates after `patience_ms` or fast failure.

        Returns `(winner_candidate, result, was_hedged_win)` for the first valid non-None result,
        immediately cancels all loser child events, and records the winner safely without relying
        on shared mutable flags across concurrent callers.
        """
        if not candidates:
            raise ValueError("HedgedProviderRace.run requires at least one candidate")
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("hedged_race_cancelled")

        ordered = self.order_candidates(candidates, promote_preferred=promote_preferred)
        hedge_cap = max(1, min(int(max_hedges), len(ordered)))
        patience_sec = max(0.0, float(patience_ms) / 1000.0)

        cond = threading.Condition()
        winner: list[tuple[int, Any, T]] = []
        errors: list[tuple[int, Any, BaseException]] = []
        child_events: dict[int, threading.Event] = {}
        active_indices: set[int] = set()
        next_idx = 0
        last_launch_ts = 0.0

        def _launch(idx: int) -> None:
            nonlocal last_launch_ts
            cand = ordered[idx]
            child_ev = threading.Event()
            child_events[idx] = child_ev
            active_indices.add(idx)
            last_launch_ts = time.monotonic()

            def _worker() -> None:
                try:
                    res = call_fn(cand, child_ev)
                    if res is None:
                        raise ValueError(f"provider '{_provider_name(cand)}' returned None")
                except BaseException as exc:
                    with cond:
                        active_indices.discard(idx)
                        errors.append((idx, cand, exc))
                        cond.notify_all()
                else:
                    with cond:
                        active_indices.discard(idx)
                        if not winner and not child_ev.is_set():
                            winner.append((idx, cand, res))
                        cond.notify_all()

            thread = threading.Thread(
                target=_worker,
                name=f"perla-hedge-{idx}-{_provider_name(cand) or 'cand'}",
                daemon=True,
            )
            thread.start()

        def _cancel_all(except_idx: Optional[int] = None) -> None:
            for c_idx, ev in child_events.items():
                if except_idx is None or c_idx != except_idx:
                    ev.set()

        with cond:
            _launch(next_idx)
            next_idx += 1

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _cancel_all()
                    raise RuntimeError("hedged_race_cancelled")

                if winner:
                    win_idx, win_cand, win_result = winner[0]
                    _cancel_all(except_idx=win_idx)
                    for _e_idx, err_cand, _exc in errors:
                        if err_cand is not win_cand:
                            self.mark_failure(err_cand)
                    self.mark_success(win_cand)
                    was_hedged = win_idx > 0
                    self.last_was_hedged_win = was_hedged
                    return win_cand, win_result, was_hedged

                # If all currently active attempts failed fast, launch the next candidate immediately
                if not active_indices:
                    if next_idx < len(ordered):
                        _launch(next_idx)
                        next_idx += 1
                        continue
                    # Exhausted all candidates
                    _cancel_all()
                    for _e_idx, err_cand, _exc in errors:
                        self.mark_failure(err_cand)
                    self.last_was_hedged_win = False
                    if errors:
                        raise errors[-1][2]
                    raise RuntimeError("All hedged provider candidates failed")

                # Can we launch a parallel hedge once patience_sec has elapsed?
                can_hedge = len(active_indices) < hedge_cap and next_idx < len(ordered)
                if can_hedge:
                    elapsed = time.monotonic() - last_launch_ts
                    remaining = patience_sec - elapsed
                    if remaining <= 0.0:
                        _launch(next_idx)
                        next_idx += 1
                        continue
                    wait_time = min(remaining, 0.02) if cancel_event is not None else remaining
                    cond.wait(timeout=wait_time)
                else:
                    wait_time = 0.02 if cancel_event is not None else None
                    cond.wait(timeout=wait_time)

    def run(
        self,
        candidates: list[Any],
        call_fn: Callable[[Any, threading.Event], T],
        *,
        patience_ms: int = 1500,
        cancel_event: Optional[threading.Event] = None,
        max_hedges: int = 2,
        promote_preferred: bool = True,
    ) -> tuple[Any, T]:
        """Run candidate 0 and hedge backup candidates after `patience_ms` or fast failure.

        Returns `(winner_candidate, result)` for the first valid non-None result, immediately
        cancels all loser child events, and promotes the winner to sticky slot 0.
        """
        win_cand, win_result, _was_hedged = self.run_with_meta(
            candidates,
            call_fn,
            patience_ms=patience_ms,
            cancel_event=cancel_event,
            max_hedges=max_hedges,
            promote_preferred=promote_preferred,
        )
        return win_cand, win_result


# ---------------------------------------------------------------------------
# Cloud-Savings & Latency Telemetry
# ---------------------------------------------------------------------------

def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    n = len(ordered)
    if n == 1:
        return round(float(ordered[0]), 2)
    pos = (max(0.0, min(100.0, float(pct))) / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    val = ordered[lo] + (ordered[hi] - ordered[lo]) * frac
    return round(float(val), 2)


class SavingsTelemetry:
    """Persistent cloud-savings and rolling p50/p95 latency telemetry (`~/.perla/savings_stats.json`)."""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        *,
        max_latency_samples: int = 200,
    ) -> None:
        self.path = Path(path).expanduser() if path is not None else DEFAULT_SAVINGS_PATH
        self.max_latency_samples = max(10, int(max_latency_samples))
        self._lock = threading.RLock()
        self._total_turns: int = 0
        self._local_turns: int = 0
        self._cloud_turns: int = 0
        self._estimated_usd_saved: float = 0.0
        self._hedged_wins: int = 0
        self._latency_samples: list[float] = []
        self._by_provider: dict[str, dict[str, Any]] = {}
        self._last_mtime_ns: Optional[int] = None
        self._last_file_sig: Optional[tuple[int, int, int]] = None
        self._load()

    def _stat_sig(self) -> Optional[tuple[int, int, int]]:
        try:
            st = self.path.stat()
            return (st.st_mtime_ns, st.st_ino, st.st_size)
        except OSError:
            return None

    def _load(self) -> None:
        sig = self._stat_sig()
        if sig is None or not self.path.is_file():
            return
        try:
            raw = self.path.read_text(encoding="utf-8", errors="replace")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return

        self._total_turns = max(0, int(data.get("total_turns", 0) or 0))
        self._local_turns = max(0, int(data.get("local_turns", 0) or 0))
        self._cloud_turns = max(0, int(data.get("cloud_turns", 0) or 0))
        self._estimated_usd_saved = max(0.0, float(data.get("estimated_usd_saved", 0.0) or 0.0))
        self._hedged_wins = max(0, int(data.get("hedged_wins", 0) or 0))

        raw_samples = data.get("latency_samples")
        if isinstance(raw_samples, list):
            clean_samples: list[float] = []
            for item in raw_samples[-self.max_latency_samples :]:
                try:
                    val = float(item)
                    if val >= 0.0 and math.isfinite(val):
                        clean_samples.append(val)
                except (TypeError, ValueError):
                    continue
            self._latency_samples = clean_samples
        else:
            self._latency_samples = []

        raw_by_prov = data.get("by_provider")
        if isinstance(raw_by_prov, dict):
            self._by_provider = {
                str(k): dict(v) for k, v in raw_by_prov.items() if isinstance(v, dict)
            }
        else:
            self._by_provider = {}

        self._last_file_sig = sig
        self._last_mtime_ns = sig[0]

    def _reload_if_changed_locked(self) -> None:
        sig = self._stat_sig()
        if sig is not None and (sig != self._last_file_sig or sig[0] != self._last_mtime_ns):
            self._load()

    def _snapshot_payload(self) -> dict[str, Any]:
        return {
            "total_turns": self._total_turns,
            "local_turns": self._local_turns,
            "cloud_turns": self._cloud_turns,
            "estimated_usd_saved": round(self._estimated_usd_saved, 6),
            "hedged_wins": self._hedged_wins,
            "latency_samples": list(self._latency_samples[-self.max_latency_samples :]),
            "by_provider": {k: dict(v) for k, v in self._by_provider.items()},
        }

    def _persist_atomic(self, payload: dict[str, Any]) -> bool:
        """Atomically write stats with `0600` permissions on POSIX; rolls back cleanly on OSError."""
        tmp_path = self.path.with_name(
            f".{self.path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                fd = os.open(
                    str(tmp_path),
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                    0o600,
                )
                try:
                    handle = os.fdopen(fd, "w", encoding="utf-8")
                except Exception:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
                with handle:
                    handle.write(encoded)
                    handle.flush()
                os.chmod(tmp_path, 0o600)
            else:
                tmp_path.write_text(encoded, encoding="utf-8")
            os.replace(tmp_path, self.path)
            if os.name == "posix":
                os.chmod(self.path, 0o600)
            sig = self._stat_sig()
            self._last_file_sig = sig
            self._last_mtime_ns = sig[0] if sig is not None else None
            return True
        except OSError as exc:
            logger.debug("SavingsTelemetry atomic persist failed: %s", exc)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return False

    def record_turn(
        self,
        *,
        provider: str,
        is_local: bool,
        input_chars: int = 0,
        output_chars: int = 0,
        latency_ms: float = 0.0,
        hedged_saved: bool = False,
    ) -> None:
        """Record a completed turn, compute local USD savings, and persist atomically."""
        prov_key = (provider or "unknown").strip().lower() or "unknown"
        in_tokens = max(0.0, float(input_chars) / 4.0)
        out_tokens = max(0.0, float(output_chars) / 4.0)
        usd_saved = (
            (in_tokens * _BASELINE_INPUT_USD_PER_TOKEN)
            + (out_tokens * _BASELINE_OUTPUT_USD_PER_TOKEN)
            if is_local
            else 0.0
        )

        with self._lock:
            prev_state = (
                self._total_turns,
                self._local_turns,
                self._cloud_turns,
                self._estimated_usd_saved,
                self._hedged_wins,
                list(self._latency_samples),
                {k: dict(v) for k, v in self._by_provider.items()},
            )

            self._total_turns += 1
            if is_local:
                self._local_turns += 1
            else:
                self._cloud_turns += 1
            self._estimated_usd_saved += usd_saved
            if hedged_saved:
                self._hedged_wins += 1

            lat = float(latency_ms or 0.0)
            if lat > 0.0 and math.isfinite(lat):
                self._latency_samples.append(round(lat, 2))
                if len(self._latency_samples) > self.max_latency_samples:
                    self._latency_samples = self._latency_samples[-self.max_latency_samples :]

            entry = self._by_provider.setdefault(
                prov_key,
                {
                    "turns": 0,
                    "is_local": bool(is_local),
                    "estimated_usd_saved": 0.0,
                    "input_tokens_est": 0,
                    "output_tokens_est": 0,
                },
            )
            entry["turns"] = int(entry.get("turns", 0)) + 1
            entry["is_local"] = bool(is_local)
            entry["estimated_usd_saved"] = round(
                float(entry.get("estimated_usd_saved", 0.0)) + usd_saved,
                6,
            )
            entry["input_tokens_est"] = int(entry.get("input_tokens_est", 0)) + int(round(in_tokens))
            entry["output_tokens_est"] = int(entry.get("output_tokens_est", 0)) + int(round(out_tokens))

            payload = self._snapshot_payload()
            if not self._persist_atomic(payload):
                # Roll back in-memory state cleanly on OSError so memory matches disk
                (
                    self._total_turns,
                    self._local_turns,
                    self._cloud_turns,
                    self._estimated_usd_saved,
                    self._hedged_wins,
                    self._latency_samples,
                    self._by_provider,
                ) = prev_state

    def summary(self) -> dict[str, Any]:
        """Return aggregated cloud-savings, local ratio, hedged wins, and p50/p95 latency stats."""
        with self._lock:
            self._reload_if_changed_locked()
            local_ratio_pct = (
                round((self._local_turns / self._total_turns) * 100.0, 1)
                if self._total_turns > 0
                else 0.0
            )
            return {
                "total_turns": self._total_turns,
                "local_turns": self._local_turns,
                "cloud_turns": self._cloud_turns,
                "local_ratio_pct": local_ratio_pct,
                "estimated_usd_saved": round(self._estimated_usd_saved, 6),
                "hedged_wins": self._hedged_wins,
                "latency_p50_ms": _percentile(self._latency_samples, 50.0),
                "latency_p95_ms": _percentile(self._latency_samples, 95.0),
                "by_provider": {k: dict(v) for k, v in self._by_provider.items()},
            }

    def reset(self) -> None:
        """Reset all counters and persist empty stats."""
        with self._lock:
            self._total_turns = 0
            self._local_turns = 0
            self._cloud_turns = 0
            self._estimated_usd_saved = 0.0
            self._hedged_wins = 0
            self._latency_samples.clear()
            self._by_provider.clear()
            self._persist_atomic(self._snapshot_payload())


__all__ = [
    "LOCAL_PROVIDER_NAMES",
    "DEFAULT_SAVINGS_PATH",
    "ComplexityAssessment",
    "score_query_complexity",
    "order_providers_by_complexity",
    "HedgedProviderRace",
    "SavingsTelemetry",
]
