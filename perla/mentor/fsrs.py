"""Pure-Python FSRS-6 spaced repetition scheduler (zero third-party dependencies).

Implements the 21-parameter FSRS-6 DSR (Difficulty, Stability, Retrievability) model:
- Power-law forgetting curve anchored so R(S, S) == 0.90
- Exact interval inversion for any desired retention in (0.5, 0.99)
- Difficulty linear damping + mean reversion toward D_0(4)
- Long-term recall growth (w15 Hard penalty, w16 Easy bonus)
- Long-term lapse stability with upper cap S / exp(w17 * w18)
- Same-day short-term stability update (w17..w19)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

RATING_AGAIN = 1
RATING_HARD = 2
RATING_GOOD = 3
RATING_EASY = 4

VALID_RATINGS: tuple[int, ...] = (RATING_AGAIN, RATING_HARD, RATING_GOOD, RATING_EASY)

# Exact 21 default FSRS-6 parameters (w0..w20)
FSRS6_DEFAULT_W: tuple[float, ...] = (
    0.212,
    1.2931,
    2.3065,
    8.2956,  # w0..w3: initial stability for Again / Hard / Good / Easy
    6.4133,
    0.8334,
    3.0194,
    0.001,  # w4..w7: initial & updated difficulty + mean reversion
    1.8722,
    0.1666,
    0.796,  # w8..w10: stability growth on recall
    1.4835,
    0.0614,
    0.2629,
    1.6483,  # w11..w14: post-lapse stability on Again (G=1)
    0.6014,
    1.8729,  # w15..w16: Hard penalty & Easy bonus
    0.5425,
    0.0912,
    0.0658,  # w17..w19: same-day short-term stability scaling/offset/saturation
    0.1542,  # w20: power-law forgetting curve decay exponent
)

MIN_STABILITY = 0.1
MAX_STABILITY = 36500.0
MAX_INTERVAL_DAYS = 36500.0
MIN_DIFFICULTY = 1.0
MAX_DIFFICULTY = 10.0
RELEARN_INTERVAL_DAYS = 10.0 / 1440.0  # 10 minutes


@dataclass(frozen=True)
class FSRSState:
    """Immutable FSRS-6 memory state for a single active-recall card."""

    state: str = "new"  # 'new' | 'learning' | 'review' | 'relearning'
    stability: float = 0.0
    difficulty: float = 5.0
    reps: int = 0
    lapses: int = 0
    last_review_at: Optional[datetime] = None
    due_at: Optional[datetime] = None


def _ensure_utc(dt: Optional[datetime]) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_weights(w: tuple[float, ...]) -> None:
    if len(w) != 21:
        raise ValueError(f"FSRS-6 requires exactly 21 weights, got {len(w)}")
    for idx, val in enumerate(w):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"FSRS-6 weight w[{idx}] must be finite, got {val!r}")
    if float(w[20]) <= 0.0:
        raise ValueError(f"FSRS-6 decay exponent w[20] must be > 0, got {w[20]}")


def _validate_rating(rating: int) -> int:
    if isinstance(rating, bool) or not isinstance(rating, int) or rating not in VALID_RATINGS:
        raise ValueError(f"FSRS rating must be an integer in 1..4, got {rating!r}")
    return rating


def _validate_desired_retention(desired_retention: float) -> float:
    r = float(desired_retention)
    if not math.isfinite(r) or not (0.5 < r < 0.99):
        raise ValueError(
            f"desired_retention must be finite and strictly inside (0.5, 0.99), got {desired_retention!r}"
        )
    return r


def _clamp_stability(value: float, *, default: float = MIN_STABILITY) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(v):
        return default
    if math.isinf(v):
        return MAX_STABILITY if v > 0 else MIN_STABILITY
    return min(MAX_STABILITY, max(MIN_STABILITY, v))


def _clamp_difficulty(value: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 5.0
    if not math.isfinite(v):
        return 5.0
    return min(MAX_DIFFICULTY, max(MIN_DIFFICULTY, v))


def _clamp_interval(value: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(v) or v <= 0.0:
        return 0.0
    if math.isinf(v):
        return MAX_INTERVAL_DAYS
    return min(MAX_INTERVAL_DAYS, max(0.0, v))


def _decay_factor(w: tuple[float, ...]) -> float:
    return (0.9 ** (-1.0 / w[20])) - 1.0


def _initial_stability(rating: int, w: tuple[float, ...]) -> float:
    return _clamp_stability(float(w[rating - 1]))


def _initial_difficulty(rating: int, w: tuple[float, ...]) -> float:
    return _clamp_difficulty(w[4] - math.exp(w[5] * (rating - 1)) + 1.0)


def _next_difficulty(difficulty: float, rating: int, w: tuple[float, ...]) -> float:
    d0_easy = _initial_difficulty(RATING_EASY, w)
    delta_d = -w[6] * (rating - 3)
    d_prime = difficulty + delta_d * ((10.0 - difficulty) / 9.0)
    reverted = w[7] * d0_easy + (1.0 - w[7]) * d_prime
    return _clamp_difficulty(reverted)


def retrievability(
    elapsed_days: float,
    stability: float,
    w: tuple[float, ...] = FSRS6_DEFAULT_W,
) -> float:
    """Compute FSRS-6 recall probability R(t, S) in [0, 1], anchored so R(S, S) == 0.90."""
    _validate_weights(w)
    try:
        s_raw = float(stability)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(s_raw) or s_raw <= 0.0:
        return 0.0
    s = min(MAX_STABILITY, s_raw)

    try:
        t_raw = float(elapsed_days)
    except (TypeError, ValueError):
        t_raw = 0.0
    if math.isnan(t_raw) or t_raw <= 0.0:
        t = 0.0
    elif math.isinf(t_raw):
        return 0.0
    else:
        t = t_raw

    factor = _decay_factor(w)
    try:
        base = 1.0 + factor * (t / s)
        if not math.isfinite(base) or base <= 0.0:
            return 0.0
        r = base ** (-w[20])
    except OverflowError:
        return 0.0
    if not math.isfinite(r):
        return 0.0
    return min(1.0, max(0.0, r))


def next_interval_days(
    stability: float,
    desired_retention: float = 0.90,
    w: tuple[float, ...] = FSRS6_DEFAULT_W,
) -> float:
    """Invert the FSRS-6 forgetting curve to find interval (in days) for target retention."""
    _validate_weights(w)
    r_d = _validate_desired_retention(desired_retention)
    s = _clamp_stability(stability)
    factor = _decay_factor(w)
    if not math.isfinite(factor) or factor <= 0.0:
        return MAX_INTERVAL_DAYS
    try:
        interval = (s / factor) * ((r_d ** (-1.0 / w[20])) - 1.0)
    except OverflowError:
        return MAX_INTERVAL_DAYS
    return _clamp_interval(interval)


def schedule_review(
    card_state: FSRSState,
    rating: int,
    *,
    now: Optional[datetime] = None,
    desired_retention: float = 0.90,
    w: tuple[float, ...] = FSRS6_DEFAULT_W,
) -> tuple[FSRSState, float]:
    """Advance an FSRS-6 card by one review and return ``(next_state, interval_days)``."""
    _validate_weights(w)
    g = _validate_rating(rating)
    r_d = _validate_desired_retention(desired_retention)
    now_utc = _ensure_utc(now)

    raw_s = float(card_state.stability)
    is_first_review = (
        card_state.state == "new"
        or card_state.reps <= 0
        or (not math.isfinite(raw_s))
        or raw_s <= 0.0
    )

    if is_first_review:
        s_next = _initial_stability(g, w)
        d_next = _initial_difficulty(g, w)
        next_reps = max(0, int(card_state.reps)) + 1
        next_lapses = max(0, int(card_state.lapses)) + (1 if g == RATING_AGAIN else 0)
        if g == RATING_AGAIN:
            next_state_name = "learning"
            interval = _clamp_interval(RELEARN_INTERVAL_DAYS)
        else:
            next_state_name = "review"
            interval = next_interval_days(s_next, desired_retention=r_d, w=w)
        due_at = now_utc + timedelta(days=interval)
        return (
            FSRSState(
                state=next_state_name,
                stability=s_next,
                difficulty=d_next,
                reps=next_reps,
                lapses=next_lapses,
                last_review_at=now_utc,
                due_at=due_at,
            ),
            interval,
        )

    s = _clamp_stability(raw_s)
    d = _clamp_difficulty(card_state.difficulty)
    if card_state.last_review_at is not None:
        last_utc = _ensure_utc(card_state.last_review_at)
        elapsed_raw = (now_utc - last_utc).total_seconds() / 86400.0
        elapsed_days = max(0.0, elapsed_raw) if math.isfinite(elapsed_raw) else 0.0
    else:
        elapsed_days = 0.0

    r_now = retrievability(elapsed_days, s, w=w)
    d_next = _next_difficulty(d, g, w)

    if elapsed_days < 1.0:
        # FSRS-6 same-day short-term stability update (w17..w19)
        try:
            s_inc = math.exp(w[17] * (g - 3 + w[18])) * (s ** (-w[19]))
            if g >= RATING_GOOD:
                s_inc = max(1.0, s_inc)
            s_next = _clamp_stability(s * s_inc)
        except OverflowError:
            s_next = MAX_STABILITY
    elif g == RATING_AGAIN:
        # Long-term lapse with upper cap S / exp(w17 * w18) and floor >= 0.1
        try:
            lapse_cap = s / math.exp(w[17] * w[18])
            s_fail = (
                w[11]
                * (d ** (-w[12]))
                * (((s + 1.0) ** w[13]) - 1.0)
                * math.exp((1.0 - r_now) * w[14])
            )
            s_next = _clamp_stability(min(lapse_cap, s_fail))
        except OverflowError:
            s_next = _clamp_stability(s)
    else:
        # Long-term recall (Hard / Good / Easy) with w15 Hard penalty & w16 Easy bonus
        hard_penalty = w[15] if g == RATING_HARD else 1.0
        easy_bonus = w[16] if g == RATING_EASY else 1.0
        try:
            growth = (
                math.exp(w[8])
                * (11.0 - d)
                * (s ** (-w[9]))
                * (math.exp((1.0 - r_now) * w[10]) - 1.0)
                * hard_penalty
                * easy_bonus
            )
            s_next = _clamp_stability(s * (1.0 + max(0.0, growth)))
        except OverflowError:
            s_next = MAX_STABILITY

    next_reps = max(0, int(card_state.reps)) + 1
    next_lapses = max(0, int(card_state.lapses)) + (1 if g == RATING_AGAIN else 0)
    if g == RATING_AGAIN:
        next_state_name = "relearning"
        interval = _clamp_interval(RELEARN_INTERVAL_DAYS)
    else:
        next_state_name = "review"
        interval = next_interval_days(s_next, desired_retention=r_d, w=w)

    due_at = now_utc + timedelta(days=interval)
    return (
        FSRSState(
            state=next_state_name,
            stability=s_next,
            difficulty=d_next,
            reps=next_reps,
            lapses=next_lapses,
            last_review_at=now_utc,
            due_at=due_at,
        ),
        interval,
    )


def format_interval_label(interval_days: float) -> str:
    """Format an interval in days into a crisp human label (e.g. '10m', '6h', '1d', '4d', '2mo')."""
    days = _clamp_interval(interval_days)
    if days < (1.0 / 24.0):
        minutes = max(1, round(days * 1440.0))
        return f"{minutes}m"
    if days < 1.0:
        hours = max(1, round(days * 24.0))
        if hours >= 24:
            return "1d"
        return f"{hours}h"
    if days < 30.0:
        return f"{max(1, round(days))}d"
    if days < 365.0:
        months = max(1, round(days / 30.0))
        return f"{months}mo"
    years = days / 365.0
    return f"{years:.1f}y"


def preview_intervals(
    card_state: FSRSState,
    *,
    now: Optional[datetime] = None,
    desired_retention: float = 0.90,
    w: tuple[float, ...] = FSRS6_DEFAULT_W,
) -> dict[int, str]:
    """Preview crisp human interval labels for all 4 ratings (Again, Hard, Good, Easy)."""
    now_utc = _ensure_utc(now)
    out: dict[int, str] = {}
    for rating in VALID_RATINGS:
        _next_state, interval_days = schedule_review(
            card_state,
            rating,
            now=now_utc,
            desired_retention=desired_retention,
            w=w,
        )
        out[rating] = format_interval_label(interval_days)
    return out


class FSRS6Scheduler:
    """Stateful-config facade around the pure FSRS-6 scheduling functions."""

    def __init__(
        self,
        *,
        desired_retention: float = 0.90,
        weights: tuple[float, ...] = FSRS6_DEFAULT_W,
    ) -> None:
        _validate_weights(weights)
        self.desired_retention = _validate_desired_retention(desired_retention)
        self.weights = tuple(float(x) for x in weights)

    def retrievability(self, elapsed_days: float, stability: float) -> float:
        return retrievability(elapsed_days, stability, w=self.weights)

    def next_interval_days(
        self,
        stability: float,
        desired_retention: Optional[float] = None,
    ) -> float:
        r_d = self.desired_retention if desired_retention is None else desired_retention
        return next_interval_days(stability, desired_retention=r_d, w=self.weights)

    def schedule(
        self,
        card_state: FSRSState,
        rating: int,
        *,
        now: Optional[datetime] = None,
        desired_retention: Optional[float] = None,
    ) -> tuple[FSRSState, float]:
        r_d = self.desired_retention if desired_retention is None else desired_retention
        return schedule_review(
            card_state,
            rating,
            now=now,
            desired_retention=r_d,
            w=self.weights,
        )

    def preview_intervals(
        self,
        card_state: FSRSState,
        *,
        now: Optional[datetime] = None,
        desired_retention: Optional[float] = None,
    ) -> dict[int, str]:
        r_d = self.desired_retention if desired_retention is None else desired_retention
        return preview_intervals(
            card_state,
            now=now,
            desired_retention=r_d,
            w=self.weights,
        )
