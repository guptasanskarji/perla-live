"""Voice-driven self-diagnostics: matches voice health-check requests and speaks concise summaries."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_DIAGNOSTICS_PATTERNS: tuple[str, ...] = (
    r"\bdiagnostics\s+(?:chalao|chala\s+do|run\s+karo|check\s+karo|karo)\b",
    r"\b(?:run|start|do)\s+(?:perla\s+)?(?:self\s+)?diagnostics\b",
    r"\b(?:audio|mic|microphone|system|self|perla)\s+(?:health\s+)?check\s+(?:karo|kar\s+do|chalao)\b",
    r"\bperla\s+(?:health\s+check|doctor|diagnostics)\b",
    r"\b(?:run|chalao)\s+perla\s+doctor\b",
    r"\bhealth\s+check\s+(?:karo|chalao|run\s+karo)\b",
    r"\bsystem\s+diagnostics\b",
)

_DIAGNOSTICS_RE = re.compile("|".join(_DIAGNOSTICS_PATTERNS), re.IGNORECASE)

_QUESTION_GUARD_RE = re.compile(
    r"^\s*(?:how\s+does|what\s+is|explain|why\s+does|tell\s+me\s+about)\b",
    re.IGNORECASE,
)


def is_diagnostics_request(text: str) -> bool:
    """Return True if spoken text asks Perla to run self-diagnostics / audio / health check."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _QUESTION_GUARD_RE.search(cleaned):
        return False
    return _DIAGNOSTICS_RE.search(cleaned) is not None


def format_diagnostics_speech(report: dict[str, Any]) -> str:
    """Format a `run_doctor()` report into a warm, concise Roman-Hinglish/English spoken summary."""
    checks = report.get("checks") or []
    if not isinstance(checks, list) or not checks:
        return "Diagnostics run ho gaya, par koi checks report nahi hue."

    passed = [c for c in checks if isinstance(c, dict) and c.get("ok")]
    failed = [c for c in checks if isinstance(c, dict) and not c.get("ok")]

    if not failed:
        # Highlight key audio/STT/HUD readiness naturally in 1 crisp sentence
        highlights: list[str] = []
        names_lower = {str(c.get("name", "")).lower(): str(c.get("detail", "")) for c in passed}
        if "microphone" in names_lower:
            highlights.append("mic")
        if "silero onnx vad" in names_lower:
            highlights.append("VAD")
        if "tts engine" in names_lower:
            highlights.append("voice")
        if any("stt" in k for k in names_lower):
            highlights.append("STT")
        if any("hud" in k for k in names_lower):
            highlights.append("HUD")

        parts = ", ".join(highlights) if highlights else "saare components"
        return (
            f"Sab kuch badhiya chal raha hai! {len(passed)} out of {len(checks)} checks pass hain — "
            f"{parts} sab ready hain."
        )

    issue_bits: list[str] = []
    for item in failed[:3]:
        name = str(item.get("name") or "Component").strip()
        fix = str(item.get("fix") or "").strip()
        detail = str(item.get("detail") or "").strip()
        if fix:
            issue_bits.append(f"{name} mein issue hai ({fix})")
        elif detail:
            issue_bits.append(f"{name}: {detail}")
        else:
            issue_bits.append(f"{name} ready nahi hai")

    more = f" Aur {len(failed) - 3} more check need attention." if len(failed) > 3 else ""
    summary = "; ".join(issue_bits)
    return (
        f"Diagnostics complete: {len(passed)} checks theek hain, par {len(failed)} fix chahiye — "
        f"{summary}.{more}"
    )


def run_voice_diagnostics(
    config_path: Path,
    *,
    check_screen: bool = False,
    doctor_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> tuple[dict[str, Any], str]:
    """Run Perla doctor checks safely in-process and return ``(report, spoken_summary)``."""
    try:
        if doctor_fn is None:
            from perla.doctor import run_doctor

            doctor_fn = run_doctor
        report = doctor_fn(config_path, check_screen=check_screen)
        spoken = format_diagnostics_speech(report)
        return report, spoken
    except Exception as exc:
        logger.warning("Voice diagnostics failed: %s", exc)
        fallback_report: dict[str, Any] = {
            "ok": False,
            "checks": [{"name": "Diagnostics", "ok": False, "detail": str(exc), "fix": ""}],
            "latency": {},
        }
        return fallback_report, f"Diagnostics chalate waqt error aa gaya: {exc}"
