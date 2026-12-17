"""Safety gate for desktop automation and risky voice actions (inspired by Freefall/Skydive)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class RiskLevel(str, Enum):
    SAFE = "safe"
    RISKY = "risky"


@dataclass
class SafetyDecision:
    allowed: bool
    needs_confirmation: bool
    risk: RiskLevel
    reason: str = ""


_RISKY_PATTERNS = (
    r"\bdelete\b",
    r"\bremove\b",
    r"\brm\s+-rf\b",
    r"\bempty\s+trash\b",
    r"\bsend\s+(?:email|mail|message|money|payment)\b",
    r"\bpay\b",
    r"\bpayment\b",
    r"\bcheckout\b",
    r"\bpurchase\b",
    r"\btransfer\b",
    r"\bpassword\b",
    r"\bpasscode\b",
    r"\botp\b",
    r"\bsudo\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\block[_\s]+screen\b",
    r"\bformat\s+disk\b",
    r"\bdrop\s+table\b",
)

_RISKY_RE = re.compile("|".join(_RISKY_PATTERNS), re.IGNORECASE)


class SafetyGate:
    """
    Guards desktop actions (click, type, shortcuts, commands).

    - Flags destructive/sensitive actions (delete, send, pay, password, sudo) as RISKY
      so Perla asks explicit confirmation before executing.
    - Supports `dry_run=True` to preview planned actions without touching mouse/keyboard.
    """

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run

    def evaluate(self, action_kind: str, detail: str = "") -> SafetyDecision:
        combined = f"{action_kind} {detail}".strip()
        if _RISKY_RE.search(combined):
            return SafetyDecision(
                allowed=False,
                needs_confirmation=True,
                risk=RiskLevel.RISKY,
                reason=f"Risky action detected ({action_kind}): confirmation required before executing.",
            )
        return SafetyDecision(
            allowed=True,
            needs_confirmation=False,
            risk=RiskLevel.SAFE,
            reason="",
        )
