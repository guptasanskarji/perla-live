"""Strict Vision Privacy Guard — blocks password managers, banking, OTP, and private screens BEFORE pixel capture."""

from __future__ import annotations

import re
from dataclasses import dataclass

from perla.utils.context import (
    get_active_browser_tab,
    get_frontmost_app,
    get_frontmost_window_title,
    is_browser_app,
    is_sensitive_url,
)

_PASSWORD_MANAGER_TOKENS: tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keychain access",
    "keepassxc",
    "keepass",
    "lastpass",
    "dashlane",
    "authenticator",
    "authy",
    "enpass",
    "nordpass",
    "proton pass",
    "roboform",
    "keeper",
)

# Exact app names (case-insensitive) that are OS credential stores
_EXACT_CREDENTIAL_APPS: frozenset[str] = frozenset({"passwords", "keychain access", "credential manager"})

_SENSITIVE_TITLE_PATTERNS: tuple[str, ...] = (
    r"\bincognito\b",
    r"\binprivate\b",
    r"\bprivate\s+browsing\b",
    r"\bprivate\s+window\b",
    r"\bnet\s*banking\b",
    r"\bonline\s+banking\b",
    r"\binternet\s+banking\b",
    r"\bone[\s-]+time\s+password\b",
    r"\botp\b",
    r"\b2fa\b",
    r"\btwo[\s-]+factor\b",
    r"\bverification\s+code\b",
    r"\bsign\s+in\b",
    r"\blog\s+in\b",
    r"\blogin\b",
    r"\bpassword\s+reset\b",
    r"\breset\s+password\b",
    r"\bcredit\s+card\b",
    r"\bdebit\s+card\b",
    r"\bcheckout\b",
    r"\bpayment\b",
    r"\bbilling\b",
    r"\bhdfc\b",
    r"\bicici\b",
    r"\bonlinesbi\b",
    r"\bpaypal\b",
    r"\bstripe\b",
    r"\bpassword\s+vault\b",
    r"\bsecret\s+key\b",
)

_SENSITIVE_TITLE_RE = re.compile("|".join(_SENSITIVE_TITLE_PATTERNS), re.IGNORECASE)


@dataclass(frozen=True)
class VisionPrivacyDecision:
    allowed: bool
    reason: str = ""
    blocked_category: str = ""  # "", "password_manager", "sensitive_url", "sensitive_title"


def check_vision_privacy(
    app_name: str = "",
    window_title: str = "",
    tab_url: str = "",
) -> VisionPrivacyDecision:
    """Evaluate active app, window title, and URL BEFORE capturing any screen pixels.

    Returns ``VisionPrivacyDecision(allowed=False, ...)`` whenever a password manager,
    sensitive URL, or private/banking/OTP window title is detected.
    """
    app_clean = (app_name or "").strip()
    title_clean = (window_title or "").strip()
    url_clean = (tab_url or "").strip()

    app_low = app_clean.lower()
    title_low = title_clean.lower()

    if app_low in _EXACT_CREDENTIAL_APPS:
        return VisionPrivacyDecision(
            allowed=False,
            blocked_category="password_manager",
            reason=(
                f"Privacy ke liye main {app_clean} (password/credential manager) ki screen capture nahi karti."
            ),
        )

    for tok in _PASSWORD_MANAGER_TOKENS:
        if tok in app_low or tok in title_low:
            return VisionPrivacyDecision(
                allowed=False,
                blocked_category="password_manager",
                reason=(
                    "Privacy ke liye main password managers ya authenticator apps ki screen capture nahi karti."
                ),
            )

    if url_clean and is_sensitive_url(url_clean):
        return VisionPrivacyDecision(
            allowed=False,
            blocked_category="sensitive_url",
            reason=(
                "Privacy ke liye main banking, login, checkout ya sensitive URLs ki screen capture nahi karti."
            ),
        )

    if title_clean and _SENSITIVE_TITLE_RE.search(title_clean):
        return VisionPrivacyDecision(
            allowed=False,
            blocked_category="sensitive_title",
            reason=(
                "Privacy ke liye main private, banking, OTP ya password windows ki screen capture nahi karti."
            ),
        )

    return VisionPrivacyDecision(allowed=True)


def check_active_screen_privacy() -> tuple[VisionPrivacyDecision, dict[str, str]]:
    """Inspect frontmost app + frontmost window title (+ browser tab ONLY if frontmost is a browser)."""
    app_name = get_frontmost_app() or ""
    front_title = get_frontmost_window_title() or ""
    browser = ""
    tab_title = ""
    tab_url = ""
    if is_browser_app(app_name):
        browser, tab_title, tab_url = get_active_browser_tab(
            frontmost_app=app_name,
            only_if_frontmost=True,
        )
    window_title = (
        " | ".join(p for p in dict.fromkeys([tab_title.strip(), front_title.strip()]) if p)
        or app_name
    )
    effective_app = browser or app_name
    decision = check_vision_privacy(
        app_name=effective_app,
        window_title=window_title,
        tab_url=tab_url,
    )
    meta = {
        "app_name": effective_app,
        "window_title": window_title,
        "tab_url": tab_url,
    }
    return decision, meta
