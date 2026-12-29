"""Universal Site-Agnostic Interactive Visual Lesson Planner for Perla.

Teaches and visually guides users step-by-step on ANY website or macOS/desktop app
(WhatsApp / WhatsApp Web, Chrome, Safari, VS Code, Colab, AWS, GitHub, Screener,
Zerodha, Excel, System Settings, etc.) using live UI element discovery, strict privacy
gating, self-healing `StepAnchor`s, Dual-Coding cues, numbered `badge_pin` annotations,
and hard click-safety enforcement.

Zero Private Chat Persistence Guarantee:
- Temporary screen inspection stays strictly in RAM or an auto-cleaned temporary directory
  inside `try/finally`.
- NEVER writes to `~/.perla/screen_timeline.jsonl` or any persistent screen log.
- Scrubs/skips long message bodies (`> 80` chars) and private PII/OTP text, keeping only
  concise UI control labels/icons needed for the user's learning goal.
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import sys
import tempfile
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from perla.ui.anchor_tracker import StepAnchor, map_dom_rect_to_screen
from perla.ui.guided_tour import (
    DEFAULT_BADGE,
    GuidedStep,
    format_concise_visual_cue,
)
from perla.utils.context import is_browser_app
from perla.vision.privacy import VisionPrivacyDecision, check_vision_privacy
from perla.vision.screen_watcher import OCRTextBox, run_local_vision_ocr

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Safety Rules
# ---------------------------------------------------------------------------

MAX_UI_ELEMENT_TEXT_CHARS = 80
DEFAULT_MAX_UI_ELEMENTS = 40
MAX_PROMPT_CHARS = 1500
MAX_LESSON_STEPS = 8
MAX_STEP_LABEL_CHARS = 80
UNIVERSAL_TEACH_BADGE = "PERLA · VISUAL GUIDE"

# Destructive, irreversible, financial, or outbound-publish actions that Perla MUST NEVER
# auto-click. Perla always points at them and sets `click=False, wait_for_user=True`.
_UNSAFE_CLICK_WORDS: frozenset[str] = frozenset(
    {
        "delete",
        "remove",
        "send",
        "pay",
        "buy",
        "sell",
        "order",
        "submit",
        "logout",
        "sign out",
        "log out",
        "transfer",
        "confirm payment",
        "publish",
        "post",
        "checkout",
        "place order",
        "unsubscribe",
        "deactivate",
        "erase",
    }
)

_UNSAFE_CLICK_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(_UNSAFE_CLICK_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Supplementary URL path tokens blocked even during explicit visual teaching
_EXTRA_SENSITIVE_URL_RE = re.compile(
    r"(?:/(?:otp|2fa|netbanking|payment|pay|checkout|billing|signin|login|password-reset)\b|\bincognito\b)",
    re.IGNORECASE,
)

# Private message / PII scrubbing patterns (never keep OTPs, phone numbers, emails, card numbers)
_PRIVATE_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:otp|one[\s-]+time\s+password|verification\s+code|passcode|pin)\b.*\b\d{4,8}\b", re.IGNORECASE),
    re.compile(r"\b\d{4,8}\b.*\b(?:otp|verification\s+code|passcode)\b", re.IGNORECASE),
    re.compile(r"\+\d{1,3}[\s.-]?(?:\(?\d{2,5}\)?[\s.-]?){1,4}\d{3,6}"),
    re.compile(r"(?<!\d)(?:\d[\s-]?){10,19}(?!\d)"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
)

_CHROMIUM_BROWSERS: frozenset[str] = frozenset(
    {"Google Chrome", "Brave Browser", "Microsoft Edge", "Arc"}
)
_SAFARI_BROWSERS: frozenset[str] = frozenset({"Safari"})

_INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "button",
        "tab",
        "menuitem",
        "link",
        "a",
        "input",
        "textarea",
        "select",
        "searchbox",
        "checkbox",
        "radio",
        "switch",
        "axbutton",
        "axtab",
        "axradiobutton",
        "axmenubutton",
        "axmenuitem",
        "axtextfield",
        "axsearchfield",
        "axlink",
        "axpopupbutton",
        "axcheckbox",
    }
)

_INPUT_ROLES: frozenset[str] = frozenset(
    {
        "input",
        "textarea",
        "searchbox",
        "textfield",
        "axtextfield",
        "axsearchfield",
        "axtextarea",
        "combobox",
    }
)

_NAV_ROLES: frozenset[str] = frozenset(
    {
        "tab",
        "axtab",
        "menuitem",
        "axmenuitem",
        "axmenubutton",
        "link",
        "a",
        "axlink",
        "navigation",
    }
)

_AX_ALLOWED_ROLES: frozenset[str] = frozenset(
    {
        "AXButton",
        "AXTab",
        "AXRadioButton",
        "AXMenuButton",
        "AXMenuItem",
        "AXTextField",
        "AXSearchField",
        "AXLink",
        "AXStaticText",
        "AXPopUpButton",
        "AXCheckBox",
    }
)

_SOURCE_PRIORITY: dict[str, int] = {"dom": 3, "ax": 2, "ocr": 1}

# ---------------------------------------------------------------------------
# 1. Intent Detection — Roman Hinglish & English Visual Teaching Requests
# ---------------------------------------------------------------------------

# Pure conceptual / code-editing / CLI patterns that should NOT falsely trigger unless
# the user explicitly asks for on-screen pointer/walkthrough guidance.
_PURE_CONCEPTUAL_OR_CLI_RE = re.compile(
    r"^\s*(?:"
    r"what\s+is\s+(?:a|an|the)?\s+|"
    r"define\s+|"
    r"explain\s+(?:the\s+)?(?:concept|theory|algorithm|difference|time\s+complexity)\b|"
    r"(?:fix|debug|refactor|review|write|generate|optimize)\s+(?:a\s+|the\s+|this\s+)?(?:bug|error|code|function|class|test|script|file|auth\.py|[a-z0-9_/-]+\.(?:py|js|ts|tsx|jsx|swift|go|rs|java|cpp|c|rb|sh))\b|"
    r"(?:git|pytest|npm|pip|brew|docker|curl|ls|cd|grep|rg)\s+[a-z0-9_.-]+"
    r")",
    re.IGNORECASE,
)

# High-confidence explicit visual / pointer / on-screen walkthrough triggers
_EXPLICIT_VISUAL_TEACH_PATTERNS: tuple[str, ...] = (
    r"\b(?:pointer|cursor|spotlight|highlight)\s+(?:se|ke\s+saath|karke|use\s+karke|with)?\s*(?:samjhao|samjha\s+do|sikhao|sikha\s+do|dikhao|dikha\s+do|batao|guide|teach|show)\b",
    r"\b(?:teach|guide|show|explain)\s+(?:me\s+)?(?:step[\s-]+by[\s-]+step|visually|on[\s-]+screen|with\s+(?:a\s+|the\s+)?pointer)\b",
    r"\b(?:step[\s-]+by[\s-]+step|screen\s+(?:pe|par|me|mein))\s+(?:sikhao|sikha\s+do|dikhao|dikha\s+do|samjhao|samjha\s+do|batao|guide\s+karo|teach)\b",
    r"\bwalk\s+me\s+through\s+(?:this|the|my)?\s*(?:page|site|website|app|screen|dashboard|interface|ui|tool|tab|window|menu|settings)\b",
    r"\b(?:guided\s+tour|visual\s+(?:guide|tour|lesson|walkthrough)|interactive\s+(?:guide|tour|lesson|walkthrough))\b",
    r"\b(?:yahan|yaha|idhar)\s+(?:pe|par)?\s*(?:kahan|kaha|kaise)\s+(?:click|tap|press|type|add|use|open|create|post|upload|lagaye|lagate|karein|karen|karu|karun|karte)\b",
    r"\b(?:click|tap)\s+(?:kahan|kaha|kaise)\s+(?:karein|karen|karu|karun|karna|karte)\b",
    r"\bwhere\s+(?:do\s+i|should\s+i|to)\s+(?:click|tap|find|add|post|upload|open|enable|change|set)\b",
    r"\b(?:guide|teach)\s+me\s+(?:on|through)\s+(?:this|the)\s+(?:page|site|website|app|screen|dashboard|tab|window)\b",
)

# English how-to-use-UI / website / app request patterns
_ENGLISH_HOWTO_UI_PATTERNS: tuple[str, ...] = (
    r"\b(?:how\s+(?:do\s+i|can\s+i|to)|teach\s+me\s+(?:how\s+)?to|show\s+me\s+(?:how\s+)?to|guide\s+me\s+(?:on\s+)?(?:how\s+)?to|help\s+me\s+(?:to\s+)?)\s+"
    r"(?:add|post|upload|put|set|create|make|open|find|use|enable|disable|change|update|share|export|send|buy|sell|install|configure|turn\s+on|turn\s+off|delete|mute|pin|archive|filter|search|run|connect|link|schedule|download|save|edit|navigate)\b"
    r".*\b(?:on|in|for|using|via|from|inside)\s+(?:this\s+|the\s+|my\s+)?[a-z0-9][a-z0-9._-]{1,30}\b",
    r"\b(?:how\s+(?:do\s+i|can\s+i|to)|teach\s+me\s+(?:how\s+)?to|show\s+me\s+(?:how\s+)?to)\s+"
    r"(?:use|navigate|explore)\s+(?:this|the)\s+(?:website|site|app|page|tool|dashboard|screen|interface|tab)\b",
    r"\b(?:how\s+(?:do\s+i|can\s+i|to)|show\s+me\s+how\s+to|teach\s+me\s+how\s+to)\s+"
    r"(?:add|post|put|upload|set|share)\s+(?:a\s+|my\s+)?(?:status|story|stories|profile\s+pic|dp|secret|extension|watchlist|alert|bookmark|filter)\b",
)

# Roman Hinglish site/app visual teaching patterns
# e.g. "WhatsApp pe status kaise lagate hain sikhao", "is website pe X kaise karein",
# "is app me X kaise karte hain sikhao", "screener pe stock kharidna sikhao",
# "colab me secret kaise add karein dikhao"
_HINGLISH_SITE_REF_HOWTO_RE = re.compile(
    r"\b(?:"
    r"(?:is|yeh|ye|iss)\s+(?:website|site|app|page|tab|screen|dashboard|portal|tool|browser)\s+(?:pe|par|me|mein)"
    r"|"
    r"(?!python\b|javascript\b|typescript\b|java\b|rust\b|golang\b|sql\b|html\b|css\b|bash\b|code\b|git\b)[a-z][a-z0-9._-]{1,24}\s+(?:pe|par|me|mein)"
    r")\b"
    r".*"
    r"\b(?:"
    r"kaise\s+(?:lagate|lagaye|lagayen|lagau|lagaun|lagana|karein|karen|karu|karun|karte|karna|add|post|upload|create|banate|banaye|banayen|dale|daale|dalte|open|kholte|khole|use|install|set|change|find|search|export|share|send|buy|kharide|kharidte|run|chalaye|click|enable|disable)"
    r"|"
    r"(?:sikhao|sikha\s+do|dikhao|dikha\s+do|guide\s+karo|walkthrough\s+do)"
    r")\b",
    re.IGNORECASE,
)

# Reverse Hinglish order: "sikhao whatsapp pe status kaise lagate hain"
_HINGLISH_REVERSE_RE = re.compile(
    r"\b(?:sikhao|sikha\s+do|dikhao|dikha\s+do|batao|samjhao)\b.*"
    r"\b(?:pe|par|me|mein)\b.*\bkaise\b",
    re.IGNORECASE,
)

_EXPLICIT_VISUAL_TEACH_RE = re.compile("|".join(_EXPLICIT_VISUAL_TEACH_PATTERNS), re.IGNORECASE)
_ENGLISH_HOWTO_UI_RE = re.compile("|".join(_ENGLISH_HOWTO_UI_PATTERNS), re.IGNORECASE)

# Programming-language-only guard when using English "how to ... in python/java/etc."
_CODING_LANG_IN_RE = re.compile(
    r"\bin\s+(?:python|javascript|typescript|java|c\+\+|rust|golang|go|sql|html|css|ruby|php|swift|kotlin)\b",
    re.IGNORECASE,
)
_CODE_FILE_IN_RE = re.compile(
    r"\b[a-z0-9_/-]+\.(?:py|js|ts|tsx|jsx|swift|go|rs|java|cpp|c|h|rb|sh|json|yaml|yml|toml)\b",
    re.IGNORECASE,
)


def is_visual_teaching_request(query: str) -> bool:
    """Detect natural Roman Hinglish & English requests for on-screen visual UI teaching.

    Returns ``True`` for site-agnostic "teach/guide/show me how to do X on ANY app/website"
    requests (WhatsApp, Screener, Colab, AWS, VS Code, Chrome, generic websites, etc.),
    and ``False`` for pure conceptual, coding, or CLI queries.
    """
    text = re.sub(r"\s+", " ", (query or "").strip())
    if len(text) < 4:
        return False

    # Always honor explicit on-screen / pointer / walkthrough cues
    if _EXPLICIT_VISUAL_TEACH_RE.search(text):
        return True

    # Reject pure conceptual definitions, bug-fix requests, and CLI commands
    if _PURE_CONCEPTUAL_OR_CLI_RE.search(text):
        return False

    # Reject pure coding-in-language questions without UI cues
    if _CODING_LANG_IN_RE.search(text) or _CODE_FILE_IN_RE.search(text):
        return False

    if _ENGLISH_HOWTO_UI_RE.search(text):
        return True

    if _HINGLISH_SITE_REF_HOWTO_RE.search(text):
        return True

    if _HINGLISH_REVERSE_RE.search(text):
        return True

    return False


# ---------------------------------------------------------------------------
# 2. Privacy-First Explicit Teaching Gate
# ---------------------------------------------------------------------------

def check_explicit_teaching_privacy(
    app_name: str = "",
    window_title: str = "",
    tab_url: str = "",
) -> VisionPrivacyDecision:
    """Privacy gate for explicit user-requested visual teaching sessions.

    Uses ``check_vision_privacy(app_name, window_title, tab_url)`` so password managers
    (1Password, Keychain Access, Bitwarden, etc.) and banking/OTP/checkout/payment/login/
    incognito screens remain STRICTLY BLOCKED, while explicitly allowing everyday apps &
    websites when the user asks for learning help (WhatsApp / WhatsApp Web, Telegram,
    Chrome, Safari, VS Code, Colab, AWS, GitHub, Screener, Zerodha, Excel, System Settings).
    """
    decision = check_vision_privacy(
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
    )
    if not decision.allowed:
        return decision

    url_clean = (tab_url or "").strip()
    if url_clean and _EXTRA_SENSITIVE_URL_RE.search(url_clean):
        return VisionPrivacyDecision(
            allowed=False,
            blocked_category="sensitive_url",
            reason=(
                "Privacy ke liye main banking, OTP, login, checkout ya payment screens par "
                "visual capture nahi karti."
            ),
        )

    return VisionPrivacyDecision(allowed=True)


def _clean_ui_text(text: str) -> str:
    """Collapse whitespace and strip control chars from discovered UI element labels."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_private_or_chat_body_text(text: str, *, max_len: int = MAX_UI_ELEMENT_TEXT_CHARS) -> bool:
    """Return True if text looks like a long private chat message or sensitive PII/OTP."""
    clean = _clean_ui_text(text)
    if not clean:
        return True
    if len(clean) > max_len:
        return True
    for pat in _PRIVATE_PII_PATTERNS:
        if pat.search(clean):
            return True
    return False


def is_unsafe_click_target(*texts: str) -> bool:
    """Return True if any label/anchor text refers to a destructive, payment, or send/post action."""
    for raw in texts:
        if raw and _UNSAFE_CLICK_RE.search(str(raw)):
            return True
    return False


# ---------------------------------------------------------------------------
# 3. Live Universal UI Element Discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UIElementCandidate:
    """Discovered clickable/readable UI element in screen top-left coordinates."""

    text: str
    role: str
    x: float
    y: float
    w: float
    h: float
    source: str  # "dom" | "ax" | "ocr"
    confidence: float = 1.0
    dom_selector: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return (round(self.x + self.w / 2.0, 2), round(self.y + self.h / 2.0, 2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "role": self.role,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "w": round(self.w, 2),
            "h": round(self.h, 2),
            "source": self.source,
            "confidence": round(self.confidence, 3),
            "dom_selector": self.dom_selector,
        }


_DOM_DISCOVER_JS = r"""
(function() {
  var MAX_LEN = 80;
  var MAX_ITEMS = 80;
  var selectorList = 'a, button, [role="button"], [role="tab"], [role="menuitem"], [aria-label], input, h1, h2, h3';
  var nodes = [];
  try { nodes = Array.prototype.slice.call(document.querySelectorAll(selectorList)); } catch (e) { return '[]'; }

  function isChatMessageNode(el) {
    try {
      if (el.closest('[data-testid="msg-container"], .message-in, .message-out, [data-pre-plain-text]')) {
        return true;
      }
    } catch (e) {}
    return false;
  }

  function cssEscape(val) {
    return String(val).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  }

  function buildSelector(el) {
    var tag = (el.tagName || '').toLowerCase();
    if (el.id && /^[A-Za-z][A-Za-z0-9_-]{0,60}$/.test(el.id)) {
      return '#' + el.id;
    }
    var testId = el.getAttribute && el.getAttribute('data-testid');
    if (testId && testId.length <= 64) {
      return '[data-testid="' + cssEscape(testId) + '"]';
    }
    var aria = el.getAttribute && el.getAttribute('aria-label');
    if (aria && aria.length <= 64) {
      return (tag || '*') + '[aria-label="' + cssEscape(aria) + '"]';
    }
    var title = el.getAttribute && el.getAttribute('title');
    if (title && title.length <= 64) {
      return (tag || '*') + '[title="' + cssEscape(title) + '"]';
    }
    var name = el.getAttribute && el.getAttribute('name');
    if (name && name.length <= 48) {
      return (tag || '*') + '[name="' + cssEscape(name) + '"]';
    }
    var role = el.getAttribute && el.getAttribute('role');
    if (role) {
      return (tag || '*') + '[role="' + cssEscape(role) + '"]';
    }
    return tag || '';
  }

  var out = [];
  var iw = window.innerWidth || 0;
  var ih = window.innerHeight || 0;
  var ow = window.outerWidth || 0;
  var oh = window.outerHeight || 0;
  var sx = (typeof window.screenX === 'number') ? window.screenX : 0;
  var sy = (typeof window.screenY === 'number') ? window.screenY : 0;

  for (var i = 0; i < nodes.length && out.length < MAX_ITEMS; i++) {
    var el = nodes[i];
    if (!el || isChatMessageNode(el)) continue;
    var r = el.getBoundingClientRect();
    if (!r || r.width < 8 || r.height < 8) continue;
    if (r.bottom <= 0 || r.right <= 0 || (ih > 0 && r.top >= ih) || (iw > 0 && r.left >= iw)) continue;

    var rawText = (
      (el.getAttribute && el.getAttribute('aria-label')) ||
      (el.getAttribute && el.getAttribute('title')) ||
      (el.getAttribute && el.getAttribute('placeholder')) ||
      el.innerText ||
      el.value ||
      ''
    );
    var text = String(rawText).replace(/\s+/g, ' ').trim();
    if (!text || text.length > MAX_LEN) continue;

    var role = (el.getAttribute && el.getAttribute('role')) || (el.tagName || '').toLowerCase();
    out.push({
      text: text,
      role: String(role).toLowerCase(),
      left: r.left,
      top: r.top,
      width: r.width,
      height: r.height,
      innerHeight: ih,
      outerHeight: oh,
      screenX: sx,
      screenY: sy,
      dom_selector: buildSelector(el)
    });
  }
  return JSON.stringify(out);
})();
"""


def _default_macos_dom_discover(
    browser_app: str,
    window_bounds: Optional[tuple[float, float, float, float]] = None,
    *,
    timeout: float = 1.8,
) -> list[UIElementCandidate]:
    """Discover interactive DOM elements in Chrome/Brave/Edge/Arc/Safari via argv-safe AppleScript."""
    if sys.platform != "darwin":
        return []

    if browser_app in _CHROMIUM_BROWSERS:
        applescript = (
            "on run argv\n"
            "  set appName to item 1 of argv\n"
            "  set jsCode to item 2 of argv\n"
            "  tell application appName\n"
            "    return execute active tab of front window javascript jsCode\n"
            "  end tell\n"
            "end run"
        )
    elif browser_app in _SAFARI_BROWSERS:
        applescript = (
            "on run argv\n"
            "  set appName to item 1 of argv\n"
            "  set jsCode to item 2 of argv\n"
            "  tell application appName\n"
            "    return do JavaScript jsCode in current tab of front window\n"
            "  end tell\n"
            "end run"
        )
    else:
        return []

    try:
        proc = subprocess.run(
            ["osascript", "-e", applescript, browser_app, _DOM_DISCOVER_JS],
            capture_output=True,
            text=True,
            timeout=max(0.3, float(timeout)),
            check=False,
        )
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            return []
        payload = json.loads(proc.stdout.strip())
        if not isinstance(payload, list):
            return []
    except Exception as exc:
        logger.debug("DOM element discovery failed for %s: %s", browser_app, exc)
        return []

    out: list[UIElementCandidate] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        text = _clean_ui_text(str(item.get("text") or ""))
        if _is_private_or_chat_body_text(text):
            continue
        dom_data = dict(item)
        dom_data["found"] = True
        mapped = map_dom_rect_to_screen(dom_data, window_bounds=window_bounds)
        if mapped is None:
            continue
        cx, cy, box = mapped
        bw = float(item.get("width") or (box[0] if box else 40.0))
        bh = float(item.get("height") or (box[1] if box else 28.0))
        if bw <= 0.0 or bh <= 0.0:
            continue
        out.append(
            UIElementCandidate(
                text=text,
                role=str(item.get("role") or "button").strip().lower(),
                x=round(cx - bw / 2.0, 2),
                y=round(cy - bh / 2.0, 2),
                w=round(bw, 2),
                h=round(bh, 2),
                source="dom",
                confidence=0.98,
                dom_selector=str(item.get("dom_selector") or "").strip()[:256],
            )
        )
    return out


def _default_macos_ax_discover(
    app_name: str,
    window_bounds: Optional[tuple[float, float, float, float]] = None,
) -> list[UIElementCandidate]:
    """Discover interactive macOS `AXUIElement` controls in the frontmost app."""
    del window_bounds
    if sys.platform != "darwin":
        return []
    try:
        import ApplicationServices as AS  # type: ignore[import-not-found]
        from AppKit import NSWorkspace  # type: ignore[import-not-found]
    except ImportError:
        return []

    try:
        ws = NSWorkspace.sharedWorkspace()
        pid = -1
        if app_name:
            target_low = app_name.strip().lower()
            for running in ws.runningApplications() or []:
                rname = str(running.localizedName() or "").strip().lower()
                if rname == target_low or target_low in rname:
                    pid = int(running.processIdentifier())
                    break
        if pid <= 0:
            front = ws.frontmostApplication()
            pid = int(front.processIdentifier()) if front is not None else -1
        if pid <= 0:
            return []

        app_el = AS.AXUIElementCreateApplication(pid)
        queue: deque[tuple[Any, int]] = deque([(app_el, 0)])
        visited = 0
        max_nodes = 260
        max_depth = 8
        out: list[UIElementCandidate] = []

        while queue and visited < max_nodes and len(out) < 80:
            el, depth = queue.popleft()
            visited += 1

            err_r, role_val = AS.AXUIElementCopyAttributeValue(el, "AXRole", None)
            el_role = str(role_val or "").strip() if err_r == 0 and role_val else ""

            if el_role in _AX_ALLOWED_ROLES:
                label = ""
                for attr in ("AXTitle", "AXDescription", "AXHelp", "AXValue"):
                    err_t, t_val = AS.AXUIElementCopyAttributeValue(el, attr, None)
                    if err_t == 0 and isinstance(t_val, str) and t_val.strip():
                        label = _clean_ui_text(t_val)
                        break

                if label and not _is_private_or_chat_body_text(label):
                    err_p, pos_val = AS.AXUIElementCopyAttributeValue(el, "AXPosition", None)
                    err_s, size_val = AS.AXUIElementCopyAttributeValue(el, "AXSize", None)
                    if err_p == 0 and err_s == 0 and pos_val is not None and size_val is not None:
                        ok_p, pt = AS.AXValueGetValue(pos_val, AS.kAXValueCGPointType, None)
                        ok_s, sz = AS.AXValueGetValue(size_val, AS.kAXValueCGSizeType, None)
                        if ok_p and ok_s and float(sz.width) >= 8.0 and float(sz.height) >= 8.0:
                            out.append(
                                UIElementCandidate(
                                    text=label,
                                    role=el_role,
                                    x=round(float(pt.x), 2),
                                    y=round(float(pt.y), 2),
                                    w=round(float(sz.width), 2),
                                    h=round(float(sz.height), 2),
                                    source="ax",
                                    confidence=0.92,
                                    dom_selector="",
                                )
                            )

            if depth < max_depth:
                for child_attr in ("AXFocusedWindow", "AXWindows", "AXChildren"):
                    err_c, children = AS.AXUIElementCopyAttributeValue(el, child_attr, None)
                    if err_c != 0 or children is None:
                        continue
                    if isinstance(children, (list, tuple)):
                        for ch in children[:40]:
                            queue.append((ch, depth + 1))
                    else:
                        queue.append((children, depth + 1))
        return out
    except Exception as exc:
        logger.debug("AXUIElement discovery failed: %s", exc)
        return []


def _default_macos_ocr_discover(
    window_bounds: Optional[tuple[float, float, float, float]] = None,
    window_id: Optional[int] = None,
) -> list[UIElementCandidate]:
    """Universal Apple Silicon Vision OCR fallback on frontmost window (zero persistence)."""
    if sys.platform != "darwin":
        return []

    ox, oy = (0.0, 0.0)
    cmd: list[str]
    if window_bounds is not None and len(window_bounds) == 4:
        wx, wy, ww, wh = (float(v) for v in window_bounds)
        if ww < 16.0 or wh < 16.0:
            return []
        ox, oy = wx, wy
        rect_arg = f"{int(round(wx))},{int(round(wy))},{int(round(ww))},{int(round(wh))}"
        cmd = ["screencapture", "-R", rect_arg, "-x"]
    elif window_id is not None and int(window_id) > 0:
        cmd = ["screencapture", "-l", str(int(window_id)), "-x"]
    else:
        return []

    tmp_path: Optional[Path] = None
    try:
        with tempfile.TemporaryDirectory(prefix="perla_univ_ocr_") as tmp_dir:
            tmp_path = Path(tmp_dir) / "window.png"
            proc = subprocess.run(
                [*cmd, str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0 or not tmp_path.is_file():
                return []
            boxes: list[OCRTextBox] = run_local_vision_ocr(tmp_path, roi=None, timeout=1.5)
    except Exception as exc:
        logger.debug("Universal Vision OCR fallback failed: %s", exc)
        return []
    finally:
        # Defense-in-depth immediate unlink even though TemporaryDirectory already removes it
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    out: list[UIElementCandidate] = []
    for box in boxes:
        text = _clean_ui_text(box.text)
        if _is_private_or_chat_body_text(text):
            continue
        if box.w < 4.0 or box.h < 4.0:
            continue
        out.append(
            UIElementCandidate(
                text=text,
                role="ocr_text",
                x=round(box.x + ox, 2),
                y=round(box.y + oy, 2),
                w=round(box.w, 2),
                h=round(box.h, 2),
                source="ocr",
                confidence=max(0.0, min(1.0, float(box.confidence))),
                dom_selector="",
            )
        )
    return out


def _bbox_iou(a: UIElementCandidate, b: UIElementCandidate) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.w * a.h)
    area_b = max(0.0, b.w * b.h)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _candidates_overlap(a: UIElementCandidate, b: UIElementCandidate) -> bool:
    if _bbox_iou(a, b) >= 0.45:
        return True
    acx, acy = a.center
    bcx, bcy = b.center
    dist = math.hypot(acx - bcx, acy - bcy)
    if dist <= 18.0:
        at = a.text.lower()
        bt = b.text.lower()
        if at == bt or at in bt or bt in at:
            return True
    return False


def _visual_prominence_score(cand: UIElementCandidate) -> float:
    """Rank discovered UI targets so crisp, clickable controls surface in the top 40."""
    role_low = cand.role.strip().lower()
    score = 0.0
    if role_low in _INTERACTIVE_ROLES:
        score += 4.0
    elif role_low in {"h1", "h2", "h3", "heading"}:
        score += 2.5
    else:
        score += 1.0

    score += float(_SOURCE_PRIORITY.get(cand.source, 1)) * 1.5
    score += max(0.0, min(1.0, cand.confidence)) * 2.0

    # Prefer reasonable button/tab/control dimensions
    if 16.0 <= cand.w <= 480.0 and 16.0 <= cand.h <= 140.0:
        score += 1.5
    if 2 <= len(cand.text) <= 40:
        score += 1.0
    if cand.dom_selector:
        score += 0.5
    return round(score, 4)


def deduplicate_and_rank_ui_elements(
    candidates: Sequence[UIElementCandidate],
    *,
    max_elements: int = DEFAULT_MAX_UI_ELEMENTS,
) -> list[UIElementCandidate]:
    """Sanitize, deduplicate overlapping UI candidates (IoU/proximity), and cap to top N."""
    valid: list[UIElementCandidate] = []
    for cand in candidates:
        text = _clean_ui_text(cand.text)
        if _is_private_or_chat_body_text(text):
            continue
        if not all(math.isfinite(float(v)) for v in (cand.x, cand.y, cand.w, cand.h)):
            continue
        if float(cand.w) < 4.0 or float(cand.h) < 4.0:
            continue
        valid.append(
            UIElementCandidate(
                text=text,
                role=(cand.role or "button").strip(),
                x=round(float(cand.x), 2),
                y=round(float(cand.y), 2),
                w=round(float(cand.w), 2),
                h=round(float(cand.h), 2),
                source=(cand.source or "ocr").strip().lower(),
                confidence=max(0.0, min(1.0, float(cand.confidence))),
                dom_selector=(cand.dom_selector or "").strip()[:256],
            )
        )

    # Process highest-priority sources first so DOM/AX win over overlapping OCR boxes
    valid.sort(
        key=lambda c: (
            _SOURCE_PRIORITY.get(c.source, 0),
            c.confidence,
            1 if c.dom_selector else 0,
            _visual_prominence_score(c),
        ),
        reverse=True,
    )

    merged: list[UIElementCandidate] = []
    for cand in valid:
        dup_idx = -1
        for i, existing in enumerate(merged):
            if _candidates_overlap(existing, cand):
                dup_idx = i
                break
        if dup_idx == -1:
            merged.append(cand)
        else:
            existing = merged[dup_idx]
            if not existing.dom_selector and cand.dom_selector:
                merged[dup_idx] = UIElementCandidate(
                    text=existing.text,
                    role=existing.role,
                    x=existing.x,
                    y=existing.y,
                    w=existing.w,
                    h=existing.h,
                    source=existing.source,
                    confidence=existing.confidence,
                    dom_selector=cand.dom_selector,
                )

    merged.sort(key=lambda c: (_visual_prominence_score(c), -c.y, -c.x), reverse=True)
    cap = max(1, int(max_elements))
    return merged[:cap]


def discover_live_ui_elements(
    *,
    app_name: str = "",
    window_title: str = "",
    tab_url: str = "",
    window_bounds: Optional[tuple[float, float, float, float]] = None,
    window_id: Optional[int] = None,
    max_elements: int = DEFAULT_MAX_UI_ELEMENTS,
    dom_discover_fn: Optional[
        Callable[[str, Optional[tuple[float, float, float, float]]], Sequence[UIElementCandidate]]
    ] = None,
    ax_discover_fn: Optional[
        Callable[[str, Optional[tuple[float, float, float, float]]], Sequence[UIElementCandidate]]
    ] = None,
    ocr_discover_fn: Optional[
        Callable[[Optional[tuple[float, float, float, float]], Optional[int]], Sequence[UIElementCandidate]]
    ] = None,
    include_ocr_fallback: bool = True,
) -> list[UIElementCandidate]:
    """Discover clickable/readable UI controls across DOM -> AXUIElement -> Apple Vision OCR.

    All 3 discovery stages are injectable for 100% deterministic unit tests. Respects
    ``check_explicit_teaching_privacy`` BEFORE inspecting any UI pixels or DOM nodes.
    """
    decision = check_explicit_teaching_privacy(
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
    )
    if not decision.allowed:
        return []

    collected: list[UIElementCandidate] = []

    # 1. Browser DOM interactive elements
    if dom_discover_fn is not None:
        try:
            collected.extend(dom_discover_fn(app_name, window_bounds) or [])
        except Exception as exc:
            logger.debug("Injected DOM discover failed: %s", exc)
    elif is_browser_app(app_name):
        collected.extend(_default_macos_dom_discover(app_name, window_bounds))

    # 2. macOS AXUIElement interactive controls
    if ax_discover_fn is not None:
        try:
            collected.extend(ax_discover_fn(app_name, window_bounds) or [])
        except Exception as exc:
            logger.debug("Injected AX discover failed: %s", exc)
    elif sys.platform == "darwin":
        collected.extend(_default_macos_ax_discover(app_name, window_bounds))

    # 3. Apple Silicon Vision OCR universal fallback (Canvas/Electron/WebGL/icons/any app)
    if ocr_discover_fn is not None:
        try:
            collected.extend(ocr_discover_fn(window_bounds, window_id) or [])
        except Exception as exc:
            logger.debug("Injected OCR discover failed: %s", exc)
    elif include_ocr_fallback and len(collected) < 12 and sys.platform == "darwin":
        collected.extend(_default_macos_ocr_discover(window_bounds, window_id))

    return deduplicate_and_rank_ui_elements(collected, max_elements=max_elements)


# ---------------------------------------------------------------------------
# 4. Dynamic Site-Agnostic Lesson Step Planner
# ---------------------------------------------------------------------------

@dataclass
class UniversalLessonPlan:
    """Grounded, site-agnostic interactive visual teaching plan runnable by GuidedTourRunner."""

    goal: str
    app_name: str
    window_title: str
    tab_url: str
    steps: list[GuidedStep] = field(default_factory=list)
    planner_mode: str = "deterministic"  # "llm" | "deterministic" | "not_visible_fallback" | "privacy_blocked"
    privacy_allowed: bool = True
    privacy_reason: str = ""
    prompt_preview: str = ""
    discovered_elements_count: int = 0
    safety_overrides: int = 0
    step_anchors: list[StepAnchor] = field(default_factory=list)


_GOAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "how",
        "do",
        "does",
        "can",
        "could",
        "should",
        "would",
        "i",
        "me",
        "my",
        "you",
        "your",
        "we",
        "to",
        "the",
        "a",
        "an",
        "on",
        "in",
        "at",
        "for",
        "of",
        "with",
        "from",
        "this",
        "that",
        "these",
        "it",
        "please",
        "teach",
        "guide",
        "show",
        "walk",
        "through",
        "step",
        "by",
        "screen",
        "pointer",
        "website",
        "site",
        "page",
        "app",
        "tab",
        "window",
        "help",
        # Roman Hinglish stopwords / helper verbs
        "pe",
        "par",
        "me",
        "mein",
        "se",
        "ko",
        "ka",
        "ki",
        "ke",
        "kaise",
        "kahan",
        "kaha",
        "kya",
        "hain",
        "hai",
        "ho",
        "hota",
        "sikhao",
        "sikha",
        "dikhao",
        "dikha",
        "batao",
        "samjhao",
        "samjha",
        "karo",
        "karein",
        "karen",
        "karu",
        "karun",
        "karte",
        "karna",
        "mujhe",
        "mera",
        "meri",
        "apna",
        "apni",
        "is",
        "iss",
        "yeh",
        "ye",
        "yahan",
        "yaha",
        "aur",
        "ya",
        "ek",
    }
)

# Bidirectional Hinglish/English UI synonym groups for zero-latency deterministic matching
_UI_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"status", "updates", "story", "stories", "mystatus"}),
    frozenset({"add", "new", "create", "plus", "compose", "upload", "post", "lagate", "lagaye", "lagana", "dale", "daale", "banate", "banaye", "+"}),
    frozenset({"settings", "preferences", "config", "options", "account", "profile", "gear"}),
    frozenset({"search", "find", "lookup", "filter", "khojo", "dhundo"}),
    frozenset({"share", "export", "forward", "download", "copy"}),
    frozenset({"chart", "charts", "graph", "plot", "analytics", "price"}),
    frozenset({"run", "play", "execute", "start", "chalao", "chalaye"}),
    frozenset({"secret", "secrets", "key", "keys", "token", "env", "api"}),
    frozenset({"extension", "extensions", "plugin", "plugins", "marketplace"}),
    frozenset({"stock", "stocks", "buy", "invest", "order", "watchlist", "kharidna", "kharide", "ratio", "ratios"}),
    frozenset({"chat", "chats", "message", "messages", "group", "community"}),
    frozenset({"file", "files", "folder", "document", "notebook", "import"}),
    frozenset({"photo", "photos", "image", "video", "media", "camera", "gallery"}),
    frozenset({"text", "caption", "type", "write", "likho"}),
    frozenset({"save", "bookmark", "star", "pin"}),
    frozenset({"edit", "rename", "modify", "change", "update", "badlo"}),
    frozenset({"send", "publish", "submit", "bhejo"}),
)

_ACTION_PHASE_TOKENS: frozenset[str] = frozenset(
    {"add", "new", "create", "plus", "+", "compose", "upload", "install", "my status", "add status", "add secret", "new secret"}
)


def _extract_goal_keywords(user_goal: str, app_name: str = "") -> tuple[list[str], set[str]]:
    """Extract primary keywords from `user_goal` plus expanded Hinglish/English UI synonyms."""
    raw_tokens = re.findall(r"[a-z0-9+]+", (user_goal or "").lower())
    app_tokens = set(re.findall(r"[a-z0-9]+", (app_name or "").lower()))

    primary: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in _GOAL_STOPWORDS:
            continue
        if len(tok) == 1 and tok != "+":
            continue
        if tok in app_tokens and len(raw_tokens) > 2:
            continue
        if tok not in seen:
            seen.add(tok)
            primary.append(tok)

    synonyms: set[str] = set()
    for tok in primary:
        for grp in _UI_SYNONYM_GROUPS:
            if tok in grp:
                synonyms.update(grp)
    synonyms.difference_update(seen)
    return primary, synonyms


def _clamp_to_window_bounds(
    x: float,
    y: float,
    window_bounds: Optional[tuple[float, float, float, float]],
) -> tuple[float, float]:
    """Clamp `(x, y)` inside `window_bounds=(wx, wy, ww, wh)` when valid bounds are supplied."""
    if window_bounds is None or len(window_bounds) != 4:
        return (round(float(x), 2), round(float(y), 2))
    wx, wy, ww, wh = (float(v) for v in window_bounds)
    if not all(math.isfinite(v) for v in (wx, wy, ww, wh)) or ww <= 0.0 or wh <= 0.0:
        return (round(float(x), 2), round(float(y), 2))
    margin_x = min(4.0, ww / 4.0)
    margin_y = min(4.0, wh / 4.0)
    cx = max(wx + margin_x, min(wx + ww - margin_x, float(x)))
    cy = max(wy + margin_y, min(wy + wh - margin_y, float(y)))
    return (round(cx, 2), round(cy, 2))


def _compute_rel_coords(
    x: float,
    y: float,
    box: Optional[tuple[float, float]],
    window_bounds: Optional[tuple[float, float, float, float]],
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    if window_bounds is None or len(window_bounds) != 4:
        return (None, None, None, None)
    wx, wy, ww, wh = (float(v) for v in window_bounds)
    if not all(math.isfinite(v) for v in (wx, wy, ww, wh)) or ww <= 0.0 or wh <= 0.0:
        return (None, None, None, None)
    rel_x = round(max(0.0, min(1.0, (x - wx) / ww)), 4)
    rel_y = round(max(0.0, min(1.0, (y - wy) / wh)), 4)
    rel_w: Optional[float] = None
    rel_h: Optional[float] = None
    if box is not None and box[0] > 0.0 and box[1] > 0.0:
        rel_w = round(max(0.005, min(1.0, box[0] / ww)), 4)
        rel_h = round(max(0.005, min(1.0, box[1] / wh)), 4)
    return (rel_x, rel_y, rel_w, rel_h)


def _attach_anchor(
    step: GuidedStep,
    anchor: StepAnchor,
) -> GuidedStep:
    """Ensure `step.anchor` retains full self-healing fields (`app`, `tab_url`, `dom_selector`, `anchor_text`, `rel_x`, `rel_y`)."""
    anchor_dict = anchor.to_dict()
    if anchor_dict:
        # `GuidedStep.__post_init__` drops rel_x/rel_y when `wid` is None; preserve them so
        # callers & StepAnchor.from_dict(step.anchor) always see normalized relative coords.
        merged = dict(step.anchor or {})
        for key, val in anchor_dict.items():
            if key not in merged:
                merged[key] = val
        step.anchor = merged
    return step


def _make_badge_pin(x: float, y: float, number: int, text: str, *, wait_for_user: bool) -> dict[str, Any]:
    pin_text = _clean_ui_text(text)[:36] or f"Step {number}"
    return {
        "type": "badge_pin",
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "number": max(1, min(99, int(number))),
        "text": pin_text,
        "color": "amber" if wait_for_user else "cyan",
    }


def _ensure_two_explain_layers(
    layers: Sequence[str],
    *,
    element_label: str,
    goal: str,
    wait_for_user: bool,
) -> list[str]:
    cleaned = [_clean_ui_text(str(item)) for item in layers if item and _clean_ui_text(str(item))]
    if len(cleaned) >= 2:
        return cleaned[:2]
    layer1 = (
        cleaned[0]
        if cleaned
        else (
            f"'{element_label}' woh main control hai jo '{goal}' ke is step ko unlock karta hai — "
            "bilkul sahi darwaze ki tarah."
        )
    )
    layer2 = (
        "Safety tip: Yahan final action ya input aap khud verify karke complete karo, "
        "taaki galti se kuch galat send ya submit na ho."
        if wait_for_user
        else (
            "Pro tip: Agar screen scroll ya resize ho jaye, tab bhi Perla ka pointer is control "
            "par locked rahega."
        )
    )
    return [layer1, layer2]


def _strip_url_query_and_fragment(url: str) -> str:
    """Strip `?query` and `#fragment` from a URL so session/auth params never reach the LLM."""
    clean = _clean_ui_text(url)
    if not clean:
        return ""
    return clean.split("#", 1)[0].split("?", 1)[0].strip()


def _point_hits_unsafe_candidate(
    x: float,
    y: float,
    ui_elements: Sequence[UIElementCandidate],
    *,
    pad_px: float = 8.0,
) -> bool:
    """Return True if `(x, y)` lands inside or within `pad_px` of any unsafe UI element."""
    pad = max(0.0, float(pad_px))
    for el in ui_elements:
        if not is_unsafe_click_target(el.text, el.dom_selector):
            continue
        if (el.x - pad) <= x <= (el.x + el.w + pad) and (el.y - pad) <= y <= (el.y + el.h + pad):
            return True
    return False


def build_universal_lesson_prompt(
    user_goal: str,
    app_name: str,
    window_title: str,
    tab_url: str,
    ui_elements: Sequence[UIElementCandidate],
    *,
    max_chars: int = MAX_PROMPT_CHARS,
) -> str:
    """Build a compact, ultra-low-token prompt (<= 1,500 chars) for LLM lesson planning."""
    budget = max(400, min(MAX_PROMPT_CHARS, int(max_chars)))
    goal_clean = _clean_ui_text(user_goal)[:160]
    app_clean = _clean_ui_text(app_name)[:48] or "Active App"
    title_clean = _clean_ui_text(window_title)[:64]
    url_clean = _strip_url_query_and_fragment(tab_url)[:80]

    header = (
        "Plan 3..8 interactive visual teaching steps in warm Roman Hinglish as strict JSON array.\n"
        f"App: {app_clean}"
        + (f" | Title: {title_clean}" if title_clean else "")
        + (f" | URL: {url_clean}" if url_clean else "")
        + f"\nGoal: {goal_clean}\n"
        "Rules: Use ONLY listed UI elements. Each JSON object: "
        '{"element_id":int,"x":num,"y":num,"box":[w,h],"label":"<=80c","speech":"...","explain_layers":["why/analogy","tip/edge-case"],"click":bool,"wait_for_user":bool,"badge_pin":"short"}. '
        "click=true ONLY for safe navigation; NEVER click Delete/Send/Pay/Buy/Sell/Post/Publish/Submit/Logout (set click=false,wait_for_user=true).\n"
        "UI Elements:\n"
    )

    lines: list[str] = []
    used = len(header)
    for idx, el in enumerate(ui_elements[:DEFAULT_MAX_UI_ELEMENTS]):
        cx, cy = el.center
        label = el.text[:36].replace('"', "'")
        role = el.role[:12]
        line = f'{idx}:{role} "{label}" ({int(round(cx))},{int(round(cy))},{int(round(el.w))}x{int(round(el.h))})\n'
        if used + len(line) > budget:
            break
        lines.append(line)
        used += len(line)

    prompt = header + "".join(lines)
    if len(prompt) > budget:
        prompt = prompt[:budget]
    return prompt


def _extract_json_array_from_llm(raw_output: Any) -> Optional[list[dict[str, Any]]]:
    """Parse a JSON list of step dicts from raw LLM text or already-decoded Python objects."""
    if isinstance(raw_output, list):
        return [item for item in raw_output if isinstance(item, dict)]
    if isinstance(raw_output, dict):
        steps = raw_output.get("steps")
        if isinstance(steps, list):
            return [item for item in steps if isinstance(item, dict)]
        return None
    if not isinstance(raw_output, str):
        return None

    text = raw_output.strip()
    if not text:
        return None

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except Exception:
        # Try extracting first JSON array slice
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except Exception:
            return None

    if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
        parsed = parsed["steps"]
    if not isinstance(parsed, list):
        return None
    return [item for item in parsed if isinstance(item, dict)]


def _parse_and_validate_llm_steps(
    raw_steps: Sequence[dict[str, Any]],
    *,
    user_goal: str,
    app_name: str,
    tab_url: str,
    window_bounds: Optional[tuple[float, float, float, float]],
    window_id: Optional[int],
    ui_elements: Sequence[UIElementCandidate],
) -> tuple[list[GuidedStep], list[StepAnchor], int]:
    """Strictly validate LLM JSON steps, clamping coordinates and enforcing click safety."""
    steps: list[GuidedStep] = []
    anchors: list[StepAnchor] = []
    safety_overrides = 0

    for item in raw_steps[:MAX_LESSON_STEPS]:
        cand: Optional[UIElementCandidate] = None
        el_id = item.get("element_id")
        if isinstance(el_id, int) and not isinstance(el_id, bool) and 0 <= el_id < len(ui_elements):
            cand = ui_elements[el_id]
        raw_anchor_hint = _clean_ui_text(str(item.get("anchor_text") or ""))
        if raw_anchor_hint:
            hint_low = raw_anchor_hint.lower()
            if cand is None or (hint_low not in cand.text.lower() and cand.text.lower() not in hint_low):
                matched_by_text = next(
                    (el for el in ui_elements if el.text.lower() == hint_low),
                    None,
                )
                if matched_by_text is not None:
                    cand = matched_by_text

        raw_x = item.get("x")
        raw_y = item.get("y")
        if (raw_x is None or raw_y is None) and cand is not None:
            x_val, y_val = cand.center
        else:
            try:
                x_val = float(raw_x)
                y_val = float(raw_y)
            except (TypeError, ValueError):
                if cand is None:
                    continue
                x_val, y_val = cand.center
            if not (math.isfinite(x_val) and math.isfinite(y_val)):
                if cand is None:
                    continue
                x_val, y_val = cand.center

        cx, cy = _clamp_to_window_bounds(x_val, y_val, window_bounds)

        # Resolve highlight box
        box: Optional[tuple[float, float]] = None
        raw_box = item.get("box")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 2:
            try:
                bw, bh = float(raw_box[0]), float(raw_box[1])
                if math.isfinite(bw) and math.isfinite(bh) and bw > 0 and bh > 0:
                    box = (round(max(16.0, min(800.0, bw)), 2), round(max(16.0, min(600.0, bh)), 2))
            except (TypeError, ValueError):
                box = None
        if box is None and cand is not None:
            box = (round(max(16.0, min(800.0, cand.w)), 2), round(max(16.0, min(600.0, cand.h)), 2))

        speech = _clean_ui_text(str(item.get("speech") or ""))
        raw_label = _clean_ui_text(str(item.get("label") or (cand.text if cand else "")))
        if not speech and raw_label:
            speech = f"Ab '{raw_label}' par dhyan do."
        if not raw_label and speech:
            raw_label = format_concise_visual_cue("", speech, max_chars=MAX_STEP_LABEL_CHARS)
        label = format_concise_visual_cue(raw_label, speech, max_chars=MAX_STEP_LABEL_CHARS)
        if len(label) > MAX_STEP_LABEL_CHARS:
            label = label[: MAX_STEP_LABEL_CHARS - 1].rstrip() + "…"

        # Extract anchor metadata
        anchor_text = _clean_ui_text(str(item.get("anchor_text") or (cand.text if cand else raw_label)))
        dom_selector = str(item.get("dom_selector") or (cand.dom_selector if cand else "")).strip()
        badge_pin_text = _clean_ui_text(str(item.get("badge_pin") or item.get("badge_pin_text") or anchor_text or label))

        # Safety denylist enforcement (NEVER auto-click destructive/send/pay/buy/post/logout)
        want_click = bool(item.get("click", False))
        wait_for_user = bool(item.get("wait_for_user", False))

        cand_role = (cand.role if cand else "").lower()
        unsafe = is_unsafe_click_target(
            label,
            anchor_text,
            badge_pin_text,
            cand.text if cand else "",
            dom_selector,
        ) or _point_hits_unsafe_candidate(cx, cy, ui_elements, pad_px=8.0)
        if unsafe:
            if want_click:
                safety_overrides += 1
            want_click = False
            wait_for_user = True
        elif cand_role in _INPUT_ROLES:
            if want_click:
                safety_overrides += 1
            want_click = False
            wait_for_user = True
        elif wait_for_user and want_click:
            want_click = False

        raw_layers = item.get("explain_layers")
        layer_list = raw_layers if isinstance(raw_layers, list) else []
        explain_layers = _ensure_two_explain_layers(
            layer_list,
            element_label=anchor_text or label,
            goal=user_goal,
            wait_for_user=wait_for_user,
        )

        step_num = len(steps) + 1
        rel_x, rel_y, rel_w, rel_h = _compute_rel_coords(cx, cy, box, window_bounds)
        ax_role = cand.role if (cand and cand.role.startswith("AX")) else ""
        ax_title = cand.text if (cand and cand.role.startswith("AX")) else ""

        step_anchor = StepAnchor(
            wid=window_id,
            app=app_name,
            tab_url=tab_url,
            rel_x=rel_x,
            rel_y=rel_y,
            rel_w=rel_w,
            rel_h=rel_h,
            dom_selector=dom_selector,
            ax_role=ax_role,
            ax_title=ax_title,
            anchor_text=anchor_text,
        )

        step = GuidedStep(
            id=f"universal_step_{step_num}",
            x=cx,
            y=cy,
            badge=UNIVERSAL_TEACH_BADGE if app_name else DEFAULT_BADGE,
            label=label,
            speech=speech,
            click=want_click,
            wait_for_user=wait_for_user,
            explain_layers=explain_layers,
            box=box,
            anchor=step_anchor.to_dict(),
            annotations=[
                _make_badge_pin(cx, cy, step_num, badge_pin_text, wait_for_user=wait_for_user)
            ],
        )
        _attach_anchor(step, step_anchor)
        steps.append(step)
        anchors.append(step_anchor)

    return steps, anchors, safety_overrides


def _score_candidate_for_goal(
    cand: UIElementCandidate,
    primary_keywords: Sequence[str],
    synonyms: set[str],
) -> float:
    """Score a UI element against extracted goal keywords & Hinglish/English synonyms."""
    text_low = cand.text.lower()
    sel_low = cand.dom_selector.lower()
    tokens = set(re.findall(r"[a-z0-9+]+", text_low))
    if "+" in cand.text:
        tokens.add("+")

    score = 0.0
    matched_primary = 0
    for kw in primary_keywords:
        if kw == text_low:
            score += 11.0
            matched_primary += 1
        elif kw in tokens:
            score += 7.5
            matched_primary += 1
        elif len(kw) >= 3 and kw in text_low:
            score += 5.5
            matched_primary += 1
        elif len(kw) >= 3 and sel_low and kw in sel_low:
            score += 3.5
            matched_primary += 1
        elif len(kw) >= 4:
            best_sim = max(
                (SequenceMatcher(None, kw, t).ratio() for t in tokens if len(t) >= 3),
                default=0.0,
            )
            if best_sim >= 0.76:
                score += 3.0
                matched_primary += 1

    matched_syn = 0
    for syn in synonyms:
        if syn == text_low:
            score += 5.5
            matched_syn += 1
        elif syn in tokens:
            score += 4.0
            matched_syn += 1
        elif len(syn) >= 3 and syn in text_low:
            score += 3.0
            matched_syn += 1

    if matched_primary == 0 and matched_syn == 0:
        return 0.0

    # Reward multi-keyword alignment & interactive roles
    if matched_primary >= 2:
        score += 2.5
    if cand.role.strip().lower() in _INTERACTIVE_ROLES:
        score += 1.5
    score += float(_SOURCE_PRIORITY.get(cand.source, 1)) * 0.3
    return round(score, 3)


def _classify_workflow_phase(cand: UIElementCandidate) -> int:
    """Order matched UI targets naturally: 0=Navigate/Section -> 1=Create/Add -> 2=Input/Final Action."""
    text_low = cand.text.lower()
    role_low = cand.role.strip().lower()
    if is_unsafe_click_target(cand.text, cand.dom_selector) or role_low in _INPUT_ROLES:
        return 2
    if any(tok in text_low for tok in _ACTION_PHASE_TOKENS):
        return 1
    if role_low in _NAV_ROLES:
        return 0
    return 0


def _plan_deterministic_lesson(
    *,
    user_goal: str,
    app_name: str,
    window_title: str,
    tab_url: str,
    window_bounds: Optional[tuple[float, float, float, float]],
    window_id: Optional[int],
    ui_elements: Sequence[UIElementCandidate],
) -> UniversalLessonPlan:
    """Zero-latency deterministic walkthrough grounded strictly to visible UI elements."""
    primary_kws, synonyms = _extract_goal_keywords(user_goal, app_name=app_name)

    scored: list[tuple[float, UIElementCandidate]] = []
    for cand in ui_elements:
        sc = _score_candidate_for_goal(cand, primary_kws, synonyms)
        if sc >= 3.0:
            scored.append((sc, cand))

    scored.sort(key=lambda pair: (pair[0], _visual_prominence_score(pair[1])), reverse=True)
    selected_pairs = scored[: min(6, MAX_LESSON_STEPS)]

    if not selected_pairs:
        # Honest fallback: target element is not currently visible on screen
        if window_bounds is not None and len(window_bounds) == 4:
            wx, wy, ww, wh = (float(v) for v in window_bounds)
            fx, fy = _clamp_to_window_bounds(wx + ww * 0.5, wy + min(180.0, wh * 0.25), window_bounds)
        else:
            fx, fy = (640.0, 220.0)

        app_label = _clean_ui_text(app_name) or "is app/website"
        hint_kw = ", ".join(primary_kws[:3]) if primary_kws else "required option"
        label = format_concise_visual_cue(
            f"'{hint_kw}' abhi visible nahi hai — pehle section kholo",
            "",
            max_chars=MAX_STEP_LABEL_CHARS,
        )
        speech = (
            f"Abhi {app_label} par '{hint_kw}' wala option screen par visible nahi hai. "
            "Pehle sahi page ya menu khol lo, phir mujhe dubara bolo — main step-by-step pointer se guide karungi!"
        )
        rel_x, rel_y, rel_w, rel_h = _compute_rel_coords(fx, fy, (260.0, 64.0), window_bounds)
        anchor = StepAnchor(
            wid=window_id,
            app=app_name,
            tab_url=tab_url,
            rel_x=rel_x,
            rel_y=rel_y,
            rel_w=rel_w,
            rel_h=rel_h,
            anchor_text=window_title or app_name or hint_kw,
        )
        step = GuidedStep(
            id="universal_step_1",
            x=fx,
            y=fy,
            badge=UNIVERSAL_TEACH_BADGE,
            label=label,
            speech=speech,
            click=False,
            wait_for_user=True,
            explain_layers=[
                "Perla sirf screen par dikhne wale real buttons par point karti hai — bina dekhe guess nahi karti.",
                "Tip: Required app/tab front me laakar ya sidebar khol kar dobara try karo.",
            ],
            box=(260.0, 64.0),
            anchor=anchor.to_dict(),
            annotations=[_make_badge_pin(fx, fy, 1, "Open target view", wait_for_user=True)],
        )
        _attach_anchor(step, anchor)
        return UniversalLessonPlan(
            goal=user_goal,
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
            steps=[step],
            planner_mode="not_visible_fallback",
            privacy_allowed=True,
            discovered_elements_count=len(ui_elements),
            step_anchors=[anchor],
        )

    # Order logically: navigation/section tabs -> add/create triggers -> inputs & final actions
    selected_cands = [
        cand
        for _sc, cand in sorted(
            selected_pairs,
            key=lambda pair: (_classify_workflow_phase(pair[1]), -pair[0]),
        )
    ]

    steps: list[GuidedStep] = []
    anchors: list[StepAnchor] = []
    total = len(selected_cands)

    for idx, cand in enumerate(selected_cands, start=1):
        cx, cy = _clamp_to_window_bounds(*cand.center, window_bounds)
        box = (
            round(max(16.0, min(800.0, cand.w)), 2),
            round(max(16.0, min(600.0, cand.h)), 2),
        )
        phase = _classify_workflow_phase(cand)
        unsafe = is_unsafe_click_target(cand.text, cand.dom_selector)
        is_input = cand.role.strip().lower() in _INPUT_ROLES
        is_last = idx == total

        if unsafe or is_input:
            want_click = False
            wait_for_user = True
        elif phase == 0 and not is_last:
            want_click = True
            wait_for_user = False
        elif phase == 1 and not is_last:
            want_click = True
            wait_for_user = False
        else:
            # Final action or single-step highlight: let user click/complete safely
            want_click = False
            wait_for_user = True

        if unsafe:
            label_raw = f"Step {idx}: '{cand.text}' aap khud click karo"
            speech = (
                f"Step {idx}: Jab aap ready ho, tab '{cand.text}' par khud click karo. "
                "Safety ke liye main final send, post, ya submit button auto-click nahi karti."
            )
        elif is_input:
            label_raw = f"Step {idx}: '{cand.text}' me details likho"
            speech = (
                f"Step {idx}: Ab '{cand.text}' box par click karke apna text ya details enter karo. "
                "Complete hone ke baad Next dabao."
            )
        elif want_click:
            label_raw = f"Step {idx}: '{cand.text}' open karo"
            speech = (
                f"Step {idx}: Pehle '{cand.text}' par chalte hain — main ise safely open kar rahi hoon "
                "taaki agla option dikh sake."
            )
        else:
            label_raw = f"Step {idx}: '{cand.text}' choose karo"
            speech = (
                f"Step {idx}: Ab '{cand.text}' par click karo aur apna content ya option select karo. "
                "Is step par main wait kar rahi hoon."
            )

        label = format_concise_visual_cue(label_raw, speech, max_chars=MAX_STEP_LABEL_CHARS)
        if len(label) > MAX_STEP_LABEL_CHARS:
            label = label[: MAX_STEP_LABEL_CHARS - 1].rstrip() + "…"

        explain_layers = _ensure_two_explain_layers(
            [],
            element_label=cand.text,
            goal=user_goal,
            wait_for_user=wait_for_user,
        )

        rel_x, rel_y, rel_w, rel_h = _compute_rel_coords(cx, cy, box, window_bounds)
        ax_role = cand.role if cand.role.startswith("AX") else ""
        ax_title = cand.text if cand.role.startswith("AX") else ""

        anchor = StepAnchor(
            wid=window_id,
            app=app_name,
            tab_url=tab_url,
            rel_x=rel_x,
            rel_y=rel_y,
            rel_w=rel_w,
            rel_h=rel_h,
            dom_selector=cand.dom_selector,
            ax_role=ax_role,
            ax_title=ax_title,
            anchor_text=cand.text,
        )

        step = GuidedStep(
            id=f"universal_step_{idx}",
            x=cx,
            y=cy,
            badge=UNIVERSAL_TEACH_BADGE,
            label=label,
            speech=speech,
            click=want_click,
            wait_for_user=wait_for_user,
            explain_layers=explain_layers,
            box=box,
            anchor=anchor.to_dict(),
            annotations=[_make_badge_pin(cx, cy, idx, cand.text, wait_for_user=wait_for_user)],
        )
        _attach_anchor(step, anchor)
        steps.append(step)
        anchors.append(anchor)

    return UniversalLessonPlan(
        goal=user_goal,
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
        steps=steps,
        planner_mode="deterministic",
        privacy_allowed=True,
        discovered_elements_count=len(ui_elements),
        step_anchors=anchors,
    )


def plan_universal_lesson(
    user_goal: str,
    app_name: str = "",
    window_title: str = "",
    tab_url: str = "",
    window_bounds: Optional[tuple[float, float, float, float]] = None,
    ui_elements: Optional[Sequence[UIElementCandidate]] = None,
    llm_plan_fn: Optional[Callable[[str], Any]] = None,
    *,
    window_id: Optional[int] = None,
) -> UniversalLessonPlan:
    """Build a site-agnostic, privacy-safe, self-healing interactive visual lesson plan.

    Flow:
    1. Privacy Gate (`check_explicit_teaching_privacy`): strictly blocks password managers,
       banking, OTP, checkout, payment, login, and incognito screens; allows everyday learning
       apps (WhatsApp, Chrome, Safari, VS Code, Colab, AWS, GitHub, Screener, etc.).
    2. Deduplicate & sanitize `ui_elements` (stripping long private chat text / PII).
    3. Primary Path (`llm_plan_fn` provided): builds a compact `<= 1,500`-char prompt, parses
       and validates the structured JSON steps, clamps coordinates inside `window_bounds`,
       attaches `badge_pin` + `StepAnchor`, and enforces `_UNSAFE_CLICK_WORDS` safety!
    4. Zero-Latency Deterministic Fallback (when `llm_plan_fn` is `None` or fails): scores
       real discovered UI elements against goal keywords + Hinglish/English synonyms and
       produces a grounded `GuidedStep` walkthrough (or honest "not visible yet" step).
    """
    decision = check_explicit_teaching_privacy(
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
    )
    if not decision.allowed:
        return UniversalLessonPlan(
            goal=user_goal,
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
            steps=[],
            planner_mode="privacy_blocked",
            privacy_allowed=False,
            privacy_reason=decision.reason,
        )

    cleaned_elements = deduplicate_and_rank_ui_elements(
        ui_elements or [],
        max_elements=DEFAULT_MAX_UI_ELEMENTS,
    )

    prompt_preview = ""
    if llm_plan_fn is not None and cleaned_elements:
        prompt_preview = build_universal_lesson_prompt(
            user_goal=user_goal,
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
            ui_elements=cleaned_elements,
            max_chars=MAX_PROMPT_CHARS,
        )
        try:
            raw_llm = llm_plan_fn(prompt_preview)
            raw_steps = _extract_json_array_from_llm(raw_llm)
            if raw_steps:
                validated_steps, step_anchors, overrides = _parse_and_validate_llm_steps(
                    raw_steps,
                    user_goal=user_goal,
                    app_name=app_name,
                    tab_url=tab_url,
                    window_bounds=window_bounds,
                    window_id=window_id,
                    ui_elements=cleaned_elements,
                )
                if validated_steps:
                    return UniversalLessonPlan(
                        goal=user_goal,
                        app_name=app_name,
                        window_title=window_title,
                        tab_url=tab_url,
                        steps=validated_steps,
                        planner_mode="llm",
                        privacy_allowed=True,
                        prompt_preview=prompt_preview,
                        discovered_elements_count=len(cleaned_elements),
                        safety_overrides=overrides,
                        step_anchors=step_anchors,
                    )
        except Exception as exc:
            logger.debug("LLM lesson planner failed, falling back to deterministic planner: %s", exc)

    plan = _plan_deterministic_lesson(
        user_goal=user_goal,
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
        window_bounds=window_bounds,
        window_id=window_id,
        ui_elements=cleaned_elements,
    )
    plan.prompt_preview = prompt_preview
    return plan


__all__ = [
    "DEFAULT_MAX_UI_ELEMENTS",
    "MAX_PROMPT_CHARS",
    "MAX_STEP_LABEL_CHARS",
    "MAX_UI_ELEMENT_TEXT_CHARS",
    "UIElementCandidate",
    "UNIVERSAL_TEACH_BADGE",
    "UniversalLessonPlan",
    "_UNSAFE_CLICK_WORDS",
    "build_universal_lesson_prompt",
    "check_explicit_teaching_privacy",
    "deduplicate_and_rank_ui_elements",
    "discover_live_ui_elements",
    "is_unsafe_click_target",
    "is_visual_teaching_request",
    "plan_universal_lesson",
]
