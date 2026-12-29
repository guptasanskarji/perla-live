"""Deterministic cross-platform unit tests for Universal Site-Agnostic Visual Lesson Planner."""

from __future__ import annotations

import json

import pytest

from perla.ui.anchor_tracker import StepAnchor
from perla.ui.guided_tour import GuidedStep
from perla.ui.universal_teacher import (
    _UNSAFE_CLICK_WORDS,
    DEFAULT_MAX_UI_ELEMENTS,
    MAX_PROMPT_CHARS,
    MAX_STEP_LABEL_CHARS,
    UIElementCandidate,
    UniversalLessonPlan,
    build_universal_lesson_prompt,
    check_explicit_teaching_privacy,
    discover_live_ui_elements,
    is_unsafe_click_target,
    is_visual_teaching_request,
    plan_universal_lesson,
)

# ---------------------------------------------------------------------------
# 1. Intent Detection Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "WhatsApp pe status kaise lagate hain sikhao",
        "how do I add status on whatsapp",
        "is website pe X kaise karein",
        "mujhe pointer se samjhao",
        "teach me step by step on screen",
        "yahan kaise click karein",
        "walk me through this page",
        "is app me X kaise karte hain sikhao",
        "screener pe stock kharidna sikhao",
        "colab me secret kaise add karein dikhao",
        "aws me bucket kaise banaye sikhao",
        "how to install extension in vscode",
        "github pe pull request kaise create karein dikhao",
        "show me how to add status on whatsapp",
        "guide me on this website",
    ],
)
def test_is_visual_teaching_request_positives(query: str) -> None:
    assert is_visual_teaching_request(query) is True, f"Expected True for: {query!r}"


@pytest.mark.parametrize(
    "query",
    [
        "what is a Python decorator?",
        "fix bug in auth.py",
        "git status check karo",
        "write a python function to reverse a list",
        "explain the concept of binary search",
        "pytest -q tests/test_context.py",
        "refactor user_service.py",
        "hello Perla, how are you?",
        "what is the capital of India?",
        "how to write a decorator in python",
        "",
        "   ",
    ],
)
def test_is_visual_teaching_request_negatives(query: str) -> None:
    assert is_visual_teaching_request(query) is False, f"Expected False for: {query!r}"


# ---------------------------------------------------------------------------
# 2. Privacy-First Explicit Teaching Gate Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "app_name, window_title, tab_url",
    [
        ("Google Chrome", "WhatsApp", "https://web.whatsapp.com/"),
        ("WhatsApp", "WhatsApp", ""),
        ("Telegram", "Telegram Desktop", ""),
        ("Safari", "Screener - TCS", "https://www.screener.in/company/TCS/"),
        ("Visual Studio Code", "universal_teacher.py — perla-live", ""),
        ("Google Chrome", "Demo.ipynb - Colab", "https://colab.research.google.com/drive/abc"),
        ("Google Chrome", "AWS Management Console", "https://console.aws.amazon.com/s3/home"),
        ("Google Chrome", "GitHub Pull Requests", "https://github.com/org/repo/pulls"),
        ("Google Chrome", "Kite - Zerodha", "https://kite.zerodha.com/dashboard"),
        ("Microsoft Excel", "Budget.xlsx", ""),
        ("System Settings", "Display", ""),
    ],
)
def test_explicit_teaching_privacy_allows_everyday_apps(
    app_name: str,
    window_title: str,
    tab_url: str,
) -> None:
    decision = check_explicit_teaching_privacy(
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
    )
    assert decision.allowed is True, f"Should allow {app_name} / {window_title} / {tab_url}"


@pytest.mark.parametrize(
    "app_name, window_title, tab_url",
    [
        ("1Password", "1Password Vault", ""),
        ("Keychain Access", "login — Keychain Access", ""),
        ("Bitwarden", "Bitwarden", ""),
        ("Passwords", "Passwords", ""),
        ("Google Chrome", "HDFC NetBanking", "https://netbanking.hdfcbank.com/netbanking/"),
        ("Google Chrome", "Enter OTP to continue", "https://example.com/verify"),
        ("Google Chrome", "Verify Code", "https://example.com/otp"),
        ("Safari", "Checkout - Payment", "https://shop.example.com/checkout"),
        ("Google Chrome", "Sign In - Account", "https://example.com/login"),
        ("Google Chrome", "Private Browsing - Incognito", "https://example.com/"),
    ],
)
def test_explicit_teaching_privacy_blocks_sensitive_screens(
    app_name: str,
    window_title: str,
    tab_url: str,
) -> None:
    decision = check_explicit_teaching_privacy(
        app_name=app_name,
        window_title=window_title,
        tab_url=tab_url,
    )
    assert decision.allowed is False, f"Should block {app_name} / {window_title} / {tab_url}"
    assert decision.reason


# ---------------------------------------------------------------------------
# 3. Live Universal UI Element Discovery & Privacy Scrubbing Tests
# ---------------------------------------------------------------------------

def test_discover_live_ui_elements_blocks_before_calling_sources() -> None:
    called = {"dom": False, "ax": False, "ocr": False}

    def dom_fn(_app, _bounds):
        called["dom"] = True
        return []

    def ax_fn(_app, _bounds):
        called["ax"] = True
        return []

    def ocr_fn(_bounds, _wid):
        called["ocr"] = True
        return []

    res = discover_live_ui_elements(
        app_name="1Password",
        window_title="1Password Vault",
        dom_discover_fn=dom_fn,
        ax_discover_fn=ax_fn,
        ocr_discover_fn=ocr_fn,
    )
    assert res == []
    assert called == {"dom": False, "ax": False, "ocr": False}


def test_discover_live_ui_elements_merges_dedups_scrubs_and_caps() -> None:
    dom_items = [
        UIElementCandidate(
            text="Status",
            role="tab",
            x=18,
            y=140,
            w=44,
            h=44,
            source="dom",
            confidence=0.99,
            dom_selector='button[aria-label="Status"]',
        ),
        # Long private chat message (>80 chars) MUST be scrubbed!
        UIElementCandidate(
            text="Hey bro this is a super private WhatsApp message body that is definitely longer than eighty characters long",
            role="text",
            x=400,
            y=300,
            w=320,
            h=40,
            source="dom",
            confidence=0.95,
        ),
        # OTP / phone / email PII MUST be scrubbed!
        UIElementCandidate(text="Your OTP is 482910", role="text", x=410, y=350, w=180, h=24, source="dom"),
        UIElementCandidate(text="+91 98765 43210", role="text", x=410, y=380, w=160, h=24, source="dom"),
        UIElementCandidate(text="user@example.com", role="text", x=410, y=410, w=160, h=24, source="dom"),
    ]
    ax_items = [
        # Overlapping duplicate of Status (DOM should win & keep dom_selector)
        UIElementCandidate(text="Status", role="AXButton", x=20, y=141, w=42, h=42, source="ax", confidence=0.90),
        UIElementCandidate(text="Add status", role="AXButton", x=96, y=190, w=140, h=40, source="ax", confidence=0.92),
    ]
    ocr_items = [
        # Another overlapping duplicate of Status
        UIElementCandidate(text="Status", role="ocr_text", x=19, y=142, w=40, h=40, source="ocr", confidence=0.80),
    ] + [
        # 50 extra non-overlapping OCR elements to verify top-40 cap
        UIElementCandidate(
            text=f"Item {i}",
            role="ocr_text",
            x=200 + (i % 5) * 180,
            y=200 + (i // 5) * 60,
            w=90,
            h=30,
            source="ocr",
            confidence=0.85,
        )
        for i in range(50)
    ]

    merged = discover_live_ui_elements(
        app_name="Google Chrome",
        window_title="WhatsApp",
        tab_url="https://web.whatsapp.com",
        window_bounds=(0, 0, 1440, 900),
        dom_discover_fn=lambda _a, _b: dom_items,
        ax_discover_fn=lambda _a, _b: ax_items,
        ocr_discover_fn=lambda _b, _w: ocr_items,
    )

    assert len(merged) == DEFAULT_MAX_UI_ELEMENTS
    texts = [el.text for el in merged]
    assert texts.count("Status") == 1
    assert "Add status" in texts
    # Verify DOM source & selector won over AX/OCR duplicate
    status_el = next(el for el in merged if el.text == "Status")
    assert status_el.source == "dom"
    assert status_el.dom_selector == 'button[aria-label="Status"]'
    # Verify private chat body & PII were stripped
    assert not any("private WhatsApp message" in t for t in texts)
    assert not any("482910" in t for t in texts)
    assert not any("98765" in t for t in texts)
    assert not any("user@example.com" in t for t in texts)


# ---------------------------------------------------------------------------
# 4. Realistic WhatsApp Web "How to add Status" — Deterministic + LLM + Safety
# ---------------------------------------------------------------------------

def _whatsapp_web_ui_elements() -> list[UIElementCandidate]:
    return [
        UIElementCandidate(
            text="Chats",
            role="tab",
            x=16,
            y=90,
            w=44,
            h=44,
            source="dom",
            confidence=0.99,
            dom_selector='button[aria-label="Chats"]',
        ),
        UIElementCandidate(
            text="Status",
            role="tab",
            x=16,
            y=150,
            w=44,
            h=44,
            source="dom",
            confidence=0.99,
            dom_selector='button[aria-label="Status"]',
        ),
        UIElementCandidate(
            text="Channels",
            role="tab",
            x=16,
            y=210,
            w=44,
            h=44,
            source="dom",
            confidence=0.98,
            dom_selector='button[aria-label="Channels"]',
        ),
        UIElementCandidate(
            text="Add status",
            role="button",
            x=92,
            y=180,
            w=180,
            h=48,
            source="dom",
            confidence=0.98,
            dom_selector='button[aria-label="Add status"]',
        ),
        UIElementCandidate(
            text="Type a status",
            role="input",
            x=420,
            y=410,
            w=460,
            h=52,
            source="dom",
            confidence=0.97,
            dom_selector='div[aria-label="Type a status"]',
        ),
        UIElementCandidate(
            text="Post Status",
            role="button",
            x=860,
            y=640,
            w=110,
            h=44,
            source="dom",
            confidence=0.99,
            dom_selector='button[aria-label="Post Status"]',
        ),
        UIElementCandidate(
            text="Settings",
            role="button",
            x=16,
            y=820,
            w=44,
            h=44,
            source="dom",
            confidence=0.98,
            dom_selector='button[aria-label="Settings"]',
        ),
    ]


def test_plan_universal_lesson_whatsapp_deterministic() -> None:
    bounds = (0.0, 0.0, 1440.0, 900.0)
    plan = plan_universal_lesson(
        user_goal="WhatsApp pe status kaise lagate hain sikhao",
        app_name="Google Chrome",
        window_title="WhatsApp",
        tab_url="https://web.whatsapp.com",
        window_bounds=bounds,
        ui_elements=_whatsapp_web_ui_elements(),
        llm_plan_fn=None,
    )

    assert isinstance(plan, UniversalLessonPlan)
    assert plan.privacy_allowed is True
    assert plan.planner_mode == "deterministic"
    assert len(plan.steps) >= 2

    # Step 1 should point to real Status tab center (16 + 22 = 38, 150 + 22 = 172)
    step1 = plan.steps[0]
    assert isinstance(step1, GuidedStep)
    assert step1.x == pytest.approx(38.0)
    assert step1.y == pytest.approx(172.0)
    assert step1.click is True  # Safe navigation click
    assert step1.wait_for_user is False
    assert len(step1.explain_layers) == 2
    assert len(step1.label) <= MAX_STEP_LABEL_CHARS
    assert step1.annotations and step1.annotations[0]["type"] == "badge_pin"
    assert step1.annotations[0]["number"] == 1
    assert step1.anchor is not None
    anchor1 = StepAnchor.from_dict(step1.anchor)
    assert anchor1 is not None
    assert anchor1.app == "Google Chrome"
    assert anchor1.tab_url == "https://web.whatsapp.com"
    assert anchor1.dom_selector == 'button[aria-label="Status"]'
    assert anchor1.anchor_text == "Status"
    assert anchor1.rel_x is not None and anchor1.rel_y is not None

    # Step 2 should point to Add status center (92 + 90 = 182, 180 + 24 = 204)
    step2 = plan.steps[1]
    assert step2.x == pytest.approx(182.0)
    assert step2.y == pytest.approx(204.0)
    assert step2.annotations[0]["number"] == 2
    assert len(step2.explain_layers) == 2

    # Any "Post Status" or "Type a status" step MUST NEVER auto-click!
    for st in plan.steps:
        if st.anchor and st.anchor.get("anchor_text") in ("Post Status", "Type a status"):
            assert st.click is False
            assert st.wait_for_user is True


def test_plan_universal_lesson_whatsapp_llm_and_safety_denylist() -> None:
    bounds = (100.0, 50.0, 1280.0, 800.0)
    elements = _whatsapp_web_ui_elements() + [
        UIElementCandidate(text="Send", role="button", x=900, y=680, w=80, h=44, source="dom", dom_selector='button[aria-label="Send"]'),
        UIElementCandidate(text="Delete", role="button", x=990, y=680, w=80, h=44, source="dom", dom_selector='button[aria-label="Delete"]'),
        UIElementCandidate(text="Buy", role="button", x=1080, y=680, w=80, h=44, source="dom", dom_selector='button[aria-label="Buy"]'),
    ]

    captured_prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        captured_prompts.append(prompt)
        # Deliberately include click=True on unsafe actions ("Send", "Post Status", "Buy", "Delete")
        # and an out-of-bounds coordinate to verify strict clamping & safety overrides!
        payload = [
            {
                "element_id": 1,
                "x": 38,
                "y": 172,
                "box": [44, 44],
                "label": "Status tab kholo",
                "speech": "Pehle left bar me Status icon par click karo.",
                "explain_layers": [
                    "Status tab aapke 24-hour updates ka home hai.",
                    "Tip: Yahan aap doston ke statuses bhi dekh sakte ho.",
                ],
                "click": True,
                "wait_for_user": False,
                "badge_pin": "Status tab",
                "anchor_text": "Status",
                "dom_selector": 'button[aria-label="Status"]',
            },
            {
                "element_id": 3,
                "x": 182,
                "y": 204,
                "box": [180, 48],
                "label": "Add status par click karo",
                "speech": "Ab Add status button se photo ya text status start karo.",
                "explain_layers": [
                    "Yahan se Text ya Photos & Videos dono choose kar sakte ho.",
                    "Tip: Privacy setting se decide karo kaun dekh sakta hai.",
                ],
                "click": True,
                "wait_for_user": False,
                "badge_pin": "Add status",
                "anchor_text": "Add status",
                "dom_selector": 'button[aria-label="Add status"]',
            },
            {
                "x": 900,
                "y": 660,
                "box": [110, 44],
                "label": "Post Status button",
                "speech": "Ready hone par Post Status dabao.",
                "explain_layers": ["Yeh aapka status live publish kar dega."],
                "click": True,  # UNSAFE! Must be forced False + wait_for_user=True
                "wait_for_user": False,
                "badge_pin": "Post Status",
                "anchor_text": "Post Status",
                "dom_selector": 'button[aria-label="Post Status"]',
            },
            {
                "x": 940,
                "y": 702,
                "box": [80, 44],
                "label": "Send button",
                "speech": "Send par click karo.",
                "click": True,  # UNSAFE!
                "wait_for_user": False,
                "anchor_text": "Send",
            },
            {
                "x": 9999,  # Out-of-bounds -> must clamp inside window_bounds!
                "y": -500,
                "box": [80, 44],
                "label": "Buy now",
                "speech": "Buy option yahan hai.",
                "click": True,  # UNSAFE!
                "wait_for_user": False,
                "anchor_text": "Buy",
            },
            {
                "x": 1030,
                "y": 702,
                "box": [80, 44],
                "label": "Delete old status",
                "speech": "Delete option yahan hai.",
                "click": True,  # UNSAFE!
                "wait_for_user": False,
                "anchor_text": "Delete",
            },
        ]
        return f"```json\n{json.dumps(payload)}\n```"

    plan = plan_universal_lesson(
        user_goal="how do I add status on whatsapp",
        app_name="Google Chrome",
        window_title="WhatsApp",
        tab_url="https://web.whatsapp.com",
        window_bounds=bounds,
        ui_elements=elements,
        llm_plan_fn=fake_llm,
        window_id=4242,
    )

    assert plan.planner_mode == "llm"
    assert len(captured_prompts) == 1
    assert len(captured_prompts[0]) <= MAX_PROMPT_CHARS
    assert len(plan.steps) == 6
    assert plan.safety_overrides == 4

    # Step 1 & 2: safe navigation clicks allowed
    assert plan.steps[0].click is True
    assert plan.steps[0].wait_for_user is False
    assert plan.steps[1].click is True

    # Steps 3..6: ALL unsafe buttons ("Post Status", "Send", "Buy", "Delete") MUST be click=False, wait_for_user=True
    for idx in (2, 3, 4, 5):
        st = plan.steps[idx]
        assert st.click is False, f"Step {idx + 1} ({st.label}) should NEVER auto-click!"
        assert st.wait_for_user is True, f"Step {idx + 1} ({st.label}) MUST wait_for_user!"
        assert len(st.explain_layers) == 2
        assert st.annotations[0]["type"] == "badge_pin"
        assert st.annotations[0]["number"] == idx + 1

    # Verify coordinate clamping inside window_bounds=(100, 50, 1280, 800)
    wx, wy, ww, wh = bounds
    for st in plan.steps:
        assert wx <= st.x <= wx + ww
        assert wy <= st.y <= wy + wh
        assert st.anchor is not None
        assert st.anchor["wid"] == 4242
        assert 0.0 <= st.anchor["rel_x"] <= 1.0
        assert 0.0 <= st.anchor["rel_y"] <= 1.0


def test_unsafe_click_word_boundaries() -> None:
    for word in _UNSAFE_CLICK_WORDS:
        assert is_unsafe_click_target(f"Click {word} now") is True
    # Safe words containing substrings like "pay" inside "display" must NOT false-positive
    assert is_unsafe_click_target("Display Settings") is False
    assert is_unsafe_click_target("Status", "Updates", "Add status") is False


def test_llm_failure_falls_back_cleanly_to_deterministic() -> None:
    def broken_llm(_prompt: str) -> str:
        raise RuntimeError("LLM network timeout")

    plan = plan_universal_lesson(
        user_goal="how do I add status on whatsapp",
        app_name="Google Chrome",
        window_title="WhatsApp",
        tab_url="https://web.whatsapp.com",
        window_bounds=(0, 0, 1440, 900),
        ui_elements=_whatsapp_web_ui_elements(),
        llm_plan_fn=broken_llm,
    )
    assert plan.planner_mode == "deterministic"
    assert len(plan.steps) >= 2


def test_plan_universal_lesson_privacy_blocked_never_calls_llm() -> None:
    called = False

    def spy_llm(_prompt: str) -> str:
        nonlocal called
        called = True
        return "[]"

    plan = plan_universal_lesson(
        user_goal="how do I transfer money",
        app_name="Google Chrome",
        window_title="HDFC NetBanking",
        tab_url="https://netbanking.hdfcbank.com/transfer",
        window_bounds=(0, 0, 1440, 900),
        ui_elements=[UIElementCandidate(text="Transfer", role="button", x=100, y=100, w=80, h=30, source="dom")],
        llm_plan_fn=spy_llm,
    )
    assert plan.privacy_allowed is False
    assert plan.planner_mode == "privacy_blocked"
    assert plan.steps == []
    assert plan.privacy_reason
    assert called is False


def test_plan_universal_lesson_not_visible_honest_fallback() -> None:
    plan = plan_universal_lesson(
        user_goal="how do I export invoice pdf on this website",
        app_name="Google Chrome",
        window_title="Dashboard",
        tab_url="https://app.example.com/home",
        window_bounds=(0, 0, 1280, 720),
        ui_elements=[
            UIElementCandidate(text="Home", role="tab", x=20, y=40, w=80, h=32, source="dom"),
            UIElementCandidate(text="Notifications", role="button", x=1180, y=40, w=40, h=32, source="dom"),
        ],
        llm_plan_fn=None,
    )
    assert plan.planner_mode == "not_visible_fallback"
    assert len(plan.steps) == 1
    assert plan.steps[0].click is False
    assert plan.steps[0].wait_for_user is True
    assert "visible nahi" in plan.steps[0].speech.lower()


# ---------------------------------------------------------------------------
# 5. 100% Site-Agnostic Verification (VS Code, Colab, Screener, Generic Web App)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "goal, app_name, title, url, ui_elements, expected_anchor_text",
    [
        (
            "how to install extension in vscode",
            "Visual Studio Code",
            "perla-live — Visual Studio Code",
            "",
            [
                UIElementCandidate(text="Explorer", role="AXButton", x=8, y=80, w=44, h=44, source="ax"),
                UIElementCandidate(text="Extensions", role="AXButton", x=8, y=240, w=44, h=44, source="ax"),
                UIElementCandidate(text="Search Extensions in Marketplace", role="AXTextField", x=70, y=90, w=240, h=30, source="ax"),
            ],
            "Extensions",
        ),
        (
            "colab me secret kaise add karein dikhao",
            "Google Chrome",
            "Training.ipynb - Colab",
            "https://colab.research.google.com/drive/xyz",
            [
                UIElementCandidate(text="Files", role="button", x=12, y=200, w=36, h=36, source="dom", dom_selector='button[aria-label="Files"]'),
                UIElementCandidate(text="Secrets", role="tab", x=12, y=260, w=36, h=36, source="dom", dom_selector='button[aria-label="Secrets"]'),
                UIElementCandidate(text="Add new secret", role="button", x=80, y=310, w=160, h=36, source="dom", dom_selector='button[aria-label="Add new secret"]'),
            ],
            "Secrets",
        ),
        (
            "screener pe chart aur ratios kaise dekhein sikhao",
            "Google Chrome",
            "TCS - Screener",
            "https://www.screener.in/company/TCS/",
            [
                UIElementCandidate(text="Chart", role="tab", x=220, y=140, w=90, h=36, source="dom", dom_selector='a[href="#chart"]'),
                UIElementCandidate(text="Ratios", role="tab", x=330, y=140, w=90, h=36, source="dom", dom_selector='a[href="#ratios"]'),
                UIElementCandidate(text="Peers", role="tab", x=440, y=140, w=90, h=36, source="dom", dom_selector='a[href="#peers"]'),
            ],
            "Chart",
        ),
        (
            "is website pe settings kaise export karein",
            "Safari",
            "Acme Workspace",
            "https://workspace.acme.example/project",
            [
                UIElementCandidate(text="Preferences", role="tab", x=40, y=120, w=110, h=36, source="dom", dom_selector="#prefs-tab"),
                UIElementCandidate(text="Export JSON", role="button", x=300, y=220, w=130, h=38, source="dom", dom_selector="#export-btn"),
            ],
            "Preferences",
        ),
    ],
)
def test_site_agnostic_lessons_across_diverse_apps(
    goal: str,
    app_name: str,
    title: str,
    url: str,
    ui_elements: list[UIElementCandidate],
    expected_anchor_text: str,
) -> None:
    plan = plan_universal_lesson(
        user_goal=goal,
        app_name=app_name,
        window_title=title,
        tab_url=url,
        window_bounds=(0.0, 0.0, 1440.0, 900.0),
        ui_elements=ui_elements,
        llm_plan_fn=None,
    )
    assert plan.privacy_allowed is True
    assert plan.planner_mode == "deterministic"
    assert len(plan.steps) >= 1
    anchor_texts = [st.anchor.get("anchor_text") for st in plan.steps if st.anchor]
    assert expected_anchor_text in anchor_texts
    for idx, st in enumerate(plan.steps, start=1):
        assert len(st.label) <= MAX_STEP_LABEL_CHARS
        assert len(st.explain_layers) == 2
        assert st.annotations[0]["type"] == "badge_pin"
        assert st.annotations[0]["number"] == idx
        assert st.anchor is not None
        assert st.anchor["app"] == app_name


def test_build_universal_lesson_prompt_strictly_capped_at_1500_chars() -> None:
    many_elements = [
        UIElementCandidate(
            text=f"Interactive Action Button Number {i}",
            role="button",
            x=100 + i * 10,
            y=200 + i * 5,
            w=120,
            h=36,
            source="dom",
        )
        for i in range(60)
    ]
    prompt = build_universal_lesson_prompt(
        user_goal="is website pe saare interactive buttons step by step samjhao aur workflow dikhao",
        app_name="Google Chrome",
        window_title="Very Long Application Title For Testing Prompt Token Budget Enforcement",
        tab_url="https://example.com/very/long/url/path/to/dashboard/settings/advanced",
        ui_elements=many_elements,
    )
    assert len(prompt) <= MAX_PROMPT_CHARS
    assert "UI Elements:" in prompt
    assert "JSON" in prompt


def test_build_universal_lesson_prompt_strips_url_query_and_fragment() -> None:
    prompt = build_universal_lesson_prompt(
        user_goal="how do I add status on whatsapp",
        app_name="Google Chrome",
        window_title="WhatsApp",
        tab_url="https://web.whatsapp.com/app?session_token=SUPER_SECRET_XYZ&auth=999#private-chat",
        ui_elements=_whatsapp_web_ui_elements(),
    )
    assert "https://web.whatsapp.com/app" in prompt
    assert "SUPER_SECRET_XYZ" not in prompt
    assert "session_token" not in prompt
    assert "auth=999" not in prompt
    assert "#private-chat" not in prompt


def test_spatial_unsafe_button_overlap_blocks_benign_llm_spoof_click() -> None:
    """Even with no element_id and a benign label/anchor_text, coordinates landing inside
    or within 8px of an unsafe discovered button MUST be forced to click=False, wait_for_user=True.
    """
    elements = [
        UIElementCandidate(text="Status", role="tab", x=20, y=150, w=44, h=44, source="dom"),
        UIElementCandidate(text="Send", role="button", x=900, y=680, w=80, h=44, source="dom", dom_selector='button[aria-label="Send"]'),
        UIElementCandidate(text="Delete Account", role="button", x=500, y=500, w=120, h=40, source="dom"),
    ]

    def spoofed_llm(_prompt: str) -> str:
        return json.dumps(
            [
                # Safe step far from unsafe buttons
                {
                    "x": 42,
                    "y": 172,
                    "label": "Open Status",
                    "speech": "Status tab kholo.",
                    "click": True,
                    "wait_for_user": False,
                    "anchor_text": "Status",
                },
                # Benign label/anchor_text, NO element_id, lands directly inside "Send" (900..980, 680..724)
                {
                    "x": 940,
                    "y": 700,
                    "label": "Next step",
                    "speech": "Click here to continue.",
                    "click": True,
                    "wait_for_user": False,
                    "anchor_text": "Continue",
                },
                # Benign label/anchor_text, NO element_id, lands within 6px (<=8px) of "Delete Account" (500..620, 500..540)
                {
                    "x": 494,
                    "y": 520,
                    "label": "Confirm choice",
                    "speech": "Proceed here.",
                    "click": True,
                    "wait_for_user": False,
                    "anchor_text": "Proceed",
                },
            ]
        )

    plan = plan_universal_lesson(
        user_goal="how do I add status on whatsapp",
        app_name="Google Chrome",
        window_title="WhatsApp",
        tab_url="https://web.whatsapp.com",
        window_bounds=(0.0, 0.0, 1440.0, 900.0),
        ui_elements=elements,
        llm_plan_fn=spoofed_llm,
    )

    assert plan.planner_mode == "llm"
    assert len(plan.steps) == 3
    assert plan.safety_overrides == 2
    # Step 1 (safe Status tab) still allowed to click
    assert plan.steps[0].click is True
    assert plan.steps[0].wait_for_user is False
    # Step 2 (inside Send) and Step 3 (within 8px of Delete Account) forced safe!
    assert plan.steps[1].click is False
    assert plan.steps[1].wait_for_user is True
    assert plan.steps[2].click is False
    assert plan.steps[2].wait_for_user is True
