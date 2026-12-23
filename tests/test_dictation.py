"""Comprehensive tests for V4-1: Universal AI Voice-to-Cursor Dictation ("Perla Flow")."""

from __future__ import annotations

import ctypes
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from perla.config import DictationConfig, PerlaConfig, load_config
from perla.dictation import (
    STATE_IDLE,
    STATE_LISTENING,
    DictationController,
    DictationFormatter,
    PersonalDictionary,
    TextInjector,
    check_injection_safety,
    classify_app_persona,
    encode_utf16_code_units,
    get_persona_system_prompt,
    is_secure_ax_element,
    is_undo_dictation_command,
    strip_fillers_and_clean,
)
from perla.live_pty import PerlaLivePTY
from perla.memory.clipboard_memory import ClipboardMemoryManager
from perla.ui.hud import PerlaHUD
from perla.ui.windows_hud import (
    ACTIVE_TICK_MS,
    MOD_ALT,
    MOD_NOREPEAT,
    MOD_SHIFT,
    VK_D,
    WM_HOTKEY,
    WindowsHotkeyManager,
    _WinMSG,
    compute_tick_interval_ms,
    get_state_palette,
    resolve_orb_click_action,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPersonaClassification:
    @pytest.mark.parametrize(
        "app_name,window_title,expected",
        [
            # macOS & Windows IDEs / Terminals
            ("Visual Studio Code", "formatter.py — perla-live", "ide_terminal"),
            ("Code", "main.py - Visual Studio Code", "ide_terminal"),
            ("Cursor", "engine.py", "ide_terminal"),
            ("Terminal", "zsh — 120×32", "ide_terminal"),
            ("iTerm2", "perla-live", "ide_terminal"),
            ("Warp", "~/projects", "ide_terminal"),
            ("Ghostty", "bash", "ide_terminal"),
            ("Xcode", "PerlaHUD.swift", "ide_terminal"),
            ("PyCharm", "perla-live", "ide_terminal"),
            ("Windows Terminal", "PowerShell", "ide_terminal"),
            ("main.py - Visual Studio Code", "", "ide_terminal"),
            # Email apps & webmail
            ("Mail", "New Message", "email"),
            ("Microsoft Outlook", "RE: Q4 Launch", "email"),
            ("Google Chrome", "Inbox (4) - Gmail - Google Chrome", "email"),
            ("Safari", "Compose Mail - Proton Mail", "email"),
            ("Superhuman", "Inbox", "email"),
            # Chat apps
            ("Slack", "#engineering", "chat"),
            ("Discord", "#general", "chat"),
            ("WhatsApp", "Team Chat", "chat"),
            ("Telegram", "Saved Messages", "chat"),
            ("Messages", "Family", "chat"),
            ("Microsoft Teams", "Daily Standup", "chat"),
            ("Google Chrome", "Slack | #releases - Google Chrome", "chat"),
            # Docs & Notes
            ("Notion", "Product Roadmap", "docs"),
            ("Obsidian", "Daily Notes", "docs"),
            ("Google Chrome", "Design Spec - Google Docs", "docs"),
            ("Microsoft Word", "Proposal.docx", "docs"),
            ("Notes", "Quick Ideas", "docs"),
            ("Notepad++", "notes.txt", "docs"),
            # Raw fallback
            ("Finder", "Downloads", "raw"),
            ("Calculator", "", "raw"),
            ("Google Chrome", "Wikipedia, the free encyclopedia", "raw"),
            ("", "", "raw"),
        ],
    )
    def test_classify_app_persona_macos_and_windows(
        self, app_name: str, window_title: str, expected: str
    ):
        assert classify_app_persona(app_name, window_title) == expected


class TestPersonalDictionary:
    def test_loads_flat_terms_and_snippets_with_word_boundaries(self, tmp_path: Path):
        dict_file = tmp_path / "dictionary.yaml"
        dict_file.write_text(
            "perla: Perla\n"
            "agy: AGY\n"
            "k8s: Kubernetes\n"
            "snippets:\n"
            '  my signoff: "Best regards, Engineering Team"\n'
            '  standup header: "Yesterday / Today / Blockers"\n',
            encoding="utf-8",
        )
        d = PersonalDictionary(dict_file)
        assert d.entry_count == 5
        assert d.terms["perla"] == "Perla"
        assert d.snippets["my signoff"] == "Best regards, Engineering Team"

        # Case-insensitive whole-word matching; never mutates substrings like 'superlative' or 'baggy'
        text = "PERLA and agy deploy to k8s — superlative baggy work. my signoff"
        out = d.apply(text)
        assert out == "Perla and AGY deploy to Kubernetes — superlative baggy work. Best regards, Engineering Team"

    def test_longest_key_wins_over_shorter_subterm(self, tmp_path: Path):
        dict_file = tmp_path / "dictionary.yaml"
        dict_file.write_text(
            "flow: Flow\n"
            "snippets:\n"
            '  perla flow: "Perla Flow™"\n',
            encoding="utf-8",
        )
        d = PersonalDictionary(dict_file)
        assert d.apply("Check out perla flow and flow state") == "Check out Perla Flow™ and Flow state"

    def test_resilient_to_missing_empty_and_malformed_yaml(self, tmp_path: Path):
        missing = PersonalDictionary(tmp_path / "does_not_exist.yaml")
        assert missing.entry_count == 0
        assert missing.apply("hello world") == "hello world"

        malformed_path = tmp_path / "bad.yaml"
        malformed_path.write_text(":::invalid: [unterminated\n", encoding="utf-8")
        bad = PersonalDictionary(malformed_path)
        assert bad.entry_count == 0
        assert bad.apply("unchanged text") == "unchanged text"

        list_yaml = tmp_path / "list.yaml"
        list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        non_map = PersonalDictionary(list_yaml)
        assert non_map.entry_count == 0

    def test_live_reload_on_file_update(self, tmp_path: Path):
        dict_file = tmp_path / "dictionary.yaml"
        dict_file.write_text("foo: FooV1\n", encoding="utf-8")
        d = PersonalDictionary(dict_file)
        assert d.apply("foo") == "FooV1"

        # Rewrite with bumped mtime to guarantee stat_mtime_ns changes across fast filesystems
        dict_file.write_text("foo: FooV2\nbar: BarV2\n", encoding="utf-8")
        st = dict_file.stat()
        os.utime(dict_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        assert d.apply("foo and bar") == "FooV2 and BarV2"


class TestOfflineFillerCleaner:
    def test_strips_english_and_hinglish_fillers_without_mangling_valid_words(self):
        raw = "uh, um, I think, you know, we should umm ship this today"
        cleaned = strip_fillers_and_clean(raw, persona="chat")
        assert cleaned == "I think, we should ship this today"

        # Hinglish combo filler "matlab um" stripped, while meaningful "matlab" is preserved
        hinglish_filler = "Yaar matlab um kal subah deploy kar dete hain erm theek hai"
        assert strip_fillers_and_clean(hinglish_filler, persona="chat") == (
            "Yaar kal subah deploy kar dete hain theek hai"
        )
        valid_hinglish = "Iska matlab kya hai? Do you know where the config is?"
        assert strip_fillers_and_clean(valid_hinglish, persona="chat") == valid_hinglish

    def test_resolves_self_corrections_safely_without_eating_prior_sentences(self):
        # Short target correction
        assert (
            strip_fillers_and_clean("Deploy to staging, wait actually production", persona="chat")
            == "Deploy to production"
        )
        # Pivot-word splice
        assert (
            strip_fillers_and_clean("Let's meet on Monday, wait actually on Tuesday", persona="chat")
            == "Let's meet on Tuesday"
        )
        # Hinglish clause correction
        assert (
            strip_fillers_and_clean("Kal milte hain, nahi nahi, parso milte hain", persona="chat")
            == "Parso milte hain"
        )
        # Prior sentence preserved!
        multi = "First update is ready. Send it on Monday, sorry actually on Wednesday"
        assert (
            strip_fillers_and_clean(multi, persona="email")
            == "First update is ready. Send it on Wednesday."
        )
        # Trailing dangling correction marker doesn't delete valid text
        assert (
            strip_fillers_and_clean("Keep this note intact wait actually", persona="chat")
            == "Keep this note intact"
        )

    def test_collapses_stutters_but_preserves_hinglish_reduplications(self):
        assert (
            strip_fillers_and_clean("the the quick fix is is ready", persona="chat")
            == "The quick fix is ready"
        )
        hinglish_redup = "dheere dheere jaldi jaldi thoda thoda kaam ho jayega"
        assert (
            strip_fillers_and_clean(hinglish_redup, persona="chat")
            == "Dheere dheere jaldi jaldi thoda thoda kaam ho jayega"
        )

    def test_ide_terminal_preserves_lowercase_commands_and_code_identifiers(self):
        assert strip_fillers_and_clean("uh git status", persona="ide_terminal") == "git status"
        assert strip_fillers_and_clean("um pytest -q tests/test_dictation.py", persona="ide_terminal") == (
            "pytest -q tests/test_dictation.py"
        )
        assert strip_fillers_and_clean("getUserById", persona="ide_terminal") == "getUserById"
        assert strip_fillers_and_clean("snake_case_var", persona="ide_terminal") == "snake_case_var"


class TestDictationFormatter:
    def test_llm_polish_uses_persona_prompt_and_reapplies_dictionary(self, tmp_path: Path):
        dict_file = tmp_path / "dictionary.yaml"
        dict_file.write_text("perla: Perla\n", encoding="utf-8")
        d = PersonalDictionary(dict_file)

        seen_prompts: list[str] = []

        def fake_polish(clean_text: str, system_prompt: str) -> str:
            seen_prompts.append(system_prompt)
            return f'"Hi team, {clean_text}"'  # Includes wrapping quotes that must be stripped

        fmt = DictationFormatter(
            dictionary=d,
            polish_fn=fake_polish,
            use_llm_cleanup=True,
            llm_timeout_s=1.0,
        )
        try:
            res = fmt.format(
                "uh please check perla status",
                app_name="Mail",
                window_title="New Message",
            )
            assert res.persona == "email"
            assert res.used_llm is True
            assert res.text == "Hi team, Please check Perla status."
            assert seen_prompts == [get_persona_system_prompt("email")]
        finally:
            fmt.close()

    def test_llm_timeout_falls_back_quickly_without_stalling(self):
        gate = threading.Event()

        def slow_polish(_text: str, _prompt: str) -> str:
            gate.wait(timeout=3.0)
            return "too late"

        fmt = DictationFormatter(
            polish_fn=slow_polish,
            use_llm_cleanup=True,
            llm_timeout_s=0.12,
        )
        t0 = time.monotonic()
        try:
            res = fmt.format("uh deploy to production now", app_name="Slack")
            elapsed = time.monotonic() - t0
            assert res.used_llm is False
            assert res.llm_fallback_reason == "timeout"
            assert res.text == "Deploy to production now"
            assert elapsed < 0.6  # Hard proof: never waited for the 3.0s hung LLM thread
        finally:
            gate.set()
            fmt.close()

    def test_llm_exception_and_runaway_output_fall_back_gracefully(self):
        fmt_err = DictationFormatter(
            polish_fn=lambda _t, _p: (_ for _ in ()).throw(RuntimeError("api down")),
            use_llm_cleanup=True,
            llm_timeout_s=0.5,
        )
        try:
            res = fmt_err.format("uh hello team", app_name="Slack")
            assert res.used_llm is False
            assert res.llm_fallback_reason == "error"
            assert res.text == "Hello team"
        finally:
            fmt_err.close()

        # Runaway LLM hallucination (> 3x + 120 chars) rejected cleanly
        fmt_huge = DictationFormatter(
            polish_fn=lambda _t, _p: "X" * 1000,
            use_llm_cleanup=True,
            llm_timeout_s=0.5,
        )
        try:
            res2 = fmt_huge.format("short note", app_name="Notion")
            assert res2.used_llm is False
            assert res2.llm_fallback_reason == "invalid_output"
            assert res2.text == "Short note"
        finally:
            fmt_huge.close()


class TestPrivacyAndTextInjector:
    @pytest.mark.parametrize(
        "app_name,window_title,tab_url,expected_cat",
        [
            ("1Password", "Vault", "", "password_manager"),
            ("Bitwarden", "Logins", "", "password_manager"),
            ("Keychain Access", "login", "", "password_manager"),
            ("KeePassXC", "Database.kdbx", "", "password_manager"),
            ("Passwords", "iCloud", "", "password_manager"),
            ("Google Chrome", "Incognito - New Tab", "", "sensitive_title"),
            ("Safari", "HDFC NetBanking", "https://netbanking.hdfcbank.com/login", "sensitive_url"),
            ("Safari", "Sign In - Account", "", "sensitive_title"),
        ],
    )
    def test_fail_closed_privacy_blocks_sensitive_apps_and_windows(
        self, app_name: str, window_title: str, tab_url: str, expected_cat: str
    ):
        dec = check_injection_safety(
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
            check_secure_field=True,
            secure_field_checker=lambda: False,
        )
        assert dec.allowed is False
        assert dec.category == expected_cat

    def test_secure_text_field_detection_and_fail_closed_on_probe_error(self):
        assert is_secure_ax_element("AXSecureTextField", "") is True
        assert is_secure_ax_element("AXTextField", "AXSecureTextField") is True
        assert is_secure_ax_element("AXTextField", "password") is True
        assert is_secure_ax_element("AXTextField", "AXSearchField") is False
        assert is_secure_ax_element("AXTextArea", "") is False

        # Secure field detected -> blocked
        dec_sec = check_injection_safety(
            app_name="Notes",
            window_title="Regular Note",
            secure_field_checker=lambda: True,
        )
        assert dec_sec.allowed is False
        assert dec_sec.category == "secure_text_field"

        # Probe raises -> fail closed!
        dec_err = check_injection_safety(
            app_name="Notes",
            window_title="Regular Note",
            secure_field_checker=lambda: (_ for _ in ()).throw(RuntimeError("ax crash")),
        )
        assert dec_err.allowed is False
        assert dec_err.category == "secure_text_field"

    def test_macos_atomic_clipboard_save_paste_restore_and_suppressor(self, tmp_path: Path):
        clipboard_state = {"bytes": "Original user clipboard 🚀".encode("utf-8")}
        pasted_values: list[str] = []
        slept: list[float] = []

        clip_mem = ClipboardMemoryManager(
            path=tmp_path / "clip.json",
            reader_fn=lambda: clipboard_state["bytes"].decode("utf-8"),
            context_fn=lambda: ("Notes", "Scratchpad", ""),
        )
        # Seed baseline clipboard entry
        assert clip_mem.poll_once() is not None
        baseline_count = len(clip_mem.list_entries())

        def fake_paste() -> None:
            # While pasting, ClipboardMemory MUST be suppressed!
            assert clip_mem.is_suppressed is True
            assert clip_mem.poll_once() is None
            pasted_values.append(clipboard_state["bytes"].decode("utf-8"))

        injector = TextInjector(
            platform_name="darwin",
            preserve_clipboard=True,
            restore_clipboard_delay_ms=120,
            clipboard_read_fn=lambda: clipboard_state["bytes"],
            clipboard_write_fn=lambda b: clipboard_state.__setitem__("bytes", b),
            paste_keystroke_fn=fake_paste,
            secure_field_fn=lambda: False,
            suppress_clipboard_memory=lambda: clip_mem.suppress(grace_seconds=0.05),
            sleep_fn=slept.append,
        )

        res = injector.inject("Hello Perla Flow", app_name="Notes", window_title="Draft", persona="docs")
        assert res.success is True
        assert res.method == "clipboard_paste"
        assert res.clipboard_restored is True
        assert res.char_count == len("Hello Perla Flow")
        assert pasted_values == ["Hello Perla Flow"]
        assert slept == [0.12]
        # Original clipboard restored identically!
        assert clipboard_state["bytes"] == "Original user clipboard 🚀".encode("utf-8")
        # Dictated text NEVER entered ClipboardMemory!
        assert len(clip_mem.list_entries()) == baseline_count
        assert all("Hello Perla Flow" not in e.text for e in clip_mem.list_entries())

    def test_clipboard_restored_even_when_paste_keystroke_raises(self):
        clipboard_state = {"bytes": b"Keep me safe"}

        injector = TextInjector(
            platform_name="darwin",
            preserve_clipboard=True,
            restore_clipboard_delay_ms=10,
            clipboard_read_fn=lambda: clipboard_state["bytes"],
            clipboard_write_fn=lambda b: clipboard_state.__setitem__("bytes", b),
            paste_keystroke_fn=lambda: (_ for _ in ()).throw(RuntimeError("Accessibility denied")),
            secure_field_fn=lambda: False,
            sleep_fn=lambda _s: None,
        )
        res = injector.inject("Dictated line", app_name="Notes")
        assert res.success is False
        assert res.clipboard_restored is True
        assert clipboard_state["bytes"] == b"Keep me safe"

    def test_windows_send_input_primary_surrogate_pairs_and_clipboard_fallback(self):
        # Verify UTF-16LE surrogate pairs for astral emoji (🚀 = U+1F680 -> 0xD83D, 0xDE80)
        units = encode_utf16_code_units("Hi 🚀")
        assert units == [ord("H"), ord("i"), ord(" "), 0xD83D, 0xDE80]

        typed: list[str] = []
        clip_writes: list[bytes] = []
        win_inj = TextInjector(
            platform_name="win32",
            win_send_unicode_fn=lambda s: (typed.append(s) or True),
            clipboard_write_fn=clip_writes.append,
            secure_field_fn=lambda: False,
        )
        res = win_inj.inject("Ship it 🚀", app_name="Slack")
        assert res.success is True
        assert res.method == "win32_send_input"
        assert typed == ["Ship it 🚀"]
        assert clip_writes == []  # Never touched clipboard!

        # Fallback to clipboard save -> Ctrl+V -> restore when SendInput returns False
        clip_buf = {"bytes": b"Original Win Clip"}
        pasted: list[str] = []
        win_fb = TextInjector(
            platform_name="win32",
            preserve_clipboard=True,
            restore_clipboard_delay_ms=50,
            win_send_unicode_fn=lambda _s: False,
            clipboard_read_fn=lambda: clip_buf["bytes"],
            clipboard_write_fn=lambda b: clip_buf.__setitem__("bytes", b),
            paste_keystroke_fn=lambda: pasted.append(clip_buf["bytes"].decode("utf-8")),
            secure_field_fn=lambda: False,
            sleep_fn=lambda _s: None,
        )
        res_fb = win_fb.inject("Fallback text", app_name="Notepad++")
        assert res_fb.success is True
        assert res_fb.method == "clipboard_paste"
        assert res_fb.clipboard_restored is True
        assert pasted == ["Fallback text"]
        assert clip_buf["bytes"] == b"Original Win Clip"

    def test_single_step_undo_state_machine_and_window_expiry(self):
        now = {"t": 100.0}
        undo_calls: list[int] = []
        clip_buf = {"bytes": b"orig"}
        injector = TextInjector(
            platform_name="darwin",
            undo_window_seconds=30.0,
            clipboard_read_fn=lambda: clip_buf["bytes"],
            clipboard_write_fn=lambda b: clip_buf.__setitem__("bytes", b),
            paste_keystroke_fn=lambda: None,
            undo_keystroke_fn=lambda: undo_calls.append(1),
            secure_field_fn=lambda: False,
            sleep_fn=lambda _s: None,
            clock_fn=lambda: now["t"],
        )

        assert injector.can_undo is False
        assert injector.undo_last().reason == "nothing_to_undo"

        res = injector.inject("First dictated line", app_name="Notes")
        assert res.success is True
        assert injector.can_undo is True

        # Single-step undo succeeds once, then clears state
        u1 = injector.undo_last()
        assert u1.success is True
        assert u1.undone_chars == len("First dictated line")
        assert len(undo_calls) == 1
        assert injector.can_undo is False

        u2 = injector.undo_last()
        assert u2.success is False
        assert u2.reason == "nothing_to_undo"
        assert len(undo_calls) == 1

        # Expiry check
        injector.inject("Second line", app_name="Notes")
        now["t"] = 140.0  # > 30s undo window
        assert injector.can_undo is False
        u3 = injector.undo_last()
        assert u3.success is False
        assert u3.reason == "undo_window_expired"


class TestDictationControllerAndZeroCleartextLogging:
    @pytest.mark.parametrize(
        "phrase,expected",
        [
            ("undo dictation", True),
            ("Undo last dictation.", True),
            ("Perla undo dictation", True),
            ("dictation undo karo", True),
            ("last dictation hatao", True),
            ("pichli dictation hata do", True),
            ("undo what i just dictated", True),
            ("hello world", False),
            ("how do I undo git commit", False),
            ("", False),
        ],
    )
    def test_is_undo_dictation_command(self, phrase: str, expected: bool):
        assert is_undo_dictation_command(phrase) is expected

    def test_controller_end_to_end_reentrancy_and_zero_cleartext_logging(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ):
        canary = "SUPER_PRIVATE_CANARY_TEXT_998877"
        clip_buf = {"bytes": b"pre-existing"}
        pasted: list[str] = []
        undone: list[int] = []
        hud_events: list[tuple[str, str]] = []
        logged_events: list[tuple[str, dict[str, Any]]] = []

        import perla.dictation.engine as engine_mod

        monkeypatch.setattr(
            engine_mod,
            "log_event",
            lambda event_name, **kwargs: logged_events.append((event_name, dict(kwargs))),
        )

        injector = TextInjector(
            platform_name="darwin",
            clipboard_read_fn=lambda: clip_buf["bytes"],
            clipboard_write_fn=lambda b: clip_buf.__setitem__("bytes", b),
            paste_keystroke_fn=lambda: pasted.append(clip_buf["bytes"].decode("utf-8")),
            undo_keystroke_fn=lambda: undone.append(1),
            secure_field_fn=lambda: False,
            sleep_fn=lambda _s: None,
        )
        ctrl = DictationController(
            formatter=DictationFormatter(use_llm_cleanup=False),
            injector=injector,
            on_state_change=lambda st, title, _sub: hud_events.append((st, title)),
            context_fn=lambda: ("Slack", "#team", ""),
        )

        with caplog.at_level(logging.DEBUG, logger="perla.dictation"):
            assert ctrl.state == STATE_IDLE
            assert ctrl.begin_listening() is True
            assert ctrl.state == STATE_LISTENING
            assert ctrl.begin_listening() is False  # Re-entrancy guard

            res = ctrl.process_and_inject(f"uh um {canary} please review")
            assert res.success is True
            assert res.persona == "chat"
            assert res.char_count == len(f"{canary} please review")
            assert ctrl.state == STATE_IDLE
            assert pasted == [f"{canary} please review"]
            assert clip_buf["bytes"] == b"pre-existing"

            # Spoken undo inside dictation controller reverses last paste instead of typing "undo dictation"
            undo_res = ctrl.process_and_inject("dictation undo karo")
            assert undo_res.success is True
            assert undo_res.undone is True
            assert len(undone) == 1
            assert len(pasted) == 1  # Did NOT paste "dictation undo karo"

        # Zero cleartext dictation logging invariant!
        for rec in caplog.records:
            assert canary not in rec.getMessage()
        for _ev_name, payload in logged_events:
            assert canary not in json.dumps(payload)

        # HUD received dictating -> processing -> idle transitions
        states_seen = [s for s, _t in hud_events]
        assert "dictating" in states_seen
        assert "processing" in states_seen
        assert states_seen[-1] == "idle"

    def test_controller_blocks_before_calling_llm_in_password_manager(self):
        llm_called = {"count": 0}

        def spy_polish(text: str, _prompt: str) -> str:
            llm_called["count"] += 1
            return text

        ctrl = DictationController(
            formatter=DictationFormatter(polish_fn=spy_polish, use_llm_cleanup=True),
            injector=TextInjector(
                platform_name="darwin",
                clipboard_read_fn=lambda: b"",
                clipboard_write_fn=lambda _b: None,
                paste_keystroke_fn=lambda: None,
                secure_field_fn=lambda: False,
            ),
            context_fn=lambda: ("1Password", "Personal Vault", ""),
        )
        try:
            res = ctrl.process_and_inject("my secret passphrase")
            assert res.success is False
            assert res.blocked_reason == "password_manager"
            assert llm_called["count"] == 0  # Fail-closed BEFORE LLM call!
        finally:
            ctrl.close()

    def test_controller_reentrancy_blocks_concurrent_process_and_inject(self):
        entered = threading.Event()
        release = threading.Event()

        def blocking_polish(text: str, _prompt: str) -> str:
            entered.set()
            release.wait(timeout=2.0)
            return text

        ctrl = DictationController(
            formatter=DictationFormatter(polish_fn=blocking_polish, use_llm_cleanup=True, llm_timeout_s=2.0),
            injector=TextInjector(
                platform_name="darwin",
                clipboard_read_fn=lambda: b"",
                clipboard_write_fn=lambda _b: None,
                paste_keystroke_fn=lambda: None,
                secure_field_fn=lambda: False,
                sleep_fn=lambda _s: None,
            ),
            context_fn=lambda: ("Notes", "Doc", ""),
        )
        first_res: list[Any] = []
        t = threading.Thread(target=lambda: first_res.append(ctrl.process_and_inject("first line")))
        t.start()
        try:
            assert entered.wait(timeout=1.5) is True
            second_res = ctrl.process_and_inject("second concurrent line")
            assert second_res.success is False
            assert second_res.blocked_reason == "busy"
        finally:
            release.set()
            t.join(timeout=2.0)
            ctrl.close()
        assert first_res and first_res[0].success is True


class TestConfigHUDAndLivePTYIntegration:
    def test_dictation_config_defaults_and_yaml_loading(self, tmp_path: Path):
        default_cfg = PerlaConfig()
        assert isinstance(default_cfg.dictation, DictationConfig)
        assert default_cfg.dictation.enabled is True
        assert default_cfg.dictation.hotkey_macos == "option+d"
        assert default_cfg.dictation.hotkey_windows == "alt+shift+d"
        assert default_cfg.dictation.use_llm_cleanup is True
        assert default_cfg.dictation.llm_timeout_s == 2.5
        assert default_cfg.dictation.dictionary_path == "~/.perla/dictionary.yaml"
        assert default_cfg.dictation.preserve_clipboard is True
        assert default_cfg.dictation.restore_clipboard_delay_ms == 180

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "dictation:\n"
            "  enabled: false\n"
            "  use_llm_cleanup: false\n"
            "  llm_timeout_s: 1.2\n"
            "  restore_clipboard_delay_ms: 220\n",
            encoding="utf-8",
        )
        loaded = load_config(cfg_path)
        assert loaded.dictation.enabled is False
        assert loaded.dictation.use_llm_cleanup is False
        assert loaded.dictation.llm_timeout_s == 1.2
        assert loaded.dictation.restore_clipboard_delay_ms == 220

    def test_hud_bridge_forwards_dictate_toggle_from_action_and_event_json(self, tmp_path: Path):
        actions: list[tuple[str, Any]] = []
        toggles: list[int] = []
        hud = PerlaHUD(
            tmp_path,
            enabled=False,
            on_action=lambda a, v=None: actions.append((a, v)),
            on_dictate_toggle=lambda: toggles.append(1),
        )

        # Simulate stdout stream containing both {"action":"dictate_toggle"} and {"event":"dictate_toggle"}
        fake_stdout = io.StringIO(
            '{"action":"dictate_toggle"}\n'
            '{"event":"dictate_toggle"}\n'
            '{"action":"push_to_talk"}\n'
        )
        hud._proc = type("_FakeProc", (), {"stdout": fake_stdout})()  # type: ignore[assignment]
        hud._read_actions()

        # P3-1: When on_dictate_toggle is set, dictate_toggle does NOT double-invoke on_action
        assert actions == [("push_to_talk", None)]
        assert len(toggles) == 2

        # Fallback: when on_dictate_toggle is NOT set, dictate_toggle routes to on_action
        fallback_actions: list[tuple[str, Any]] = []
        hud_fb = PerlaHUD(
            tmp_path,
            enabled=False,
            on_action=lambda a, v=None: fallback_actions.append((a, v)),
        )
        hud_fb._proc = type("_FakeProc", (), {"stdout": io.StringIO('{"action":"dictate_toggle"}\n')})()  # type: ignore[assignment]
        hud_fb._read_actions()
        assert fallback_actions == [("dictate_toggle", None)]

    def test_windows_hud_dictating_state_and_alt_shift_d_hotkey(self):
        pal = get_state_palette("dictating")
        assert pal["badge"] == "✍️"
        assert compute_tick_interval_ms("dictating") == ACTIVE_TICK_MS
        assert resolve_orb_click_action("dictating") == "dictate_toggle"

        registered: list[tuple[int, int, int]] = []
        dispatched: list[str] = []
        done = threading.Event()
        queued = [WindowsHotkeyManager.HOTKEY_DICTATE_ID]

        class FakeUser32:
            def RegisterHotKey(self, hwnd, hk_id, mods, vk):
                registered.append((hk_id, mods, vk))
                return 1

            def UnregisterHotKey(self, hwnd, hk_id):
                return 1

            def PeekMessageW(self, msg_ptr, hwnd, fmin, fmax, remove):
                if queued:
                    hk_id = queued.pop(0)
                    win_msg = ctypes.cast(msg_ptr, ctypes.POINTER(_WinMSG)).contents
                    win_msg.message = WM_HOTKEY
                    win_msg.wParam = hk_id
                    return 1
                return 0

        def _on_act(act: str) -> None:
            dispatched.append(act)
            done.set()

        mgr = WindowsHotkeyManager(on_action=_on_act, user32=FakeUser32())
        assert mgr.start() is True
        try:
            assert (
                WindowsHotkeyManager.HOTKEY_DICTATE_ID,
                MOD_ALT | MOD_SHIFT | MOD_NOREPEAT,
                VK_D,
            ) in registered
            assert done.wait(timeout=1.5) is True
            assert dispatched == ["dictate_toggle"]
        finally:
            mgr.stop()

    def test_swift_hud_dictating_state_and_option_d_contract(self):
        src = (REPO_ROOT / "ui" / "PerlaHUD.swift").read_text(encoding="utf-8")
        assert 'case "dictating":' in src
        assert "kVK_ANSI_D" in src
        assert '"dictate_toggle"' in src
        assert "Perla · Dictating" in src

        if sys.platform == "darwin" and not os.environ.get("CI"):
            binary = REPO_ROOT / "ui" / "perla-hud"
            assert binary.is_file() and os.access(binary, os.X_OK)
            proc = subprocess.Popen(
                [str(binary), "--position", "top-right", "--theme", "pearl", "--ephemeral"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert proc.stdin is not None
            try:
                for msg in (
                    {"state": "dictating", "title": "Perla · Dictating", "subtitle": "Testing Perla Flow", "level": 0.65},
                    {"state": "idle", "title": "Perla · Ready", "subtitle": ""},
                ):
                    proc.stdin.write(json.dumps(msg) + "\n")
                    proc.stdin.flush()
                    time.sleep(0.08)
                proc.stdin.close()
                assert proc.wait(timeout=3.0) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)

    def test_live_pty_dictate_toggle_undo_command_and_hot_reload(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nconversation:\n  vad_enabled: false\ndictation:\n  enabled: true\n  use_llm_cleanup: false\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="auto", config_path=cfg_path, headless=True)
        try:
            # P2-2: Pressing toggle twice while still idle cancels _dictate_event cleanly
            app.handle_hud_action("dictate_toggle")
            assert app._dictate_event.is_set() is True
            assert app._dictate_stop_event.is_set() is False

            app.handle_hud_action("dictate_toggle")
            assert app._dictate_event.is_set() is False
            assert app._dictate_stop_event.is_set() is False

            # When actively listening, second press signals _dictate_stop_event to finish immediately
            app.dictation._context_fn = lambda: ("Notes", "Draft", "")
            app.dictation.injector._secure_field_fn = lambda: False
            assert app.dictation.begin_listening() is True
            app.handle_hud_action("dictate_toggle")
            assert app._dictate_stop_event.is_set() is True
            app.dictation.cancel()

            # Emergency stop clears dictation cleanly
            app.trigger_stop_now()
            assert app._dictate_event.is_set() is False

            # Quick command "dictation undo karo" routes to DictationController.undo_last()
            undone_calls: list[int] = []
            app.dictation.injector = TextInjector(
                platform_name="darwin",
                clipboard_read_fn=lambda: b"orig",
                clipboard_write_fn=lambda _b: None,
                paste_keystroke_fn=lambda: None,
                undo_keystroke_fn=lambda: undone_calls.append(1),
                secure_field_fn=lambda: False,
                sleep_fn=lambda _s: None,
            )
            assert app.dictation.injector.inject("Injected phrase", app_name="Notes").success is True
            assert app._handle_quick_command("dictation undo karo") is True
            assert len(undone_calls) == 1

            # Normal PTT still works completely untouched
            app.handle_hud_action("push_to_talk")
            assert app._ptt_event.is_set() is True

            # Config hot-reload updates dictation settings live
            cfg_path.write_text(
                "ui:\n  enabled: false\nconversation:\n  vad_enabled: false\ndictation:\n  enabled: false\n  llm_timeout_s: 1.5\n",
                encoding="utf-8",
            )
            assert app.reload_config() is True
            assert app.dictation.enabled is False
            assert app.dictation.formatter.llm_timeout_s == 1.5
        finally:
            app.dictation.close()


class TestDictationPrincipalSkepticFixes:
    def test_p1_3_colon_preservation_dictionary_order_and_you_know_guard(self, tmp_path: Path):
        dict_file = tmp_path / "dict.yaml"
        dict_file.write_text(
            "snippets:\n"
            '  my email: "mailto:dev@example.com"\n'
            '  base img: "python:alpine"\n',
            encoding="utf-8",
        )
        d = PersonalDictionary(dict_file)

        # Colons in code/identifiers/URLs/snippets NEVER get spaces inserted or `::` collapsed
        assert strip_fillers_and_clean("docker pull python:alpine", persona="ide_terminal") == "docker pull python:alpine"
        assert strip_fillers_and_clean("std::vector<int>", persona="ide_terminal") == "std::vector<int>"
        assert strip_fillers_and_clean("git push origin HEAD:main", persona="ide_terminal") == "git push origin HEAD:main"
        assert strip_fillers_and_clean("Contact my email for base img", persona="chat", dictionary=d) == (
            "Contact mailto:dev@example.com for python:alpine"
        )

        # Tighten "you know" filler: real clauses preserved, parenthetical/hesitation stripped
        assert strip_fillers_and_clean("You know him well", persona="chat") == "You know him well"
        assert strip_fillers_and_clean("Only you know the answer", persona="chat") == "Only you know the answer"
        assert strip_fillers_and_clean("You know, we should ship it", persona="chat") == "We should ship it"
        assert strip_fillers_and_clean("uh you know we should ship it", persona="chat") == "We should ship it"
        assert strip_fillers_and_clean("We should ship it, you know", persona="chat") == "We should ship it"

    def test_p1_1_and_p1_2_secure_field_fail_closed_and_windows_vk_return(self, monkeypatch: pytest.MonkeyPatch):
        import perla.dictation.injector as inj_mod

        # macOS: Carbon HIToolbox fast-path returning True blocks without invoking osascript
        monkeypatch.setattr(inj_mod, "_check_macos_secure_event_input", lambda: True)
        assert inj_mod._check_macos_secure_text_field() is True

        # macOS: TimeoutExpired fails closed (returns True)
        monkeypatch.setattr(inj_mod, "_check_macos_secure_event_input", lambda: False)
        monkeypatch.setattr(
            inj_mod.subprocess,
            "run",
            lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("osascript", 0.6)),
        )
        assert inj_mod._check_macos_secure_text_field() is True

        # Windows: SendMessageTimeoutW with SMTO_ABORTIFHUNG fails closed on timeout (return 0)
        class _FakeUser32:
            def __init__(self, sm_ok: int, pwd_val: int) -> None:
                self.sm_ok = sm_ok
                self.pwd_val = pwd_val
                self.flags_seen: list[int] = []

            def GetGUIThreadInfo(self, _tid: int, ptr: Any) -> int:
                # Set hwndFocus (field index 3 -> offset after cbSize, flags, hwndActive)
                gti = ptr._obj
                gti.hwndFocus = 0x1234
                return 1

            def SendMessageTimeoutW(self, _hwnd: Any, _msg: int, _wp: int, _lp: int, flags: int, _to: int, res_ptr: Any) -> int:
                self.flags_seen.append(flags)
                res_ptr._obj.value = self.pwd_val
                return self.sm_ok

        u_hung = _FakeUser32(sm_ok=0, pwd_val=0)
        assert inj_mod._check_windows_secure_text_field(user32=u_hung) is True
        assert u_hung.flags_seen == [inj_mod.SMTO_ABORTIFHUNG]

        u_clear = _FakeUser32(sm_ok=1, pwd_val=0)
        assert inj_mod._check_windows_secure_text_field(user32=u_clear) is False

        u_pwd = _FakeUser32(sm_ok=1, pwd_val=ord("*"))
        assert inj_mod._check_windows_secure_text_field(user32=u_pwd) is True

        # P1-2: _windows_send_unicode_text emits VK_RETURN for '\n' and skips '\r'
        captured_inputs: list[tuple[int, int, int]] = []

        class _FakeSendUser32:
            def SendInput(self, n: int, arr_ptr: Any, _sz: int) -> int:
                arr = arr_ptr._obj
                for i in range(n):
                    ki = arr[i].union.ki
                    captured_inputs.append((ki.wVk, ki.wScan, ki.dwFlags))
                return n

        assert inj_mod._windows_send_unicode_text("a\r\nb", user32=_FakeSendUser32()) is True
        assert (inj_mod.VK_RETURN, 0, 0) in captured_inputs
        assert (inj_mod.VK_RETURN, 0, inj_mod.KEYEVENTF_KEYUP) in captured_inputs
        assert all(scan != 0x000A and scan != 0x000D for _vk, scan, _fl in captured_inputs)

    def test_p2_1_cancel_event_on_timeout_and_p2_2_early_privacy_and_pill_preservation(self):
        # P2-1: cancel_event is passed to polish_fn and set when timeout fires
        seen_cancel: list[threading.Event] = []

        def slow_cancellable(_text: str, _prompt: str, *, cancel_event: threading.Event | None = None, **_kw: Any) -> str:
            assert cancel_event is not None
            seen_cancel.append(cancel_event)
            cancel_event.wait(timeout=2.0)
            return ""

        fmt = DictationFormatter(polish_fn=slow_cancellable, use_llm_cleanup=True, llm_timeout_s=0.08)
        try:
            res = fmt.format("hello world", app_name="Slack")
            assert res.llm_fallback_reason == "timeout"
            assert seen_cancel and seen_cancel[0].is_set() is True
        finally:
            fmt.close()

        # P2-2: begin_listening() blocks early in password manager and preserves Privacy Protected HUD pill
        hud_calls: list[tuple[str, str]] = []
        ctrl = DictationController(
            formatter=DictationFormatter(use_llm_cleanup=False),
            injector=TextInjector(platform_name="darwin", secure_field_fn=lambda: False),
            on_state_change=lambda st, title, _sub: hud_calls.append((st, title)),
            context_fn=lambda: ("1Password", "Vault", ""),
        )
        assert ctrl.begin_listening() is False
        assert ctrl.state == STATE_IDLE
        assert hud_calls[-1] == ("action", "Perla · Privacy Protected")

        # process_and_inject blocked pill is NOT overwritten by idle in finally:
        hud_calls.clear()
        res_blk = ctrl.process_and_inject("secret")
        assert res_blk.success is False
        assert hud_calls[-1] == ("action", "Perla · Privacy Protected")
