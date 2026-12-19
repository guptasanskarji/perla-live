"""Unit and integration tests for Perla's persistent local Personal Memory."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

from perla.config import load_config
from perla.doctor import run_doctor
from perla.live_pty import PerlaLivePTY
from perla.memory import (
    SECRET_REFUSAL_MESSAGE,
    PersonalMemoryManager,
    contains_sensitive_secret,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPersonalMemoryStore:
    """Tests Markdown files, SQLite FTS5 + LIKE fallback, privacy guard, and voice router."""

    def test_remember_creates_markdown_daily_log_and_sqlite_fts5_index(self, tmp_path: Path):
        mem_dir = tmp_path / "memory"
        mgr = PersonalMemoryManager(memory_dir=mem_dir)
        assert mgr.count_facts() == 0
        assert not mem_dir.exists()  # read-only probe does not clutter disk

        res1 = mgr.handle("Yaad rakhna mujhe black coffee pasand hai")
        assert res1.matched is True
        assert res1.action == "remember"
        assert res1.title == "Perla · Remembered"
        assert "black coffee" in res1.message

        res2 = mgr.handle("Remember that I use FastAPI with PostgreSQL")
        assert res2.matched is True
        assert res2.title == "Perla · Remembered"

        res3 = mgr.handle("Save to memory my laptop is an M4 MacBook Pro")
        assert res3.matched is True

        assert mgr.count_facts() == 3

        # USER.md created with editable template
        assert (mem_dir / "USER.md").is_file()
        user_md = (mem_dir / "USER.md").read_text(encoding="utf-8")
        assert "# Perla User Profile" in user_md

        # MEMORY.md lists all facts in - [YYYY-MM-DD] <fact> format
        today = datetime.now().strftime("%Y-%m-%d")
        memory_md = (mem_dir / "MEMORY.md").read_text(encoding="utf-8")
        assert f"- [{today}] mujhe black coffee pasand hai" in memory_md
        assert f"- [{today}] I use FastAPI with PostgreSQL" in memory_md
        assert f"- [{today}] my laptop is an M4 MacBook Pro" in memory_md

        # daily/YYYY-MM-DD.md logs each remembered entry
        daily_md = (mem_dir / "daily" / f"{today}.md").read_text(encoding="utf-8")
        assert "Remembered: mujhe black coffee pasand hai" in daily_md
        assert "Remembered: I use FastAPI with PostgreSQL" in daily_md

        # SQLite memory.db has both memories table and memories_fts index populated
        db_path = mem_dir / "memory.db"
        assert db_path.is_file()
        with closing(sqlite3.connect(str(db_path))) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert cnt == 3
            fts_rows = conn.execute(
                "SELECT fact FROM memories_fts WHERE memories_fts MATCH '\"fastapi\"'"
            ).fetchall()
            assert len(fts_rows) == 1
            assert "FastAPI" in fts_rows[0][0]

    def test_deduplication_is_case_insensitive_and_avoids_clutter(self, tmp_path: Path):
        mgr = PersonalMemoryManager(memory_dir=tmp_path / "memory")

        r1 = mgr.handle("Remember that I prefer dark mode in VS Code.")
        r2 = mgr.handle("yaad rakhna i prefer DARK MODE in vs code")
        r3 = mgr.handle("remember   I prefer dark mode in VS Code!")

        assert r1.matched and r2.matched and r3.matched
        assert mgr.count_facts() == 1
        assert "pehle se yaad" in r2.message.lower()

        bullet_lines = [
            ln
            for ln in (tmp_path / "memory" / "MEMORY.md").read_text(encoding="utf-8").splitlines()
            if ln.startswith("- ")
        ]
        assert len(bullet_lines) == 1

    def test_empty_body_guard_returns_hint_without_writing(self, tmp_path: Path):
        mem_dir = tmp_path / "memory"
        mgr = PersonalMemoryManager(memory_dir=mem_dir)

        for phrase in ("remember", "remember that", "yaad rakhna", "yaad rakho", "save to memory"):
            res = mgr.handle(phrase)
            assert res.matched is True, f"Expected match on empty command {phrase!r}"
            assert res.title == "Perla · Memory"
            assert "yaad rakhna" in res.message.lower()

        assert mgr.count_facts() == 0
        assert not (mem_dir / "memory.db").exists()

    def test_sensitive_secret_guard_refuses_passwords_otp_keys_cards_and_pins(self, tmp_path: Path):
        mem_dir = tmp_path / "memory"
        mgr = PersonalMemoryManager(memory_dir=mem_dir)

        secret_utterances = (
            "yaad rakhna mera password supersecret hai",
            "remember my passcode is 4488",
            "remember that my OTP is 982314",
            "remember my API key is abcdef123456",
            "remember my secret key is xyz999",
            "remember sk-1234567890abcdef1234",
            "save to memory ghp_1234567890abcdef",
            "remember my credit card ends in 4242",
            "remember my CVV is 812",
            "yaad rakhna my pin is 9090",
        )
        for text in secret_utterances:
            assert contains_sensitive_secret(text) is True, f"Secret not caught: {text!r}"
            res = mgr.handle(text)
            assert res.matched is True
            assert res.action == "blocked"
            assert res.title == "Perla · Memory"
            assert res.message == SECRET_REFUSAL_MESSAGE

        assert mgr.count_facts() == 0
        assert not (mem_dir / "memory.db").exists()

    def test_recall_all_and_topic_filtered_recall(self, tmp_path: Path):
        mgr = PersonalMemoryManager(memory_dir=tmp_path / "memory")

        # Empty memory response
        empty_res = mgr.handle("mere baare mein kya yaad hai?")
        assert empty_res.matched is True
        assert empty_res.action == "recall"
        assert "nahi hai" in empty_res.message.lower()

        mgr.handle("remember that I live in Bengaluru")
        mgr.handle("yaad rakhna mujhe filter coffee pasand hai")
        mgr.handle("remember my Python linter is ruff")

        # Recall all (English + Hinglish variants)
        for phrase in (
            "mere baare mein kya yaad hai",
            "what do you remember about me?",
            "show my memory",
            "meri memory batao",
        ):
            res = mgr.handle(phrase)
            assert res.matched is True, f"Failed recall-all on {phrase!r}"
            assert res.action == "recall"
            assert res.title == "Perla · Memory"
            assert "Bengaluru" in res.message
            assert "filter coffee" in res.message
            assert "ruff" in res.message

        # Topic-filtered recall (English + Hinglish)
        r_py = mgr.handle("what do you remember about Python?")
        assert r_py.matched is True and r_py.action == "recall"
        assert "ruff" in r_py.message
        assert "Bengaluru" not in r_py.message

        r_hi1 = mgr.handle("coffee ke baare mein kya yaad hai")
        assert r_hi1.matched is True and "filter coffee" in r_hi1.message

        r_hi2 = mgr.handle("kya yaad hai Bengaluru ke baare mein")
        assert r_hi2.matched is True and "Bengaluru" in r_hi2.message

        r_miss = mgr.handle("what do you remember about Kubernetes?")
        assert r_miss.matched is True and "nahi hai" in r_miss.message.lower()

    def test_forget_by_topic_and_forget_last(self, tmp_path: Path):
        mem_dir = tmp_path / "memory"
        mgr = PersonalMemoryManager(memory_dir=mem_dir)

        mgr.handle("remember that I use Neovim for Rust")
        mgr.handle("remember that I drink black coffee")
        mgr.handle("yaad rakhna meri standup 10 baje hoti hai")
        assert mgr.count_facts() == 3

        # "forget that" / "pichli baat bhool jao" removes ONLY the most recent fact
        f_last = mgr.handle("forget that")
        assert f_last.matched is True
        assert f_last.action == "forget"
        assert f_last.title == "Perla · Forgotten"
        assert "standup" in f_last.message
        assert mgr.count_facts() == 2

        # Forget by topic (English & Hinglish)
        f_topic = mgr.handle("bhool jao coffee")
        assert f_topic.matched is True
        assert f_topic.title == "Perla · Forgotten"
        assert "coffee" in f_topic.message
        assert mgr.count_facts() == 1

        # MEMORY.md stays synchronized after deletions
        memory_md = (mem_dir / "MEMORY.md").read_text(encoding="utf-8")
        assert "Neovim" in memory_md
        assert "coffee" not in memory_md
        assert "standup" not in memory_md

        # Daily log records Forgot events
        today = datetime.now().strftime("%Y-%m-%d")
        daily_md = (mem_dir / "daily" / f"{today}.md").read_text(encoding="utf-8")
        assert "Forgot: meri standup 10 baje hoti hai" in daily_md
        assert "Forgot: I drink black coffee" in daily_md

        # Hinglish forget last removes the remaining item
        f_last_hi = mgr.handle("pichli baat bhool jao")
        assert f_last_hi.matched is True
        assert f_last_hi.title == "Perla · Forgotten"
        assert "Neovim" in f_last_hi.message
        assert mgr.count_facts() == 0

    def test_coding_questions_are_never_hijacked(self, tmp_path: Path):
        mgr = PersonalMemoryManager(memory_dir=tmp_path / "memory")
        mgr.handle("remember that I use Python 3.12")

        coding_prompts = (
            "how does memory management work in Python",
            "do you remember what a closure is",
            "what is shared memory in C++",
            "explain virtual memory and paging",
            "don't forget to close the file handle in finally",
            "what happens if you forget await in asyncio",
            "remember how decorators work in Python?",
            "why is my app leaking memory in Node.js",
        )
        for prompt in coding_prompts:
            res = mgr.handle(prompt)
            assert res.matched is False, f"Falsely hijacked coding prompt: {prompt!r}"

    def test_relevant_context_fts5_stopwords_max_chars_and_like_fallback(self, tmp_path: Path):
        mgr = PersonalMemoryManager(memory_dir=tmp_path / "memory")
        mgr.handle("remember that my primary backend stack is FastAPI and PostgreSQL")
        mgr.handle("remember that I deploy containers on Fly.io in Singapore")
        mgr.handle("remember that I prefer concise bullet-point code reviews")

        # 1) Genuine keyword match returns compact single-line summary
        ctx = mgr.relevant_context("Can you help me optimize my FastAPI PostgreSQL query?")
        assert ctx.startswith("[Perla Memory: ")
        assert ctx.endswith("]")
        assert "\n" not in ctx
        assert "FastAPI" in ctx

        # 2) Unrelated query or stopword-only query returns ""
        assert mgr.relevant_context("what is the weather right now?") == ""
        assert mgr.relevant_context("kya hai ye sab") == ""

        # 3) Strictly honors max_chars cap
        capped = mgr.relevant_context(
            "FastAPI PostgreSQL Singapore containers code reviews",
            max_items=3,
            max_chars=55,
        )
        assert capped.startswith("[Perla Memory: ")
        assert capped.endswith("]")
        assert len(capped) <= 55

        # 4) LIKE fallback works identically when FTS5 is unavailable
        mgr._fts5_available = False
        like_ctx = mgr.relevant_context("Help me debug Singapore containers")
        assert like_ctx.startswith("[Perla Memory: ")
        assert "Singapore" in like_ctx


class TestPersonalMemoryLivePTYIntegration:
    """End-to-end integration tests with PerlaLivePTY and perla-doctor."""

    def test_live_pty_voice_commands_and_lean_auto_context_injection(self, tmp_path: Path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n  auto_persona: false\n"
            "memory:\n  enabled: true\n  auto_inject: true\n  max_context_items: 3\n  max_context_chars: 320\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.cues = MagicMock()
        app.memory = PersonalMemoryManager(memory_dir=tmp_path / "mem")

        injected: list[str] = []
        app._inject_prompt = lambda text: injected.append(text)  # type: ignore[method-assign]

        # 1) Voice remember -> quick command (~1ms), HUD bubble + spoken confirmation, never hits PTY
        assert app._handle_quick_command("Yaad rakhna mera frontend Next.js aur Tailwind mein hai") is True
        assert injected == []
        assert app._speak_queue.get_nowait().startswith("Yaad rakh liya:")
        assert app.hud.update.call_args.kwargs["title"] == "Perla · Remembered"

        # 2) Voice recall -> speaks saved fact
        assert app._handle_quick_command("mere baare mein kya yaad hai") is True
        recalled = app._speak_queue.get_nowait()
        assert "Next.js" in recalled
        assert app.hud.update.call_args.kwargs["title"] == "Perla · Memory"

        # 3) Matching user query automatically gets lean [Perla Memory: ...] context prepended
        app._dispatch_user_query("Fix the Tailwind navbar layout in my frontend")
        assert len(injected) == 1
        assert injected[-1].startswith("[Perla Memory: mera frontend Next.js aur Tailwind mein hai] ")
        assert "Fix the Tailwind navbar layout" in injected[-1]
        assert "\n" not in injected[-1]
        app._clear_inflight_query()

        # 4) Works cleanly alongside Brief voice mode prefix
        app.set_voice_mode("brief", announce=False)
        app._dispatch_user_query("Optimize my Next.js build")
        assert "[Brief Mode:" in injected[-1]
        assert "[Perla Memory: mera frontend Next.js aur Tailwind mein hai]" in injected[-1]
        app.set_voice_mode("normal", announce=False)
        app._clear_inflight_query()

        # 5) Unrelated query stays 100% clean (no memory injected)
        app._dispatch_user_query("What is the capital of Japan?")
        assert injected[-1] == "What is the capital of Japan?"
        app._clear_inflight_query()

        # 6) auto_inject: false suppresses prompt injection while keeping explicit voice commands active
        app.config.memory.auto_inject = False
        app._dispatch_user_query("Update Tailwind theme colors")
        assert injected[-1] == "Update Tailwind theme colors"
        assert "[Perla Memory:" not in injected[-1]

        # 7) Voice forget -> removes fact and shows Perla · Forgotten bubble
        assert app._handle_quick_command("forget Tailwind") is True
        forgotten = app._speak_queue.get_nowait()
        assert "Bhool gayi:" in forgotten
        assert app.hud.update.call_args.kwargs["title"] == "Perla · Forgotten"
        assert app.memory.count_facts() == 0

    def test_doctor_reports_personal_memory_check(self):
        report = run_doctor(REPO_ROOT / "config.yaml", check_screen=False)
        by_name = {c["name"]: c for c in report["checks"]}
        assert "Personal Memory" in by_name
        mem_check = by_name["Personal Memory"]
        assert mem_check["ok"] is True
        assert "~/.perla/memory" in mem_check["detail"]
        assert "facts" in mem_check["detail"]
