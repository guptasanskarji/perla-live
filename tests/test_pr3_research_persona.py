"""Unit and integration tests for PR 3:
- Deep Webpage & YouTube Reader + Privacy Domain Blocklist
- Draft-First Rewrite
- Auto App-Aware Adaptive Persona
- Free No-Subscription README Guide (macOS & Windows)
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

from perla.config import ConversationConfig, load_config
from perla.live_pty import PerlaLivePTY
from perla.utils import context as ctx_mod
from perla.utils.context import (
    ActiveContext,
    build_context_prompt,
    detect_context_kind,
    extract_readable_text_from_html,
    extract_youtube_video_id,
    fetch_webpage_text,
    fetch_youtube_transcript,
    gather_context,
    is_sensitive_url,
    parse_youtube_captions_xml,
)
from perla.utils.modes import VoiceModeManager, detect_app_persona

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeHTTPResponse:
    def __init__(self, body: bytes, url: str = "https://example.com/article", charset: str = "utf-8") -> None:
        self._body = body
        self._url = url
        self._charset = charset
        self.headers = self

    def get_content_charset(self) -> str:
        return self._charset

    def geturl(self) -> str:
        return self._url

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestYouTubeReader:
    def test_extract_youtube_video_id_all_formats(self):
        assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
        assert (
            extract_youtube_video_id("https://m.youtube.com/watch?v=abcDEF_12-9&t=42s")
            == "abcDEF_12-9"
        )
        assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?si=xyz") == "dQw4w9WgXcQ"
        assert (
            extract_youtube_video_id("https://www.youtube.com/shorts/9bZkp7q19f0?feature=share")
            == "9bZkp7q19f0"
        )
        assert extract_youtube_video_id("https://docs.python.org/3/") is None
        assert extract_youtube_video_id("") is None

    def test_parse_youtube_captions_xml_and_unescape(self):
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            "<transcript>"
            '<text start="0.0" dur="3.1">Welcome to Python&#39;s async world &amp; beyond.</text>'
            '<text start="3.1" dur="2.5">Line one\nline two &quot;quoted&quot;.</text>'
            "</transcript>"
        )
        parsed = parse_youtube_captions_xml(xml)
        assert "\n" not in parsed
        assert "Python's async world & beyond." in parsed
        assert '"quoted"' in parsed
        assert parse_youtube_captions_xml("<broken") == ""
        assert parse_youtube_captions_xml("") == ""

    def test_fetch_youtube_transcript_prefers_en_and_handles_offline(self, monkeypatch):
        tracks = [
            {"languageCode": "es", "baseUrl": "https://www.youtube.com/api/timedtext?lang=es"},
            {
                "languageCode": "en",
                "kind": "asr",
                "baseUrl": "https://www.youtube.com/api/timedtext?lang=en&kind=asr",
            },
            {"languageCode": "en", "baseUrl": "https://www.youtube.com/api/timedtext?lang=en"},
        ]
        watch_html = f'<html><script>var x = {{"captionTracks":{json.dumps(tracks)}}};</script></html>'
        caption_xml = "<transcript><text>First point</text><text>Second &amp; final point</text></transcript>"

        requested_urls: list[str] = []

        def fake_urlopen(req, timeout=3.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            requested_urls.append(url)
            if "youtube.com/watch" in url:
                return _FakeHTTPResponse(watch_html.encode("utf-8"), url=url)
            return _FakeHTTPResponse(caption_xml.encode("utf-8"), url=url)

        monkeypatch.setattr(ctx_mod.urllib.request, "urlopen", fake_urlopen)
        transcript = fetch_youtube_transcript("dQw4w9WgXcQ")
        assert transcript == "First point Second & final point"
        assert any(u.endswith("lang=en") for u in requested_urls)

        # Offline / network error returns "" gracefully without raising
        def offline_urlopen(req, timeout=3.0):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(ctx_mod.urllib.request, "urlopen", offline_urlopen)
        assert fetch_youtube_transcript("dQw4w9WgXcQ") == ""

    def test_gather_context_video_with_and_without_captions(self, monkeypatch):
        monkeypatch.setattr(ctx_mod, "get_frontmost_app", lambda: "Google Chrome")
        monkeypatch.setattr(
            ctx_mod,
            "get_active_browser_tab",
            lambda frontmost_app="": (
                "Google Chrome",
                "System Design Basics - YouTube",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            ),
        )
        monkeypatch.setattr(ctx_mod, "fetch_youtube_transcript", lambda vid: "Load balancers distribute traffic.")

        ctx = gather_context("video")
        assert ctx.context_kind == "video"
        assert ctx.snippet_source == "youtube_transcript"
        assert "Load balancers" in ctx.snippet
        prompt = build_context_prompt("is video ko summarize karo", ctx)
        assert "YouTube Transcript: Load balancers distribute traffic." in prompt
        assert "\n" not in prompt

        # Graceful fallback when captions are disabled/unavailable -> still keeps title + URL
        monkeypatch.setattr(ctx_mod, "fetch_youtube_transcript", lambda vid: "")
        fallback_ctx = gather_context("video")
        assert fallback_ctx.snippet == ""
        assert fallback_ctx.tab_title == "System Design Basics - YouTube"
        assert "dQw4w9WgXcQ" in fallback_ctx.tab_url


class TestWebpageReaderAndPrivacyBlocklist:
    def test_extract_readable_text_strips_boilerplate(self):
        sample_html = """
        <html>
          <head>
            <title>Ignored Head</title>
            <style>body { color: red; }</style>
            <script>console.log("secret_script");</script>
          </head>
          <body>
            <header><div>Site Header Banner</div></header>
            <nav><a href="/">Home</a><a href="/pricing">Pricing</a></nav>
            <svg><text>SVG Icon Label</text></svg>
            <noscript>Enable JavaScript</noscript>
            <main>
              <h1>Async Python Guide</h1>
              <p>Event loops run   concurrent\n\tcoroutines cleanly.</p>
            </main>
            <footer>Copyright 2026 Example Corp</footer>
          </body>
        </html>
        """
        text = extract_readable_text_from_html(sample_html)
        assert "\n" not in text
        assert "Async Python Guide" in text
        assert "Event loops run concurrent coroutines cleanly." in text
        for stripped in ("secret_script", "color: red", "Site Header Banner", "Pricing", "SVG Icon", "Enable JavaScript", "Copyright 2026"):
            assert stripped not in text

    def test_sensitive_url_blocklist(self):
        blocked = [
            "https://my.1password.com/vault",
            "https://vault.bitwarden.com/#/",
            "https://lastpass.com/vault",
            "https://app.dashlane.com/",
            "https://www.paypal.com/myaccount/summary",
            "https://dashboard.stripe.com/payments",
            "https://netbanking.hdfcbank.com/netbanking/",
            "https://infinity.icicibank.com/",
            "https://retail.onlinesbi.sbi/retail/login.htm",
            "https://secure.chase.com/web/auth/",
            "https://www.bankofamerica.com/",
            "https://accounts.google.com/v3/signin",
            "https://shop.example.com/checkout",
            "https://example.com/login",
            "https://example.com/signin?next=/app",
            "https://app.example.com/account/billing",
            "http://localhost:8080/admin",
            "1password.com",
            "hdfcbank.com",
        ]
        for url in blocked:
            assert is_sensitive_url(url) is True, f"Expected sensitive block for {url}"

        allowed = [
            "https://docs.python.org/3/library/html.parser.html",
            "https://en.wikipedia.org/wiki/Python_(programming_language)",
            "https://purchase-guide.example.com/laptops",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        ]
        for url in allowed:
            assert is_sensitive_url(url) is False, f"Expected allowed URL for {url}"

    def test_fetch_webpage_text_blocks_sensitive_without_network_and_reads_safe_pages(self, monkeypatch):
        called = False

        def guarded_urlopen(req, timeout=3.0):
            nonlocal called
            called = True
            return _FakeHTTPResponse(
                b"<html><body><nav>Nav</nav><article><p>Clean article content.</p></article></body></html>"
            )

        monkeypatch.setattr(ctx_mod.urllib.request, "urlopen", guarded_urlopen)

        # Sensitive URL MUST NEVER touch network
        assert fetch_webpage_text("https://www.paypal.com/myaccount") == ""
        assert fetch_webpage_text("https://shop.example.com/checkout") == ""
        assert called is False

        # Safe URL fetches and strips boilerplate
        text = fetch_webpage_text("https://example.com/blog/python")
        assert called is True
        assert text == "Clean article content."

        # Offline error returns "" gracefully
        def fail_urlopen(req, timeout=3.0):
            raise urllib.error.URLError("offline")

        monkeypatch.setattr(ctx_mod.urllib.request, "urlopen", fail_urlopen)
        assert fetch_webpage_text("https://example.com/blog/python") == ""


class TestContextDetectionAndRewrite:
    def test_detect_context_kind_video_page_rewrite_tab_clipboard_and_normal(self):
        # Video
        assert detect_context_kind("is video ko summarize karo") == "video"
        assert detect_context_kind("summarize this video") == "video"
        assert detect_context_kind("youtube video summarize") == "video"
        assert detect_context_kind("is video ke key points") == "video"
        assert detect_context_kind("explain this video") == "video"

        # Page
        assert detect_context_kind("is page ko summarize karo") == "page"
        assert detect_context_kind("summarize this page") == "page"
        assert detect_context_kind("is article ko samjhao") == "page"
        assert detect_context_kind("read this page") == "page"
        assert detect_context_kind("summarize this article") == "page"

        # Rewrite
        assert detect_context_kind("isko polite banao") == "rewrite"
        assert detect_context_kind("isko formal banao") == "rewrite"
        assert detect_context_kind("isko professional rewrite karo") == "rewrite"
        assert detect_context_kind("rewrite this politely") == "rewrite"
        assert detect_context_kind("rewrite this formally") == "rewrite"
        assert detect_context_kind("polish this message") == "rewrite"
        assert detect_context_kind("improve this draft") == "rewrite"
        assert detect_context_kind("grammar fix karo") == "rewrite"

        # Existing tab & clipboard preserved 100%
        assert detect_context_kind("What page am I on?") == "tab"
        assert detect_context_kind("is tab mein kya hai") == "tab"
        assert detect_context_kind("browser mein kya khula hai") == "tab"
        assert detect_context_kind("isko explain karo") == "clipboard"
        assert detect_context_kind("Read my clipboard") == "clipboard"
        assert detect_context_kind("fix this error") == "clipboard"

        # Normal questions are NOT hijacked
        assert detect_context_kind("How does Python asyncio work?") is None
        assert detect_context_kind("What is the capital of France?") is None
        assert detect_context_kind("Explain binary search in simple words") is None

    def test_draft_first_rewrite_prompt_builder(self):
        ctx = ActiveContext(
            app_name="Slack",
            snippet="send the report asap i need it now",
            snippet_source="clipboard",
            context_kind="rewrite",
        )
        prompt = build_context_prompt("isko polite banao", ctx)
        assert "\n" not in prompt
        assert "[Draft-First Rewrite — App: Slack | Original: send the report asap i need it now]" in prompt
        assert "Request: isko polite banao" in prompt
        assert "Reply with ONLY the polished text ready to copy; never auto-send." in prompt

    def test_live_pty_rewrite_and_sensitive_page_guards(self, tmp_path: Path, monkeypatch):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n  auto_persona: false\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.cues = MagicMock()
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        # 1) Empty clipboard during rewrite -> speaks graceful guard & does NOT inject
        monkeypatch.setattr(
            "perla.live_pty.gather_context",
            lambda kind: ActiveContext(app_name="Mail", context_kind=kind),
        )
        app._dispatch_user_query("isko polite banao")
        assert injected == []
        spoken = app._speak_queue.get_nowait()
        assert "select ya copy" in spoken

        # 2) Non-empty clipboard during rewrite -> injects Draft-First prompt
        monkeypatch.setattr(
            "perla.live_pty.gather_context",
            lambda kind: ActiveContext(
                app_name="Mail",
                snippet="hey fix this bug today",
                snippet_source="selection",
                context_kind=kind,
            ),
        )
        app._dispatch_user_query("rewrite this formally")
        assert len(injected) == 1
        assert injected[0].startswith("[Draft-First Rewrite — App: Mail | Original: hey fix this bug today]")
        assert "never auto-send" in injected[0]

        # 3) Sensitive page -> privacy guard speaks aloud & never injects
        monkeypatch.setattr(
            "perla.live_pty.gather_context",
            lambda kind: ActiveContext(
                app_name="Google Chrome",
                tab_title="HDFC NetBanking",
                tab_url="https://netbanking.hdfcbank.com/",
                context_kind="page",
                privacy_blocked=True,
                privacy_note="Sensitive/private domain detected.",
            ),
        )
        app._dispatch_user_query("is page ko summarize karo")
        assert len(injected) == 1
        privacy_msg = app._speak_queue.get_nowait()
        assert "Privacy" in privacy_msg


class TestAutoAppAwarePersona:
    def test_detect_app_persona_coding_study_comm_and_desktop(self):
        for coding_app in (
            "Code",
            "Visual Studio Code",
            "Cursor",
            "Terminal",
            "iTerm",
            "iTerm2",
            "Xcode",
            "PyCharm",
            "WindowsTerminal",
            "PowerShell",
            "main.py - perla-live - Visual Studio Code",
        ):
            res = detect_app_persona(coding_app)
            assert res is not None and res[0] == "coding", f"Failed coding persona for {coding_app}"
            assert "[App Context: Coding" in res[1]

        for study_app in (
            "Preview",
            "Obsidian",
            "Notion",
            "Books",
            "Anki",
            "Adobe Acrobat",
            "lecture.pdf - Adobe Acrobat",
        ):
            res = detect_app_persona(study_app)
            assert res is not None and res[0] == "study", f"Failed study persona for {study_app}"
            assert "[App Context: Study" in res[1]

        for comm_app in (
            "Mail",
            "Slack",
            "WhatsApp",
            "Messages",
            "Microsoft Outlook",
            "Discord",
            "Telegram",
            "Inbox - Microsoft Outlook",
        ):
            res = detect_app_persona(comm_app)
            assert res is not None and res[0] == "communication", f"Failed comm persona for {comm_app}"
            assert "never auto-send" in res[1]

        for neutral_app in ("Finder", "Desktop", "System Settings", "Spotify", "", "Mail tips - Google Chrome"):
            assert detect_app_persona(neutral_app) is None

    def test_voice_mode_manager_manual_override_and_auto_persona_toggle(self):
        mgr = VoiceModeManager(initial_mode="normal")

        # Auto-persona off by default in format_prompt
        assert mgr.format_prompt("Explain GIL", app_name="Code") == "Explain GIL"

        # Auto-persona enabled in normal mode
        coded = mgr.format_prompt("Explain GIL", app_name="Code", auto_persona=True)
        assert coded.startswith("[App Context: Coding")
        assert coded.endswith("Explain GIL")

        # Desktop/unknown app -> no hint
        assert mgr.format_prompt("Explain GIL", app_name="Finder", auto_persona=True) == "Explain GIL"

        # Manual mode ALWAYS wins over auto_persona
        mgr.set_mode("brief")
        brief_prompt = mgr.format_prompt("Explain GIL", app_name="Obsidian", auto_persona=True)
        assert brief_prompt.startswith("[Brief Mode:")
        assert "[App Context:" not in brief_prompt

        mgr.set_mode("study")
        study_prompt = mgr.format_prompt("Explain GIL", app_name="Code", auto_persona=True)
        assert study_prompt.startswith("[Study Mode:")
        assert "[App Context:" not in study_prompt

    def test_live_pty_auto_persona_wiring_and_zero_overhead_in_manual_mode(self, tmp_path: Path, monkeypatch):
        assert ConversationConfig().auto_persona is True
        repo_cfg = load_config(REPO_ROOT / "config.yaml")
        assert repo_cfg.conversation.auto_persona is True

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            "ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n  auto_persona: true\n"
            "memory:\n  enabled: false\n",
            encoding="utf-8",
        )
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="agy", config_path=cfg_path)
        app.hud = MagicMock()
        app.cues = MagicMock()
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]

        frontmost_calls = 0

        def fake_frontmost() -> str:
            nonlocal frontmost_calls
            frontmost_calls += 1
            return "Cursor"

        monkeypatch.setattr("perla.live_pty.get_frontmost_app", fake_frontmost)

        # Normal mode + auto_persona=True -> calls get_frontmost_app() and injects coding hint
        app._dispatch_user_query("How do decorators work?")
        assert frontmost_calls == 1
        assert injected[-1].startswith("[App Context: Coding")
        assert "How do decorators work?" in injected[-1]
        app._clear_inflight_query()

        # Manual Brief mode -> does NOT call get_frontmost_app() and Brief mode wins
        app.set_voice_mode("brief", announce=False)
        app._dispatch_user_query("What is a closure?")
        assert frontmost_calls == 1
        assert injected[-1].startswith("[Brief Mode:")
        assert "[App Context:" not in injected[-1]
        app._clear_inflight_query()

        # Normal mode + auto_persona=False -> does NOT call get_frontmost_app() and clean prompt
        app.set_voice_mode("normal", announce=False)
        app.config.conversation.auto_persona = False
        app._dispatch_user_query("What is a generator?")
        assert frontmost_calls == 1
        assert injected[-1] == "What is a generator?"


class TestFreeNoSubscriptionReadmeGuide:
    def test_readme_documents_free_no_subscription_options_for_mac_and_windows(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        required_snippets = [
            "Using Perla Without Any Paid Subscription",
            "Ollama",
            "brew install ollama",
            "winget install Ollama.Ollama",
            "ollama pull qwen2.5:7b",
            "perla-live --backend ollama",
            "NVIDIA NIM",
            "build.nvidia.com",
            "https://integrate.api.nvidia.com/v1",
            "NVIDIA_API_KEY",
            "Google Gemini AI Studio",
            "aistudio.google.com",
            "Groq",
            "console.groq.com",
            "Zero-LLM Local-Only Mode",
        ]
        for snippet in required_snippets:
            assert snippet in readme, f"README.md missing expected no-subscription guide text: {snippet}"
