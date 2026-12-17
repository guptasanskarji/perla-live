"""Unit tests for Option 4: Privacy-guarded multimodal vision and zero-dep local document Q&A."""

from __future__ import annotations

import base64
import sys
import threading
import types
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

from perla.brain.streaming_client import RateLimitError, StreamResult
from perla.brain.tools import BrainToolRegistry
from perla.config import BrainConfig, load_config
from perla.live_pty import PerlaLivePTY
from perla.utils.context import detect_context_kind
from perla.utils.screen import is_screen_request
from perla.vision.capture import capture_vision_image, resize_and_encode_image
from perla.vision.documents import (
    _read_pptx_stdlib,
    _read_xlsx_stdlib,
    build_document_prompt,
    find_active_document_path,
    is_document_request,
    read_local_document,
)
from perla.vision.privacy import VisionPrivacyDecision, check_vision_privacy
from perla.vision.vision_client import (
    VISION_DEFAULT_MODELS,
    VisionClient,
    build_vision_messages,
    resolve_vision_provider_chain,
)


def _create_minimal_xlsx(dest: Path) -> Path:
    """Create a valid minimal OOXML .xlsx file using pure stdlib zipfile."""
    shared_strings = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="3" uniqueCount="3">'
        "<si><t>Item</t></si>"
        "<si><t>Amount</t></si>"
        "<si><t>Coffee</t></si>"
        "<si><t>Lunch</t></si>"
        "</sst>"
    )
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>150</v></c></row>'
        '<row r="3"><c r="A3" t="s"><v>3</v></c><c r="B3"><v>350</v></c></row>'
        "</sheetData>"
        "</worksheet>"
    )
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", shared_strings)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)
    return dest


def _create_minimal_pptx(dest: Path) -> Path:
    """Create a valid minimal OOXML .pptx file with 2 slides using pure stdlib zipfile."""
    slide1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:p>"
        "<a:r><a:t>Q4 Roadmap</a:t></a:r><a:r><a:t>Launch Perla Vision</a:t></a:r>"
        "</a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    slide2 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody><a:p>"
        "<a:r><a:t>Latency Goals</a:t></a:r><a:r><a:t>Sub-500ms voice response</a:t></a:r>"
        "</a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr("ppt/slides/slide2.xml", slide2)
        zf.writestr("ppt/slides/slide1.xml", slide1)
    return dest


class TestVisionPrivacyGuard:
    def test_blocks_password_managers_banking_otp_and_sensitive_urls(self):
        for pm in ("1Password", "Bitwarden", "Keychain Access", "KeePassXC", "LastPass", "Dashlane", "Authenticator", "Passwords"):
            dec = check_vision_privacy(app_name=pm)
            assert dec.allowed is False, f"Expected block for {pm}"
            assert dec.blocked_category == "password_manager"

        dec_url = check_vision_privacy(
            app_name="Google Chrome",
            window_title="Account Dashboard",
            tab_url="https://netbanking.hdfcbank.com/portal",
        )
        assert dec_url.allowed is False
        assert dec_url.blocked_category == "sensitive_url"

        for title in (
            "Google Chrome — Incognito",
            "Verify your OTP code",
            "HDFC NetBanking Portal",
            "Checkout — Credit Card Payment",
        ):
            dec_t = check_vision_privacy(app_name="Google Chrome", window_title=title)
            assert dec_t.allowed is False, f"Expected block for title {title!r}"
            assert dec_t.blocked_category == "sensitive_title"

    def test_allows_normal_dev_browser_and_document_screens(self):
        dec = check_vision_privacy(
            app_name="Visual Studio Code",
            window_title="live_pty.py — perla-live",
            tab_url="",
        )
        assert dec.allowed is True

        dec_web = check_vision_privacy(
            app_name="Google Chrome",
            window_title="React useEffect Docs",
            tab_url="https://react.dev/reference/react/useEffect",
        )
        assert dec_web.allowed is True


class TestVisionCaptureAndResize:
    def test_resize_and_encode_uses_sips_or_raw_png_fallback(self, tmp_path: Path, monkeypatch):
        raw_png = tmp_path / "shot.png"
        raw_png.write_bytes(b"\x89PNG\r\n\x1a\nRAW_PNG_BYTES")

        # Block Pillow to test macOS sips path
        monkeypatch.setitem(sys.modules, "PIL", None)
        monkeypatch.setitem(sys.modules, "PIL.Image", None)
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("perla.vision.capture.shutil.which", lambda name: "/usr/bin/sips" if name == "sips" else None)

        def fake_sips(cmd, **kw):
            out_idx = cmd.index("--out") + 1
            Path(cmd[out_idx]).write_bytes(b"\xff\xd8\xff\xe0FAKE_JPEG_DATA")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr("perla.vision.capture.subprocess.run", fake_sips)
        data, mime, meta = resize_and_encode_image(raw_png, max_edge=1280, jpeg_quality=82)
        assert mime == "image/jpeg"
        assert data.startswith(b"\xff\xd8\xff")
        assert meta["encoder"] == "sips"

        # Without PIL or sips -> clean raw PNG fallback
        monkeypatch.setattr("perla.vision.capture.shutil.which", lambda name: None)
        data2, mime2, meta2 = resize_and_encode_image(raw_png)
        assert mime2 == "image/png"
        assert data2.startswith(b"\x89PNG")
        assert meta2["encoder"] == "raw_png"

    def test_capture_vision_image_prefers_active_window_and_cleans_temp_files(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr("perla.vision.capture._get_macos_active_window_id", lambda: 777)
        seen_cmds: list[list[str]] = []

        def fake_run(cmd, **kw):
            seen_cmds.append(list(cmd))
            if cmd[0] == "screencapture":
                Path(cmd[-1]).write_bytes(b"\x89PNG\r\n\x1a\nWINDOW_SHOT")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            return types.SimpleNamespace(returncode=1, stdout="", stderr="")

        monkeypatch.setattr("perla.vision.capture.subprocess.run", fake_run)
        monkeypatch.setitem(sys.modules, "PIL", None)
        monkeypatch.setitem(sys.modules, "PIL.Image", None)
        monkeypatch.setattr("perla.vision.capture.shutil.which", lambda name: None)

        data, mime, meta = capture_vision_image(active_window_first=True)
        assert data == b"\x89PNG\r\n\x1a\nWINDOW_SHOT"
        assert mime == "image/png"
        assert meta["capture_scope"] == "window"
        assert any("-l" in cmd and "777" in cmd for cmd in seen_cmds)
        # Temp capture file must be cleaned up automatically
        captured_path = Path(seen_cmds[0][-1])
        assert not captured_path.exists()


class TestVisionClientPayloadAndFailover:
    def test_build_vision_messages_and_provider_cascade(self):
        img = b"\xff\xd8\xff\xe0TEST_JPEG"
        msgs = build_vision_messages("Explain this error", img, mime_type="image/jpeg")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        user_content = msgs[1]["content"]
        assert user_content[0] == {"type": "text", "text": "Explain this error"}
        data_uri = user_content[1]["image_url"]["url"]
        assert data_uri.startswith("data:image/jpeg;base64,")
        assert base64.b64decode(data_uri.split(",", 1)[1]) == img

        env = {
            "GEMINI_API_KEY": "gem-secret-123",
            "NVIDIA_API_KEY": "nv-secret-456",
            "GROQ_API_KEY": "gsk-secret-789",
        }
        chain = resolve_vision_provider_chain(
            BrainConfig(provider="auto"),
            environ=env,
            ollama_probe=lambda url: True,
        )
        names = [p.name for p in chain]
        assert names == ["gemini", "nvidia", "groq", "ollama"]
        assert chain[0].model == VISION_DEFAULT_MODELS["gemini"] == "gemini-2.5-flash"
        assert chain[1].model == "qwen/qwen2.5-vl-72b-instruct"
        assert chain[2].model == "meta-llama/llama-4-scout-17b-16e-instruct"
        assert chain[3].model == "qwen2.5vl:7b"

    def test_vision_client_failover_streams_clauses(self):
        attempted: list[str] = []

        class FakeStreamingClient:
            def stream_chat(self, provider, messages, **kwargs):
                attempted.append(provider.name)
                if provider.name == "gemini":
                    raise RateLimitError("429 quota", provider="gemini", status_code=429)
                on_tok = kwargs.get("on_token")
                reply = "Screen pe TypeError dikh raha hai. Line 42 pe null check add kar do."
                if on_tok:
                    for ch in reply.split(" "):
                        on_tok(ch + " ")
                return StreamResult(content=reply, ttft_ms=85.0, total_ms=210.0)

        vc = VisionClient(
            config=BrainConfig(provider="auto"),
            client=FakeStreamingClient(),  # type: ignore[arg-type]
            environ={"GEMINI_API_KEY": "g1", "GROQ_API_KEY": "g2"},
            ollama_probe=lambda url: False,
        )
        clauses: list[str] = []
        res = vc.analyze_image(
            b"\xff\xd8\xffJPEG",
            "Is error ko samjhao",
            on_clause=clauses.append,
        )
        assert attempted == ["gemini", "groq"]
        assert res.provider == "groq"
        assert "TypeError" in res.text
        assert len(clauses) >= 1


class TestZeroDepDocumentReaders:
    def test_csv_and_tsv_reader_computes_numeric_stats(self, tmp_path: Path):
        csv_file = tmp_path / "sales.csv"
        csv_file.write_text(
            "Product,Revenue,Units\nAlpha,100.5,2\nBeta,249.5,3\nGamma,150,5\n",
            encoding="utf-8",
        )
        doc = read_local_document(csv_file)
        assert doc.error == ""
        assert doc.kind == "csv"
        assert doc.stats["row_count"] == 3
        assert doc.stats["numeric_columns"]["Revenue"]["sum"] == 500.0
        assert doc.stats["numeric_columns"]["Units"]["sum"] == 10.0
        assert doc.stats["numeric_columns"]["Units"]["max"] == 5.0
        assert "sum=500.0" in doc.text

        tsv_file = tmp_path / "data.tsv"
        tsv_file.write_text("Name\tScore\nA\t10\nB\t20\n", encoding="utf-8")
        tdoc = read_local_document(tsv_file)
        assert tdoc.kind == "tsv"
        assert tdoc.stats["numeric_columns"]["Score"]["mean"] == 15.0

    def test_xlsx_stdlib_xml_reader_computes_totals(self, tmp_path: Path):
        xlsx_file = _create_minimal_xlsx(tmp_path / "expenses.xlsx")
        doc = _read_xlsx_stdlib(xlsx_file)
        assert doc.error == ""
        assert doc.kind == "xlsx"
        assert doc.stats["row_count"] == 2
        assert doc.stats["numeric_columns"]["Amount"]["sum"] == 500.0
        assert "Coffee" in doc.text and "Lunch" in doc.text

    def test_pptx_stdlib_xml_reader_extracts_slides_in_order(self, tmp_path: Path):
        pptx_file = _create_minimal_pptx(tmp_path / "deck.pptx")
        doc = _read_pptx_stdlib(pptx_file)
        assert doc.error == ""
        assert doc.kind == "pptx"
        assert doc.stats["slide_count"] == 2
        assert doc.text.index("Slide 1:") < doc.text.index("Slide 2:")
        assert "Launch Perla Vision" in doc.text
        assert "Sub-500ms voice response" in doc.text

    def test_markdown_bounded_read_sensitive_file_block_and_pdf_fallback(self, tmp_path: Path, monkeypatch):
        md_file = tmp_path / "notes.md"
        md_file.write_text("# Design\n" + ("hello world " * 200), encoding="utf-8")
        doc = read_local_document(md_file, max_chars=200)
        assert doc.kind == "text"
        assert doc.truncated is True
        assert doc.text.endswith("... [truncated]")

        # Sensitive files blocked
        env_file = tmp_path / ".env"
        env_file.write_text("SECRET_KEY=abc\n", encoding="utf-8")
        blocked = read_local_document(env_file)
        assert blocked.error != "" and "Privacy" in blocked.error

        # PDF fallback when extractors unavailable
        pdf_file = tmp_path / "scanned.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")
        for mod in ("pypdf", "pypdfium2", "fitz", "Quartz", "Foundation"):
            monkeypatch.setitem(sys.modules, mod, None)
        monkeypatch.setattr("perla.vision.documents.shutil.which", lambda name: None)
        pdf_doc = read_local_document(pdf_file)
        assert pdf_doc.kind == "pdf"
        assert "screen dekho" in pdf_doc.error.lower()

        # PDF pdftotext CLI fallback success
        monkeypatch.setattr(
            "perla.vision.documents.shutil.which",
            lambda name: "/usr/bin/pdftotext" if name == "pdftotext" else None,
        )
        monkeypatch.setattr(
            "perla.vision.documents.subprocess.run",
            lambda cmd, **kw: types.SimpleNamespace(returncode=0, stdout="Quarterly report summary text."),
        )
        pdf_ok = read_local_document(pdf_file)
        assert pdf_ok.error == ""
        assert "Quarterly report summary text." in pdf_ok.text
        assert pdf_ok.stats["extractor"] == "pdftotext"

        # Active document finder picks up explicit path or clipboard path
        assert find_active_document_path(f"Summarize {md_file}") == md_file
        prompt = build_document_prompt("Summarize this", doc)
        assert "notes.md" in prompt and "Summarize this" in prompt


class TestVisionAndDocumentRoutingAndTools:
    def test_voice_triggers_and_live_pty_privacy_blocked_vision_and_doc_dispatch(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        # Vision triggers
        assert is_screen_request("screen dekho") is True
        assert is_screen_request("is error ko samjhao") is True
        assert is_screen_request("what is on my screen") is True
        assert is_screen_request("look at my screen") is True

        # Document triggers
        for phrase in (
            "is pdf ko summarize karo",
            "is slide ko samjhao",
            "is sheet ka total batao",
            "is excel ko samjhao",
            "is document ko explain karo",
            "summarize this pdf",
            "summarize this document",
        ):
            assert is_document_request(phrase) is True, f"Should match document request: {phrase!r}"
            assert detect_context_kind(phrase) == "document"

        # PerlaLivePTY vision privacy guard blocks BEFORE capture_screen/capture_vision_image is called!
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("ui:\n  enabled: false\nconversation:\n  vad_enabled: false\n", encoding="utf-8")
        app = PerlaLivePTY(load_config(cfg_path), tmp_path, backend="auto", config_path=cfg_path)
        app.hud = MagicMock()
        app.cues = MagicMock()

        monkeypatch.setattr(
            "perla.live_pty.check_active_screen_privacy",
            lambda: (
                VisionPrivacyDecision(
                    allowed=False,
                    blocked_category="password_manager",
                    reason="Privacy ke liye blocked.",
                ),
                {"app_name": "1Password"},
            ),
        )
        capture_called = {"count": 0}

        def _fail_capture(*a, **kw):
            capture_called["count"] += 1
            raise AssertionError("Must NEVER capture pixels when privacy guard blocks!")

        monkeypatch.setattr("perla.live_pty.capture_vision_image", _fail_capture)
        monkeypatch.setattr("perla.live_pty.capture_screen", _fail_capture)

        app._dispatch_user_query("screen dekho")
        assert capture_called["count"] == 0
        assert app._speak_queue.get_nowait() == "Privacy ke liye blocked."

        # Standalone vision path streams clauses when allowed
        monkeypatch.setattr(
            "perla.live_pty.check_active_screen_privacy",
            lambda: (VisionPrivacyDecision(allowed=True), {"app_name": "Code"}),
        )
        monkeypatch.setattr(
            "perla.live_pty.capture_vision_image",
            lambda: (b"\xff\xd8\xffJPEG", "image/jpeg", {"capture_scope": "window"}),
        )
        done_evt = threading.Event()

        def fake_analyze(img_bytes, prompt, mime_type="image/jpeg", on_clause=None, **kw):
            if on_clause:
                on_clause("Line 10 pe syntax error hai.")
            done_evt.set()
            return types.SimpleNamespace(text="Line 10 pe syntax error hai.", error="")

        app.vision.analyze_image = fake_analyze  # type: ignore[method-assign]
        app._dispatch_user_query("is error ko samjhao")
        assert done_evt.wait(timeout=1.5) is True
        item = app._speak_queue.get(timeout=1.0)
        assert item == ("__clause__", "Line 10 pe syntax error hai.")

        # Document Q&A routing in PerlaLivePTY
        csv_file = tmp_path / "budget.csv"
        csv_file.write_text("Category,Cost\nFood,200\nTravel,300\n", encoding="utf-8")
        injected: list[str] = []
        app._inject_prompt = injected.append  # type: ignore[method-assign]
        monkeypatch.setattr("perla.live_pty.find_active_document_path", lambda user_text="": csv_file)

        app._dispatch_user_query("is sheet ka total batao")
        assert len(injected) == 1
        assert "budget.csv" in injected[0]
        assert "sum=500.0" in injected[0]

    def test_brain_tools_register_read_local_document_and_privacy_guarded_screen(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        reg = BrainToolRegistry()
        tool_names = [s["function"]["name"] for s in reg.schemas()]
        assert "read_local_document" in tool_names
        assert "inspect_active_screen" in tool_names

        csv_file = tmp_path / "metrics.csv"
        csv_file.write_text("Metric,Value\nA,10\nB,30\n", encoding="utf-8")
        out_doc = reg.execute("read_local_document", {"path": str(csv_file)})
        assert "metrics.csv" in out_doc and "sum=40.0" in out_doc

        monkeypatch.setattr(
            "perla.vision.privacy.check_active_screen_privacy",
            lambda: (
                VisionPrivacyDecision(
                    allowed=False,
                    blocked_category="password_manager",
                    reason="1Password blocked.",
                ),
                {"app_name": "1Password"},
            ),
        )
        out_screen = reg.execute("inspect_active_screen", {"question": "What is on screen?"})
        assert "Blocked for privacy" in out_screen
