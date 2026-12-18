"""Comprehensive tests for V3-2 Telegram Superpowers:
1. Phone Photo Vision/OCR & Document Q&A
2. Fail-Closed Laptop File Delivery (`sendDocument`)
3. Personal Natural-Language Recurring Automations + ProactiveScheduler + Dashboard API
"""

from __future__ import annotations

import http.client
import json
import os
import stat
import threading
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from perla.bridge import (
    MAX_INCOMING_DOC_BYTES,
    MAX_OUTBOUND_FILE_BYTES,
    TelegramBridge,
    TelegramHTTPClient,
    build_bridge_from_config,
    is_allowed_outbound_file,
    load_telegram_chat_history,
    parse_outbound_file_request,
)
from perla.config import PerlaConfig, load_config
from perla.memory import PersonalMemoryManager
from perla.proactive import (
    SILENT_PILL,
    SPEAK,
    PersonalAutomationManager,
    ProactiveNotification,
    ProactiveScheduler,
)
from perla.proactive import automations as automations_mod
from perla.rag import SecondBrainIndex
from perla.utils.notes_timers import NotesAndTimersManager
from perla.vision.vision_client import NO_VISION_PROVIDER_MESSAGE, VisionResult
from perla.web.dashboard import DashboardPaths, DashboardServer


class _FakeTelegramAPI:
    """In-memory Telegram API client recording outbound calls and serving mock inbound files."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files: dict[str, bytes] = dict(files or {})
        self.sent_messages: list[tuple[str, str]] = []
        self.sent_documents: list[tuple[str, Path, str]] = []
        self.get_file_calls: list[str] = []
        self.download_calls: list[tuple[str, Path]] = []

    def send_message(self, chat_id: Any, text: str) -> dict[str, Any]:
        self.sent_messages.append((str(chat_id), text))
        return {"ok": True}

    def send_document(self, chat_id: Any, file_path: Path, caption: str = "") -> dict[str, Any]:
        self.sent_documents.append((str(chat_id), Path(file_path), caption))
        return {"ok": True}

    def get_file(self, file_id: str) -> dict[str, Any]:
        self.get_file_calls.append(file_id)
        if file_id in self.files:
            return {"file_id": file_id, "file_path": f"remote/{file_id}"}
        return {}

    def download_file(
        self,
        remote_file_path: str,
        dest_path: Path,
        *,
        timeout: float = 20.0,
        max_bytes: int = MAX_INCOMING_DOC_BYTES,
    ) -> Path:
        fid = remote_file_path.split("/", 1)[-1]
        data = self.files[fid]
        if len(data) > max_bytes:
            raise RuntimeError("oversized")
        dest_path.write_bytes(data)
        self.download_calls.append((remote_file_path, dest_path))
        return dest_path


class _StubVisionClient:
    def __init__(self, reply: str = "Receipt total is Rs 450.", error: str = "") -> None:
        self.reply = reply
        self.error = error
        self.calls: list[tuple[bytes, str, str]] = []

    def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        *,
        mime_type: str = "image/jpeg",
        **kwargs: Any,
    ) -> VisionResult:
        self.calls.append((image_bytes, prompt, mime_type))
        return VisionResult(
            text=self.reply,
            provider="gemini" if not self.error else "",
            model="gemini-2.5-flash" if not self.error else "",
            error=self.error,
        )


class _StubBrain:
    def __init__(self, prefix: str = "BrainAnswer") -> None:
        self.calls: list[str] = []
        self.prefix = prefix

    def respond(self, text: str, **kwargs: Any) -> Any:
        self.calls.append(text)
        return SimpleNamespace(text=f"{self.prefix}: {text[:80]}", error="")


def _make_sample_pptx(dest: Path, slides: list[str]) -> Path:
    with zipfile.ZipFile(dest, "w") as zf:
        for idx, body in enumerate(slides, start=1):
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml)
    return dest


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    csrf: str | None = None,
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": f"127.0.0.1:{port}"}
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if csrf is not None:
        headers["X-Perla-CSRF"] = csrf
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(raw) if raw else {}


# ---------------------------------------------------------------------------
# 1. Phone Photo Vision/OCR & Document Q&A
# ---------------------------------------------------------------------------


class TestTelegramPhotoAndDocumentQA:
    def test_photo_vision_picks_largest_under_10mb_cleans_temp_and_saves_todo(self, tmp_path: Path):
        mem = PersonalMemoryManager(memory_dir=tmp_path / "mem")
        nt = NotesAndTimersManager(notes_path=tmp_path / "notes.md", state_path=tmp_path / "tasks.json")
        chat_log = tmp_path / "tg_chat.jsonl"
        api = _FakeTelegramAPI(
            {
                "small_id": b"\xff\xd8\xffSMALL",
                "best_id": b"\xff\xd8\xffBEST_JPEG_DATA",
                "huge_id": b"X" * 10,
            }
        )
        vision = _StubVisionClient(reply="Electricity bill Rs 1850 due on 25 Dec")
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="777001",
            memory=mem,
            notes_timers=nt,
            vision=vision,  # type: ignore[arg-type]
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
            automations=PersonalAutomationManager(path=tmp_path / "automations.json"),
        )
        try:
            reply = bridge.handle_update(
                {
                    "update_id": 10,
                    "message": {
                        "chat": {"id": 777001},
                        "caption": "Bill ka total nikalo aur todo add karo",
                        "photo": [
                            {"file_id": "small_id", "file_size": 12_000, "width": 320, "height": 240},
                            {"file_id": "best_id", "file_size": 450_000, "width": 1280, "height": 960},
                            {"file_id": "huge_id", "file_size": 12 * 1024 * 1024, "width": 4000, "height": 3000},
                        ],
                    },
                }
            )
            assert reply is not None
            assert "1850" in reply
            assert "[Saved to todos]" in reply
            assert api.get_file_calls == ["best_id"]
            assert len(vision.calls) == 1
            assert vision.calls[0][0] == b"\xff\xd8\xffBEST_JPEG_DATA"
            assert vision.calls[0][2] == "image/jpeg"
            # Temp file MUST be deleted in finally!
            assert len(api.download_calls) == 1
            assert not api.download_calls[0][1].exists()
            # Todo persisted
            todos = nt.get_pending_todos(limit=5)
            assert any("1850" in t for t in todos)
            # Recorded in telegram_chat.jsonl with [Photo] prefix
            hist = load_telegram_chat_history(chat_log)
            assert len(hist) == 2
            assert hist[0]["direction"] == "in"
            assert hist[0]["text"].startswith("[Photo] Bill ka total")
            assert hist[1]["route"] == "vision"
        finally:
            nt.shutdown()

    def test_photo_no_vision_provider_returns_safe_fallback_and_oversized_rejected(self, tmp_path: Path):
        api = _FakeTelegramAPI({"p1": b"\xff\xd8\xffIMG"})
        vision = _StubVisionClient(reply=NO_VISION_PROVIDER_MESSAGE, error="no_vision_provider")
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="777001",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
            vision=vision,  # type: ignore[arg-type]
            chat_log_path=tmp_path / "chat.jsonl",
            api_client=api,  # type: ignore[arg-type]
            automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
        )
        try:
            r1 = bridge.handle_update(
                {
                    "update_id": 11,
                    "message": {
                        "chat": {"id": 777001},
                        "photo": [{"file_id": "p1", "file_size": 5000}],
                    },
                }
            )
            assert r1 == NO_VISION_PROVIDER_MESSAGE
            # Oversized photo (>10 MB) rejected without downloading
            r2 = bridge.handle_update(
                {
                    "update_id": 12,
                    "message": {
                        "chat": {"id": 777001},
                        "photo": [{"file_id": "p_big", "file_size": 11 * 1024 * 1024}],
                    },
                }
            )
            assert r2 is not None and "10 MB" in r2
            assert "p_big" not in api.get_file_calls
        finally:
            bridge.notes_timers.shutdown()

    def test_document_qa_csv_pptx_image_and_15mb_cap(self, tmp_path: Path):
        pptx_file = _make_sample_pptx(tmp_path / "deck.pptx", ["Q4 Launch Plan", "Revenue target 2M"])
        csv_bytes = b"Item,Amount\nHosting,120\nDomain,30\n"
        png_bytes = b"\x89PNG\r\n\x1a\nFAKEPNG"

        api = _FakeTelegramAPI(
            {
                "doc_csv": csv_bytes,
                "doc_pptx": pptx_file.read_bytes(),
                "doc_png": png_bytes,
            }
        )
        vision = _StubVisionClient(reply="Screenshot shows green build passing.")
        brain = _StubBrain("FallbackBrain")
        agy_prompts: list[str] = []
        agy_ok = {"enabled": True}

        def fake_agy(prompt: str, timeout: float = 90.0) -> tuple[bool, str]:
            agy_prompts.append(prompt)
            if agy_ok["enabled"]:
                return (True, "AGY summary: total amount is 150.")
            return (False, "agy unavailable")

        chat_log = tmp_path / "chat.jsonl"
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="777002",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
            brain=brain,  # type: ignore[arg-type]
            vision=vision,  # type: ignore[arg-type]
            agy_responder=fake_agy,
            route_to_agy=True,
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
            automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
        )
        try:
            # 1. CSV document -> routed strictly to isolated StandaloneBrain (NEVER raw into agy PTY!)
            r_csv = bridge.handle_update(
                {
                    "update_id": 20,
                    "message": {
                        "chat": {"id": 777002},
                        "caption": "Total amount kya hai?",
                        "document": {
                            "file_id": "doc_csv",
                            "file_name": "../../expenses.csv",
                            "file_size": len(csv_bytes),
                        },
                    },
                }
            )
            assert r_csv is not None and r_csv.startswith("FallbackBrain:")
            assert len(agy_prompts) == 0
            assert len(brain.calls) == 1
            assert "expenses.csv" in brain.calls[0]
            assert "150" in brain.calls[0]  # numeric column sum computed by read_local_document!
            assert not api.download_calls[-1][1].exists()

            # 2. PPTX document -> also routed strictly to isolated StandaloneBrain
            agy_ok["enabled"] = False
            r_pptx = bridge.handle_update(
                {
                    "update_id": 21,
                    "message": {
                        "chat": {"id": 777002},
                        "document": {
                            "file_id": "doc_pptx",
                            "file_name": "roadmap.pptx",
                            "file_size": pptx_file.stat().st_size,
                        },
                    },
                }
            )
            assert r_pptx is not None and r_pptx.startswith("FallbackBrain:")
            assert len(agy_prompts) == 0
            assert len(brain.calls) == 2
            assert "Q4 Launch Plan" in brain.calls[1]
            assert not api.download_calls[-1][1].exists()

            # 3. Image sent as document (.png) -> routed straight to VisionClient
            r_png = bridge.handle_update(
                {
                    "update_id": 22,
                    "message": {
                        "chat": {"id": 777002},
                        "caption": "Build status batao",
                        "document": {
                            "file_id": "doc_png",
                            "file_name": "ci_status.png",
                            "file_size": len(png_bytes),
                        },
                    },
                }
            )
            assert r_png == "Screenshot shows green build passing."
            assert vision.calls[-1][2] == "image/png"
            assert not api.download_calls[-1][1].exists()

            # 4. Incoming document > 15 MB rejected cleanly BEFORE downloading
            r_huge = bridge.handle_update(
                {
                    "update_id": 23,
                    "message": {
                        "chat": {"id": 777002},
                        "document": {
                            "file_id": "doc_huge",
                            "file_name": "archive.pdf",
                            "file_size": 16 * 1024 * 1024,
                        },
                    },
                }
            )
            assert r_huge is not None and "15 MB" in r_huge
            assert "doc_huge" not in api.get_file_calls

            # Check chat history recorded [Document: <name>] entries
            hist = load_telegram_chat_history(chat_log)
            in_texts = [h["text"] for h in hist if h["direction"] == "in"]
            assert any("[Document: expenses.csv]" in t for t in in_texts)
            assert any("[Document: roadmap.pptx]" in t for t in in_texts)
            assert any("[Document: ci_status.png]" in t for t in in_texts)
        finally:
            bridge.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 2. Fail-Closed Laptop File Delivery (`sendDocument`)
# ---------------------------------------------------------------------------


class TestFailClosedOutboundFileDelivery:
    def test_is_allowed_outbound_file_security_boundaries(self, tmp_path: Path):
        allowed_dir = tmp_path / "Documents"
        allowed_dir.mkdir()
        outside_dir = tmp_path / "Outside"
        outside_dir.mkdir()

        # 1. Valid regular file inside allowlist
        safe_pdf = allowed_dir / "resume.pdf"
        safe_pdf.write_bytes(b"%PDF-1.4 safe resume content")
        ok, reason = is_allowed_outbound_file(safe_pdf, [allowed_dir])
        assert ok is True, reason

        # 2. Outside allowlist -> blocked
        outside_file = outside_dir / "secret_notes.txt"
        outside_file.write_text("outside", encoding="utf-8")
        ok, _ = is_allowed_outbound_file(outside_file, [allowed_dir])
        assert ok is False

        # 3. Symlink inside allowlist escaping outside -> blocked!
        escape_link = allowed_dir / "innocent_link.pdf"
        escape_link.symlink_to(outside_file)
        ok, reason = is_allowed_outbound_file(escape_link, [allowed_dir])
        assert ok is False
        assert "outside" in reason.lower() or "denied" in reason.lower()

        # 4. Sensitive filenames & extensions inside allowlist -> ALL blocked!
        blocked_names = [
            ".env",
            ".env.local",
            "secrets.env",
            "id_rsa",
            "server.pem",
            "private.key",
            "cert.p12",
            "second_brain.db",
            "app.sqlite",
            "data.sqlite3",
            "voiceprint.npy",
        ]
        for fname in blocked_names:
            f = allowed_dir / fname
            f.write_bytes(b"sensitive")
            ok, _ = is_allowed_outbound_file(f, [allowed_dir])
            assert ok is False, f"{fname} must be hard-blocked!"

        # 5. Sensitive directories inside allowlist (.ssh, .aws, .gnupg, .kube, .perla) -> blocked!
        for sens_dir_name in (".ssh", ".aws", ".gnupg", ".kube", ".perla"):
            d = allowed_dir / sens_dir_name
            d.mkdir()
            sf = d / "config.txt"
            sf.write_text("sensitive", encoding="utf-8")
            ok, _ = is_allowed_outbound_file(sf, [allowed_dir])
            assert ok is False, f"{sens_dir_name}/config.txt must be hard-blocked!"

        # 6. Directory (non-regular file) -> blocked!
        sub_dir = allowed_dir / "folder"
        sub_dir.mkdir()
        ok, reason = is_allowed_outbound_file(sub_dir, [allowed_dir])
        assert ok is False
        assert "regular" in reason.lower()

        # 7. FIFO (named pipe) -> blocked!
        if os.name == "posix":
            fifo_path = allowed_dir / "pipe.txt"
            os.mkfifo(fifo_path)
            ok, reason = is_allowed_outbound_file(fifo_path, [allowed_dir])
            assert ok is False
            assert "regular" in reason.lower()

        # 8. File > 45 MB -> blocked! (sparse file, zero actual disk bloat)
        huge_file = allowed_dir / "huge_video.bin"
        with open(huge_file, "wb") as fh:
            fh.seek(MAX_OUTBOUND_FILE_BYTES + 1024)
            fh.write(b"\x00")
        ok, reason = is_allowed_outbound_file(huge_file, [allowed_dir])
        assert ok is False
        assert "45 MB" in reason

    def test_send_document_real_local_http_multipart(self, tmp_path: Path):
        captured: dict[str, Any] = {}

        class _MockTGHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                captured["path"] = self.path
                captured["content_type"] = self.headers.get("Content-Type", "")
                captured["body"] = self.rfile.read(length)
                resp = json.dumps({"ok": True, "result": {"message_id": 99}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        srv = HTTPServer(("127.0.0.1", 0), _MockTGHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            sample = tmp_path / "resume.pdf"
            sample.write_bytes(b"%PDF-1.4 HELLO_PERLA_DOC")
            client = TelegramHTTPClient(
                "123456:TESTTOKEN",
                base_url=f"http://127.0.0.1:{srv.server_address[1]}",
            )
            res = client.send_document("555123", sample, caption="Sent from laptop: resume.pdf")
            assert res == {"message_id": 99}
            assert captured["path"].endswith("/sendDocument")
            assert "multipart/form-data; boundary=" in captured["content_type"]
            body_bytes = captured["body"]
            assert b'name="document"; filename="resume.pdf"' in body_bytes
            assert b"Content-Type: application/octet-stream" in body_bytes
            assert b"Sent from laptop: resume.pdf" in body_bytes
            assert b"%PDF-1.4 HELLO_PERLA_DOC" in body_bytes
        finally:
            srv.shutdown()
            srv.server_close()

    def test_outbound_file_triggers_match_ambiguity_rag_and_refusal(self, tmp_path: Path):
        docs = tmp_path / "Documents"
        docs.mkdir()
        rag_dir = tmp_path / "Notes"
        rag_dir.mkdir()
        secret_out = tmp_path / "outside_secret.txt"
        secret_out.write_text("top secret", encoding="utf-8")

        resume = docs / "resume.pdf"
        resume.write_bytes(b"%PDF-1.4 Resume")
        inv1 = docs / "invoice_jan.pdf"
        inv1.write_bytes(b"%PDF-1.4 Jan")
        inv2 = docs / "invoice_feb.pdf"
        inv2.write_bytes(b"%PDF-1.4 Feb")
        dot_env = docs / ".env"
        dot_env.write_text("SECRET_KEY=abc", encoding="utf-8")
        bad_link = docs / "leaked.txt"
        bad_link.symlink_to(secret_out)

        guide = rag_dir / "architecture_guide.md"
        guide.write_text("# Perla Architecture\nZero-port Telegram superpowers.\n", encoding="utf-8")
        rag = SecondBrainIndex(db_path=tmp_path / "rag.db")
        rag.index_folders([rag_dir])

        # Verify parser for English + Hinglish triggers
        assert parse_outbound_file_request("send file resume.pdf") == "resume.pdf"
        assert parse_outbound_file_request("send my resume pdf") == "resume pdf"
        assert parse_outbound_file_request("mera resume pdf bhej do") == "resume pdf"
        assert parse_outbound_file_request("resume file telegram par bhej do") == "resume"
        assert parse_outbound_file_request("document bhej do invoice") == "invoice"
        assert parse_outbound_file_request("bhej do resume.pdf") == "resume.pdf"
        assert parse_outbound_file_request("send weather") is None

        api = _FakeTelegramAPI()
        chat_log = tmp_path / "chat.jsonl"
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="888001",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "mem"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
            rag_index=rag,
            allowed_send_dirs=[docs, rag_dir],
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
            automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
        )
        try:
            # 1. Hinglish clear single match -> sendDocument called!
            r1 = bridge.handle_update(
                {"update_id": 30, "message": {"chat": {"id": 888001}, "text": "mera resume pdf bhej do"}}
            )
            assert r1 is not None and "resume.pdf" in r1
            assert len(api.sent_documents) == 1
            assert api.sent_documents[0][1].name == "resume.pdf"
            assert api.sent_documents[0][2] == "Sent from laptop: resume.pdf"

            # 2. Ambiguous matches -> numbered list of safe filenames, NO document sent yet!
            r2 = bridge.handle_update(
                {"update_id": 31, "message": {"chat": {"id": 888001}, "text": "document bhej do invoice"}}
            )
            assert r2 is not None
            assert "1." in r2 and "2." in r2
            assert "invoice_jan.pdf" in r2 and "invoice_feb.pdf" in r2
            assert len(api.sent_documents) == 1

            # 3. Exact filename disambiguation -> sends exact file
            r3 = bridge.handle_update(
                {"update_id": 32, "message": {"chat": {"id": 888001}, "text": "send file invoice_feb.pdf"}}
            )
            assert r3 is not None and "invoice_feb.pdf" in r3
            assert len(api.sent_documents) == 2
            assert api.sent_documents[-1][1].name == "invoice_feb.pdf"

            # 4. RAG-indexed file match inside allowed rag_dir -> sent!
            r4 = bridge.handle_update(
                {"update_id": 33, "message": {"chat": {"id": 888001}, "text": "send file architecture_guide.md"}}
            )
            assert r4 is not None and "architecture_guide.md" in r4
            assert len(api.sent_documents) == 3

            # 5. Sensitive file (.env) -> politely refused, NEVER sent!
            r5 = bridge.handle_update(
                {"update_id": 34, "message": {"chat": {"id": 888001}, "text": "send file .env"}}
            )
            assert r5 is not None and ("blocked" in r5.lower() or "security" in r5.lower())
            assert len(api.sent_documents) == 3

            # 6. Symlink escaping allowlist -> politely refused, NEVER sent!
            r6 = bridge.handle_update(
                {"update_id": 35, "message": {"chat": {"id": 888001}, "text": "send file leaked.txt"}}
            )
            assert r6 is not None and ("blocked" in r6.lower() or "denied" in r6.lower())
            assert len(api.sent_documents) == 3
        finally:
            bridge.notes_timers.shutdown()

    def test_config_and_build_bridge_merge_rag_folders(self, tmp_path: Path):
        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        assert cfg.bridge.telegram.max_outbound_file_mb == 45
        assert "~/Documents" in cfg.bridge.telegram.send_file_allowed_dirs
        assert "~/Desktop" in cfg.bridge.telegram.send_file_allowed_dirs
        assert "~/Downloads" in cfg.bridge.telegram.send_file_allowed_dirs

        custom_cfg = PerlaConfig()
        custom_cfg.bridge.telegram.send_file_allowed_dirs = [str(tmp_path / "Docs")]
        custom_cfg.rag.folders = [str(tmp_path / "SecondBrain")]
        bridge = build_bridge_from_config(
            custom_cfg,
            memory=PersonalMemoryManager(memory_dir=tmp_path / "m"),
            notes_timers=NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "t.json"),
            brain=SimpleNamespace(respond=lambda *a, **k: SimpleNamespace(text="ok", error="")),  # type: ignore[arg-type]
            automations=PersonalAutomationManager(path=tmp_path / "auto.json"),
            allow_headless_agy=False,
        )
        try:
            dirs_str = [str(d) for d in bridge.allowed_send_dirs]
            assert str(tmp_path / "Docs") in dirs_str
            assert str(tmp_path / "SecondBrain") in dirs_str
        finally:
            bridge.notes_timers.shutdown()


# ---------------------------------------------------------------------------
# 3. Personal Recurring Automations, ProactiveScheduler & Dashboard API
# ---------------------------------------------------------------------------


class TestPersonalAutomationsAndDashboard:
    def test_natural_language_create_list_pause_resume_delete_and_safety(self, tmp_path: Path):
        auto_path = tmp_path / "automations.json"
        mgr = PersonalAutomationManager(path=auto_path)

        # 1. Hinglish daily weather + todos on Telegram
        r1 = mgr.handle("har roz subah 9 baje weather aur todos telegram par bhej dena", source="voice")
        assert r1.matched and r1.rule is not None
        assert r1.rule.schedule_kind == "daily"
        assert (r1.rule.hour, r1.rule.minute) == (9, 0)
        assert r1.rule.weekday is None
        assert r1.rule.channel == "telegram"
        assert r1.rule.action_kind == "digest"

        # 2. English daily 8:30 am weather + calendar on Telegram
        r2 = mgr.handle("every day at 8:30 am send weather and calendar on telegram", source="telegram")
        assert r2.matched and r2.rule is not None
        assert r2.rule.schedule_kind == "daily"
        assert (r2.rule.hour, r2.rule.minute) == (8, 30)
        assert r2.rule.channel == "telegram"
        assert r2.rule.action_kind == "digest"

        # 3. Hinglish weekly Monday 10am reminder (defaults to voice when source="voice")
        r3 = mgr.handle("har monday subah 10 baje weekly review yaad dilana", source="voice")
        assert r3.matched and r3.rule is not None
        assert r3.rule.schedule_kind == "weekly"
        assert r3.rule.weekday == 0
        assert (r3.rule.hour, r3.rule.minute) == (10, 0)
        assert r3.rule.channel == "voice"
        assert r3.rule.action_kind == "reminder"
        assert "weekly review" in r3.rule.query.lower()

        # 4. English weekly Friday 6pm pending todos on Telegram
        r4 = mgr.handle("every friday at 6 pm send my pending todos on telegram", source="telegram")
        assert r4.matched and r4.rule is not None
        assert r4.rule.schedule_kind == "weekly"
        assert r4.rule.weekday == 4
        assert (r4.rule.hour, r4.rule.minute) == (18, 0)
        assert r4.rule.channel == "telegram"
        assert r4.rule.action_kind == "todos"

        # 5. Short form daily morning briefing
        r5 = mgr.handle("daily 9am morning briefing on telegram", source="telegram")
        assert r5.matched and r5.rule is not None
        assert (r5.rule.hour, r5.rule.minute) == (9, 0)
        assert r5.rule.action_kind == "digest"

        # File perms 0600 on POSIX
        if os.name == "posix":
            mode = stat.S_IMODE(auto_path.stat().st_mode)
            assert mode == 0o600

        # List, Pause, Resume, Delete
        lst = mgr.handle("mere automations batao")
        assert lst.matched and "#1" in lst.message and "#5" in lst.message

        p = mgr.handle("automation 1 pause karo")
        assert p.matched and p.rule is not None and p.rule.enabled is False

        res = mgr.handle("resume automation 1")
        assert res.matched and res.rule is not None and res.rule.enabled is True

        d = mgr.handle("automation 5 delete karo")
        assert d.matched and len(mgr.list_rules()) == 4

        # Destructive / shell / lock commands MUST be refused!
        for bad_cmd in (
            "har roz subah 9 baje sudo rm -rf / run karo",
            "every day at 10 pm shutdown my mac",
            "daily 8am lock my screen",
        ):
            blocked = mgr.handle(bad_cmd, source="telegram")
            assert blocked.matched and blocked.action == "blocked"
            assert len(mgr.list_rules()) == 4

        # Verify conftest isolated DEFAULT_AUTOMATIONS_PATH away from real ~/.perla
        assert str(tmp_path) in str(automations_mod.DEFAULT_AUTOMATIONS_PATH) or "_pytest_perla" in str(
            automations_mod.DEFAULT_AUTOMATIONS_PATH
        )

    def test_proactive_scheduler_due_fire_dedup_and_telegram_push(self, tmp_path: Path):
        nt = NotesAndTimersManager(notes_path=tmp_path / "n.md", state_path=tmp_path / "tasks.json")
        nt.add_todo("Ship V3-2 release")
        auto_mgr = PersonalAutomationManager(path=tmp_path / "automations.json")
        auto_mgr.handle("har roz subah 9 baje weather aur todos telegram par bhej dena", source="telegram")
        auto_mgr.handle("har monday subah 10 baje weekly review yaad dilana", source="voice")

        api = _FakeTelegramAPI()
        chat_log = tmp_path / "tg_chat.jsonl"
        bridge = TelegramBridge(
            bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890",
            allowed_chat_id="999001",
            memory=PersonalMemoryManager(memory_dir=tmp_path / "m"),
            notes_timers=nt,
            automations=auto_mgr,
            chat_log_path=chat_log,
            api_client=api,  # type: ignore[arg-type]
        )

        voice_notes: list[ProactiveNotification] = []
        gate_state = {"dnd_active": False}

        sched = ProactiveScheduler(
            enabled=True,
            morning_briefing=False,
            state_path=tmp_path / "proactive_state.json",
            notes_timers=nt,
            on_notify=voice_notes.append,
            weather_fetcher=lambda city: (True, f"{city}: 26°C Sunny"),
            calendar_fetcher=lambda hrs, now: (True, [], ""),
            gate_context_fn=lambda: {
                "is_muted": False,
                "mode": "normal",
                "dnd_active": gate_state["dnd_active"],
                "active_app": "Terminal",
                "active_title": "",
                "mic_busy": False,
            },
            automations=auto_mgr,
            on_telegram_push=bridge.send_proactive_message,
        )
        try:
            # Monday 08:59 -> not due yet
            mon_early = datetime(2026, 12, 21, 8, 59, 0, tzinfo=timezone.utc)
            assert sched.tick(now=mon_early) == []
            assert api.sent_messages == []

            # Monday 09:00:45 (inside 2-minute window!) -> fires Telegram digest ONCE!
            mon_9am = datetime(2026, 12, 21, 9, 0, 45, tzinfo=timezone.utc)
            fired1 = sched.tick(now=mon_9am)
            assert len(fired1) == 1
            assert len(api.sent_messages) == 1
            assert "26°C Sunny" in api.sent_messages[0][1]
            assert "Ship V3-2 release" in api.sent_messages[0][1]
            # Telegram-only rule does NOT trigger desktop voice notification
            assert voice_notes == []

            # Second tick 30s later (09:01:15) -> deduplicated via last_run_date!
            mon_901 = datetime(2026, 12, 21, 9, 1, 15, tzinfo=timezone.utc)
            assert sched.tick(now=mon_901) == []
            assert len(api.sent_messages) == 1

            # Next day Tuesday 09:00:30 -> fires again!
            tue_9am = datetime(2026, 12, 22, 9, 0, 30, tzinfo=timezone.utc)
            fired_tue = sched.tick(now=tue_9am)
            assert len(fired_tue) == 1
            assert len(api.sent_messages) == 2

            # Monday 10:00:20 voice automation respects DND gate (becomes SILENT_PILL instead of SPEAK)
            gate_state["dnd_active"] = True
            mon_10am = datetime(2026, 12, 21, 10, 0, 20, tzinfo=timezone.utc)
            # Reset Tuesday's last_run_date only affects rule #1; rule #2 has not run yet
            fired_voice = sched.tick(now=mon_10am)
            assert len(fired_voice) == 1
            assert fired_voice[0].delivery == SILENT_PILL
            assert len(voice_notes) == 1 and voice_notes[0].delivery == SILENT_PILL

            # Next Monday 10:00:10 with DND off -> SPEAK!
            gate_state["dnd_active"] = False
            next_mon_10am = datetime(2026, 12, 28, 10, 0, 10, tzinfo=timezone.utc)
            fired_speak = sched.tick(now=next_mon_10am)
            assert any(n.delivery == SPEAK and "weekly review" in n.message.lower() for n in fired_speak)

            # Verify Telegram proactive messages were logged to telegram_chat.jsonl
            hist = load_telegram_chat_history(chat_log)
            assert len(hist) == 2
            assert all(h["route"] == "automation" and h["direction"] == "out" for h in hist)
        finally:
            nt.shutdown()

    def test_dashboard_automations_api_csrf_and_xss_safe_ui(self, tmp_path: Path):
        auto_path = tmp_path / "automations.json"
        mgr = PersonalAutomationManager(path=auto_path)
        mgr.handle("har roz subah 9 baje <script>alert(1)</script> yaad dilana", source="telegram")

        paths = DashboardPaths(
            config_path=tmp_path / "config.yaml",
            memory_dir=tmp_path / "mem",
            tasks_state_path=tmp_path / "tasks.json",
            mcp_config_path=tmp_path / "mcp.json",
            meetings_dir=tmp_path / "meetings",
            secrets_path=tmp_path / "secrets.env",
            voiceprint_path=tmp_path / "vp.npy",
            routines_path=tmp_path / "routines.yaml",
            latency_path=tmp_path / "latency.jsonl",
            rag_db_path=tmp_path / "rag.db",
            telegram_chat_path=tmp_path / "tg_chat.jsonl",
            automations_path=auto_path,
        )
        server = DashboardServer(
            config_path=paths.config_path,
            config=PerlaConfig(),
            port=0,
            paths=paths,
            doctor_fn=lambda *a, **k: {"checks": []},
        )
        server.start(background=True)
        try:
            # 1. GET HTML contains Personal Automations card
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
            conn.request("GET", "/", headers={"Host": f"127.0.0.1:{server.port}"})
            html_resp = conn.getresponse()
            html_body = html_resp.read().decode("utf-8")
            conn.close()
            assert html_resp.status == 200
            assert "Personal Automations" in html_body
            assert "loadAutomations" in html_body

            # 2. GET /api/automations returns created rule
            st, data = _http_json(server.port, "GET", "/api/automations")
            assert st == 200
            assert data["count"] == 1
            assert data["automations"][0]["id"] == 1
            assert data["automations"][0]["enabled"] is True

            # 3. POST /api/automations/1/toggle WITHOUT CSRF -> 403!
            st_no_csrf, _ = _http_json(server.port, "POST", "/api/automations/1/toggle", body={})
            assert st_no_csrf == 403

            # 4. POST /api/automations/1/toggle WITH CSRF -> 200 & toggled!
            st_tog, tog_data = _http_json(
                server.port, "POST", "/api/automations/1/toggle", body={}, csrf=server.csrf_token
            )
            assert st_tog == 200
            assert tog_data["automation"]["enabled"] is False

            # 5. DELETE /api/automations/1 WITHOUT CSRF -> 403!
            st_del_no_csrf, _ = _http_json(server.port, "DELETE", "/api/automations/1")
            assert st_del_no_csrf == 403

            # 6. DELETE /api/automations/1 WITH CSRF -> 200 & deleted!
            st_del, del_data = _http_json(
                server.port, "DELETE", "/api/automations/1", csrf=server.csrf_token
            )
            assert st_del == 200
            assert del_data["deleted_id"] == 1

            st_after, data_after = _http_json(server.port, "GET", "/api/automations")
            assert st_after == 200
            assert data_after["count"] == 0
        finally:
            server.stop()
