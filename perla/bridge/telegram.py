"""Zero-port, single-user private Telegram long-polling bridge ("Perla Anywhere").

Security & Privacy Design:
- Zero open inbound ports — uses outbound HTTPS long-polling against ``api.telegram.org``.
- Loads ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_ALLOWED_CHAT_ID`` strictly from env vars or
  ``~/.perla/secrets.env`` (NEVER stored in ``config.yaml``).
- Strict single-user whitelist: silently drops and logs (async write-only, redacted) any
  message from an unauthorized ``chat_id``.
- Strict Remote ``SafetyGate``: blocks destructive, shell, system-lock, shutdown, or GUI
  control actions remotely; allows safe assistant queries (todos, notes, weather, Google
  Calendar, personal memory, file search, webpage/YouTube summary, Standalone Brain Q&A).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.actions.calendar_sync import (
    fetch_upcoming_google_calendar_events,
    format_calendar_events_speech,
    is_calendar_query,
)
from perla.actions.commands import fetch_weather, search_local_files
from perla.brain import BrainTurnResult, StandaloneBrain
from perla.brain.providers import DEFAULT_SECRETS_PATH, resolve_api_key
from perla.brain.tools import BrainToolRegistry
from perla.config import PerlaConfig, load_config
from perla.memory import PersonalMemoryManager
from perla.utils.logging_manager import init_logging, log_event, redact_secrets, shutdown_logging
from perla.utils.notes_timers import NotesAndTimersManager
from perla.utils.subprocess_utils import win_no_window_kwargs

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"

# Safe remote Brain tool allowlist for Telegram (blocks local screen/clipboard/document/MCP exfil)
REMOTE_SAFE_BRAIN_TOOLS: frozenset[str] = frozenset(
    {
        "remember_fact",
        "recall_memory",
        "add_todo",
        "list_todos",
        "set_timer",
        "get_weather",
        "get_current_time",
    }
)

_REMOTE_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "shell_or_command_execution",
        re.compile(
            r"\b(?:sudo|rm\s+-rf|rm\s+-r|chmod|chown|mkfs|dd\s+if=|bash\s+-c|sh\s+-c|"
            r"powershell|cmd\.exe|run\s+shell|execute\s+command|terminal\s+command|killall|pkill)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_power_or_lock",
        re.compile(
            r"\b(?:lock\s+(?:my\s+|the\s+)?screen|screen\s+lock|shutdown|shut\s+down|"
            r"reboot|restart\s+(?:my\s+|the\s+)?(?:mac|pc|computer|laptop)|sleep\s+mac|log\s*out)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "destructive_file_or_system_action",
        re.compile(
            r"\b(?:delete\s+(?:all\s+|my\s+)?files?|erase\s+disk|format\s+drive|"
            r"wipe\s+|empty\s+trash|uninstall\s+|drop\s+table)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "remote_gui_hijack",
        re.compile(
            r"\b(?:click\s+at|double\s+click|type\s+this|press\s+shortcut|hotkey)\b",
            re.IGNORECASE,
        ),
    ),
)

_WEATHER_QUERY_RE = re.compile(
    r"(?:weather(?:\s+(?:in|of|for))?\s*(?P<city1>[A-Za-z ]*)|(?P<city2>[A-Za-z ]+)\s+ka\s+weather)",
    re.IGNORECASE,
)

_FILE_FIND_RE = re.compile(
    r"^(?:find\s+file|search\s+file|file\s+dhundo)\s+(.+)$",
    re.IGNORECASE,
)


def resolve_telegram_credentials(
    *,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
) -> tuple[str, str]:
    """Resolve `(bot_token, allowed_chat_id)` from env vars or `~/.perla/secrets.env`."""
    sec = Path(secrets_path).expanduser() if secrets_path is not None else DEFAULT_SECRETS_PATH
    token = resolve_api_key("TELEGRAM_BOT_TOKEN", secrets_path=sec, environ=environ)
    chat_id = resolve_api_key("TELEGRAM_ALLOWED_CHAT_ID", secrets_path=sec, environ=environ)
    return (token.strip(), chat_id.strip())


def is_authorized_chat(chat_id: Any, allowed_chat_id: str) -> bool:
    """Strict single-user chat whitelist check."""
    allowed = str(allowed_chat_id or "").strip()
    incoming = str(chat_id if chat_id is not None else "").strip()
    if not allowed or not incoming:
        return False
    return incoming == allowed


def check_remote_safety(text: str) -> tuple[bool, str]:
    """Strict Remote SafetyGate blocking destructive, shell, lock, and shutdown actions."""
    clean = (text or "").strip()
    if not clean:
        return (False, "Empty message.")
    for category, pat in _REMOTE_BLOCKED_PATTERNS:
        if pat.search(clean):
            return (
                False,
                f"Remote SafetyGate blocked '{category}': destructive, shell, lock, and power commands "
                "cannot be run remotely over Telegram.",
            )
    return (True, "")


def decode_ogg_to_pcm16k(ogg_path: Path, *, timeout: float = 20.0) -> Optional[np.ndarray]:
    """Decode a Telegram `.ogg` (Opus) voice note to 16 kHz mono float32 PCM via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not ogg_path.is_file():
        return None
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(ogg_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=timeout,
            check=False,
            **win_no_window_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout:
            return None
        even = len(proc.stdout) - (len(proc.stdout) % 4)
        if even <= 0:
            return None
        return np.frombuffer(proc.stdout[:even], dtype=np.float32).copy()
    except Exception as exc:
        logger.debug("ffmpeg voice-note decode failed: %s", exc)
        return None


def synthesize_voice_note_ogg(
    text: str,
    *,
    voice: str = "en-IN-NeerjaExpressiveNeural",
    rate: str = "+2%",
) -> Optional[Path]:
    """Synthesize a temporary `.ogg` (Opus) voice reply using Edge-TTS + ffmpeg (caller deletes file)."""
    clean = (text or "").strip()
    ffmpeg_bin = shutil.which("ffmpeg")
    if not clean or not ffmpeg_bin:
        return None
    mp3_path: Optional[Path] = None
    ogg_path: Optional[Path] = None
    try:
        import edge_tts

        fd_mp3, raw_mp3 = tempfile.mkstemp(prefix="perla_tg_", suffix=".mp3")
        os.close(fd_mp3)
        mp3_path = Path(raw_mp3)

        async def _gen() -> None:
            comm = edge_tts.Communicate(clean[:1200], voice=voice, rate=rate)
            await comm.save(str(mp3_path))

        asyncio.run(_gen())
        fd_ogg, raw_ogg = tempfile.mkstemp(prefix="perla_tg_", suffix=".ogg")
        os.close(fd_ogg)
        ogg_path = Path(raw_ogg)

        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(mp3_path),
                "-c:a",
                "libopus",
                "-b:a",
                "32k",
                str(ogg_path),
            ],
            capture_output=True,
            timeout=20.0,
            check=False,
            **win_no_window_kwargs(),
        )
        if proc.returncode == 0 and ogg_path.is_file() and ogg_path.stat().st_size > 0:
            return ogg_path
        try:
            ogg_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    except Exception as exc:
        logger.debug("Telegram Edge-TTS voice reply failed: %s", exc)
        if ogg_path is not None:
            try:
                ogg_path.unlink(missing_ok=True)
            except OSError:
                pass
        return None
    finally:
        if mp3_path is not None:
            try:
                mp3_path.unlink(missing_ok=True)
            except OSError:
                pass


def _build_multipart_form(
    fields: dict[str, str],
    file_field: str,
    file_path: Path,
    content_type: str = "audio/ogg",
) -> tuple[bytes, str]:
    boundary = f"----PerlaBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{v}\r\n".encode("utf-8"))
    file_bytes = file_path.read_bytes()
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        (
            f'Content-Disposition: form-data; name="{file_field}"; '
            f'filename="{file_path.name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(file_bytes)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return (b"".join(chunks), f"multipart/form-data; boundary={boundary}")


class TelegramAPIError(RuntimeError):
    """Raised on redacted Telegram Bot API transport/response errors."""


class TelegramHTTPClient:
    """Pure-stdlib HTTPS client for Telegram Bot API (zero open ports, redacted errors)."""

    def __init__(self, bot_token: str, *, base_url: str = TELEGRAM_API_BASE) -> None:
        self._token = (bot_token or "").strip()
        self._base_url = base_url.rstrip("/")
        self._resp_lock = threading.Lock()
        self._active_resp: Any = None

    def abort_active(self) -> None:
        """Interrupt any in-flight long-polling HTTP response so stop() returns promptly."""
        with self._resp_lock:
            resp = self._active_resp
            self._active_resp = None
        if resp is not None:
            try:
                fp = getattr(resp, "fp", None)
                raw = getattr(fp, "raw", None)
                sock = getattr(raw, "_sock", None)
                if sock is not None:
                    sock.shutdown(2)
            except Exception:
                pass
            try:
                resp.close()
            except Exception:
                pass

    def _api_url(self, method: str) -> str:
        return f"{self._base_url}/bot{self._token}/{method}"

    def _file_url(self, file_path: str) -> str:
        clean_fp = file_path.lstrip("/")
        return f"{self._base_url}/file/bot{self._token}/{clean_fp}"

    def call_json(
        self,
        method: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        timeout: float = 35.0,
    ) -> Any:
        body = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            self._api_url(method),
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "Perla-Bridge/1.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with self._resp_lock:
                    self._active_resp = resp
                try:
                    raw = resp.read().decode("utf-8", errors="replace")
                finally:
                    with self._resp_lock:
                        if self._active_resp is resp:
                            self._active_resp = None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TelegramAPIError(redact_secrets(f"Telegram API {method} failed: {exc}")) from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TelegramAPIError(f"Invalid Telegram JSON response for {method}") from exc
        if not isinstance(data, dict) or not data.get("ok"):
            desc = redact_secrets(str(data.get("description", "unknown error")) if isinstance(data, dict) else raw)
            raise TelegramAPIError(f"Telegram API {method} error: {desc}")
        return data.get("result")

    def get_updates(self, *, offset: int = 0, timeout: int = 25) -> list[dict[str, Any]]:
        res = self.call_json(
            "getUpdates",
            {"offset": int(offset), "timeout": int(timeout), "allowed_updates": ["message"]},
            timeout=float(timeout) + 10.0,
        )
        return res if isinstance(res, list) else []

    def send_message(self, chat_id: str | int, text: str) -> dict[str, Any]:
        clipped = (text or "").strip()[:4000]
        res = self.call_json("sendMessage", {"chat_id": str(chat_id), "text": clipped}, timeout=15.0)
        return res if isinstance(res, dict) else {}

    def get_file(self, file_id: str) -> dict[str, Any]:
        res = self.call_json("getFile", {"file_id": str(file_id)}, timeout=15.0)
        return res if isinstance(res, dict) else {}

    def download_file(self, remote_file_path: str, dest_path: Path, *, timeout: float = 20.0) -> Path:
        req = urllib.request.Request(
            self._file_url(remote_file_path),
            headers={"User-Agent": "Perla-Bridge/1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read(10 * 1024 * 1024)  # 10 MB safety cap
            dest_path.write_bytes(data)
            return dest_path
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TelegramAPIError(redact_secrets(f"Telegram file download failed: {exc}")) from exc

    def send_voice(self, chat_id: str | int, ogg_path: Path, *, caption: str = "") -> dict[str, Any]:
        fields: dict[str, str] = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:1000]
        body, ctype = _build_multipart_form(fields, "voice", ogg_path, content_type="audio/ogg")
        req = urllib.request.Request(
            self._api_url("sendVoice"),
            data=body,
            headers={"Content-Type": ctype, "User-Agent": "Perla-Bridge/1.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=25.0) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return data.get("result", {}) if isinstance(data, dict) else {}
        except Exception as exc:
            raise TelegramAPIError(redact_secrets(f"Telegram sendVoice failed: {exc}")) from exc


class _RemoteSafeToolRegistryProxy:
    """Non-mutating tool registry wrapper enforcing REMOTE_SAFE_BRAIN_TOOLS for Telegram."""

    def __init__(
        self,
        inner: Any,
        allowed_tools: frozenset[str] = REMOTE_SAFE_BRAIN_TOOLS,
    ) -> None:
        self._inner = inner
        base_allowed = getattr(inner, "allowed_tools", None)
        self.allowed_tools: frozenset[str] = (
            frozenset(allowed_tools) & frozenset(base_allowed)
            if base_allowed is not None
            else frozenset(allowed_tools)
        )

    def schemas(self) -> list[dict[str, Any]]:
        raw = self._inner.schemas() if hasattr(self._inner, "schemas") else []
        return [
            schema
            for schema in raw
            if str((schema.get("function") or {}).get("name") or "") in self.allowed_tools
        ]

    def execute(self, name: str, arguments: Any = None) -> str:
        tool_name = (name or "").strip()
        if tool_name not in self.allowed_tools:
            log_event("brain_tool_blocked", level="WARNING", tool=tool_name)
            return f"Tool '{tool_name}' is disabled in remote safety mode."
        return self._inner.execute(tool_name, arguments)

    def close(self) -> None:
        """No-op: proxy does not own `_inner` or its MCP subprocesses."""
        return None

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _RemoteSafeBrainProxy:
    """Non-mutating brain proxy that isolates Telegram tool access without altering caller brain."""

    def __init__(self, inner_brain: Any) -> None:
        self._inner = inner_brain
        self.tools = _RemoteSafeToolRegistryProxy(inner_brain.tools, REMOTE_SAFE_BRAIN_TOOLS)
        if isinstance(inner_brain, StandaloneBrain):
            self._isolated: Optional[StandaloneBrain] = StandaloneBrain(
                config=inner_brain.config,
                client=inner_brain.client,
                tools=self.tools,  # type: ignore[arg-type]
                session=inner_brain.session,
                memory=inner_brain.memory,
                notes_timers=inner_brain.notes_timers,
                memory_enabled=inner_brain.memory_enabled,
                max_memory_items=inner_brain.max_memory_items,
                max_memory_chars=inner_brain.max_memory_chars,
                environ=inner_brain._environ,
                ollama_probe=inner_brain._ollama_probe,
            )
        else:
            self._isolated = None

    def respond(self, user_text: str, **kwargs: Any) -> Any:
        if self._isolated is not None:
            return self._isolated.respond(user_text, **kwargs)
        # Refuse to invoke an arbitrary non-StandaloneBrain with unfiltered `.tools`
        log_event(
            "telegram_unisolated_brain_blocked",
            level="WARNING",
            brain_type=type(self._inner).__name__,
        )
        return BrainTurnResult(
            text="",
            error="Custom brain with unrestricted tools is blocked in remote safety mode.",
        )

    def close(self) -> None:
        """No-op: proxy does not own `_inner` or its MCP subprocesses."""
        return None

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


def _isolate_remote_brain(brain: Optional[Any]) -> Optional[Any]:
    """Return a remote-safe brain without mutating caller-owned brain/tools in place."""
    if brain is None or not hasattr(brain, "tools"):
        return brain
    existing_allowed = getattr(brain.tools, "allowed_tools", None)
    if existing_allowed is not None and frozenset(existing_allowed).issubset(REMOTE_SAFE_BRAIN_TOOLS):
        return brain
    return _RemoteSafeBrainProxy(brain)


class TelegramBridge:
    """Single-user zero-port Telegram phone bridge routing text & voice notes to Perla."""

    def __init__(
        self,
        *,
        bot_token: Optional[str] = None,
        allowed_chat_id: Optional[str] = None,
        secrets_path: Optional[str | Path] = None,
        environ: Optional[dict[str, str]] = None,
        memory: Optional[PersonalMemoryManager] = None,
        notes_timers: Optional[NotesAndTimersManager] = None,
        brain: Optional[StandaloneBrain] = None,
        transcriber: Optional[Callable[[np.ndarray], str]] = None,
        voice_replies: bool = True,
        edge_voice: str = "en-IN-NeerjaExpressiveNeural",
        edge_rate: str = "+2%",
        default_city: str = "New Delhi",
        poll_timeout: int = 25,
        api_client: Optional[TelegramHTTPClient] = None,
        ogg_decoder: Optional[Callable[[Path], Optional[np.ndarray]]] = None,
        voice_synthesizer: Optional[Callable[[str], Optional[Path]]] = None,
        _owns_brain: bool = False,
    ) -> None:
        env_token, env_chat = resolve_telegram_credentials(
            secrets_path=secrets_path,
            environ=environ,
        )
        self._bot_token = (bot_token if bot_token is not None else env_token).strip()
        self.allowed_chat_id = (
            str(allowed_chat_id).strip() if allowed_chat_id is not None else env_chat
        )
        self.memory = memory or PersonalMemoryManager()
        self.notes_timers = notes_timers or NotesAndTimersManager()
        self._owns_brain: bool = bool(_owns_brain)
        self.brain = _isolate_remote_brain(brain)
        self.transcriber = transcriber
        self.voice_replies = bool(voice_replies)
        self.edge_voice = edge_voice
        self.edge_rate = edge_rate
        self.default_city = default_city
        self.poll_timeout = max(1, min(15, int(poll_timeout)))
        self.api = api_client or (
            TelegramHTTPClient(self._bot_token) if self._bot_token else None
        )
        self._ogg_decoder = ogg_decoder or decode_ogg_to_pcm16k
        self._voice_synthesizer = voice_synthesizer

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._offset: int = 0

    @property
    def is_configured(self) -> bool:
        return bool(self._bot_token and self.allowed_chat_id and self.api is not None)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def process_text(self, text: str) -> str:
        """Process an authorized remote user message through SafetyGate -> reflexes -> Brain."""
        clean = (text or "").strip()
        if not clean:
            return "Koi message text nahi mila."

        if clean.lower() in ("/start", "/help"):
            return (
                "Namaste! Main Perla hoon (private single-user Telegram bridge). "
                "Mujhse text ya voice note bhej kar todos, reminders, weather, Google Calendar, "
                "personal memory, file search, ya AI questions puch sakte ho."
            )

        # 1. Strict Remote SafetyGate
        safe, block_reason = check_remote_safety(clean)
        if not safe:
            log_event("telegram_remote_safety_blocked", reason=block_reason)
            return block_reason

        # 2. Local safe reflexes (Memory, Todos/Notes/Timers, Google Calendar, Weather, File Search)
        mem_res = self.memory.handle(clean)
        if mem_res.matched:
            return mem_res.message

        nt_res = self.notes_timers.handle(clean)
        if nt_res.matched:
            return nt_res.message

        if is_calendar_query(clean):
            ok, events, err = fetch_upcoming_google_calendar_events(hours_ahead=24.0)
            return format_calendar_events_speech(events) if ok else err

        m_file = _FILE_FIND_RE.match(clean)
        if m_file:
            query = m_file.group(1).strip()
            matches = search_local_files(query, limit=5)
            if not matches:
                return f"'{query}' naam ki koi local file nahi mili."
            return "Found files:\n" + "\n".join(f"- {p}" for p in matches)

        if "weather" in clean.lower():
            m_w = _WEATHER_QUERY_RE.search(clean)
            city = self.default_city
            if m_w:
                cand = (m_w.group("city1") or m_w.group("city2") or "").strip(" ?.,")
                if cand and cand.lower() not in ("batao", "check", "today", "aaj", "kaisa", "hai"):
                    city = cand
            ok, summary = fetch_weather(city)
            return summary if ok else f"Weather lookup failed: {summary}"

        # 3. Standalone Brain Q&A (with personal memory & safe local tools)
        if self.brain is not None:
            res = self.brain.respond(clean, auto_persona=False)
            if res.text:
                return res.text
            if res.error:
                return f"AI response error: {redact_secrets(res.error)}"

        return "Perla Brain abhi configured nahi hai. ~/.perla/secrets.env mein Groq/Gemini key set karo ya local commands use karo."

    def _synthesize_voice(self, reply_text: str) -> Optional[Path]:
        if self._voice_synthesizer is not None:
            return self._voice_synthesizer(reply_text)
        return synthesize_voice_note_ogg(
            reply_text,
            voice=self.edge_voice,
            rate=self.edge_rate,
        )

    def handle_update(self, update: dict[str, Any]) -> Optional[str]:
        """Process a single Telegram update dict with strict whitelist enforcement."""
        if not isinstance(update, dict):
            return None
        msg = update.get("message")
        if not isinstance(msg, dict):
            return None
        chat = msg.get("chat") or {}
        chat_id = chat.get("id")

        if not is_authorized_chat(chat_id, self.allowed_chat_id):
            log_event(
                "telegram_unauthorized_dropped",
                level="WARNING",
                chat_id=str(chat_id),
            )
            return None

        reply_text: Optional[str] = None
        is_voice = False

        if isinstance(msg.get("text"), str) and msg["text"].strip():
            reply_text = self.process_text(msg["text"])
        elif isinstance(msg.get("voice"), dict) and msg["voice"].get("file_id"):
            is_voice = True
            file_id = str(msg["voice"]["file_id"])
            reply_text = self._handle_voice_note(file_id)

        if not reply_text:
            return None

        if self.api is not None:
            self.api.send_message(chat_id, reply_text)
            if is_voice and self.voice_replies:
                voice_path = self._synthesize_voice(reply_text)
                if voice_path is not None:
                    try:
                        self.api.send_voice(chat_id, voice_path)
                    except Exception as exc:
                        log_event(
                            "telegram_send_voice_error",
                            level="WARNING",
                            error=redact_secrets(str(exc)),
                        )
                    finally:
                        try:
                            voice_path.unlink(missing_ok=True)
                        except OSError:
                            pass
        return reply_text

    def _handle_voice_note(self, file_id: str) -> str:
        """Download Telegram `.ogg`, decode via ffmpeg to 16 kHz PCM, transcribe, and process."""
        if self.api is None:
            return "Telegram API client not initialized."
        if self.transcriber is None:
            return "Voice note transcription engine abhi loaded nahi hai."

        tmp_ogg: Optional[Path] = None
        try:
            file_info = self.api.get_file(file_id)
            remote_path = str(file_info.get("file_path") or "").strip()
            if not remote_path:
                return "Voice note download path nahi mila."

            fd, raw_tmp = tempfile.mkstemp(prefix="perla_tg_in_", suffix=".ogg")
            os.close(fd)
            tmp_ogg = Path(raw_tmp)

            self.api.download_file(remote_path, tmp_ogg)
            pcm = self._ogg_decoder(tmp_ogg)
            if pcm is None or pcm.size == 0:
                return "Voice note decode nahi ho paya (ffmpeg check karo)."

            transcript = (self.transcriber(pcm) or "").strip()
            if not transcript:
                return "Voice note mein clear speech samajh nahi aayi."

            log_event("telegram_voice_transcribed", chars=len(transcript))
            return self.process_text(transcript)
        except Exception as exc:
            err = redact_secrets(str(exc))
            log_event("telegram_voice_error", level="WARNING", error=err)
            return f"Voice note process karne mein error aaya: {err}"
        finally:
            if tmp_ogg is not None:
                try:
                    tmp_ogg.unlink(missing_ok=True)
                except OSError:
                    pass

    def poll_once(self) -> int:
        """Run one long-polling cycle and return count of updates processed."""
        if not self.is_configured or self.api is None:
            return 0
        updates = self.api.get_updates(offset=self._offset, timeout=self.poll_timeout)
        handled = 0
        for upd in updates:
            upd_id = upd.get("update_id")
            if isinstance(upd_id, int):
                self._offset = max(self._offset, upd_id + 1)
            if self.handle_update(upd) is not None:
                handled += 1
        return handled

    def _poll_loop(self) -> None:
        log_event("telegram_bridge_started", voice_replies=self.voice_replies)
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                self.poll_once()
                backoff = 1.0
            except Exception as exc:
                err = redact_secrets(str(exc))
                log_event("telegram_poll_error", level="WARNING", error=err)
                self._stop_event.wait(timeout=backoff)
                backoff = min(30.0, backoff * 2.0)
        log_event("telegram_bridge_stopped")

    def start(self) -> bool:
        """Start the background long-polling daemon thread (idempotent)."""
        if not self.is_configured:
            logger.warning(
                "TelegramBridge not started: set TELEGRAM_BOT_TOKEN and TELEGRAM_ALLOWED_CHAT_ID "
                "in environment or ~/.perla/secrets.env"
            )
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="perla-telegram-bridge",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the background long-polling daemon thread and close Brain/MCP resources cleanly."""
        self._stop_event.set()
        if self.api is not None and hasattr(self.api, "abort_active"):
            try:
                self.api.abort_active()
            except Exception:
                pass
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        if self._owns_brain and self.brain is not None and hasattr(self.brain, "close"):
            try:
                self.brain.close()
            except Exception:
                pass


def _build_lazy_stt_transcriber(config: PerlaConfig) -> Callable[[np.ndarray], str]:
    """Build a thread-safe lazy local STT callable for standalone `perla-bridge` voice notes."""
    init_lock = threading.Lock()
    state: dict[str, Any] = {"engine": None}

    def _transcribe(audio_f32: np.ndarray) -> str:
        with init_lock:
            engine = state["engine"]
            if engine is None:
                idle_sec = max(float(config.stt.idle_unload_seconds or 0.0), 120.0)
                if sys.platform == "win32":
                    from perla.stt.faster_whisper_engine import FasterWhisperEngine

                    engine = FasterWhisperEngine(
                        model=config.stt.model,
                        wake_model=None,
                        batch_size=config.stt.batch_size,
                        language=config.stt.language,
                        task=config.stt.task,
                        romanize_devanagari=config.stt.romanize_devanagari,
                        initial_prompt=config.stt.initial_prompt,
                        idle_unload_seconds=idle_sec,
                    )
                else:
                    from perla.stt.whisper_mlx import WhisperMLXEngine

                    engine = WhisperMLXEngine(
                        model=config.stt.model,
                        wake_model=None,
                        batch_size=config.stt.batch_size,
                        language=config.stt.language,
                        task=config.stt.task,
                        romanize_devanagari=config.stt.romanize_devanagari,
                        initial_prompt=config.stt.initial_prompt,
                        idle_unload_seconds=idle_sec,
                    )
                state["engine"] = engine
        return engine.transcribe(audio_f32, sample_rate=16000, fast_wake=False)

    return _transcribe


def build_bridge_from_config(
    config: PerlaConfig,
    *,
    memory: Optional[PersonalMemoryManager] = None,
    notes_timers: Optional[NotesAndTimersManager] = None,
    brain: Optional[StandaloneBrain] = None,
    transcriber: Optional[Callable[[np.ndarray], str]] = None,
) -> TelegramBridge:
    """Create a configured `TelegramBridge` wired to Perla's Brain, Memory, and Todos."""
    mem = memory or PersonalMemoryManager()
    nt = notes_timers or NotesAndTimersManager()
    owns_brain = brain is None
    if brain is None:
        safe_tools = BrainToolRegistry(
            memory=mem,
            notes_timers=nt,
            default_city=config.weather.default_city,
            brain_config=config.brain,
            allowed_tools=REMOTE_SAFE_BRAIN_TOOLS,
        )
        br: StandaloneBrain = StandaloneBrain(
            config=config.brain,
            tools=safe_tools,
            memory=mem,
            notes_timers=nt,
            default_city=config.weather.default_city,
            memory_enabled=config.memory.enabled and config.memory.auto_inject,
            max_memory_items=config.memory.max_context_items,
            max_memory_chars=config.memory.max_context_chars,
        )
    else:
        br = brain
    tg_cfg = config.bridge.telegram
    eff_transcriber = transcriber if transcriber is not None else _build_lazy_stt_transcriber(config)
    return TelegramBridge(
        secrets_path=config.brain.secrets_file,
        memory=mem,
        notes_timers=nt,
        brain=br,
        transcriber=eff_transcriber,
        voice_replies=tg_cfg.voice_replies,
        edge_voice=config.tts.edge_voice,
        edge_rate=config.tts.edge_rate,
        default_city=config.weather.default_city,
        poll_timeout=tg_cfg.poll_timeout,
        _owns_brain=owns_brain,
    )


def main() -> None:
    """Standalone CLI runner: `perla-bridge`."""
    parser = argparse.ArgumentParser(
        description="perla-bridge — Zero-port private single-user Telegram phone bridge for Perla",
        prog="perla-bridge",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent.parent.parent / "config.yaml"),
        help="Path to config.yaml",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    init_logging(cfg.logging)
    bridge = build_bridge_from_config(cfg)
    if not bridge.is_configured:
        print(
            "Telegram bridge requires TELEGRAM_BOT_TOKEN and TELEGRAM_ALLOWED_CHAT_ID "
            "in environment variables or ~/.perla/secrets.env (never store tokens in config.yaml)."
        )
        shutdown_logging()
        raise SystemExit(1)

    print("Perla Anywhere · Telegram Phone Bridge running (zero open ports, single-user whitelist). Ctrl+C to stop.")
    bridge.start()
    try:
        while bridge.is_running:
            threading.Event().wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.stop()
        bridge.notes_timers.shutdown()
        shutdown_logging()


if __name__ == "__main__":
    main()
