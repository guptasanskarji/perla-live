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
import http.client
import inspect
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from perla.actions.calendar_sync import (
    fetch_upcoming_google_calendar_events,
    format_calendar_events_speech,
    is_calendar_query,
)
from perla.actions.commands import fetch_weather, search_local_files
from perla.actions.github_watchdog import GitHubWatchdog
from perla.actions.shell_hook import ShellEventWatcher
from perla.brain import BrainTurnResult, StandaloneBrain
from perla.brain.providers import DEFAULT_SECRETS_PATH, resolve_api_key
from perla.brain.tools import BrainToolRegistry
from perla.bridge.hitl_bridge import (
    ApprovalTicket,
    RemoteApprovalBroker,
)
from perla.config import BrainConfig, PerlaConfig, load_config, resolve_default_config_path
from perla.gateway.session_watcher import (
    _UUID_SESSION_ID_RE,
    MultiSessionManager,
    _is_valid_session_id,
    format_resume_command,
    normalize_category,
)
from perla.memory import ClipboardMemoryManager, PersonalMemoryManager
from perla.memory.voice_capture import (
    DEFAULT_VAULT_DIR,
    FilingReceipt,
    VoiceCaptureTriage,
)
from perla.orchestrator import OrchestratorCommandHandler, is_orchestrator_command
from perla.plugins import PluginManager
from perla.proactive.automations import PersonalAutomationManager
from perla.tts.personas import VoicePersonaManager, parse_persona_command
from perla.tts.text_cleaner import condense_for_speech
from perla.utils.logging_manager import init_logging, log_event, redact_secrets, shutdown_logging
from perla.utils.notes_timers import NotesAndTimersManager
from perla.utils.screen import capture_screen
from perla.bridge.remote_control import LaptopControl, TravelMode, parse_travel_command
from perla.utils.subprocess_utils import win_no_window_kwargs
from perla.vision.documents import (
    build_document_prompt,
    is_sensitive_document_path,
    read_local_document,
)
from perla.vision.vision_client import NO_VISION_PROVIDER_MESSAGE, VisionClient

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"
DEFAULT_TELEGRAM_CHAT_PATH = Path.home() / ".perla" / "telegram_chat.jsonl"
MAX_TELEGRAM_CHAT_LINES = 500
MAX_INCOMING_PHOTO_BYTES = 10 * 1024 * 1024
MAX_INCOMING_DOC_BYTES = 15 * 1024 * 1024
MAX_OUTBOUND_FILE_BYTES = 45 * 1024 * 1024
DEFAULT_PHOTO_PROMPT = (
    "Describe this image clearly and extract any key text, numbers, totals, or action items."
)
DEFAULT_DOCUMENT_PROMPT = (
    "Summarize this document concisely with key points and action items."
)
_OUTBOUND_BLOCKED_EXTENSIONS: frozenset[str] = frozenset(
    {".env", ".pem", ".key", ".p12", ".pfx", ".kdbx", ".db", ".sqlite", ".sqlite3", ".npy"}
)

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "pehla": 1,
    "pehle": 1,
    "second": 2,
    "doosra": 2,
    "dusra": 2,
    "third": 3,
    "teesra": 3,
    "tisra": 3,
    "fourth": 4,
    "chautha": 4,
    "fifth": 5,
    "panchwa": 5,
    "paanchwa": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}

_JOB_OPTION_PICK_RE = re.compile(
    r"^(?:(?:ok|okay|hmm|haan|han|yes|yep|sure|let'?s|lets|please|plz|pls|bro|bhai|perla|do|go\s+with|build|pick|choose|implement|start|try|run|the)\s+)*"
    r"(?:(?:option|number|no\.?|item|#)\s*)?"
    r"(?P<num>(?:\d{1,2})(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|pehla|pehle|doosra|dusra|teesra|tisra|chautha|panchwa|paanchwa)"
    r"(?:\s+(?:one|option|wala|wali|item|krdo|karo|kar\s+do|kr\s+do|please|plz|pls|bhai|bro|yaar|hi|banado|banao|implement\s+karo|start\s+karo|kar\s+de))*$",
    re.IGNORECASE,
)

_JOB_LEADING_FILLER_RE = re.compile(
    r"^(?:hey|hi|hello|perla|hmm|haan|han|ok|okay|please|pls|plz|bro|bhai|yaar|"
    r"can\s+you|could\s+you|would\s+you|will\s+you|give\s+me|tell\s+me|show\s+me|"
    r"batao|bata\s+do|karo|krdo|kar\s+do|kr\s+do|just|abhi|zara|thoda)[\s,.:;-]+",
    re.IGNORECASE,
)

_JOB_TRAILING_FILLER_RE = re.compile(
    r"[\s,.:;-]+(?:karo|krdo|kar\s+do|kr\s+do|batao|bata\s+do|please|pls|plz|bro|bhai|yaar|right\s+now|abhi)$",
    re.IGNORECASE,
)

_JOB_GIT_SYNC_RE = re.compile(r"\bgit\b.*\b(?:push|commit|tag|pull|rebase|merge|sync)\b|\b(?:push|commit|tag)\b.*\bgit\b", re.IGNORECASE)
_JOB_GIT_STATUS_RE = re.compile(r"\bgit\b.*\b(?:status|diff|log|branch)\b|\bgit\b", re.IGNORECASE)
_JOB_QA_RE = re.compile(r"\b(?:qa|skeptic|audit)\b", re.IGNORECASE)
_JOB_TEST_RE = re.compile(r"\b(?:pytest|tests?|verify|verification)\b", re.IGNORECASE)
_JOB_PERSONA_RE = re.compile(r"\b(?:personas?|voice\s+studio)\b", re.IGNORECASE)
_JOB_ROAST_RE = re.compile(r"\b(?:roast|code\s+review)\b", re.IGNORECASE)
_JOB_MENTOR_RE = re.compile(r"\b(?:quiz|radar|study)\b", re.IGNORECASE)
_JOB_WEATHER_RE = re.compile(r"\b(?:weather|mausam)\b", re.IGNORECASE)
_JOB_SCREEN_RE = re.compile(r"\b(?:screenshots?|screen)\b", re.IGNORECASE)
_JOB_WHATSAPP_RE = re.compile(r"\bwhatsapp\b", re.IGNORECASE)
_JOB_STATUS_RE = re.compile(r"\b(?:status|kaam\s+ka)\b", re.IGNORECASE)
_JOB_FEATURE_RE = re.compile(r"\b(?:features?|add\s+more|interesting)\b", re.IGNORECASE)
_JOB_README_RE = re.compile(r"\breadme(?:\.md)?\b", re.IGNORECASE)
_JOB_LEADING_BOLD_RE = re.compile(r"^\*\*(?P<bold>[^*]+?)\*\*")
_JOB_PARENS_RE = re.compile(r"\([^)]*\)")


def _truncate_job_title(text: str, max_len: int) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rstrip(" .,;:-—–/")
    if " " in cut and len(cut) > max_len // 2:
        word_cut = cut.rsplit(" ", 1)[0].rstrip(" .,;:-—–/")
        if len(word_cut) >= 6:
            cut = word_cut
    return (cut or cleaned[: max_len - 1]) + "…"


def _extract_numbered_option_title(last_reply: str, idx: int, *, max_len: int) -> str:
    if not last_reply or idx < 1:
        return ""
    item_pat = re.compile(
        rf"^\s*(?:[-*•]\s*)?(?:\*\*)?{idx}(?:\*\*)?\s*[.)]\s+(?P<body>.+)$",
        re.MULTILINE,
    )
    m = item_pat.search(last_reply)
    if not m:
        return ""
    body = m.group("body").strip()
    m_bold = _JOB_LEADING_BOLD_RE.match(body)
    if m_bold:
        candidate = m_bold.group("bold").strip()
    else:
        candidate = body
    candidate = candidate.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    stripped_parens = _JOB_PARENS_RE.sub("", candidate).strip()
    if stripped_parens:
        candidate = stripped_parens
    for sep in (" — ", " – ", " - ", ":"):
        if sep in candidate:
            left = candidate.split(sep, 1)[0].strip()
            if len(left) >= 2:
                candidate = left
                break
    candidate = re.sub(r"\s+", " ", candidate).strip(" :;,.-—–/!?\"'")
    candidate = redact_secrets(candidate)
    if not candidate:
        return ""
    return _truncate_job_title(candidate, max_len)


def summarize_job_title(
    prompt: str,
    *,
    last_assistant_reply: str = "",
    max_len: int = 44,
) -> str:
    """Return a concise, context-aware, secret-redacted human title for a Telegram async job."""
    eff_max = max(12, int(max_len))
    raw_prompt = redact_secrets(str(prompt or "")).strip()
    if not raw_prompt:
        return "Background task"
    raw_reply = redact_secrets(str(last_assistant_reply or "")).strip()

    # 1. Resolve short option picks ("1", "2nd", "3rd one", "option 3", "4th wala") against last menu
    pick_clean = re.sub(r"\s+", " ", raw_prompt.strip(" .,!?:;\"'"))
    if raw_reply and len(pick_clean.split()) <= 7:
        m_pick = _JOB_OPTION_PICK_RE.match(pick_clean)
        if m_pick:
            tok = m_pick.group("num").lower()
            idx: Optional[int] = None
            m_digits = re.match(r"^(\d{1,2})", tok)
            if m_digits:
                idx = int(m_digits.group(1))
            elif tok in _ORDINAL_WORDS:
                idx = _ORDINAL_WORDS[tok]
            if idx is not None:
                opt_title = _extract_numbered_option_title(raw_reply, idx, max_len=eff_max)
                if opt_title:
                    return opt_title

    # 2. Deterministic intent keyword titles
    if _JOB_README_RE.search(raw_prompt):
        return _truncate_job_title("README update", eff_max)
    if _JOB_GIT_SYNC_RE.search(raw_prompt):
        return _truncate_job_title("Git sync", eff_max)
    if _JOB_GIT_STATUS_RE.search(raw_prompt):
        return _truncate_job_title("Git status check", eff_max)
    if _JOB_QA_RE.search(raw_prompt):
        return _truncate_job_title("Skeptic QA audit", eff_max)
    if _JOB_TEST_RE.search(raw_prompt):
        return _truncate_job_title("Test verification", eff_max)
    if _JOB_PERSONA_RE.search(raw_prompt):
        return _truncate_job_title("Voice Persona Studio", eff_max)
    if _JOB_ROAST_RE.search(raw_prompt):
        return _truncate_job_title("Code review roast", eff_max)
    if _JOB_MENTOR_RE.search(raw_prompt):
        return _truncate_job_title("Senior SWE Mentor", eff_max)
    if _JOB_WEATHER_RE.search(raw_prompt):
        return _truncate_job_title("Weather check", eff_max)
    if _JOB_SCREEN_RE.search(raw_prompt):
        return _truncate_job_title("Screen check", eff_max)
    if _JOB_WHATSAPP_RE.search(raw_prompt):
        return _truncate_job_title("WhatsApp check", eff_max)
    if _JOB_STATUS_RE.search(raw_prompt):
        return _truncate_job_title("Live status check", eff_max)
    if _JOB_FEATURE_RE.search(raw_prompt):
        return _truncate_job_title("Feature ideas", eff_max)

    # 3. Fallback: strip leading/trailing filler words & condense to a crisp redacted title
    condensed = raw_prompt.replace("**", "").replace("*", "").replace("__", "").replace("`", "")
    condensed = re.sub(r"\s+", " ", condensed).strip(" .,!?:;\"'")
    for _ in range(5):
        next_c = _JOB_LEADING_FILLER_RE.sub("", condensed).strip(" .,!?:;\"'")
        if next_c == condensed:
            break
        condensed = next_c
    for _ in range(3):
        next_c = _JOB_TRAILING_FILLER_RE.sub("", condensed).strip(" .,!?:;\"'")
        if next_c == condensed:
            break
        condensed = next_c

    words = [w for w in condensed.split() if w]
    if not words:
        return "Background task"
    snippet = " ".join(words[:6]).strip(" .,!?:;\"'-")
    snippet = redact_secrets(snippet)
    if not snippet:
        return "Background task"
    snippet = snippet[0].upper() + snippet[1:]
    return _truncate_job_title(snippet, eff_max)
_OUTBOUND_BLOCKED_DIR_NAMES: frozenset[str] = frozenset(
    {".ssh", ".aws", ".gnupg", ".kube", ".perla"}
)
_OUTBOUND_BLOCKED_FILENAMES: frozenset[str] = frozenset({".env", "secrets.env"})
_IMAGE_DOC_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_COMMON_FILE_EXT_WORDS: frozenset[str] = frozenset(
    {
        "pdf",
        "docx",
        "doc",
        "xlsx",
        "xls",
        "pptx",
        "ppt",
        "csv",
        "tsv",
        "txt",
        "md",
        "json",
        "yaml",
        "yml",
        "py",
        "js",
        "ts",
        "html",
        "png",
        "jpg",
        "jpeg",
        "webp",
        "zip",
        "log",
        "xml",
    }
)
_TELEGRAM_CHAT_LOCK = threading.Lock()

# Safe remote Brain tool allowlist for Telegram (strictly excludes local screen/clipboard/document/MCP/browser_* tools)
REMOTE_SAFE_BRAIN_TOOLS: frozenset[str] = frozenset(
    {
        "remember_fact",
        "recall_memory",
        "add_todo",
        "list_todos",
        "set_timer",
        "get_weather",
        "get_current_time",
        "get_last_terminal_event",
        "mentor_get_weak_points",
        "mentor_log_weak_point",
        "mentor_get_due_cards",
        "mentor_record_review",
        "mentor_create_card",
        "mentor_roast_code",
        "list_worker_tasks",
        "cancel_worker_task",
    }
)

_REMOTE_BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "shell_or_command_execution",
        re.compile(
            r"(?:"
            r"(?<![A-Za-z0-9])(?:sudo|rm\s+-rf|rm\s+-r|chmod|chown|mkfs|dd\s+if=|"
            r"rm(?![A-Za-z0-9])(?:\\\r?\n|[^\n])*?--(?:force|recursive)|"
            r"(?:bash|sh|zsh|dash|ksh|fish)(?![A-Za-z0-9])(?:\\\r?\n|[^\n])*\s-[a-zA-Z]*c(?![A-Za-z0-9])|"
            r"(?:python3?|node|perl|ruby|osascript)\s+-[a-zA-Z]*[ce](?![A-Za-z0-9])|"
            r"powershell|cmd\.exe|run\s+shell|execute\s+command|terminal\s+command|killall|pkill)(?![A-Za-z0-9])|"
            r"(?<![A-Za-z0-9])(?:curl|wget)(?![A-Za-z0-9])[\s\S]*?\|\s*(?:/\S+/)?(?:sh|bash|zsh|python3?)(?![A-Za-z0-9])"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "system_power_or_lock",
        re.compile(
            r"(?<![A-Za-z0-9])(?:lock\s+(?:my\s+|the\s+)?screen|screen\s+lock|shutdown|shut\s+down|"
            r"reboot|restart\s+(?:my\s+|the\s+)?(?:mac|pc|computer|laptop)|sleep\s+mac|log\s*out)(?![A-Za-z0-9])",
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

_OUTBOUND_SEND_PREFIX_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:send(?:\s+me)?|bhej(?:\s+do|\s+dena)?)\s+"
    r"(?:(?:my|the|mera|meri|mere)\s+)?"
    r"(?:(?:file|document|doc)\s+)?(?P<q>.+)$",
    re.IGNORECASE,
)
_OUTBOUND_SEND_SUFFIX_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:(?:laptop\s+se|from\s+laptop)\s+)?"
    r"(?:(?:my|the|mera|meri|mere)\s+)?"
    r"(?P<q>.+?)\s+"
    r"(?:(?:file|document|doc)\s+)?"
    r"(?:(?:telegram\s+(?:par|pe|mein|me)|on\s+telegram|via\s+telegram)\s+)?"
    r"(?:bhej\s+do|bhej\s+dena|bhejo|send\s+karo|send\s+kar\s+do)$",
    re.IGNORECASE,
)
_OUTBOUND_DOC_BHEJ_RE = re.compile(
    r"^(?:please\s+|perla\s+)?(?:document|doc|file)\s+(?:bhej\s+do|bhej\s+dena|send\s+karo)\s+(?P<q>.+)$",
    re.IGNORECASE,
)
_NON_FILE_SEND_TOPICS_RE = re.compile(
    r"^(?:weather|mausam|todos?|pending\s+todos?|tasks?|pending\s+tasks?|calendar|meetings?|briefing|morning\s+briefing|automations?)$",
    re.IGNORECASE,
)
_OUTBOUND_FILE_CUE_RE = re.compile(
    r"\b(?:file|document|doc|pdf|sheet|excel|csv|pptx|slide|resume|zip|photo|image)\b",
    re.IGNORECASE,
)
_OUTBOUND_LAPTOP_CUE_RE = re.compile(
    r"\b(?:from\s+laptop|laptop\s+se)\b",
    re.IGNORECASE,
)
_OUTBOUND_FILE_EXT_RE = re.compile(
    r"(?:\.[a-z0-9]{1,6}\b)",
    re.IGNORECASE,
)
_PHOTO_SAVE_MEMORY_RE = re.compile(
    r"\b(?:yaad\s+rakhna|yaad\s+rakh\s+lena|remember\s+this|save\s+(?:this\s+)?(?:to\s+)?(?:memory|note)|note\s+save)\b",
    re.IGNORECASE,
)
_PHOTO_SAVE_TODO_RE = re.compile(
    r"\b(?:todo\s+add|add\s+(?:this\s+)?(?:to\s+)?todo|todo\s+mein\s+add|task\s+add)\b",
    re.IGNORECASE,
)

_JOBS_LIST_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:(?:running|background|active|my|mere|all|list|show)\s+)?jobs"
    r"(?:\s+(?:batao|dikhao|status|list(?:\s+karo)?))?$",
    re.IGNORECASE,
)
_JOB_CANCEL_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:(?:cancel|stop)\s+job\s+#?(?P<id1>\d+)|"
    r"job\s+#?(?P<id2>\d+)\s+(?:ko\s+)?(?:cancel|stop|band)(?:\s+karo|\s+kar\s+do)?)$",
    re.IGNORECASE,
)

_MISSION_CONTROL_RE = re.compile(
    r"^(?:please\s+|perla\s+)?(?:/mission|mission(?:\s+control)?|sessions?\s+card)$",
    re.IGNORECASE,
)
_SCREEN_SHOT_RE = re.compile(
    r"^(?:please\s+|perla\s+)?(?:"
    r"/screen|/screenshot|screen|screenshot(?:\s+(?:bhejo|bhej\s+do|do|lo|le\s+lo|send\s+karo))?|"
    r"(?:send\s+(?:me\s+)?(?:a\s+)?|take\s+(?:a\s+)?)screenshot|"
    r"(?:laptop\s+(?:ki|ka)\s+)?screen\s+(?:dikhao|dikha\s+do|bhejo|bhej\s+do|dekhna\s+hai)|"
    r"show\s+(?:me\s+)?(?:the\s+|my\s+)?(?:laptop\s+)?screen"
    r")$",
    re.IGNORECASE,
)
_RESET_SESSION_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:/reset_session|reset\s+session|clear\s+session|default\s+session|"
    r"session\s+reset(?:\s+karo|\s+kar\s+do)?)$",
    re.IGNORECASE,
)
_MENTOR_QUIZ_CMD_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:/quiz|quiz|daily\s+drill|revision|micro[\s-]?quiz)$",
    re.IGNORECASE,
)
_MENTOR_RADAR_CMD_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:/radar|weakness\s+radar|(?:mere|my)\s+weak\s+points?|weak\s+points?)$",
    re.IGNORECASE,
)
_MENTOR_ROAST_CMD_RE = re.compile(
    r"^(?:please\s+|perla\s+)?/roast(?:@[A-Za-z0-9_]+)?(?:\s+(?P<code>[\s\S]+))?$",
    re.IGNORECASE,
)
_STUDY_CMD_RE = re.compile(
    r"^/study(?:@[A-Za-z0-9_]+)?(?:\s+(?P<rest>[\s\S]+))?$",
    re.IGNORECASE,
)
_CAT_CMD_RE = re.compile(
    r"^/cat(?:@[A-Za-z0-9_]+)?(?:\s+(?P<rest>[\s\S]+))?$",
    re.IGNORECASE,
)
_SESSIONS_CMD_RE = re.compile(
    r"^/sessions(?:@[A-Za-z0-9_]+)?(?:\s+(?P<arg>.+))?$",
    re.IGNORECASE,
)
_MENTOR_EXPLAIN_ESCAPE_RE = re.compile(
    r"^(?:/cancel|cancel|skip|exit)$",
    re.IGNORECASE,
)

BOT_COMMANDS: tuple[dict[str, str], ...] = (
    {"command": "help", "description": "Show Perla Telegram commands"},
    {"command": "study", "description": "Dedicated Study session (status, pin, or ask)"},
    {"command": "cat", "description": "Category-pinned sessions (list, pin, or ask)"},
    {"command": "sessions", "description": "List agy/claude sessions with badges & resume cmds"},
    {"command": "mission", "description": "Interactive Mission Control card"},
    {"command": "quiz", "description": "Daily 60s Senior SWE micro-quiz"},
    {"command": "radar", "description": "Senior SWE weakness radar"},
    {"command": "roast", "description": "5-YoE Senior SWE code review roast"},
    {"command": "capture", "description": "Triage & file notes/todos to vault"},
    {"command": "persona", "description": "Switch or list voice personas"},
    {"command": "workers", "description": "Inspect background worker tasks"},
    {"command": "reset_session", "description": "Reset active switched session to default"},
)
_SLOW_CALLBACK_KINDS: frozenset[str] = frozenset(
    {"send_to_agy", "explain_terminal_error", "send_terminal_to_agy"}
)

_AGY_FAILURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:not\s+logged\s+in|please\s+(?:run\s+)?(?:`?agy\s+login`?|log\s*in|sign\s*in)|"
        r"authentication\s+(?:required|failed|error)|unauthenticated|"
        r"invalid\s+(?:credentials|token|api\s*key)|expired\s+(?:token|session|credentials))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:quota\s+exceeded|rate\s+limit\s+exceeded|resource[_\s]exhausted|"
        r"subscription\s+(?:expired|required|inactive|ended)|no\s+active\s+subscription|"
        r"billing\s+(?:error|required|issue)|payment\s+required|credits?\s+exhausted|"
        r"upgrade\s+your\s+plan|401\s+unauthorized|402\s+payment\s+required|429\s+too\s+many\s+requests)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:failed\s+to\s+connect\s+to\s+(?:language\s+)?server|no\s+shared\s+server\s+running)\b",
        re.IGNORECASE,
    ),
)

_AGY_HEADLESS_ALLOWED_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--model", "--effort", "--project", "--conversation", "-r", "--resume"}
)


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def is_agy_failure_response(text: str) -> bool:
    """Return True when an `agy` output indicates auth, quota, subscription, or server failure."""
    clean = (text or "").strip()
    if not clean:
        return True
    if len(clean) > 600:
        return False
    return any(pat.search(clean) for pat in _AGY_FAILURE_PATTERNS)


def _filter_headless_agy_args(extra_args: Optional[list[str]]) -> list[str]:
    """Keep only safe non-conflicting value flags for headless `agy --print` calls."""
    if not extra_args:
        return []
    out: list[str] = []
    idx = 0
    n = len(extra_args)
    while idx < n:
        arg = str(extra_args[idx])
        if arg in _AGY_HEADLESS_ALLOWED_VALUE_FLAGS and idx + 1 < n:
            out.extend([arg, str(extra_args[idx + 1])])
            idx += 2
            continue
        idx += 1
    return out


def _resolve_agy_binary(binary: str = "agy") -> Optional[str]:
    found = shutil.which(binary)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / binary
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def run_agy_headless_query(
    text: str,
    *,
    timeout: float = 90.0,
    binary: str = "agy",
    extra_args: Optional[list[str]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[bool, str]:
    """Run a single bounded non-interactive `agy --print` query for standalone `perla-bridge`.

    Supports cooperative subprocess cancellation via ``cancel_event`` and returns
    ``(False, reason)`` on missing binary, cancel, non-zero exit, timeout, or auth/quota
    failure so ``TelegramBridge`` immediately falls back or stops cleanly.
    """
    clean = (text or "").strip()
    if not clean:
        return (False, "Empty query")
    if cancel_event is not None and cancel_event.is_set():
        return (False, "agy headless query cancelled")
    agy_bin = _resolve_agy_binary(binary)
    if not agy_bin:
        return (False, "agy CLI not found")

    eff_timeout = max(5.0, float(timeout))
    cmd = [
        agy_bin,
        *_filter_headless_agy_args(extra_args),
        "--disable-slash-commands",
        "--output-format",
        "text",
        "--print-timeout",
        f"{int(eff_timeout)}s",
        f"--print={clean}",
    ]
    from perla.gateway.session_watcher import _run_subprocess_cancellable

    try:
        timed_out, cancelled, rc, stdout, stderr = _run_subprocess_cancellable(
            cmd,
            timeout=eff_timeout + 5.0,
            cancel_event=cancel_event,
        )
    except Exception as exc:
        return (False, redact_secrets(f"agy headless failed: {exc}"))

    if cancelled:
        return (False, "agy headless query cancelled")
    if timed_out:
        return (False, "agy headless query timed out")
    if rc != 0:
        reason = redact_secrets((stderr or stdout or f"agy exited with code {rc}").strip())
        return (False, reason)
    if not stdout or is_agy_failure_response(stdout):
        return (False, redact_secrets(stdout or stderr or "agy returned empty/error response"))
    return (True, stdout)


def append_telegram_chat_message(
    path: Optional[str | Path] = None,
    *,
    direction: str,
    text: str,
    is_voice: bool = False,
    route: str = "local",
    max_lines: int = MAX_TELEGRAM_CHAT_LINES,
) -> dict[str, Any]:
    """Append a redacted Telegram chat turn to JSONL with atomic >max_lines trim and 0600 perms."""
    target = Path(path).expanduser() if path is not None else DEFAULT_TELEGRAM_CHAT_PATH
    now_epoch = time.time()
    entry: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "epoch": round(now_epoch, 3),
        "direction": "in" if direction == "in" else "out",
        "text": redact_secrets((text or "").strip())[:4000],
        "is_voice": bool(is_voice),
        "route": str(route or "local"),
    }
    serialized = json.dumps(entry, ensure_ascii=False)
    cap = max(1, int(max_lines))

    with _TELEGRAM_CHAT_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        existing_lines: list[str] = []
        if target.is_file():
            try:
                existing_lines = [
                    ln for ln in target.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
                ]
            except OSError:
                existing_lines = []

        if len(existing_lines) + 1 > cap:
            kept = (existing_lines + [serialized])[-cap:]
            tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
            _chmod_private(tmp)
            os.replace(tmp, target)
            _chmod_private(target)
        else:
            if not target.exists() and os.name == "posix":
                fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(serialized + "\n")
            else:
                with open(target, "a", encoding="utf-8") as fh:
                    fh.write(serialized + "\n")
            _chmod_private(target)

    return entry


def load_telegram_chat_history(
    path: Optional[str | Path] = None,
    *,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Load the most recent redacted Telegram chat history entries in chronological order."""
    target = Path(path).expanduser() if path is not None else DEFAULT_TELEGRAM_CHAT_PATH
    if not target.is_file():
        return []
    cap = max(1, min(MAX_TELEGRAM_CHAT_LINES, int(limit)))
    try:
        raw_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    parsed: list[dict[str, Any]] = []
    for line in raw_lines:
        clean = line.strip()
        if not clean:
            continue
        try:
            item = json.loads(clean)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        parsed.append(
            {
                "ts": str(item.get("ts") or ""),
                "epoch": float(item.get("epoch") or 0.0),
                "direction": "in" if item.get("direction") == "in" else "out",
                "text": redact_secrets(str(item.get("text") or "")),
                "is_voice": bool(item.get("is_voice", False)),
                "route": str(item.get("route") or "local"),
            }
        )
    return parsed[-cap:]


def clear_telegram_chat_history(path: Optional[str | Path] = None) -> bool:
    """Clear the local persistent Telegram chat history file."""
    target = Path(path).expanduser() if path is not None else DEFAULT_TELEGRAM_CHAT_PATH
    with _TELEGRAM_CHAT_LOCK:
        if not target.is_file():
            return False
        try:
            target.unlink()
            return True
        except OSError:
            return False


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


def is_authorized_callback(callback_query: dict[str, Any], allowed_chat_id: str) -> bool:
    """Strict fail-closed auth for Telegram `callback_query`: BOTH `from.id` AND `message.chat.id` must match."""
    if not isinstance(callback_query, dict):
        return False
    sender = callback_query.get("from")
    msg = callback_query.get("message")
    if not isinstance(sender, dict) or not isinstance(msg, dict):
        return False
    chat = msg.get("chat")
    if not isinstance(chat, dict):
        return False
    from_id = sender.get("id")
    chat_id = chat.get("id")
    return is_authorized_chat(from_id, allowed_chat_id) and is_authorized_chat(
        chat_id, allowed_chat_id
    )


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


def _path_has_blocked_outbound_component(p: Path) -> Optional[str]:
    """Check sensitive filenames, extensions, and blocked directories on a single path."""
    name_low = p.name.lower()
    if (
        name_low in _OUTBOUND_BLOCKED_FILENAMES
        or name_low.startswith((".env", "secrets.", ".netrc", ".npmrc", ".pypirc"))
        or name_low.endswith(".env")
    ):
        return f"Blocked sensitive file '{p.name}'."
    if p.suffix.lower() in _OUTBOUND_BLOCKED_EXTENSIONS:
        return f"Blocked sensitive/binary file type '{p.suffix}'."
    parts_low = [part.lower() for part in p.parts]
    for blocked_dir in _OUTBOUND_BLOCKED_DIR_NAMES:
        if blocked_dir in parts_low:
            return f"Blocked sensitive directory '{blocked_dir}'."
    if is_sensitive_document_path(p):
        return f"Blocked sensitive path '{p.name}'."
    return None


def is_allowed_outbound_file(
    path: Path,
    allowed_dirs: list[Path],
    max_bytes: int = MAX_OUTBOUND_FILE_BYTES,
) -> tuple[bool, str]:
    """Fail-closed gate for laptop-to-phone file delivery (`sendDocument`).

    Allows ONLY existing regular files whose resolved real path resides inside `allowed_dirs`,
    respects the <= 45 MB cap, never follows symlinks escaping the allowlist, and hard-blocks
    `~/.perla`, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `.env`, `secrets.env`, private keys,
    databases (`.db`/`.sqlite`/`.sqlite3`), and `.npy` voiceprints.
    """
    eff_max_bytes = min(max(1, int(max_bytes)), MAX_OUTBOUND_FILE_BYTES)
    raw = Path(path).expanduser()

    # Reject sensitive raw paths before even resolving
    raw_block = _path_has_blocked_outbound_component(raw)
    if raw_block is not None:
        return (False, raw_block)

    try:
        resolved = raw.resolve(strict=True)
    except (FileNotFoundError, OSError):
        return (False, f"File not found: '{raw.name}'.")

    # Reject non-regular files (directories, FIFOs, sockets, devices)
    try:
        st = resolved.stat()
    except OSError:
        return (False, f"Could not inspect file '{resolved.name}'.")
    if not stat.S_ISREG(st.st_mode):
        return (False, "Only regular files can be sent (directories, FIFOs, and special files are blocked).")
    if st.st_size > eff_max_bytes:
        limit_mb = max(1, eff_max_bytes // (1024 * 1024))
        size_mb = round(st.st_size / (1024 * 1024), 1)
        return (False, f"File '{resolved.name}' ({size_mb} MB) exceeds the {limit_mb} MB Telegram safety limit.")

    # Hard-block sensitive directories/files/extensions on the resolved real path
    res_block = _path_has_blocked_outbound_component(resolved)
    if res_block is not None:
        return (False, res_block)

    try:
        home_resolved = Path.home().resolve(strict=False)
        for blocked_rel in (".perla", ".ssh", ".aws", ".gnupg", ".kube"):
            blocked_root = home_resolved / blocked_rel
            try:
                resolved.relative_to(blocked_root)
                return (False, f"Blocked sensitive directory '~/{blocked_rel}'.")
            except ValueError:
                pass
    except Exception:
        pass

    # Fail-closed allowlist containment check (blocks symlink escapes!)
    resolved_allowed: list[Path] = []
    for d in allowed_dirs or []:
        try:
            ad = Path(d).expanduser().resolve(strict=False)
            resolved_allowed.append(ad)
        except OSError:
            continue
    if not resolved_allowed:
        return (False, "No outbound allowed directories are configured.")

    in_allowlist = False
    for ad in resolved_allowed:
        try:
            rel = resolved.relative_to(ad)
            if rel.parts:
                in_allowlist = True
                break
        except ValueError:
            continue

    if not in_allowlist:
        return (
            False,
            f"Access denied: '{raw.name}' resolves outside the allowed folders "
            "(~/Documents, ~/Desktop, ~/Downloads, and configured rag.folders).",
        )

    return (True, "")


def parse_outbound_file_request(text: str) -> Optional[str]:
    """Parse natural English & Hinglish laptop-to-phone file delivery requests."""
    clean = (text or "").strip().strip(" .,!?")
    if not clean:
        return None

    candidate: Optional[str] = None
    for pat in (_OUTBOUND_DOC_BHEJ_RE, _OUTBOUND_SEND_SUFFIX_RE, _OUTBOUND_SEND_PREFIX_RE):
        m = pat.match(clean)
        if m:
            candidate = (m.group("q") or "").strip()
            break

    if not candidate:
        return None

    # Clean trailing/leading delivery phrasing
    q = re.sub(
        r"\b(?:telegram\s+(?:par|pe|mein|me)|on\s+telegram|via\s+telegram|to\s+telegram|"
        r"laptop\s+se|from\s+laptop|please|mujhe)\b",
        " ",
        candidate,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"^(?:my|the|mera|meri|mere)\s+", "", q.strip(), flags=re.IGNORECASE)
    q = re.sub(r"^(?:file|document|doc)\s+", "", q.strip(), flags=re.IGNORECASE)
    q = re.sub(r"\s+(?:file|document|doc)$", "", q.strip(), flags=re.IGNORECASE)
    q = re.sub(r"\s+", " ", q).lstrip(" ,!?\"'").rstrip(" .,!?\"'")
    if not q:
        return None
    if _NON_FILE_SEND_TOPICS_RE.match(q):
        return None
    # Guard against long conversational "send an email to..." / "send a message..." prompts
    if re.match(r"^(?:an?\s+)?(?:email|mail|message|msg|sms|whatsapp|reply|note)\b", q, re.IGNORECASE):
        return None

    # Require an explicit file cue, path separator, extension, or "from laptop" / "laptop se"
    q_words = re.findall(r"[a-z0-9]+", q.lower())
    has_file_cue = bool(_OUTBOUND_FILE_CUE_RE.search(clean))
    has_laptop_cue = bool(_OUTBOUND_LAPTOP_CUE_RE.search(clean))
    has_path_sep = any(sep in clean for sep in ("/", "\\", "~"))
    has_ext = bool(
        _OUTBOUND_FILE_EXT_RE.search(q)
        or (len(q_words) >= 2 and q_words[-1] in _COMMON_FILE_EXT_WORDS)
    )
    if not (has_file_cue or has_laptop_cue or has_path_sep or has_ext):
        return None
    return q


def _sanitize_doc_filename(raw_name: str, fallback: str = "document.txt") -> tuple[str, str]:
    """Return `(safe_display_name, safe_extension)` with path components stripped."""
    base = Path((raw_name or "").replace("\\", "/")).name.strip()
    if not base or base in (".", ".."):
        base = fallback
    ext = Path(base).suffix.lower()
    safe_ext = re.sub(r"[^a-z0-9.]", "", ext)
    if not safe_ext or safe_ext == "." or len(safe_ext) > 12:
        safe_ext = ".txt"
    safe_name = re.sub(r"[^\w.\- ]+", "_", base)[:120].strip() or fallback
    return (safe_name, safe_ext)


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
    *,
    max_bytes: int = MAX_OUTBOUND_FILE_BYTES,
) -> tuple[bytes, str]:
    boundary = f"----PerlaBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{v}\r\n".encode("utf-8"))
    cap = max(1, int(max_bytes))
    with open(file_path, "rb") as fh:
        file_bytes = fh.read(cap + 1)
    if len(file_bytes) > cap:
        limit_mb = max(1, cap // (1024 * 1024))
        raise TelegramAPIError(
            f"File '{file_path.name}' exceeded the {limit_mb} MB upload safety limit while reading."
        )
    safe_filename = re.sub(r'[\r\n"\\]+', "_", file_path.name).strip() or "file"
    chunks.append(f"--{boundary}\r\n".encode("utf-8"))
    chunks.append(
        (
            f'Content-Disposition: form-data; name="{file_field}"; '
            f'filename="{safe_filename}"\r\n'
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
        self._active_resps: set[Any] = set()

    def abort_active(self) -> None:
        """Interrupt all in-flight HTTP responses so stop() returns promptly."""
        with self._resp_lock:
            resps = list(self._active_resps)
            self._active_resps.clear()
        for resp in resps:
            shut_down = False
            try:
                fp = getattr(resp, "fp", None)
                raw = getattr(fp, "raw", None)
                sock = getattr(raw, "_sock", None)
                if sock is not None:
                    sock.shutdown(2)
                    shut_down = True
            except Exception:
                pass
            if not shut_down:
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
                    self._active_resps.add(resp)
                try:
                    raw = resp.read().decode("utf-8", errors="replace")
                finally:
                    with self._resp_lock:
                        self._active_resps.discard(resp)
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
            AttributeError,
        ) as exc:
            raise TelegramAPIError(redact_secrets(f"Telegram API {method} failed: {exc}")) from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TelegramAPIError(f"Invalid Telegram JSON response for {method}") from exc
        if not isinstance(data, dict) or not data.get("ok"):
            desc = redact_secrets(str(data.get("description", "unknown error")) if isinstance(data, dict) else raw)
            raise TelegramAPIError(f"Telegram API {method} error: {desc}")
        return data.get("result")

    def get_updates(
        self,
        *,
        offset: int = 0,
        timeout: int = 25,
        allowed_updates: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        updates_filter = (
            list(allowed_updates)
            if allowed_updates is not None
            else ["message", "callback_query"]
        )
        res = self.call_json(
            "getUpdates",
            {
                "offset": int(offset),
                "timeout": int(timeout),
                "allowed_updates": updates_filter,
            },
            timeout=float(timeout) + 10.0,
        )
        return res if isinstance(res, list) else []

    def send_message(
        self,
        chat_id: str | int,
        text: str,
        *,
        reply_markup: Optional[dict[str, Any]] = None,
        parse_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        clipped = (text or "").strip()[:4000]
        payload: dict[str, Any] = {"chat_id": str(chat_id), "text": clipped}
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        if parse_mode:
            payload["parse_mode"] = str(parse_mode)
        res = self.call_json("sendMessage", payload, timeout=15.0)
        return res if isinstance(res, dict) else {}

    def answer_callback_query(
        self,
        callback_query_id: str,
        text: str = "",
        show_alert: bool = False,
    ) -> bool:
        payload: dict[str, Any] = {
            "callback_query_id": str(callback_query_id),
            "show_alert": bool(show_alert),
        }
        if text:
            payload["text"] = redact_secrets(str(text))[:200]
        res = self.call_json("answerCallbackQuery", payload, timeout=10.0)
        return bool(res)

    def edit_message_reply_markup(
        self,
        chat_id: str | int,
        message_id: int,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> bool:
        payload: dict[str, Any] = {
            "chat_id": str(chat_id),
            "message_id": int(message_id),
            "reply_markup": reply_markup if reply_markup is not None else {"inline_keyboard": []},
        }
        res = self.call_json("editMessageReplyMarkup", payload, timeout=10.0)
        return bool(res)

    def edit_message_text(
        self,
        chat_id: str | int,
        message_id: int,
        text: str,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> bool:
        payload: dict[str, Any] = {
            "chat_id": str(chat_id),
            "message_id": int(message_id),
            "text": redact_secrets((text or "").strip())[:4000],
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        res = self.call_json("editMessageText", payload, timeout=15.0)
        return bool(res)

    def get_file(self, file_id: str) -> dict[str, Any]:
        res = self.call_json("getFile", {"file_id": str(file_id)}, timeout=15.0)
        return res if isinstance(res, dict) else {}

    def download_file(
        self,
        remote_file_path: str,
        dest_path: Path,
        *,
        timeout: float = 20.0,
        max_bytes: int = MAX_INCOMING_DOC_BYTES,
    ) -> Path:
        cap = max(1, int(max_bytes))
        req = urllib.request.Request(
            self._file_url(remote_file_path),
            headers={"User-Agent": "Perla-Bridge/1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with self._resp_lock:
                    self._active_resps.add(resp)
                try:
                    data = resp.read(cap + 1)
                finally:
                    with self._resp_lock:
                        self._active_resps.discard(resp)
            if len(data) > cap:
                raise TelegramAPIError(
                    f"Telegram file exceeds {max(1, cap // (1024 * 1024))} MB safety limit."
                )
            dest_path.write_bytes(data)
            return dest_path
        except TelegramAPIError:
            raise
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
            AttributeError,
        ) as exc:
            raise TelegramAPIError(redact_secrets(f"Telegram file download failed: {exc}")) from exc

    def send_document(
        self,
        chat_id: str | int,
        file_path: Path,
        caption: str = "",
    ) -> dict[str, Any]:
        fields: dict[str, str] = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:1000]
        body, ctype = _build_multipart_form(
            fields,
            "document",
            Path(file_path),
            content_type="application/octet-stream",
        )
        req = urllib.request.Request(
            self._api_url("sendDocument"),
            data=body,
            headers={"Content-Type": ctype, "User-Agent": "Perla-Bridge/1.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                with self._resp_lock:
                    self._active_resps.add(resp)
                try:
                    raw = resp.read().decode("utf-8", errors="replace")
                finally:
                    with self._resp_lock:
                        self._active_resps.discard(resp)
            data = json.loads(raw)
            if not isinstance(data, dict) or not data.get("ok"):
                desc = redact_secrets(str(data.get("description", "unknown error")) if isinstance(data, dict) else raw)
                raise TelegramAPIError(f"Telegram sendDocument error: {desc}")
            result = data.get("result")
            return result if isinstance(result, dict) else {}
        except TelegramAPIError:
            raise
        except Exception as exc:
            raise TelegramAPIError(redact_secrets(f"Telegram sendDocument failed: {exc}")) from exc

    def set_my_commands(self, commands: Optional[list[dict[str, str]]] = None) -> bool:
        """Register Telegram slash-command menu via Bot API `setMyCommands`."""
        cmds = list(commands) if commands is not None else list(BOT_COMMANDS)
        res = self.call_json("setMyCommands", {"commands": cmds}, timeout=10.0)
        return bool(res)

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
                with self._resp_lock:
                    self._active_resps.add(resp)
                try:
                    raw = resp.read().decode("utf-8", errors="replace")
                finally:
                    with self._resp_lock:
                        self._active_resps.discard(resp)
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
                mentor=getattr(inner_brain, "mentor", None),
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


def _format_job_elapsed(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem}s" if rem else f"{mins}m"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m}m"


@dataclass
class TelegramAsyncJob:
    """Tracked async background job for slow Telegram requests."""

    job_id: int
    chat_id: str
    label: str
    status: str = "running"  # "running" | "completed" | "failed" | "cancelled"
    started_epoch: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    finished_mono: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    ack_sent_event: threading.Event = field(default_factory=threading.Event)
    promoted_to_async: bool = False
    route: str = "local"
    result_text: str = ""
    error: str = ""
    progress_count: int = 0
    last_progress_mono: float = 0.0
    thread: Optional[threading.Thread] = None
    state_lock: threading.Lock = field(default_factory=threading.Lock)

    def elapsed_seconds(self, now_mono: Optional[float] = None) -> float:
        end = self.finished_mono if self.finished_mono is not None else (
            time.monotonic() if now_mono is None else float(now_mono)
        )
        return max(0.0, end - self.started_mono)

    def to_dict(self) -> dict[str, Any]:
        with self.state_lock:
            return {
                "job_id": self.job_id,
                "chat_id": self.chat_id,
                "label": redact_secrets(self.label),
                "status": self.status,
                "elapsed_seconds": round(self.elapsed_seconds(), 2),
                "promoted_to_async": self.promoted_to_async,
                "route": self.route,
                "progress_count": self.progress_count,
            }


class AsyncTelegramJobManager:
    """Bounded async job manager for non-blocking Telegram progress & completion pushes."""

    def __init__(
        self,
        *,
        max_concurrent: int = 4,
        sync_wait_seconds: float = 12.0,
        progress_throttle_seconds: float = 2.0,
        max_recent: int = 20,
        on_push: Optional[Callable[[str, str, str], None]] = None,
    ) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.sync_wait_seconds = max(0.01, float(sync_wait_seconds))
        self.progress_throttle_seconds = max(0.0, float(progress_throttle_seconds))
        self.max_recent = max(4, int(max_recent))
        self._on_push = on_push

        self._lock = threading.Lock()
        self._next_id: int = 1
        self._jobs: dict[int, TelegramAsyncJob] = {}
        self._stopped = threading.Event()

    @staticmethod
    def _is_live_worker(job: TelegramAsyncJob) -> bool:
        with job.state_lock:
            t = job.thread
            if t is not None and t.is_alive():
                return True
            return job.status == "running" and not job.done_event.is_set()

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if self._is_live_worker(j))

    def mark_ack_sent(self, job_id: Optional[int]) -> None:
        """Signal that the foreground ack for `job_id` has been sent so pushes preserve ordering."""
        if job_id is None:
            return
        with self._lock:
            job = self._jobs.get(int(job_id))
        if job is not None:
            job.ack_sent_event.set()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: (0 if j.status == "running" else 1, -j.job_id))
        return [j.to_dict() for j in jobs[: self.max_recent]]

    def format_jobs_list(self) -> str:
        items = self.list_jobs()
        if not items:
            return "Abhi koi background job nahi chal raha hai."
        active = [j for j in items if j["status"] == "running"]
        recent = [j for j in items if j["status"] != "running"][:6]
        lines: list[str] = []
        if active:
            lines.append(f"Running jobs ({len(active)}/{self.max_concurrent}):")
            for j in active:
                lines.append(
                    f"• Job #{j['job_id']} [running · {_format_job_elapsed(j['elapsed_seconds'])}] — {j['label']}"
                )
        else:
            lines.append("Abhi koi running job nahi hai.")
        if recent:
            lines.append("Recent jobs:")
            for j in recent:
                lines.append(
                    f"• Job #{j['job_id']} [{j['status']} · {_format_job_elapsed(j['elapsed_seconds'])}] — {j['label']}"
                )
        return redact_secrets("\n".join(lines))

    def cancel_job(self, job_id: int) -> tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(int(job_id))
        if job is None:
            return (False, f"Job #{job_id} nahi mila.")
        with job.state_lock:
            if job.status != "running":
                return (False, f"Job #{job.job_id} already {job.status} hai.")
            job.cancel_event.set()
            job.ack_sent_event.set()
            job.status = "cancelled"
            job.finished_mono = time.monotonic()
            label = redact_secrets(job.label)
        log_event("telegram_async_job_cancelled", job_id=job.job_id)
        return (True, f"Job #{job.job_id} cancel signal bhej diya gaya hai ({label}).")

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self.max_recent:
            return
        finished = sorted(
            (
                j.job_id
                for j in self._jobs.values()
                if j.status != "running" and not (j.thread is not None and j.thread.is_alive())
            ),
        )
        excess = len(self._jobs) - self.max_recent
        for jid in finished[:excess]:
            self._jobs.pop(jid, None)

    def _push(self, chat_id: str, text: str, route: str) -> None:
        cb = self._on_push
        if cb is None or self._stopped.is_set():
            return
        clean = redact_secrets((text or "").strip())[:4000]
        if not clean:
            return
        try:
            cb(chat_id, clean, route)
        except Exception as exc:
            log_event(
                "telegram_async_job_push_callback_error",
                level="WARNING",
                error=redact_secrets(str(exc)),
            )

    def _wait_for_ack_sent(self, job: TelegramAsyncJob) -> bool:
        """Wait until foreground ack has been sent (or cancelled/stopped); return True if safe to push."""
        while not job.ack_sent_event.wait(timeout=0.05):
            if self._stopped.is_set() or job.cancel_event.is_set():
                return False
        return not (self._stopped.is_set() or job.cancel_event.is_set())

    def submit(
        self,
        *,
        chat_id: str,
        label: str,
        work_fn: Callable[[threading.Event, Callable[[str], None]], tuple[str, str]],
        sync_wait_seconds: Optional[float] = None,
        defer_ack_signal: bool = False,
    ) -> tuple[bool, str, str, Optional[int]]:
        """Execute `work_fn(cancel_event, on_progress)` with sync fast-path & async promotion.

        Returns `(promoted_to_async, reply_text, route, job_id)`.
        """
        if self._stopped.is_set():
            return (
                False,
                "Background job manager band ho raha hai — naya job accept nahi hoga.",
                "local",
                None,
            )

        eff_wait = (
            max(0.01, float(sync_wait_seconds))
            if sync_wait_seconds is not None
            else self.sync_wait_seconds
        )
        clean_label = re.sub(r"\s+", " ", redact_secrets((label or "").strip()))[:64] or "task"

        with self._lock:
            if self._stopped.is_set():
                return (
                    False,
                    "Background job manager band ho raha hai — naya job accept nahi hoga.",
                    "local",
                    None,
                )
            active_now = sum(1 for j in self._jobs.values() if self._is_live_worker(j))
            if active_now >= self.max_concurrent:
                return (
                    False,
                    (
                        f"Abhi {active_now}/{self.max_concurrent} background jobs chal rahe hain "
                        "(limit full). 'jobs' ya 'cancel job <id>' bolkar manage karo."
                    ),
                    "local",
                    None,
                )
            job_id = self._next_id
            self._next_id += 1
            job = TelegramAsyncJob(
                job_id=job_id,
                chat_id=str(chat_id),
                label=clean_label,
            )
            self._jobs[job_id] = job
            self._prune_locked()

        def _on_progress(progress_msg: str) -> None:
            clean_p = redact_secrets((progress_msg or "").strip())[:1000]
            if not clean_p:
                return
            now_m = time.monotonic()
            with job.state_lock:
                if (
                    job.cancel_event.is_set()
                    or job.status != "running"
                    or not job.promoted_to_async
                ):
                    return
                if (
                    self.progress_throttle_seconds > 0.0
                    and job.last_progress_mono > 0.0
                    and (now_m - job.last_progress_mono) < self.progress_throttle_seconds
                ):
                    return
                job.last_progress_mono = now_m
                job.progress_count += 1
            if not self._wait_for_ack_sent(job):
                return
            elapsed = max(0, int(round(job.elapsed_seconds())))
            title = job.label
            has_title = bool(title) and title.lower() not in ("background task", "task")
            if has_title:
                progress_text = f"⏳ {title} abhi chal raha hai ({elapsed}s)...\n{clean_p}"
            else:
                progress_text = f"⏳ Abhi chal raha hai ({elapsed}s)...\n{clean_p}"
            self._push(job.chat_id, progress_text, "job_progress")

        def _worker() -> None:
            reply_text = ""
            route = "local"
            failed = False
            try:
                res = work_fn(job.cancel_event, _on_progress)
                if isinstance(res, tuple) and len(res) == 2:
                    reply_text = str(res[0] or "")
                    route = str(res[1] or "local")
                else:
                    reply_text = str(res or "")
            except Exception as exc:
                failed = True
                reply_text = redact_secrets(str(exc).strip() or "Unknown error.")
                route = "job_error"
                log_event(
                    "telegram_async_job_failed",
                    level="WARNING",
                    job_id=job.job_id,
                    error=redact_secrets(str(exc)),
                )

            redacted_reply = redact_secrets(reply_text.strip())
            with job.state_lock:
                was_cancelled = job.cancel_event.is_set() or job.status == "cancelled"
                job.result_text = redacted_reply
                job.route = route
                if job.finished_mono is None:
                    job.finished_mono = time.monotonic()
                if was_cancelled:
                    job.status = "cancelled"
                elif failed:
                    job.status = "failed"
                    job.error = redacted_reply
                else:
                    job.status = "completed"
                should_push = job.promoted_to_async and not was_cancelled and not self._stopped.is_set()
                job.done_event.set()

            if should_push:
                if not self._wait_for_ack_sent(job):
                    return
                title = job.label
                has_title = bool(title) and title.lower() not in ("background task", "task")
                if failed:
                    err_text = redacted_reply or "Unknown error."
                    if has_title:
                        final_msg = f"⚠️ {title} mein issue aaya: {err_text}"
                    else:
                        final_msg = f"⚠️ Issue aaya: {err_text}"
                else:
                    body = redacted_reply or "Done!"
                    if has_title:
                        final_msg = f"✨ {title}\n\n{body}"
                    else:
                        final_msg = body
                self._push(job.chat_id, final_msg, route)
                log_event(
                    "telegram_async_job_pushed",
                    job_id=job.job_id,
                    status="failed" if failed else "completed",
                    route=route,
                )

        worker = threading.Thread(
            target=_worker,
            name=f"perla-tg-job-{job.job_id}",
            daemon=True,
        )
        with self._lock:
            if self._stopped.is_set():
                with job.state_lock:
                    job.status = "cancelled"
                    job.cancel_event.set()
                    job.done_event.set()
                    job.ack_sent_event.set()
                self._jobs.pop(job.job_id, None)
                return (
                    False,
                    "Background job manager band ho raha hai — naya job accept nahi hoga.",
                    "local",
                    None,
                )
            with job.state_lock:
                job.thread = worker
            worker.start()

        job.done_event.wait(timeout=eff_wait)

        with job.state_lock:
            if job.done_event.is_set():
                job.ack_sent_event.set()
                res_tuple = (False, job.result_text, job.route, job.job_id)
                sync_done = True
            else:
                job.promoted_to_async = True
                if not defer_ack_signal:
                    job.ack_sent_event.set()
                sync_done = False

        if sync_done:
            if worker.is_alive() and worker is not threading.current_thread():
                worker.join(timeout=0.2)
            return res_tuple

        has_title = bool(clean_label) and clean_label.lower() not in ("background task", "task")
        if has_title:
            ack = f"⏳ {clean_label} par kaam kar rahi hoon — complete hote hi update bhej dungi!"
        else:
            ack = "⏳ Is par kaam kar rahi hoon — complete hote hi update bhej dungi!"
        log_event("telegram_async_job_promoted", job_id=job.job_id, label=clean_label)
        return (True, ack, "job_ack", job.job_id)

    def submit_async(
        self,
        *,
        chat_id: str,
        label: str,
        work_fn: Callable[[threading.Event], None],
        defer_ack_signal: bool = False,
    ) -> tuple[bool, Optional[int], str]:
        """Dispatch a non-blocking background task immediately (never blocks `_poll_loop`)."""
        if self._stopped.is_set():
            return (False, None, "Background job manager is stopping.")

        clean_label = re.sub(r"\s+", " ", redact_secrets((label or "").strip()))[:64] or "callback"
        with self._lock:
            if self._stopped.is_set():
                return (False, None, "Background job manager is stopping.")
            active_now = sum(1 for j in self._jobs.values() if self._is_live_worker(j))
            if active_now >= self.max_concurrent:
                return (
                    False,
                    None,
                    f"Busy ({active_now}/{self.max_concurrent} background jobs active).",
                )
            job_id = self._next_id
            self._next_id += 1
            job = TelegramAsyncJob(
                job_id=job_id,
                chat_id=str(chat_id),
                label=clean_label,
                promoted_to_async=True,
            )
            if not defer_ack_signal:
                job.ack_sent_event.set()
            self._jobs[job_id] = job
            self._prune_locked()

        def _worker() -> None:
            failed = False
            err_msg = ""
            try:
                if defer_ack_signal and not self._wait_for_ack_sent(job):
                    return
                work_fn(job.cancel_event)
            except Exception as exc:
                failed = True
                err_msg = redact_secrets(str(exc))
                log_event(
                    "telegram_async_callback_error",
                    level="WARNING",
                    job_id=job.job_id,
                    error=err_msg,
                )
            finally:
                with job.state_lock:
                    was_cancelled = job.cancel_event.is_set() or job.status == "cancelled"
                    if job.finished_mono is None:
                        job.finished_mono = time.monotonic()
                    if was_cancelled:
                        job.status = "cancelled"
                    elif failed:
                        job.status = "failed"
                        job.error = err_msg
                    else:
                        job.status = "completed"
                    job.done_event.set()

        worker = threading.Thread(
            target=_worker,
            name=f"perla-tg-cb-{job.job_id}",
            daemon=True,
        )
        with self._lock:
            if self._stopped.is_set():
                with job.state_lock:
                    job.status = "cancelled"
                    job.cancel_event.set()
                    job.done_event.set()
                self._jobs.pop(job.job_id, None)
                return (False, None, "Background job manager is stopping.")
            with job.state_lock:
                job.thread = worker
            worker.start()

        return (True, job.job_id, "")

    def stop(self, timeout: float = 3.0) -> None:
        """Cancel all running jobs and join worker threads cleanly (zero leaked threads)."""
        self._stopped.set()
        with self._lock:
            jobs = list(self._jobs.values())
        threads: list[threading.Thread] = []
        for job in jobs:
            with job.state_lock:
                job.cancel_event.set()
                job.ack_sent_event.set()
                if job.status == "running":
                    job.status = "cancelled"
                    job.finished_mono = time.monotonic()
                t = job.thread
            if t is not None and t.is_alive() and t is not threading.current_thread():
                threads.append(t)
        deadline = time.monotonic() + max(0.1, float(timeout))
        for t in threads:
            rem = max(0.05, deadline - time.monotonic())
            t.join(timeout=rem)


class TelegramBridge:
    """Single-user zero-port Telegram phone bridge routing text, voice, photos, docs & files to Perla."""

    def __init__(
        self,
        *,
        bot_token: Optional[str] = None,
        allowed_chat_id: Optional[str] = None,
        secrets_path: Optional[str | Path] = None,
        environ: Optional[dict[str, str]] = None,
        memory: Optional[PersonalMemoryManager] = None,
        notes_timers: Optional[NotesAndTimersManager] = None,
        clipboard_memory: Optional[ClipboardMemoryManager] = None,
        github_watchdog: Optional[GitHubWatchdog] = None,
        plugins: Optional[PluginManager] = None,
        brain: Optional[StandaloneBrain] = None,
        brain_config: Optional[BrainConfig] = None,
        vision: Optional[VisionClient] = None,
        automations: Optional[PersonalAutomationManager] = None,
        session_watcher: Optional[Any] = None,
        rag_index: Optional[Any] = None,
        allowed_send_dirs: Optional[list[str | Path]] = None,
        max_outbound_file_mb: int = 45,
        agy_responder: Optional[Callable[..., tuple[bool, str]]] = None,
        route_to_agy: bool = True,
        agy_timeout_seconds: float = 90.0,
        chat_log_path: Optional[str | Path] = None,
        transcriber: Optional[Callable[[np.ndarray], str]] = None,
        voice_replies: bool = True,
        edge_voice: str = "en-IN-NeerjaExpressiveNeural",
        edge_rate: str = "+2%",
        default_city: str = "New Delhi",
        poll_timeout: int = 25,
        api_client: Optional[TelegramHTTPClient] = None,
        ogg_decoder: Optional[Callable[[Path], Optional[np.ndarray]]] = None,
        voice_synthesizer: Optional[Callable[[str], Optional[Path]]] = None,
        max_concurrent_jobs: int = 4,
        sync_wait_seconds: float = 12.0,
        progress_throttle_seconds: float = 2.0,
        vault_dir: Optional[str | Path] = None,
        inline_controls: bool = True,
        approval_timeout_seconds: float = 120.0,
        approval_broker: Optional[RemoteApprovalBroker] = None,
        voice_capture: Optional[VoiceCaptureTriage] = None,
        workspace_dir: Optional[str | Path] = None,
        mentor_manager: Optional[Any] = None,
        vault_sync: Optional[Any] = None,
        quiz_session: Optional[Any] = None,
        worker_pool: Optional[Any] = None,
        persona_manager: Optional[Any] = None,
        on_persona_change: Optional[Callable[[Any], None]] = None,
        laptop_control: bool = False,
        travel_min_battery: int = 20,
        travel_quit_apps: Optional[list[str]] = None,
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
        self.clipboard_memory = clipboard_memory or ClipboardMemoryManager()
        self.github_watchdog = github_watchdog or GitHubWatchdog(secrets_path=secrets_path)
        self.plugins = plugins or PluginManager()
        self._owns_brain: bool = bool(_owns_brain)
        self.brain = _isolate_remote_brain(brain)
        self._brain_config = brain_config or (
            getattr(brain, "config", None) if brain is not None else None
        ) or BrainConfig()
        self.vision = vision
        self.automations = automations or PersonalAutomationManager()
        self._owns_session_watcher: bool = session_watcher is None
        self.session_watcher: Any = (
            session_watcher
            if session_watcher is not None
            else MultiSessionManager(on_update=self._on_session_update)
        )
        self.rag_index = rag_index
        raw_allowed = (
            allowed_send_dirs
            if allowed_send_dirs is not None
            else [Path("~/Documents"), Path("~/Desktop"), Path("~/Downloads")]
        )
        self.allowed_send_dirs: list[Path] = [Path(d).expanduser() for d in raw_allowed if str(d).strip()]
        self.max_outbound_file_bytes: int = min(
            max(1, int(max_outbound_file_mb)),
            45,
        ) * 1024 * 1024
        self.agy_responder = agy_responder
        self.route_to_agy = bool(route_to_agy)
        self.agy_timeout_seconds = max(1.0, float(agy_timeout_seconds))
        self._chat_log_path = Path(chat_log_path).expanduser() if chat_log_path is not None else None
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
        self.laptop_control: Optional[LaptopControl] = LaptopControl() if laptop_control else None
        self.travel_mode = TravelMode(
            notify=self._notify_owner, min_battery=travel_min_battery, quit_apps=travel_quit_apps
        )
        self._last_route: str = "local"
        self.sync_wait_seconds: float = max(0.01, float(sync_wait_seconds))
        self.job_manager: AsyncTelegramJobManager = AsyncTelegramJobManager(
            max_concurrent=max_concurrent_jobs,
            sync_wait_seconds=self.sync_wait_seconds,
            progress_throttle_seconds=progress_throttle_seconds,
            on_push=self._push_async_job_message,
        )
        self.inline_controls: bool = bool(inline_controls)
        self.approval_timeout_seconds: float = max(1.0, float(approval_timeout_seconds))
        self.approval_broker: RemoteApprovalBroker = (
            approval_broker
            if approval_broker is not None
            else RemoteApprovalBroker(default_approval_ttl=self.approval_timeout_seconds)
        )
        self.voice_capture: VoiceCaptureTriage = (
            voice_capture
            if voice_capture is not None
            else VoiceCaptureTriage(
                vault_dir=vault_dir if vault_dir is not None else DEFAULT_VAULT_DIR,
                notes_manager=self.notes_timers,
                personal_memory=self.memory,
                second_brain=self.rag_index,
            )
        )
        self.workspace_dir: Path = (
            Path(workspace_dir).expanduser() if workspace_dir is not None else Path.cwd()
        )
        self._active_session_id: Optional[str] = None
        self._callback_handlers: dict[str, Callable[..., Any]] = {}
        self._slow_callback_kinds: set[str] = set(_SLOW_CALLBACK_KINDS)
        self._callback_threads: list[threading.Thread] = []
        self.mentor_manager: Optional[Any] = mentor_manager
        self.vault_sync: Optional[Any] = vault_sync
        self.quiz_session: Optional[Any] = quiz_session
        self.worker_pool: Optional[Any] = worker_pool
        self.orchestrator_commands: Optional[OrchestratorCommandHandler] = (
            OrchestratorCommandHandler(worker_pool) if worker_pool is not None else None
        )
        self.persona_manager: Optional[Any] = persona_manager
        self._on_persona_change: Optional[Callable[[Any], None]] = on_persona_change
        self._last_assistant_reply: str = ""
        self._last_reply_lock = threading.Lock()
        if self.mentor_manager is not None:
            from perla.mentor.telegram_quiz import (
                TelegramQuizSession,
                register_mentor_telegram_callbacks,
            )

            if self.quiz_session is None:
                self.quiz_session = TelegramQuizSession()
            register_mentor_telegram_callbacks(
                self,
                self.mentor_manager,
                self.quiz_session,
                vault_sync=self.vault_sync,
            )

    @property
    def client(self) -> Optional[TelegramHTTPClient]:
        """Alias for `self.api` for Telegram client access."""
        return self.api

    @property
    def chat_log_path(self) -> Path:
        return self._chat_log_path if self._chat_log_path is not None else DEFAULT_TELEGRAM_CHAT_PATH

    @property
    def is_configured(self) -> bool:
        return bool(self._bot_token and self.allowed_chat_id and self.api is not None)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _invoke_agy_responder(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> tuple[bool, str]:
        fn = self.agy_responder
        if fn is None:
            return (False, "agy responder not configured")
        kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if cancel_event is not None and (has_var_kw or "cancel_event" in params):
                kwargs["cancel_event"] = cancel_event
            if on_progress is not None and (has_var_kw or "on_progress" in params):
                kwargs["on_progress"] = on_progress
        except (TypeError, ValueError):
            pass
        try:
            res = fn(text, self.agy_timeout_seconds, **kwargs)
        except TypeError:
            try:
                res = fn(text, **kwargs)
            except TypeError:
                res = fn(text)
        if isinstance(res, tuple) and len(res) == 2:
            return (bool(res[0]), str(res[1] or ""))
        if isinstance(res, str):
            return (bool(res.strip()), res)
        return (False, "invalid agy responder result")

    def _push_async_job_message(self, chat_id: str, text: str, route: str) -> None:
        """Push a redacted async job progress or completion message to Telegram & chat history."""
        clean = redact_secrets((text or "").strip())[:4000]
        if not clean:
            return
        client = self.client
        if client is not None:
            try:
                client.send_message(chat_id, clean)
            except Exception as exc:
                log_event(
                    "telegram_async_job_send_error",
                    level="WARNING",
                    error=redact_secrets(str(exc)),
                )
        if route not in ("job_progress", "job_ack", "job_error"):
            with self._last_reply_lock:
                self._last_assistant_reply = clean
        try:
            append_telegram_chat_message(
                self.chat_log_path,
                direction="out",
                text=clean,
                is_voice=False,
                route=route,
            )
        except Exception as exc:
            logger.debug("Telegram async job chat log write failed: %s", redact_secrets(str(exc)))

    def _handle_job_control_command(self, text: str) -> Optional[tuple[str, str]]:
        """Handle instant `'jobs'` / `'cancel job <id>'` commands directly in the poll loop."""
        clean = (text or "").strip().strip(" .,!?")
        if not clean:
            return None
        if _JOBS_LIST_RE.match(clean):
            return (self.job_manager.format_jobs_list(), "jobs")
        m_cancel = _JOB_CANCEL_RE.match(clean)
        if m_cancel:
            raw_id = m_cancel.group("id1") or m_cancel.group("id2") or ""
            if raw_id.isdigit():
                _ok, msg = self.job_manager.cancel_job(int(raw_id))
                return (msg, "jobs")
        return None

    def _notify_persona_change(self, persona: Any) -> None:
        cb = self._on_persona_change
        if cb is None:
            return
        try:
            cb(persona)
        except Exception as exc:
            logger.warning(
                "Telegram on_persona_change callback failed: %s",
                redact_secrets(str(exc)),
            )

    def _handle_persona_command(self, text: str) -> Optional[tuple[str, str]]:
        """Handle instant Voice Studio persona commands ('/persona', 'personas batao', 'strict interviewer bano', 'reset persona')."""
        mgr = self.persona_manager
        if mgr is None:
            return None
        try:
            avail = [p.name for p in mgr.list_personas()]
        except Exception:
            avail = None
        pcmd = parse_persona_command(text, available_names=avail)
        if pcmd is None:
            return None

        if pcmd.action == "list":
            return (mgr.format_list_reply(), "persona")

        if pcmd.action == "reset":
            persona = mgr.reset()
            self.edge_voice = getattr(persona, "edge_voice", self.edge_voice) or self.edge_voice
            self.edge_rate = getattr(persona, "rate", self.edge_rate) or self.edge_rate
            self._notify_persona_change(persona)
            return (
                f"Persona reset ho gaya — ab {persona.display_name} ({persona.name}) active hai.",
                "persona",
            )

        if pcmd.action == "switch":
            try:
                persona = mgr.set_active(pcmd.persona_name)
            except ValueError:
                names = ", ".join(avail or [])
                return (
                    f"'{redact_secrets(pcmd.persona_name)}' naam ka persona nahi mila. "
                    f"Available personas: {names}.",
                    "persona",
                )
            self.edge_voice = getattr(persona, "edge_voice", self.edge_voice) or self.edge_voice
            self.edge_rate = getattr(persona, "rate", self.edge_rate) or self.edge_rate
            self._notify_persona_change(persona)
            return (
                f"Voice persona switch ho gaya — ab {persona.display_name} ({persona.name}) active hai!",
                "persona",
            )

        return None

    # ------------------------------------------------------------------
    # Interactive Mission Control, Callback Router & HITL Remote Approvals
    # ------------------------------------------------------------------

    def register_callback_handler(
        self,
        kind: str,
        fn: Callable[..., Any],
        *,
        slow: bool = False,
    ) -> None:
        """Register an extensible callback handler for opaque `cb:<nonce>` buttons of type `kind`."""
        clean_kind = re.sub(r"[^A-Za-z0-9_.-]+", "_", (kind or "").strip())[:48]
        if not clean_kind:
            raise ValueError("Callback handler kind must be non-empty.")
        self._callback_handlers[clean_kind] = fn
        if slow:
            self._slow_callback_kinds.add(clean_kind)

    def _send_api_message(
        self,
        chat_id: str | int,
        text: str,
        *,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if self.api is None:
            return {}
        if reply_markup is None:
            res = self.api.send_message(chat_id, text)
            return res if isinstance(res, dict) else {}
        try:
            res = self.api.send_message(chat_id, text, reply_markup=reply_markup)
            return res if isinstance(res, dict) else {}
        except TypeError:
            res = self.api.send_message(chat_id, text)
            return res if isinstance(res, dict) else {}

    def _answer_api_callback(
        self,
        callback_query_id: str,
        text: str = "",
        *,
        show_alert: bool = False,
    ) -> bool:
        if self.api is None or not callback_query_id or not hasattr(self.api, "answer_callback_query"):
            return False
        try:
            return bool(
                self.api.answer_callback_query(
                    callback_query_id,
                    text=text,
                    show_alert=show_alert,
                )
            )
        except Exception as exc:
            log_event(
                "telegram_answer_callback_error",
                level="WARNING",
                error=redact_secrets(str(exc)),
            )
            return False

    def _edit_api_reply_markup(
        self,
        chat_id: str | int,
        message_id: Optional[int],
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> bool:
        if (
            self.api is None
            or message_id is None
            or not hasattr(self.api, "edit_message_reply_markup")
        ):
            return False
        try:
            return bool(
                self.api.edit_message_reply_markup(
                    chat_id,
                    int(message_id),
                    reply_markup=reply_markup,
                )
            )
        except Exception as exc:
            log_event(
                "telegram_edit_markup_error",
                level="WARNING",
                error=redact_secrets(str(exc)),
            )
            return False

    def _edit_api_text(
        self,
        chat_id: str | int,
        message_id: Optional[int],
        text: str,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> bool:
        if (
            self.api is None
            or message_id is None
            or not hasattr(self.api, "edit_message_text")
        ):
            return False
        try:
            return bool(
                self.api.edit_message_text(
                    chat_id,
                    int(message_id),
                    text,
                    reply_markup=reply_markup,
                )
            )
        except Exception as exc:
            log_event(
                "telegram_edit_text_error",
                level="WARNING",
                error=redact_secrets(str(exc)),
            )
            return False

    def _run_safe_git_diff_stat(self, repo_dir: Optional[Path] = None) -> str:
        """Run a strictly read-only `git diff --stat` against the workspace repo."""
        target = Path(repo_dir).expanduser() if repo_dir is not None else self.workspace_dir
        if not target.is_dir():
            return "Workspace folder unavailable for git diff."
        git_bin = shutil.which("git")
        if not git_bin:
            return "git CLI not found on host."
        try:
            proc = subprocess.run(
                [git_bin, "-C", str(target), "diff", "--stat"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
                **win_no_window_kwargs(),
            )
        except subprocess.TimeoutExpired:
            return "git diff --stat timed out."
        except Exception as exc:
            return redact_secrets(f"git diff --stat error: {exc}")
        if proc.returncode != 0:
            err = redact_secrets((proc.stderr or proc.stdout or "").strip())
            return f"Not a git repository or git error: {err[:240]}"
        out = redact_secrets((proc.stdout or "").strip())
        if not out:
            return f"Working tree clean (`{target.name}` — no unstaged diff)."
        return f"📊 `git diff --stat` ({target.name}):\n{out[:3400]}"

    def build_mission_control_card(self) -> tuple[str, Optional[dict[str, Any]]]:
        """Build a concise Mission Control card + opaque inline keyboard for sessions, repo, and jobs."""
        sessions: list[Any] = []
        if self.session_watcher is not None and hasattr(self.session_watcher, "list_sessions"):
            try:
                sessions = list(self.session_watcher.list_sessions(limit=5))
            except Exception as exc:
                logger.debug("Mission Control session discovery failed: %s", exc)

        # Include pinned sessions if any aren't already in the top 5
        if self.session_watcher is not None and hasattr(self.session_watcher, "list_pinned_sessions"):
            try:
                seen_ids = {getattr(s, "session_id", "") for s in sessions}
                for ps in self.session_watcher.list_pinned_sessions():
                    if getattr(ps, "session_id", "") not in seen_ids:
                        sessions.append(ps)
                        seen_ids.add(getattr(ps, "session_id", ""))
            except Exception:
                pass

        running_jobs = [
            j for j in self.job_manager.list_jobs() if j.get("status") == "running"
        ]

        lines: list[str] = ["🎛️ Perla Mission Control"]
        if sessions:
            lines.append(f"Sessions ({len(sessions)}):")
            for idx, sess in enumerate(sessions[:5], start=1):
                kind = getattr(sess, "kind", "agy")
                title = redact_secrets(str(getattr(sess, "title", "") or getattr(sess, "session_id", "")[:12]))[:48]
                sid = str(getattr(sess, "session_id", ""))
                badges: list[str] = []
                if getattr(sess, "pinned", False):
                    badges.append("📌")
                sess_cat = str(getattr(sess, "category", "") or "").strip()
                if sess_cat:
                    badges.append(f"[{sess_cat}]")
                if self._active_session_id and sid == self._active_session_id:
                    badges.append("★active")
                badge_str = (" " + " ".join(badges)) if badges else ""
                lines.append(f"{idx}. [{kind}] {title}{badge_str}")
        else:
            lines.append("Sessions: koi active agy/claude session nahi mila.")

        if running_jobs:
            lines.append(f"Active Jobs ({len(running_jobs)}):")
            for job in running_jobs[:4]:
                lines.append(
                    f"• Job #{job['job_id']} ({_format_job_elapsed(job['elapsed_seconds'])}) — {job['label']}"
                )
        else:
            lines.append("Active Jobs: none")

        if not self.inline_controls:
            return (redact_secrets("\n".join(lines)), None)

        keyboard: list[list[dict[str, str]]] = []
        for idx, sess in enumerate(sessions[:3], start=1):
            sid = str(getattr(sess, "session_id", "") or "")
            if not sid:
                continue
            switch_tok = self.approval_broker.register_action(
                "switch_session",
                {"session_id": sid, "index": idx},
            )
            watch_tok = self.approval_broker.register_action(
                "watch_session",
                {"session_id": sid, "index": idx},
            )
            keyboard.append(
                [
                    {"text": f"Switch #{idx}", "callback_data": switch_tok},
                    {"text": f"Watch #{idx}", "callback_data": watch_tok},
                ]
            )

        if self._active_session_id:
            reset_tok = self.approval_broker.register_action("reset_session", {})
            keyboard.append([{"text": "Reset to Default 🔄", "callback_data": reset_tok}])

        diff_tok = self.approval_broker.register_action(
            "git_diff",
            {"repo": "workspace"},
        )
        keyboard.append([{"text": "Git Diff --stat 📊", "callback_data": diff_tok}])

        for job in running_jobs[:3]:
            cancel_tok = self.approval_broker.register_action(
                "cancel_job",
                {"job_id": int(job["job_id"])},
                single_use=True,
            )
            keyboard.append(
                [{"text": f"Cancel Job #{job['job_id']} 🛑", "callback_data": cancel_tok}]
            )

        reply_markup = {"inline_keyboard": keyboard} if keyboard else None
        return (redact_secrets("\n".join(lines)), reply_markup)

    def _handle_voice_capture_command(
        self,
        text: str,
    ) -> tuple[str, str, Optional[dict[str, Any]]]:
        """Triage & file a `/capture` or travel voice-note into the local Obsidian vault + buttons."""
        receipt: FilingReceipt = self.voice_capture.triage_and_file(text)
        summary = self.voice_capture.format_receipt(receipt)
        if not self.inline_controls or not receipt.filed_items:
            return (summary, "capture", None)

        row: list[dict[str, str]] = []
        undo_tok = self.approval_broker.register_action(
            "undo_capture",
            {"filing_id": receipt.filing_id},
            single_use=True,
        )
        row.append({"text": "Undo Last Filing ↩️", "callback_data": undo_tok})

        if receipt.code_tasks:
            agy_tok = self.approval_broker.register_action(
                "send_to_agy",
                {
                    "filing_id": receipt.filing_id,
                    "tasks": [it.text for it in receipt.code_tasks],
                    "undo_callback_data": undo_tok,
                },
                single_use=True,
            )
            row.append({"text": "Send Task to agy 🚀", "callback_data": agy_tok})

        return (summary, "capture", {"inline_keyboard": [row]})

    def request_remote_approval(
        self,
        action_label: str,
        details: str = "",
        *,
        source: str = "safety_gate",
        command_text: str = "",
        timeout_s: Optional[float] = None,
    ) -> tuple[bool, str]:
        """Send an `[Approve ✅] [Deny ❌]` card to Telegram and await the phone tap (fail-closed)."""
        eff_timeout = (
            max(0.05, float(timeout_s))
            if timeout_s is not None
            else self.approval_timeout_seconds
        )
        try:
            ticket: ApprovalTicket = self.approval_broker.create_approval(
                action_label,
                details,
                source=source,
                command_text=command_text,
                ttl_seconds=eff_timeout,
            )
        except PermissionError as exc:
            return (False, str(exc))

        if self.api is None or not str(self.allowed_chat_id or "").strip():
            return (False, "Telegram bridge is not configured for remote approval.")

        card_lines = [
            f"🔐 Approval Requested ({ticket.source})",
            f"Action: {ticket.action_label}",
        ]
        if ticket.details:
            card_lines.append(f"Details: {ticket.details}")
        card_lines.append(f"Expires in {int(round(eff_timeout))}s.")
        card_text = redact_secrets("\n".join(card_lines))

        try:
            sent_msg = self._send_api_message(
                self.allowed_chat_id,
                card_text,
                reply_markup=ticket.reply_markup,
            )
        except Exception as exc:
            self.approval_broker.expire_ticket(ticket.nonce)
            err = redact_secrets(str(exc))
            log_event("telegram_approval_send_error", level="WARNING", error=err)
            return (False, f"Failed to send remote approval request: {err}")

        sent_msg_id = sent_msg.get("message_id") if isinstance(sent_msg, dict) else None
        if sent_msg_id is None:
            self.approval_broker.expire_ticket(ticket.nonce)
            log_event("telegram_approval_send_empty", level="WARNING")
            return (False, f"Remote approval failed to deliver card: {ticket.action_label}")

        decision = self.approval_broker.wait_for_decision(ticket.nonce, timeout_s=eff_timeout)
        if decision is True:
            return (True, f"Approved remotely: {ticket.action_label}")
        if decision is False:
            return (False, f"Denied remotely: {ticket.action_label}")

        # Expired / timed out — best-effort clear buttons (avoid duplicate edit 400 error)
        self.approval_broker.expire_ticket(ticket.nonce)
        edited = self._edit_api_text(
            self.allowed_chat_id,
            int(sent_msg_id),
            f"{card_text}\n\n⌛ Expired",
            reply_markup={"inline_keyboard": []},
        )
        if not edited:
            self._edit_api_reply_markup(
                self.allowed_chat_id,
                int(sent_msg_id),
                reply_markup={"inline_keyboard": []},
            )
        return (False, f"Remote approval timed out: {ticket.action_label}")

    def _dispatch_opaque_action(
        self,
        kind: str,
        payload: dict[str, Any],
        callback_query: dict[str, Any],
    ) -> tuple[str, str, bool, Optional[dict[str, Any]]]:
        """Dispatch a resolved `cb:<nonce>` action. Returns `(toast, reply_text, clear_buttons, reply_markup)`."""
        # 1. Extensible custom handler (V4-4 Terminal Copilot, Senior SWE Mentor, MCP, plugins)
        custom_fn = self._callback_handlers.get(kind)
        if custom_fn is not None:
            try:
                res = custom_fn(payload, callback_query)
            except TypeError:
                res = custom_fn(payload)
            if isinstance(res, dict):
                toast = str(res.get("toast") or "Done")
                reply = str(res.get("text") or toast)
                clear_btns = bool(res.get("clear_buttons", False))
                markup = res.get("reply_markup")
                eff_markup = markup if isinstance(markup, dict) else None
                return (toast, redact_secrets(reply), clear_btns, eff_markup)
            if isinstance(res, tuple) and len(res) == 2:
                return (str(res[0] or "Done"), redact_secrets(str(res[1] or "")), False, None)
            msg = redact_secrets(str(res or "Done"))
            return (msg[:120], msg, False, None)

        # 2. Built-in Mission Control & Capture handlers
        if kind == "switch_session":
            sid = str(payload.get("session_id") or "").strip()
            if not sid or self.session_watcher is None:
                return ("Session unavailable", "Session watcher available nahi hai.", False, None)
            info = (
                self.session_watcher.resolve_session(sid)
                if hasattr(self.session_watcher, "resolve_session")
                else None
            )
            if info is None:
                return ("Session not found", f"Session '{sid[:12]}' nahi mila.", False, None)
            self._active_session_id = info.session_id
            summary = ""
            if hasattr(self.session_watcher, "summarize_session"):
                try:
                    _ok, summary = self.session_watcher.summarize_session(info)
                except Exception:
                    summary = ""
            reply = f"Switched active session to [{info.kind}] {redact_secrets(info.title)}."
            if summary:
                reply = f"{reply}\n{redact_secrets(summary)}"
            return (f"Switched to {info.title[:32]}", reply, False, None)

        if kind == "reset_session":
            self._active_session_id = None
            return ("Session reset", "Active session reset to default.", False, None)

        if kind == "watch_session":
            sid = str(payload.get("session_id") or "").strip()
            if not sid or self.session_watcher is None:
                return ("Session unavailable", "Session watcher available nahi hai.", False, None)
            try:
                ok, msg = self.session_watcher.watch_session(sid, add=True)
            except TypeError:
                ok, msg = self.session_watcher.watch_session(sid)
            return ("Watching session" if ok else "Watch failed", redact_secrets(msg), False, None)

        if kind == "git_diff":
            diff_text = self._run_safe_git_diff_stat()
            return ("Git diff loaded", diff_text, False, None)

        if kind == "cancel_job":
            raw_jid = payload.get("job_id")
            if raw_jid is None:
                return ("Invalid job", "Job ID missing.", True, None)
            ok, msg = self.job_manager.cancel_job(int(raw_jid))
            return ("Job cancelled" if ok else "Cancel failed", redact_secrets(msg), True, None)

        if kind == "undo_capture":
            fid = str(payload.get("filing_id") or "").strip()
            ok, msg = self.voice_capture.undo_filing(fid)
            return ("Filing undone ↩️" if ok else "Undo failed", redact_secrets(msg), ok, None)

        if kind == "send_to_agy":
            tasks = payload.get("tasks")
            if not isinstance(tasks, list) or not tasks:
                return ("No tasks", "Send karne ke liye koi code task nahi mila.", True, None)
            clean_tasks = [redact_secrets(str(t).strip()) for t in tasks if str(t).strip()]
            prompt = (
                "Voice capture code task(s):\n"
                + "\n".join(f"- {t}" for t in clean_tasks)
            )
            safe, block_reason = check_remote_safety(prompt)
            if not safe:
                log_event("telegram_remote_safety_blocked", reason=block_reason)
                return ("Blocked by SafetyGate", block_reason, True, None)
            llm_reply, _route = self._answer_prompt_with_llm(prompt, allow_agy=True)
            if llm_reply is not None:
                return ("Sent to agy 🚀", redact_secrets(llm_reply), True, None)
            return (
                "agy unavailable",
                "agy / StandaloneBrain abhi available nahi hai — task vault mein saved hai.",
                False,
                None,
            )

        return ("Unknown action", f"Unsupported button action: {kind}", False, None)

    @staticmethod
    def _build_markup_preserving_siblings(
        orig_markup: Any,
        tapped_data: str,
        *,
        fallback_undo_cb: str = "",
    ) -> dict[str, Any]:
        """Remove ONLY the tapped button while keeping sibling buttons (e.g. Undo) intact."""
        if isinstance(orig_markup, dict) and isinstance(orig_markup.get("inline_keyboard"), list):
            new_rows: list[list[dict[str, Any]]] = []
            for row in orig_markup["inline_keyboard"]:
                if not isinstance(row, list):
                    continue
                kept = [
                    btn
                    for btn in row
                    if isinstance(btn, dict) and str(btn.get("callback_data") or "") != tapped_data
                ]
                if kept:
                    new_rows.append(kept)
            return {"inline_keyboard": new_rows}
        if fallback_undo_cb:
            return {
                "inline_keyboard": [
                    [{"text": "Undo Last Filing ↩️", "callback_data": fallback_undo_cb}]
                ]
            }
        return {"inline_keyboard": []}

    def _apply_callback_result(
        self,
        *,
        kind: str,
        payload: dict[str, Any],
        tapped_data: str,
        chat_id: Any,
        message_id: Any,
        orig_markup: Any,
        reply_text: str,
        clear_buttons: bool,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> None:
        if clear_buttons and message_id is not None:
            if kind == "send_to_agy":
                undo_cb = str(payload.get("undo_callback_data") or "").strip()
                updated_markup = self._build_markup_preserving_siblings(
                    orig_markup,
                    tapped_data,
                    fallback_undo_cb=undo_cb,
                )
            else:
                updated_markup = {"inline_keyboard": []}
            self._edit_api_reply_markup(
                chat_id,
                int(message_id),
                reply_markup=updated_markup,
            )
        if reply_text:
            self._send_api_message(
                chat_id,
                reply_text,
                reply_markup=(reply_markup if self.inline_controls else None),
            )
            self._record_chat_turn(
                incoming_text=f"[Button: {kind}]",
                reply_text=reply_text,
                is_voice=False,
                route="callback",
            )
        self._last_route = "callback"
        log_event("telegram_callback_handled", kind=kind)

    def _handle_callback_query(self, callback_query: dict[str, Any]) -> Optional[str]:
        """Process an authorized Telegram `callback_query` (HITL approval or opaque button)."""
        cb_id = str(callback_query.get("id") or "").strip()
        data = str(callback_query.get("data") or "").strip()
        sender = callback_query.get("from") or {}
        from_id = sender.get("id")
        msg = callback_query.get("message") or {}
        chat = msg.get("chat") or {}
        chat_id = chat.get("id")
        message_id = msg.get("message_id")
        orig_text = str(msg.get("text") or "").strip()
        orig_markup = msg.get("reply_markup")

        # 1. HITL Approval callback (`ap:<nonce>:y` / `ap:<nonce>:n`) — always fast & synchronous
        parsed_approval = self.approval_broker.parse_approval_callback(data)
        if parsed_approval is not None:
            nonce, approved = parsed_approval
            ok, status_msg = self.approval_broker.resolve_approval(
                nonce,
                approved,
                actor_id=str(from_id or ""),
            )
            self._answer_api_callback(cb_id, text=status_msg, show_alert=not ok)
            if ok and message_id is not None:
                badge = "✅ Approved" if approved else "❌ Denied"
                updated_text = f"{orig_text}\n\n{badge}" if orig_text else f"{status_msg}\n{badge}"
                edited = self._edit_api_text(
                    chat_id,
                    int(message_id),
                    updated_text,
                    reply_markup={"inline_keyboard": []},
                )
                if not edited:
                    self._edit_api_reply_markup(
                        chat_id,
                        int(message_id),
                        reply_markup={"inline_keyboard": []},
                    )
            self._last_route = "approval"
            log_event("telegram_approval_callback", ok=ok, approved=approved)
            return status_msg

        # 2. Opaque inline action callback (`cb:<nonce>`)
        resolved = self.approval_broker.consume_action(data)
        if resolved is None:
            expired_msg = "Button expired or already used."
            self._answer_api_callback(cb_id, text=expired_msg, show_alert=True)
            log_event("telegram_callback_expired")
            return expired_msg

        kind, payload = resolved

        # 2a. Slow LLM/agy callbacks run asynchronously so `_poll_loop` NEVER blocks or deadlocks
        if kind in self._slow_callback_kinds:
            self._answer_api_callback(cb_id, text="Working...", show_alert=False)

            def _run_slow_callback(_cancel_ev: Optional[threading.Event] = None) -> None:
                try:
                    _toast, reply_text, clear_buttons, reply_markup = self._dispatch_opaque_action(
                        kind,
                        payload,
                        callback_query,
                    )
                except Exception as exc:
                    err = redact_secrets(f"Action '{kind}' failed: {exc}")
                    log_event("telegram_callback_error", level="WARNING", kind=kind, error=err)
                    self._send_api_message(chat_id, err)
                    return
                self._apply_callback_result(
                    kind=kind,
                    payload=payload,
                    tapped_data=data,
                    chat_id=chat_id,
                    message_id=message_id,
                    orig_markup=orig_markup,
                    reply_text=reply_text,
                    clear_buttons=clear_buttons,
                    reply_markup=reply_markup,
                )

            jm = getattr(self, "job_manager", None)
            if jm is not None and hasattr(jm, "submit_async"):
                ok_sub, _jid, err_sub = jm.submit_async(
                    chat_id=str(chat_id if chat_id is not None else self.allowed_chat_id),
                    label=f"callback:{kind}",
                    work_fn=_run_slow_callback,
                )
                if not ok_sub:
                    msg_busy = err_sub or "Background worker busy — try again shortly."
                    self._send_api_message(chat_id, msg_busy)
                    return msg_busy
            else:
                worker = threading.Thread(
                    target=_run_slow_callback,
                    name=f"perla-tg-cb-{kind}",
                    daemon=True,
                )
                with self._lock:
                    self._callback_threads = [t for t in self._callback_threads if t.is_alive()]
                    self._callback_threads.append(worker)
                worker.start()

            self._last_route = "callback"
            return "Working..."

        # 2b. Fast callbacks execute synchronously and crisply
        try:
            toast, reply_text, clear_buttons, reply_markup = self._dispatch_opaque_action(
                kind,
                payload,
                callback_query,
            )
        except Exception as exc:
            err = redact_secrets(f"Action '{kind}' failed: {exc}")
            self._answer_api_callback(cb_id, text=err[:180], show_alert=True)
            log_event("telegram_callback_error", level="WARNING", kind=kind, error=err)
            return err

        self._answer_api_callback(cb_id, text=toast[:180], show_alert=False)
        self._apply_callback_result(
            kind=kind,
            payload=payload,
            tapped_data=data,
            chat_id=chat_id,
            message_id=message_id,
            orig_markup=orig_markup,
            reply_text=reply_text,
            clear_buttons=clear_buttons,
            reply_markup=reply_markup,
        )
        return reply_text or toast

    def _get_vision_client(self) -> VisionClient:
        if self.vision is None:
            self.vision = VisionClient(config=self._brain_config)
        return self.vision

    def _on_session_update(self, session: Any, summary: str) -> None:
        """Push watched session updates to the whitelisted Telegram user."""
        self.send_proactive_message(summary)

    def send_proactive_message(
        self,
        text: str,
        *,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Push a proactive/automation message (with optional inline keyboard) to the whitelisted user."""
        clean = redact_secrets((text or "").strip())[:4000]
        if not clean or not self.is_configured or self.api is None:
            return False
        try:
            self._send_api_message(
                self.allowed_chat_id,
                clean,
                reply_markup=reply_markup if self.inline_controls else None,
            )
            append_telegram_chat_message(
                self.chat_log_path,
                direction="out",
                text=clean,
                is_voice=False,
                route="automation",
            )
            log_event("telegram_proactive_sent", chars=len(clean))
            return True
        except Exception as exc:
            log_event(
                "telegram_proactive_error",
                level="WARNING",
                error=redact_secrets(str(exc)),
            )
            return False

    def _answer_prompt_with_llm(
        self,
        prompt: str,
        *,
        allow_agy: bool = True,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> tuple[Optional[str], str]:
        """Answer a prompt via active agy (when allowed), then automatic fallback to isolated StandaloneBrain."""
        if cancel_event is not None and cancel_event.is_set():
            return ("Job cancelled.", "cancelled")

        if allow_agy and self.route_to_agy and self.agy_responder is not None:
            try:
                ok, agy_reply = self._invoke_agy_responder(
                    prompt,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
            except Exception as exc:
                ok, agy_reply = (False, redact_secrets(str(exc)))
            if cancel_event is not None and cancel_event.is_set():
                return ("Job cancelled.", "cancelled")
            clean_agy = (agy_reply or "").strip()
            if ok and clean_agy and not is_agy_failure_response(clean_agy):
                return (clean_agy, "agy")
            log_event(
                "telegram_agy_fallback",
                level="INFO",
                reason=redact_secrets(clean_agy[:180] if clean_agy else "agy_unavailable"),
            )

        if cancel_event is not None and cancel_event.is_set():
            return ("Job cancelled.", "cancelled")

        if self.brain is not None:
            if cancel_event is not None:
                try:
                    res = self.brain.respond(
                        prompt,
                        auto_persona=False,
                        cancel_event=cancel_event,
                    )
                except TypeError:
                    res = self.brain.respond(prompt, auto_persona=False)
            else:
                res = self.brain.respond(prompt, auto_persona=False)
            if cancel_event is not None and cancel_event.is_set():
                return ("Job cancelled.", "cancelled")
            if getattr(res, "cancelled", False):
                return ("Job cancelled.", "cancelled")
            if res.text:
                return (res.text, "brain")
            if res.error:
                return (f"AI response error: {redact_secrets(res.error)}", "brain")

        return (None, "local")

    def _discover_outbound_candidates(self, query: str) -> list[Path]:
        """Discover candidate local files from explicit paths, SecondBrainIndex, search_local_files, and bounded walk."""
        clean_q = (query or "").strip()
        if not clean_q:
            return []

        candidates: list[Path] = []
        q_low = clean_q.lower()
        q_tokens = [tok for tok in re.split(r"[\s._\-/\\]+", q_low) if tok]
        # Build dot-joined variant like "resume pdf" -> "resume.pdf"
        alt_dot_name = ""
        if len(q_tokens) >= 2 and q_tokens[-1] in _COMMON_FILE_EXT_WORDS:
            alt_dot_name = ".".join(["_".join(q_tokens[:-1]), q_tokens[-1]])
            alt_dot_plain = f"{' '.join(q_tokens[:-1])}.{q_tokens[-1]}"
        else:
            alt_dot_plain = ""

        # 1. Explicit path or sensitive filename directly mentioned (so fail-closed gate can explicitly refuse!)
        if any(sep in clean_q for sep in ("/", "\\")) or clean_q.startswith(("~", ".")):
            candidates.append(Path(clean_q).expanduser())

        # 2. SecondBrainIndex hits (if configured)
        if self.rag_index is not None and hasattr(self.rag_index, "search"):
            try:
                for hit in self.rag_index.search(clean_q, top_k=5):
                    fp = getattr(hit, "file_path", "")
                    if fp:
                        candidates.append(Path(fp))
            except Exception as exc:
                logger.debug("RAG search during outbound file lookup failed: %s", exc)

        # 3. search_local_files restricted to allowed_send_dirs
        existing_roots = [d for d in self.allowed_send_dirs if d.is_dir()]
        if existing_roots:
            search_terms = [clean_q]
            if len(q_tokens) >= 2 and q_tokens[-1] in _COMMON_FILE_EXT_WORDS:
                search_terms.append(q_tokens[0])
            for term in search_terms:
                try:
                    candidates.extend(search_local_files(term, roots=existing_roots, limit=8))
                except Exception:
                    pass

            # 4. Bounded walk fallback (max_depth=4) so unindexed/fresh/test folders work reliably on macOS too
            skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv"}
            for root in existing_roots:
                # Check direct sensitive match if explicitly named (e.g., ".env" or "secrets.env")
                direct = root / clean_q
                if direct.exists() or direct.is_symlink():
                    candidates.append(direct)

                root_depth = len(root.parts)
                for dirpath, dirnames, filenames in os.walk(root):
                    cur = Path(dirpath)
                    depth = len(cur.parts) - root_depth
                    dirnames[:] = [
                        d for d in dirnames
                        if d not in skip_dirs and not d.startswith(".") and depth < 4
                    ]
                    for fname in filenames:
                        fl = fname.lower()
                        if fname.startswith(".") and fl != q_low:
                            continue
                        matched = (
                            fl == q_low
                            or (alt_dot_name and fl == alt_dot_name)
                            or (alt_dot_plain and fl == alt_dot_plain)
                            or (q_low in fl)
                            or (q_tokens and all(t in fl for t in q_tokens))
                        )
                        if matched:
                            candidates.append(cur / fname)
                            if len(candidates) >= 40:
                                break
                    if len(candidates) >= 40:
                        break

        # Deduplicate preserving order
        seen: set[str] = set()
        unique: list[Path] = []
        for p in candidates:
            key = str(p)
            if key not in seen:
                seen.add(key)
                unique.append(p)
        return unique

    def _rank_outbound_match(self, path: Path, query: str) -> tuple[int, int, int]:
        q_low = (query or "").strip().lower()
        tokens = [tok for tok in re.split(r"[\s._\-/\\]+", q_low) if tok]
        alt_dot = f"{' '.join(tokens[:-1])}.{tokens[-1]}" if (len(tokens) >= 2 and tokens[-1] in _COMMON_FILE_EXT_WORDS) else ""
        alt_dot_u = f"{'_'.join(tokens[:-1])}.{tokens[-1]}" if (len(tokens) >= 2 and tokens[-1] in _COMMON_FILE_EXT_WORDS) else ""
        name_low = path.name.lower()
        stem_low = path.stem.lower()
        if name_low == q_low or (alt_dot and name_low == alt_dot) or (alt_dot_u and name_low == alt_dot_u):
            tier = 0
        elif stem_low == q_low or (len(tokens) >= 2 and stem_low == tokens[0] and path.suffix.lower() == f".{tokens[-1]}"):
            tier = 1
        elif tokens and all(t in name_low for t in tokens):
            tier = 2
        elif q_low in name_low:
            tier = 3
        else:
            tier = 4
        return (tier, len(path.parts), len(path.name))

    def _handle_outbound_file_request(
        self,
        query: str,
        *,
        chat_id: Optional[str | int] = None,
    ) -> tuple[str, str]:
        """Search and fail-closed deliver a safe local file to the user's Telegram via `sendDocument`."""
        candidates = self._discover_outbound_candidates(query)
        allowed_matches: list[Path] = []
        blocked_matches: list[tuple[Path, str]] = []
        seen_resolved: set[str] = set()

        for cand in candidates:
            ok, reason = is_allowed_outbound_file(
                cand,
                self.allowed_send_dirs,
                max_bytes=self.max_outbound_file_bytes,
            )
            if ok:
                res_key = str(cand.resolve(strict=False))
                if res_key not in seen_resolved:
                    seen_resolved.add(res_key)
                    allowed_matches.append(cand.resolve(strict=False))
            else:
                if cand.exists() or cand.is_symlink() or _path_has_blocked_outbound_component(cand) is not None:
                    blocked_matches.append((cand, reason))

        if not allowed_matches:
            if blocked_matches:
                _bad_path, reason = blocked_matches[0]
                log_event(
                    "telegram_document_blocked",
                    level="WARNING",
                    filename=redact_secrets(_bad_path.name),
                    reason=redact_secrets(reason),
                )
                return (f"Security policy blocked sending '{_bad_path.name}': {reason}", "local")
            return (f"Allowed folders mein '{query}' naam ki koi safe file nahi mili.", "local")

        allowed_matches.sort(key=lambda p: self._rank_outbound_match(p, query))

        # Check ambiguity: if multiple matches share the same top rank tier (and it's not a single exact hit)
        if len(allowed_matches) > 1:
            r0 = self._rank_outbound_match(allowed_matches[0], query)[0]
            r1 = self._rank_outbound_match(allowed_matches[1], query)[0]
            if r0 == r1:
                top_three = allowed_matches[:3]
                choices = "\n".join(f"{idx}. {p.name}" for idx, p in enumerate(top_three, start=1))
                return (
                    f"Multiple matching files mile. Exact filename reply karo (e.g. 'send file {top_three[0].name}'):\n{choices}",
                    "local",
                )

        matched_path = allowed_matches[0]
        # Final fail-closed re-check right before send
        ok, reason = is_allowed_outbound_file(
            matched_path,
            self.allowed_send_dirs,
            max_bytes=self.max_outbound_file_bytes,
        )
        if not ok:
            log_event("telegram_document_blocked", level="WARNING", filename=matched_path.name, reason=reason)
            return (f"Security policy blocked sending '{matched_path.name}': {reason}", "local")

        target_chat = chat_id if chat_id is not None else self.allowed_chat_id
        if self.api is None or not str(target_chat or "").strip():
            return (f"File ready hai ({matched_path.name}), par Telegram API client configured nahi hai.", "local")

        try:
            self.api.send_document(
                target_chat,
                matched_path,
                caption=f"Sent from laptop: {matched_path.name}",
            )
            log_event(
                "telegram_document_sent",
                filename=matched_path.name,
                size_bytes=matched_path.stat().st_size,
            )
            return (f"File bhej di hai: {matched_path.name}", "file")
        except Exception as exc:
            err = redact_secrets(str(exc))
            log_event("telegram_send_document_error", level="WARNING", error=err)
            return (f"File bhejne mein error aaya ({matched_path.name}): {err}", "local")

    def _notify_owner(self, text: str) -> None:
        if self.api is not None and str(self.allowed_chat_id or "").strip():
            self._send_api_message(self.allowed_chat_id, text)

    def _handle_laptop_control(self, command: str, *, chat_id: Optional[str | int] = None) -> tuple[str, str]:
        """Run a desktop command, then send a screenshot so the owner sees the result from the phone."""
        assert self.laptop_control is not None
        msg, executed = self.laptop_control.execute(command)
        log_event("telegram_laptop_control", command=redact_secrets(command[:80]), executed=executed)
        if not executed:
            return (msg, "local")
        time.sleep(0.8)  # let the UI settle before capturing
        shot_msg, _route = self._handle_screen_request(chat_id=chat_id)
        if shot_msg != "Screenshot bhej diya.":
            msg = f"{msg}\n{shot_msg}"
        return (msg, "local")

    def _handle_screen_request(self, *, chat_id: Optional[str | int] = None) -> tuple[str, str]:
        """Capture the laptop screen and send it (full resolution) to the allowed chat, then delete it."""
        target_chat = chat_id if chat_id is not None else self.allowed_chat_id
        if self.api is None or not str(target_chat or "").strip():
            return ("Telegram API client configured nahi hai, screenshot nahi bhej sakti.", "local")
        image_path, err = capture_screen()
        if image_path is None:
            log_event("telegram_screenshot_error", level="WARNING", error=redact_secrets(err or ""))
            return (f"Screenshot nahi le paayi: {err}", "local")
        try:
            self.api.send_document(
                target_chat,
                image_path,
                caption=f"Laptop screen, {time.strftime('%H:%M:%S')}",
            )
            log_event("telegram_screenshot_sent", size_bytes=image_path.stat().st_size)
            return ("Screenshot bhej diya.", "file")
        except Exception as exc:
            err_txt = redact_secrets(str(exc))
            log_event("telegram_screenshot_error", level="WARNING", error=err_txt)
            return (f"Screenshot bhejne mein error aaya: {err_txt}", "local")
        finally:
            try:
                image_path.unlink()
            except OSError:
                pass

    def _handle_mentor_quiz_command(
        self,
        *,
        chat_id: Optional[str | int] = None,
    ) -> tuple[str, str, Optional[dict[str, Any]]]:
        """Serve the next due FSRS-6 Senior SWE 60s micro-quiz card with opaque inline buttons."""
        if self.mentor_manager is None:
            return (
                "Senior SWE Mentor abhi enabled nahi hai (config.yaml mein mentor.enabled: true set karo).",
                "mentor_quiz",
                None,
            )
        from perla.mentor.telegram_quiz import TelegramQuizSession, build_quiz_card_message

        if self.quiz_session is None:
            self.quiz_session = TelegramQuizSession()

        due = self.mentor_manager.store.get_due_cards(limit=1)
        if not due:
            due = self.mentor_manager.store.pick_drill_queue(limit=1)
        if not due:
            return ("Sab Senior SWE revision cards fresh hain! Abhi koi card due nahi hai.", "mentor_quiz", None)

        card = due[0]
        eff_chat_id = str(chat_id if chat_id is not None else self.allowed_chat_id or "default")
        state = self.quiz_session.start_card(eff_chat_id, card)
        text, markup = build_quiz_card_message(
            card,
            self.mentor_manager,
            self.approval_broker,
            quiz_token=state.quiz_token,
        )
        return (text, "mentor_quiz", markup if self.inline_controls else None)

    def _offload_vault_sync(
        self,
        sync_fn: Callable[[], Any],
        *,
        chat_id: Optional[str | int] = None,
        label: str = "mentor_vault_sync",
    ) -> None:
        """Offload Obsidian vault disk sync off `_poll_loop` onto job_manager or daemon thread."""

        def _bg(_cancel_event: Optional[threading.Event] = None) -> None:
            try:
                sync_fn()
            except Exception as exc:
                logger.debug("Background vault sync skipped: %s", exc)

        eff_chat_id = str(chat_id if chat_id is not None else self.allowed_chat_id or "default")
        jm = getattr(self, "job_manager", None)
        if jm is not None and hasattr(jm, "submit_async"):
            try:
                ok, _jid, _err = jm.submit_async(
                    chat_id=eff_chat_id,
                    label=label,
                    work_fn=_bg,
                )
                if ok:
                    return
            except Exception:
                pass
        threading.Thread(target=_bg, name=f"perla-{label}", daemon=True).start()

    def _handle_mentor_radar_command(
        self,
        *,
        chat_id: Optional[str | int] = None,
    ) -> tuple[str, str]:
        """Build concise Senior SWE Weakness Radar and asynchronously sync Obsidian Markdown vault."""
        if self.mentor_manager is None:
            return (
                "Senior SWE Mentor abhi enabled nahi hai (config.yaml mein mentor.enabled: true set karo).",
                "mentor_radar",
            )
        from perla.mentor.telegram_quiz import format_weakness_radar_message

        radar_text = format_weakness_radar_message(self.mentor_manager)
        if self.vault_sync is not None:
            self._offload_vault_sync(
                self.vault_sync.sync_all,
                chat_id=chat_id,
                label="mentor_vault_sync_all",
            )
            radar_text = f"{radar_text}\n🗂 Obsidian vault synced."
        return (radar_text, "mentor_radar")

    def _handle_mentor_explain_reply_async(
        self,
        user_answer: str,
        quiz_state: Any,
        *,
        chat_id: Any,
        _promoted_job_ids: Optional[list[int]] = None,
    ) -> tuple[str, str]:
        """Evaluate a quiz Explain-mode reply asynchronously off `_poll_loop` and push feedback + rating buttons."""
        from perla.mentor.telegram_quiz import evaluate_quiz_reply

        eff_chat_id = str(chat_id if chat_id is not None else self.allowed_chat_id)
        card = dict(quiz_state.card)
        quiz_token = str(quiz_state.quiz_token)

        def _brain_eval_fn(prompt: str) -> Optional[str]:
            if self.brain is None:
                return None
            try:
                res = self.brain.respond(
                    prompt,
                    auto_persona=False,
                    save_to_session=False,
                    strip_mentor_eval=False,
                    allow_tools=False,
                )
            except TypeError:
                res = self.brain.respond(prompt, auto_persona=False)
            if getattr(res, "cancelled", False):
                return None
            ans = str(getattr(res, "text", res) or "").strip()
            return ans or None

        def _work(cancel_event: threading.Event) -> None:
            if cancel_event.is_set():
                return
            eval_res = evaluate_quiz_reply(
                user_answer,
                card,
                self.mentor_manager,
                self.approval_broker,
                brain_fn=_brain_eval_fn if self.brain is not None else None,
                quiz_token=quiz_token,
            )
            if cancel_event.is_set():
                return
            if self.quiz_session is not None:
                self.quiz_session.record_evaluation(
                    quiz_token,
                    missing_points=eval_res.get("missing_points"),
                    error_pattern=str(eval_res.get("error_pattern") or ""),
                    user_answer_brief=str(eval_res.get("user_answer_brief") or ""),
                )
            self._send_api_message(
                eff_chat_id,
                eval_res["text"],
                reply_markup=(eval_res["reply_markup"] if self.inline_controls else None),
            )
            self._record_chat_turn(
                incoming_text=user_answer,
                reply_text=eval_res["text"],
                is_voice=False,
                route="mentor_eval",
            )
            log_event(
                "mentor_telegram_explain_evaluated",
                card_id=card.get("id"),
                suggested_rating=eval_res.get("suggested_rating"),
            )

        ok, job_id, err = self.job_manager.submit_async(
            chat_id=eff_chat_id,
            label=f"mentor_eval:{card.get('concept_id', 'card')}",
            work_fn=_work,
            defer_ack_signal=(_promoted_job_ids is not None),
        )
        if not ok:
            return (err or "Background evaluator busy — thodi der mein dobara bhejo.", "mentor_eval")
        if job_id is not None and _promoted_job_ids is not None:
            _promoted_job_ids.append(job_id)
        return (
            "🎙 Answer mil gaya! 5 YoE interviewer ki tarah evaluate kar rahi hoon...",
            "mentor_eval_ack",
        )

    def _handle_mentor_roast_async(
        self,
        code: str,
        *,
        chat_id: Any,
        _promoted_job_ids: Optional[list[int]] = None,
    ) -> tuple[str, str]:
        """Run privacy-guarded 5-YoE Code Review Roast asynchronously off `_poll_loop`."""
        if self.mentor_manager is None:
            return (
                "Senior SWE Mentor abhi enabled nahi hai (config.yaml mein mentor.enabled: true set karo).",
                "mentor_roast",
            )

        from perla.mentor.code_roast import (
            CODE_ROAST_SECRET_REFUSAL_MESSAGE,
            contains_roast_secret,
            roast_code,
        )

        clean_code = (code or "").strip()
        if not clean_code:
            return (
                "Code roast ke liye `/roast` ke baad apna snippet bhejo.\n"
                "Example:\n`/roast def fetch(u): return requests.get(u).json()`",
                "mentor_roast",
            )

        # Fail-closed secret check synchronously BEFORE spinning up any async job
        if contains_roast_secret(clean_code):
            return (CODE_ROAST_SECRET_REFUSAL_MESSAGE, "mentor_roast")

        eff_chat_id = str(chat_id if chat_id is not None else self.allowed_chat_id)

        def _work(cancel_event: threading.Event) -> None:
            if cancel_event.is_set():
                return

            def _brain_roast_fn(prompt: str) -> Optional[str]:
                if self.brain is None or cancel_event.is_set():
                    return None
                try:
                    res = self.brain.respond(
                        prompt,
                        auto_persona=False,
                        save_to_session=False,
                        strip_mentor_eval=False,
                        allow_tools=False,
                        cancel_event=cancel_event,
                    )
                except TypeError:
                    try:
                        res = self.brain.respond(
                            prompt,
                            auto_persona=False,
                            save_to_session=False,
                            strip_mentor_eval=False,
                            allow_tools=False,
                        )
                    except TypeError:
                        res = self.brain.respond(prompt, auto_persona=False)
                if getattr(res, "cancelled", False) or cancel_event.is_set():
                    return None
                ans = str(getattr(res, "text", res) or "").strip()
                return ans or None

            roast_res = roast_code(
                clean_code,
                mentor_manager=self.mentor_manager,
                brain_fn=_brain_roast_fn if self.brain is not None else None,
                log_weak_points=True,
            )
            if cancel_event.is_set():
                return
            reply_text = str(roast_res.get("roast") or "Code roast unavailable.")
            self._send_api_message(eff_chat_id, reply_text)
            self._record_chat_turn(
                incoming_text="/roast [code snippet]",
                reply_text=reply_text,
                is_voice=False,
                route="mentor_roast",
            )
            log_event(
                "mentor_telegram_code_roast",
                allowed=bool(roast_res.get("allowed", False)),
                smell_count=len(roast_res.get("smells") or []),
                used_llm=bool(roast_res.get("used_llm", False)),
            )

        ok, job_id, err = self.job_manager.submit_async(
            chat_id=eff_chat_id,
            label="mentor_roast",
            work_fn=_work,
            defer_ack_signal=(_promoted_job_ids is not None),
        )
        if not ok:
            return (err or "Background worker busy — thodi der mein `/roast` dobara bhejo.", "mentor_roast")
        if job_id is not None and _promoted_job_ids is not None:
            _promoted_job_ids.append(job_id)
        return (
            "🔍 Code mil gaya! 5 YoE Senior SWE lens se roast ready kar rahi hoon...",
            "mentor_roast_ack",
        )

    @staticmethod
    def _parse_category_slash_command(text: str) -> Optional[tuple[str, str, str]]:
        """Parse `/study ...` and `/cat ...` into `(mode, category, arg)` or None.

        Modes:
          - `"status"`: `/study`, `/study status`, `/cat <category>`, `/cat <category> status`
          - `"pin"`: `/study pin <ref>`, `/cat pin <category> <ref>`
          - `"list"`: `/cat`, `/cat list`
          - `"prompt"`: `/study <prompt>`, `/cat <category> <prompt>`
          - `"usage"`: missing required arguments for `pin`
        """
        clean = (text or "").strip()
        m_study = _STUDY_CMD_RE.match(clean)
        if m_study:
            rest = (m_study.group("rest") or "").strip()
            if not rest or rest.lower() == "status":
                return ("status", "study", "")
            parts = rest.split(None, 1)
            first = parts[0].lower()
            if first == "pin":
                ref = parts[1].strip() if len(parts) > 1 else ""
                if not ref:
                    return ("usage", "study", "pin")
                return ("pin", "study", ref)
            return ("prompt", "study", rest)

        m_cat = _CAT_CMD_RE.match(clean)
        if m_cat:
            rest = (m_cat.group("rest") or "").strip()
            if not rest or rest.lower() == "list":
                return ("list", "", "")
            parts = rest.split(None, 1)
            first = parts[0].lower()
            if first == "pin":
                tail = parts[1].strip() if len(parts) > 1 else ""
                tail_parts = tail.split(None, 1) if tail else []
                if len(tail_parts) < 2:
                    return ("usage", tail_parts[0] if tail_parts else "", "pin")
                return ("pin", tail_parts[0], tail_parts[1].strip())
            cat_name = parts[0]
            arg = parts[1].strip() if len(parts) > 1 else ""
            if not arg or arg.lower() == "status":
                return ("status", cat_name, "")
            return ("prompt", cat_name, arg)

        return None

    @staticmethod
    def _parse_category_pin_ref(raw_ref: str) -> tuple[str, str, bool]:
        """Parse optional explicit `agy <id>` / `claude <id>` prefix. Returns `(kind, ref, explicit_kind)`."""
        clean = (raw_ref or "").strip()
        parts = clean.split(None, 1)
        if len(parts) == 2 and parts[0].lower() in ("agy", "claude"):
            return (parts[0].lower(), parts[1].strip(), True)
        return ("agy", clean, False)

    def _format_category_unpinned_reply(self, category: str) -> str:
        norm = normalize_category(category) or "study"
        if norm == "study":
            return (
                "Abhi koi Study session pinned nahi hai.\n"
                "Pin karne ke liye bhejo:\n"
                "/study pin <session_id or title>\n"
                "(Available sessions dekhne ke liye /sessions bhejo.)"
            )
        return (
            f"Abhi '[{norm}]' category ke liye koi session pinned nahi hai.\n"
            f"Pin karne ke liye bhejo:\n"
            f"/cat pin {norm} <session_id or title>\n"
            "(Available sessions dekhne ke liye /sessions bhejo.)"
        )

    def _handle_sessions_slash_command(self, arg: str = "") -> tuple[str, str]:
        if self.session_watcher is None:
            return ("Session watcher configured nahi hai.", "session")
        clean_arg = (arg or "").strip().lower()
        if clean_arg in ("pinned", "pin", "important"):
            if hasattr(self.session_watcher, "format_pinned_sessions_list"):
                return (self.session_watcher.format_pinned_sessions_list(), "session")
        if hasattr(self.session_watcher, "format_sessions_list"):
            return (self.session_watcher.format_sessions_list(limit=10), "session")
        if hasattr(self.session_watcher, "list_sessions"):
            sessions = list(self.session_watcher.list_sessions(limit=10))
            if not sessions:
                return ("Koi recent agy ya claude session nahi mila.", "session")
            lines = [f"Recent sessions ({len(sessions)}):"]
            for idx, s in enumerate(sessions, start=1):
                kind = getattr(s, "kind", "agy")
                sid = str(getattr(s, "session_id", "") or "")
                title = redact_secrets(str(getattr(s, "title", "") or sid[:12]))
                cat = str(getattr(s, "category", "") or "").strip()
                star = "★ " if getattr(s, "pinned", False) else ""
                badge = f" [{cat}]" if cat else ""
                line = f"{idx}. {star}[{kind}] {title}{badge}"
                if getattr(s, "pinned", False):
                    rcmd = format_resume_command(kind, sid)
                    if rcmd:
                        line = f"{line}\n   Open: {rcmd}"
                lines.append(line)
            return (redact_secrets("\n".join(lines)), "session")
        return ("Session listing unavailable.", "session")

    def _handle_cat_list_command(self) -> tuple[str, str]:
        if self.session_watcher is None or not hasattr(self.session_watcher, "list_category_sessions"):
            return ("Category sessions unavailable (session watcher missing).", "session")
        cats = self.session_watcher.list_category_sessions()
        if not cats:
            return (
                "Abhi koi category-pinned session nahi hai.\n"
                "Pin karne ke liye: /cat pin <category> <session_id or title>\n"
                "Examples: /study pin <session_id>  |  /cat pin work <title>",
                "session",
            )
        lines = [f"Category-pinned sessions ({len(cats)}):"]
        for cat_name in sorted(cats.keys()):
            ps = cats[cat_name]
            title = redact_secrets(str(getattr(ps, "title", "") or ps.session_id))
            rcmd = format_resume_command(ps.kind, ps.session_id)
            line = f"• [{cat_name}] [{ps.kind}] {title}"
            if rcmd:
                line = f"{line}\n  Open: {rcmd}"
            lines.append(line)
        return (redact_secrets("\n".join(lines)), "session")

    def _handle_category_status_command(self, category: str) -> tuple[str, str]:
        norm = normalize_category(category)
        if not norm:
            return (
                "Invalid category name. Letters, numbers, '-' ya '_' use karo (e.g. /cat list).",
                "session",
            )
        if self.session_watcher is None or not hasattr(self.session_watcher, "get_pinned_by_category"):
            return ("Session watcher configured nahi hai.", "session")
        pinned = self.session_watcher.get_pinned_by_category(norm)
        if pinned is None:
            return (self._format_category_unpinned_reply(norm), "session")

        title = redact_secrets(str(getattr(pinned, "title", "") or pinned.session_id))
        resume_cmd = format_resume_command(pinned.kind, pinned.session_id)
        heading = "📚 Study Session [study]" if norm == "study" else f"📌 Category Session [{norm}]"
        lines = [
            heading,
            f"Title: {title}",
            f"Kind: {pinned.kind}",
            f"ID: {pinned.session_id}",
        ]
        if resume_cmd:
            lines.append(f"Open: {resume_cmd}")

        if hasattr(self.session_watcher, "summarize_session"):
            try:
                _ok, summary = self.session_watcher.summarize_session(pinned.session_id)
                clean_summary = redact_secrets(str(summary or "").strip())
                if clean_summary:
                    lines.append("")
                    lines.append(clean_summary)
            except Exception as exc:
                logger.debug("Category session summary failed (%s): %s", norm, exc)

        return (redact_secrets("\n".join(lines)), "session")

    def _handle_category_pin_command(self, category: str, raw_ref: str) -> tuple[str, str]:
        norm = normalize_category(category)
        if not norm:
            return (
                "Invalid category name. Letters, numbers, '-' ya '_' use karo.",
                "session",
            )
        if self.session_watcher is None:
            return ("Session watcher configured nahi hai.", "session")
        kind, ref, explicit_kind = self._parse_category_pin_ref(raw_ref)
        if not ref:
            if norm == "study":
                return ("Usage: /study pin <session_id or title>", "session")
            return (f"Usage: /cat pin {norm} <session_id or title>", "session")

        # If the user wrote e.g. `/study pin agy notes` and a session is literally titled "agy notes",
        # resolve the full raw_ref first before stripping the kind prefix.
        target_ref = ref
        if explicit_kind and hasattr(self.session_watcher, "resolve_session"):
            full_clean = (raw_ref or "").strip()
            if full_clean and self.session_watcher.resolve_session(full_clean) is not None:
                target_ref = full_clean

        try:
            ok, msg = self.session_watcher.pin_session(target_ref, category=norm, kind=kind)
            return (redact_secrets(msg), "session")
        except TypeError:
            pass

        # Fallback for custom/mock session_watchers whose pin_session doesn't accept `kind`/`category`
        resolved = (
            self.session_watcher.resolve_session(target_ref)
            if hasattr(self.session_watcher, "resolve_session")
            else None
        )
        if resolved is None and explicit_kind and not ref.isdigit() and _is_valid_session_id(ref):
            looks_like_structured_id = (
                len(ref) >= 8 and "-" in ref and any(ch.isdigit() for ch in ref)
            )
            in_agy_meta = False
            if kind == "agy" and hasattr(self.session_watcher, "_load_agy_summaries_meta"):
                try:
                    in_agy_meta = ref in self.session_watcher._load_agy_summaries_meta()
                except Exception:
                    in_agy_meta = False
            if (
                (_UUID_SESSION_ID_RE.fullmatch(ref) or looks_like_structured_id or in_agy_meta)
                and hasattr(self.session_watcher, "pin_session_by_id")
            ):
                _ok, msg = self.session_watcher.pin_session_by_id(kind, ref, category=norm)
                return (redact_secrets(msg), "session")

        _ok, msg = self.session_watcher.pin_session(target_ref)
        return (redact_secrets(msg), "session")

    def _handle_category_instant_command(
        self,
        parsed: tuple[str, str, str],
    ) -> Optional[tuple[str, str]]:
        """Handle fast/instant `/study` and `/cat` subcommands (status, pin, list, usage, or unpinned error)."""
        mode, category, arg = parsed
        if mode == "list":
            return self._handle_cat_list_command()
        if mode == "usage":
            if category == "study":
                return ("Usage: /study pin <session_id or title>", "session")
            return ("Usage: /cat pin <category> <session_id or title>", "session")
        if mode == "status":
            return self._handle_category_status_command(category)
        if mode == "pin":
            return self._handle_category_pin_command(category, arg)
        if mode == "prompt":
            norm = normalize_category(category)
            if not norm:
                return (
                    "Invalid category name. Letters, numbers, '-' ya '_' use karo.",
                    "session",
                )
            safe, block_reason = check_remote_safety(arg)
            if not safe:
                log_event("telegram_remote_safety_blocked", reason=block_reason)
                return (block_reason, "local")
            if self.session_watcher is None or not hasattr(self.session_watcher, "get_pinned_by_category"):
                return ("Session watcher configured nahi hai.", "session")
            if self.session_watcher.get_pinned_by_category(norm) is None:
                return (self._format_category_unpinned_reply(norm), "session")
        return None

    def _route_category_prompt(
        self,
        category: str,
        prompt: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
        auto_resume_sessions: bool = False,
    ) -> tuple[str, str]:
        """Route a remote-safe prompt exclusively to a category-pinned session (never main `perla`)."""
        norm = normalize_category(category)
        if not norm:
            return ("Invalid category name.", "session")
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return self._handle_category_status_command(norm)

        safe, block_reason = check_remote_safety(clean_prompt)
        if not safe:
            log_event("telegram_remote_safety_blocked", reason=block_reason)
            return (block_reason, "local")

        if self.session_watcher is None or not hasattr(self.session_watcher, "get_pinned_by_category"):
            return ("Session watcher configured nahi hai.", "session")

        pinned = self.session_watcher.get_pinned_by_category(norm)
        if pinned is None:
            return (self._format_category_unpinned_reply(norm), "session")

        send_fn = getattr(self.session_watcher, "send_prompt_to_session", None)
        if callable(send_fn):
            try:
                _ok, reply = send_fn(
                    pinned.session_id,
                    clean_prompt,
                    remote=True,
                    timeout=self.agy_timeout_seconds,
                    auto_resume=auto_resume_sessions,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
            except TypeError:
                try:
                    _ok, reply = send_fn(pinned.session_id, clean_prompt, remote=True)
                except TypeError:
                    _ok, reply = send_fn(pinned.session_id, clean_prompt)
            return (redact_secrets(str(reply or "").strip() or "Session returned an empty reply."), "session")

        if hasattr(self.session_watcher, "send_prompt"):
            try:
                _ok, reply = self.session_watcher.send_prompt(
                    clean_prompt,
                    ref=pinned.session_id,
                    remote=True,
                    timeout=self.agy_timeout_seconds,
                    auto_resume=auto_resume_sessions,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
            except TypeError:
                _ok, reply = self.session_watcher.send_prompt(clean_prompt, ref=pinned.session_id)
            return (redact_secrets(str(reply or "").strip() or "Session returned an empty reply."), "session")

        return ("Session prompt routing unavailable.", "session")

    def _process_text_routed(
        self,
        text: str,
        *,
        chat_id: Optional[str | int] = None,
        cancel_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
        auto_resume_sessions: bool = False,
        _reply_markup_out: Optional[dict[str, Any]] = None,
    ) -> tuple[str, str]:
        """Process an authorized remote message through SafetyGate -> reflexes -> agy -> Brain."""
        clean = (text or "").strip()
        if not clean:
            return ("Koi message text nahi mila.", "local")

        # 1. /start, /help
        if clean.lower() in ("/start", "/help"):
            return (
                "Namaste! Main Perla hoon (private single-user Telegram bridge). "
                "Mujhse text, voice note, photo, ya document (PDF/XLSX/CSV/PPTX) bhejo; "
                "dedicated Study & category-pinned sessions use karo ('/study', '/study pin <ref>', '/study <prompt>', '/cat list', '/cat pin <category> <ref>', '/cat <category> <prompt>'), "
                "sessions & resume commands dekho ('/sessions', '/sessions pinned'), "
                "interactive Mission Control kholo ('/mission'), travel notes/todos file karo ('/capture <text>'), "
                "laptop se safe file mangwao ('send file resume.pdf'), "
                "laptop ki screen dekho ('/screen' ya 'screen dikhao'), "
                "travel mode ('/travel on', '/travel off', '/travel'), "
                "laptop control ('/pc help'), "
                "agy/claude sessions watch, relay, ya prompt karo ('sessions batao', 'watch session 1', 'watch add 2', 'relay session 1 to 2', 'session 1 ko bolo ...'), "
                "background jobs manage karo ('jobs', 'cancel job 1'), "
                "voice personas switch karo ('/persona', '/persona interviewer', 'reset persona'), "
                "Senior SWE mentor use karo ('/quiz', '/radar', '/roast <code>'), "
                "ya recurring automations set karo ('har roz subah 9 baje weather aur todos telegram par bhej dena').",
                "local",
            )

        # 1b. Senior SWE Code Review Roast (`/roast <code>`) — strictly passive text audit (never executes!)
        m_roast = _MENTOR_ROAST_CMD_RE.match(clean)
        if m_roast:
            if self.mentor_manager is None:
                return (
                    "Senior SWE Mentor abhi enabled nahi hai (config.yaml mein mentor.enabled: true set karo).",
                    "mentor_roast",
                )
            snippet = (m_roast.group("code") or "").strip()
            if not snippet:
                return (
                    "Code roast ke liye `/roast` ke baad apna snippet bhejo.\n"
                    "Example:\n`/roast def fetch(u): return requests.get(u).json()`",
                    "mentor_roast",
                )
            from perla.mentor.code_roast import (
                CODE_ROAST_SECRET_REFUSAL_MESSAGE,
                contains_roast_secret,
                roast_code,
            )

            if contains_roast_secret(snippet):
                return (CODE_ROAST_SECRET_REFUSAL_MESSAGE, "mentor_roast")

            def _brain_roast_sync(prompt: str) -> Optional[str]:
                if self.brain is None or (cancel_event is not None and cancel_event.is_set()):
                    return None
                try:
                    res = self.brain.respond(
                        prompt,
                        auto_persona=False,
                        save_to_session=False,
                        strip_mentor_eval=False,
                        allow_tools=False,
                        cancel_event=cancel_event,
                    )
                except TypeError:
                    try:
                        res = self.brain.respond(
                            prompt,
                            auto_persona=False,
                            save_to_session=False,
                            strip_mentor_eval=False,
                            allow_tools=False,
                        )
                    except TypeError:
                        res = self.brain.respond(prompt, auto_persona=False)
                if getattr(res, "cancelled", False) or (cancel_event is not None and cancel_event.is_set()):
                    return None
                return str(getattr(res, "text", res) or "").strip() or None

            roast_res = roast_code(
                snippet,
                mentor_manager=self.mentor_manager,
                brain_fn=_brain_roast_sync if self.brain is not None else None,
                log_weak_points=True,
            )
            return (str(roast_res.get("roast") or "Code roast unavailable."), "mentor_roast")

        # 2. Strict Remote SafetyGate (NEVER bypass!)
        safe, block_reason = check_remote_safety(clean)
        if not safe:
            log_event("telegram_remote_safety_blocked", reason=block_reason)
            return (block_reason, "local")

        # 2b. Instant Async Job Control commands ('jobs', 'cancel job <id>')
        job_ctrl = self._handle_job_control_command(clean)
        if job_ctrl is not None:
            return job_ctrl

        # 2b-ii. Instant Multi-Worker Orchestrator commands ('/workers', 'cancel task <id>', etc.)
        if self.orchestrator_commands is not None:
            orch_res = self.orchestrator_commands.handle(clean)
            if orch_res.matched:
                return (orch_res.message, "orchestrator")

        # 2b-iii. Instant Multi-Persona Voice Studio commands ('/persona', 'personas batao', 'strict interviewer bano')
        persona_res = self._handle_persona_command(clean)
        if persona_res is not None:
            return persona_res

        # 2b-iv. Laptop screenshot to the owner's phone (`/screen`, 'screen dikhao')
        if _SCREEN_SHOT_RE.match(clean.strip(" .,!?")):
            return self._handle_screen_request(chat_id=chat_id)

        # 2b-v. Travel mode: keep the laptop awake with the lid closed (`/travel on|off`)
        travel_action = parse_travel_command(clean)
        if travel_action is not None:
            return (self.travel_mode.handle(travel_action), "local")

        # 2b-vi. Opt-in laptop control (`/pc ...`, 'open chrome', 'type ...', 'press enter', 'click x y')
        if self.laptop_control is not None:
            pc_cmd = self.laptop_control.match(clean)
            if pc_cmd is not None:
                return self._handle_laptop_control(pc_cmd, chat_id=chat_id)

        # 2c. Interactive Mission Control Card (`/mission`, `mission`, `sessions card`), `/sessions`, `/study`, `/cat`, & session reset
        if _RESET_SESSION_RE.match(clean.strip(" .,!?")):
            self._active_session_id = None
            return ("Active session reset to default.", "session")

        m_sessions = _SESSIONS_CMD_RE.match(clean)
        if m_sessions:
            return self._handle_sessions_slash_command(m_sessions.group("arg") or "")

        parsed_cat_cmd = self._parse_category_slash_command(clean)
        if parsed_cat_cmd is not None:
            instant_res = self._handle_category_instant_command(parsed_cat_cmd)
            if instant_res is not None:
                return instant_res
            _mode, cat_name, cat_prompt = parsed_cat_cmd
            return self._route_category_prompt(
                cat_name,
                cat_prompt,
                cancel_event=cancel_event,
                on_progress=on_progress,
                auto_resume_sessions=auto_resume_sessions,
            )

        if _MISSION_CONTROL_RE.match(clean.strip(" .,!?")):
            card_text, markup = self.build_mission_control_card()
            if _reply_markup_out is not None and markup is not None:
                _reply_markup_out["reply_markup"] = markup
            return (card_text, "mission")

        # 2c-ii. Senior SWE Mentor Micro-Quiz (`/quiz`, `quiz`, `daily drill`, `revision`) & Weakness Radar (`/radar`)
        if self.mentor_manager is not None and _MENTOR_QUIZ_CMD_RE.match(clean.strip(" .,!?")):
            q_text, q_route, q_markup = self._handle_mentor_quiz_command(chat_id=chat_id)
            if _reply_markup_out is not None and q_markup is not None:
                _reply_markup_out["reply_markup"] = q_markup
            return (q_text, q_route)

        if self.mentor_manager is not None and _MENTOR_RADAR_CMD_RE.match(clean.strip(" .,!?")):
            return self._handle_mentor_radar_command(chat_id=chat_id)

        # 2d. Travel Voice-Note PKM Capture & Triage (`/capture ...`, `Capture: ...`, multi-intent)
        if self.voice_capture.is_capture_intent(clean):
            cap_text, cap_route, cap_markup = self._handle_voice_capture_command(clean)
            if _reply_markup_out is not None and cap_markup is not None:
                _reply_markup_out["reply_markup"] = cap_markup
            return (cap_text, cap_route)

        # 3. Personal Recurring Automations (checked before notes_timers & outbound file send)
        auto_res = self.automations.handle(clean, source="telegram")
        if auto_res.matched:
            return (auto_res.message, "automation")

        # 3b. Multi-Session Watcher & Prompt Router (`agy` & `claude` sessions)
        if self.session_watcher is not None:
            try:
                sess_res = self.session_watcher.handle(
                    clean,
                    source="telegram",
                    auto_resume=auto_resume_sessions,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
            except TypeError:
                sess_res = self.session_watcher.handle(clean, source="telegram")
            if sess_res.matched:
                return (sess_res.message, "session")

        # 4. Fail-Closed Laptop-to-Phone File Delivery (`sendDocument`)
        outbound_query = parse_outbound_file_request(clean)
        if outbound_query is not None:
            return self._handle_outbound_file_request(outbound_query, chat_id=chat_id)

        # 5. Instant local reflexes (Memory, Clipboard Memory, Todos/Notes/Timers, Google Calendar, File Search, Weather)
        mem_res = self.memory.handle(clean)
        if mem_res.matched:
            return (mem_res.message, "local")

        clip_res = self.clipboard_memory.handle(clean, source="telegram")
        if clip_res.matched:
            return (clip_res.message, "local")

        gh_res = self.github_watchdog.handle(clean, source="telegram")
        if gh_res.matched:
            return (gh_res.message, "local")

        nt_res = self.notes_timers.handle(clean)
        if nt_res.matched:
            return (nt_res.message, "local")

        if is_calendar_query(clean):
            ok, events, err = fetch_upcoming_google_calendar_events(hours_ahead=24.0)
            return (format_calendar_events_speech(events) if ok else err, "local")

        m_file = _FILE_FIND_RE.match(clean)
        if m_file:
            query = m_file.group(1).strip()
            matches = search_local_files(query, limit=5)
            if not matches:
                return (f"'{query}' naam ki koi local file nahi mili.", "local")
            return ("Found files:\n" + "\n".join(f"- {p}" for p in matches), "local")

        if "weather" in clean.lower():
            m_w = _WEATHER_QUERY_RE.search(clean)
            city = self.default_city
            if m_w:
                cand = (m_w.group("city1") or m_w.group("city2") or "").strip(" ?.,")
                if cand and cand.lower() not in ("batao", "check", "today", "aaj", "kaisa", "hai"):
                    city = cand
            ok, summary = fetch_weather(city)
            return (summary if ok else f"Weather lookup failed: {summary}", "local")

        # 5b. Opt-in Remote-Safe Custom Plugins (strictly AFTER core reflexes & Remote SafetyGate)
        plugin_res = self.plugins.handle(
            clean,
            source="telegram",
            context={"channel": "telegram", "chat_id": str(chat_id or "")},
        )
        if plugin_res.matched:
            return (plugin_res.message, "plugin")

        # 5c. Active switched session routing (from Mission Control `[Switch #N]`)
        active_sid = self._active_session_id
        if active_sid and self.session_watcher is not None and hasattr(self.session_watcher, "send_prompt"):
            resolved_sess = (
                self.session_watcher.resolve_session(active_sid)
                if hasattr(self.session_watcher, "resolve_session")
                else True
            )
            if resolved_sess is not None:
                try:
                    ok_sp, sp_reply = self.session_watcher.send_prompt(
                        clean,
                        ref=active_sid,
                        remote=True,
                        timeout=self.agy_timeout_seconds,
                        auto_resume=auto_resume_sessions,
                        cancel_event=cancel_event,
                        on_progress=on_progress,
                    )
                except TypeError:
                    ok_sp, sp_reply = self.session_watcher.send_prompt(clean, ref=active_sid)
                if ok_sp or (sp_reply or "").strip():
                    return (redact_secrets(str(sp_reply or "")), "session")
            else:
                self._active_session_id = None

        # 6. Active agy session -> Automatic Free Fallback (Isolated StandaloneBrain)
        llm_reply, llm_route = self._answer_prompt_with_llm(
            clean,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )
        if llm_reply is not None:
            return (llm_reply, llm_route)

        # 7. Friendly hint if neither agy nor any free Brain provider is configured
        return (
            "Perla Brain abhi configured nahi hai. ~/.perla/secrets.env mein Groq/Gemini/NVIDIA key set karo, "
            "active agy session chalao, ya local commands use karo.",
            "local",
        )

    def _handle_text_with_async_support(
        self,
        incoming_text: str,
        *,
        chat_id: Any,
        _promoted_job_ids: Optional[list[int]] = None,
        _reply_markup_out: Optional[dict[str, Any]] = None,
    ) -> tuple[str, str]:
        """Run text messages with strict pre-launch SafetyGate, instant job controls, and async promotion."""
        clean = (incoming_text or "").strip()
        if not clean:
            return ("Koi message text nahi mila.", "local")

        eff_chat_id = str(chat_id) if chat_id is not None else self.allowed_chat_id

        # 0. Explain-Mode Escape Hatch: /cancel, cancel, skip, exit, or ANY '/' slash command disarms cleanly!
        if (
            self.mentor_manager is not None
            and self.quiz_session is not None
            and self.quiz_session.is_awaiting_explanation(eff_chat_id)
        ):
            if _MENTOR_EXPLAIN_ESCAPE_RE.match(clean.strip(" .,!?")):
                self.quiz_session.cancel_explanation(eff_chat_id)
                return (
                    "Quiz explanation mode cancel kar diya. Jab ready ho, `/quiz` ya Reveal tap karo.",
                    "mentor_quiz",
                )
            if (
                clean.startswith("/")
                or _RESET_SESSION_RE.match(clean.strip(" .,!?"))
                or _MISSION_CONTROL_RE.match(clean.strip(" .,!?"))
                or _MENTOR_QUIZ_CMD_RE.match(clean.strip(" .,!?"))
                or _MENTOR_RADAR_CMD_RE.match(clean.strip(" .,!?"))
                or is_orchestrator_command(clean)
                or self.voice_capture.is_capture_intent(clean)
            ):
                self.quiz_session.cancel_explanation(eff_chat_id)

        # 1. Instant /start, /help
        if clean.lower() in ("/start", "/help"):
            return self._process_text_routed(clean, chat_id=chat_id)

        # 1b. Async non-blocking Senior SWE Code Review Roast (`/roast <code>`)
        m_roast_async = _MENTOR_ROAST_CMD_RE.match(clean)
        if m_roast_async:
            return self._handle_mentor_roast_async(
                m_roast_async.group("code") or "",
                chat_id=eff_chat_id,
                _promoted_job_ids=_promoted_job_ids,
            )

        # 2. Enforce strict Remote SafetyGate BEFORE launching any async job!
        safe, block_reason = check_remote_safety(clean)
        if not safe:
            log_event("telegram_remote_safety_blocked", reason=block_reason)
            return (block_reason, "local")

        # 3. Instant job management commands ('jobs', 'cancel job <id>') directly in poll loop
        job_ctrl = self._handle_job_control_command(clean)
        if job_ctrl is not None:
            return job_ctrl

        # 3a-ii. Instant Multi-Worker Orchestrator commands directly in poll loop (~1ms, zero LLM stall)
        if self.orchestrator_commands is not None:
            orch_res = self.orchestrator_commands.handle(clean)
            if orch_res.matched:
                return (orch_res.message, "orchestrator")

        # 3a-iii. Instant Multi-Persona Voice Studio commands directly in poll loop (zero LLM stall!)
        persona_res = self._handle_persona_command(clean)
        if persona_res is not None:
            return persona_res

        # 3b. Instant Mission Control, `/sessions`, `/study`, `/cat`, Senior SWE Mentor, & Capture commands directly in poll loop
        if _RESET_SESSION_RE.match(clean.strip(" .,!?")):
            self._active_session_id = None
            return ("Active session reset to default.", "session")

        m_sessions_fast = _SESSIONS_CMD_RE.match(clean)
        if m_sessions_fast:
            return self._handle_sessions_slash_command(m_sessions_fast.group("arg") or "")

        parsed_cat_async = self._parse_category_slash_command(clean)
        if parsed_cat_async is not None:
            instant_res = self._handle_category_instant_command(parsed_cat_async)
            if instant_res is not None:
                return instant_res

        if _MISSION_CONTROL_RE.match(clean.strip(" .,!?")):
            card_text, markup = self.build_mission_control_card()
            if _reply_markup_out is not None and markup is not None:
                _reply_markup_out["reply_markup"] = markup
            return (card_text, "mission")

        if self.mentor_manager is not None and _MENTOR_QUIZ_CMD_RE.match(clean.strip(" .,!?")):
            q_text, q_route, q_markup = self._handle_mentor_quiz_command(chat_id=chat_id)
            if _reply_markup_out is not None and q_markup is not None:
                _reply_markup_out["reply_markup"] = q_markup
            return (q_text, q_route)

        if self.mentor_manager is not None and _MENTOR_RADAR_CMD_RE.match(clean.strip(" .,!?")):
            return self._handle_mentor_radar_command(chat_id=chat_id)

        # 3c. Armed Quiz Explain-Mode Reply Capture (non-blocking async evaluation off `_poll_loop`!)
        if (
            self.mentor_manager is not None
            and self.quiz_session is not None
            and self.quiz_session.is_awaiting_explanation(eff_chat_id)
        ):
            armed_state = self.quiz_session.pop_awaiting_explanation(eff_chat_id)
            if armed_state is not None:
                return self._handle_mentor_explain_reply_async(
                    clean,
                    armed_state,
                    chat_id=eff_chat_id,
                    _promoted_job_ids=_promoted_job_ids,
                )

        if self.voice_capture.is_capture_intent(clean):
            cap_text, cap_route, cap_markup = self._handle_voice_capture_command(clean)
            if _reply_markup_out is not None and cap_markup is not None:
                _reply_markup_out["reply_markup"] = cap_markup
            return (cap_text, cap_route)

        # 4. Run via bounded AsyncTelegramJobManager (sync fast-path <= sync_wait_seconds, auto-ack + push if slow)

        def _work(
            cancel_event: threading.Event,
            on_progress: Callable[[str], None],
        ) -> tuple[str, str]:
            return self._process_text_routed(
                clean,
                chat_id=chat_id,
                cancel_event=cancel_event,
                on_progress=on_progress,
                auto_resume_sessions=True,
                _reply_markup_out=_reply_markup_out,
            )

        with self._last_reply_lock:
            last_reply_ctx = self._last_assistant_reply
        if parsed_cat_async is not None and parsed_cat_async[0] == "prompt":
            norm_cat = normalize_category(parsed_cat_async[1]) or "study"
            inner_title = summarize_job_title(
                parsed_cat_async[2],
                last_assistant_reply=last_reply_ctx,
                max_len=36,
            )
            job_title = (
                f"Study: {inner_title}"
                if norm_cat == "study"
                else f"[{norm_cat}] {inner_title}"
            )
        else:
            job_title = summarize_job_title(clean, last_assistant_reply=last_reply_ctx)

        promoted, reply, route, job_id = self.job_manager.submit(
            chat_id=eff_chat_id,
            label=job_title,
            work_fn=_work,
            sync_wait_seconds=self.sync_wait_seconds,
            defer_ack_signal=(_promoted_job_ids is not None),
        )
        if promoted and job_id is not None and _promoted_job_ids is not None:
            _promoted_job_ids.append(job_id)
        return (reply, route)

    def process_text(self, text: str) -> str:
        """Process an authorized remote user message through SafetyGate -> reflexes -> agy -> Brain."""
        reply, route = self._process_text_routed(text)
        self._last_route = route
        if reply and route not in ("job_ack", "job_progress", "jobs"):
            with self._last_reply_lock:
                self._last_assistant_reply = redact_secrets(reply)
        return reply

    def _synthesize_voice(self, reply_text: str) -> Optional[Path]:
        if self._voice_synthesizer is not None:
            return self._voice_synthesizer(reply_text)
        return synthesize_voice_note_ogg(
            reply_text,
            voice=self.edge_voice,
            rate=self.edge_rate,
        )

    def _record_chat_turn(
        self,
        *,
        incoming_text: str,
        reply_text: str,
        is_voice: bool,
        route: str,
    ) -> None:
        try:
            chat_path = self.chat_log_path
            append_telegram_chat_message(
                chat_path,
                direction="in",
                text=incoming_text,
                is_voice=is_voice,
                route=route,
            )
            append_telegram_chat_message(
                chat_path,
                direction="out",
                text=reply_text,
                is_voice=is_voice,
                route=route,
            )
        except Exception as exc:
            logger.debug("Telegram chat history write failed: %s", redact_secrets(str(exc)))

    def handle_update(self, update: dict[str, Any]) -> Optional[str]:
        """Process a single Telegram update dict with strict whitelist enforcement."""
        if not isinstance(update, dict):
            return None

        # 1. Strict fail-closed callback_query handling (BOTH from.id AND message.chat.id must match)
        cb_query = update.get("callback_query")
        if isinstance(cb_query, dict):
            if not is_authorized_callback(cb_query, self.allowed_chat_id):
                sender = cb_query.get("from") or {}
                cb_msg = cb_query.get("message") or {}
                cb_chat = cb_msg.get("chat") or {}
                log_event(
                    "telegram_unauthorized_callback_dropped",
                    level="WARNING",
                    from_id=redact_secrets(str(sender.get("id"))),
                    chat_id=redact_secrets(str(cb_chat.get("id"))),
                )
                return None
            return self._handle_callback_query(cb_query)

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

        incoming_text: str = ""
        reply_text: Optional[str] = None
        route: str = "local"
        is_voice = False
        promoted_jobs: list[int] = []
        reply_markup_holder: dict[str, Any] = {}

        try:
            if isinstance(msg.get("text"), str) and msg["text"].strip():
                incoming_text = msg["text"].strip()
                reply_text, route = self._handle_text_with_async_support(
                    incoming_text,
                    chat_id=chat_id,
                    _promoted_job_ids=promoted_jobs,
                    _reply_markup_out=reply_markup_holder,
                )
            elif isinstance(msg.get("voice"), dict) and msg["voice"].get("file_id"):
                is_voice = True
                file_id = str(msg["voice"]["file_id"])
                incoming_text, reply_text, route = self._handle_voice_note_routed(
                    file_id,
                    chat_id=chat_id,
                    _promoted_job_ids=promoted_jobs,
                    _reply_markup_out=reply_markup_holder,
                )
            elif isinstance(msg.get("photo"), list) and msg["photo"]:
                caption = str(msg.get("caption") or "").strip()
                incoming_text, reply_text, route = self._handle_photo_routed(msg["photo"], caption=caption)
            elif isinstance(msg.get("document"), dict) and msg["document"].get("file_id"):
                caption = str(msg.get("caption") or "").strip()
                incoming_text, reply_text, route = self._handle_document_routed(msg["document"], caption=caption)

            if not reply_text:
                return None

            self._last_route = route
            if route not in ("job_ack", "job_progress", "mentor_eval_ack", "mentor_roast_ack", "jobs"):
                with self._last_reply_lock:
                    self._last_assistant_reply = redact_secrets(reply_text)
            logged_incoming = incoming_text or ("[Voice note]" if is_voice else "")
            if route in ("mentor_roast", "mentor_roast_ack") or (
                incoming_text and _MENTOR_ROAST_CMD_RE.match(incoming_text)
            ):
                logged_incoming = "/roast [code snippet]"
            self._record_chat_turn(
                incoming_text=logged_incoming,
                reply_text=reply_text,
                is_voice=is_voice,
                route=route,
            )
            log_event(
                "telegram_message_handled",
                route=route,
                is_voice=is_voice,
                reply_chars=len(reply_text),
            )

            if self.api is not None:
                self._send_api_message(
                    chat_id,
                    reply_text,
                    reply_markup=reply_markup_holder.get("reply_markup"),
                )
                for jid in promoted_jobs:
                    self.job_manager.mark_ack_sent(jid)
                promoted_jobs.clear()
                if is_voice and self.voice_replies and route not in ("job_ack", "mentor_eval_ack", "mentor_roast_ack"):
                    spoken_reply = condense_for_speech(reply_text, mode="normal") or reply_text
                    voice_path = self._synthesize_voice(spoken_reply)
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
        finally:
            for jid in promoted_jobs:
                self.job_manager.mark_ack_sent(jid)

    def _maybe_save_vision_caption_action(self, caption: str, extracted_text: str) -> str:
        """If the user's photo caption explicitly asks to remember or add a todo, persist safely."""
        clean_cap = (caption or "").strip()
        summary = re.sub(r"\s+", " ", (extracted_text or "")).strip()[:280]
        if not clean_cap or not summary:
            return ""
        notes: list[str] = []
        if _PHOTO_SAVE_TODO_RE.search(clean_cap):
            try:
                res = self.notes_timers.add_todo(summary)
                if res.matched:
                    notes.append("[Saved to todos]")
            except Exception as exc:
                logger.debug("Photo todo save failed: %s", exc)
        if _PHOTO_SAVE_MEMORY_RE.search(clean_cap):
            try:
                mem_res = self.memory.remember(summary)
                if mem_res.matched:
                    notes.append("[Saved to memory]")
            except Exception as exc:
                logger.debug("Photo memory save failed: %s", exc)
        return (" " + " ".join(notes)) if notes else ""

    def _analyze_image_bytes(
        self,
        image_bytes: bytes,
        *,
        caption: str = "",
        mime_type: str = "image/jpeg",
    ) -> tuple[str, str]:
        question = (caption or "").strip() or DEFAULT_PHOTO_PROMPT
        vision_client = self._get_vision_client()
        try:
            vres = vision_client.analyze_image(
                image_bytes,
                question,
                mime_type=mime_type,
                system_prompt=(
                    "You are Perla, a helpful concise assistant analyzing an image sent from the user's phone via Telegram. "
                    "Answer clearly in English or Roman-Hinglish matching the user's caption, extracting key text, numbers, "
                    "totals, or action items accurately."
                ),
            )
            answer = (vres.text or "").strip()
            if not answer:
                answer = NO_VISION_PROVIDER_MESSAGE
            suffix = self._maybe_save_vision_caption_action(caption, answer) if not vres.error else ""
            return (answer + suffix, "vision")
        except Exception as exc:
            err = redact_secrets(str(exc))
            log_event("telegram_vision_error", level="WARNING", error=err)
            return (f"{NO_VISION_PROVIDER_MESSAGE} ({err})", "vision")

    def _handle_photo_routed(
        self,
        photos: list[dict[str, Any]],
        *,
        caption: str = "",
    ) -> tuple[str, str, str]:
        """Download largest Telegram photo (<10 MB), analyze via VisionClient, and always delete temp file."""
        clean_cap = (caption or "").strip()
        in_label = f"[Photo] {clean_cap}" if clean_cap else "[Photo]"

        if clean_cap:
            safe, block_reason = check_remote_safety(clean_cap)
            if not safe:
                log_event("telegram_remote_safety_blocked", reason=block_reason)
                return (in_label, block_reason, "local")

        if self.api is None:
            return (in_label, "Telegram API client not initialized.", "local")

        valid_photos = [p for p in photos if isinstance(p, dict) and p.get("file_id")]
        if not valid_photos:
            return (in_label, "Photo metadata invalid tha.", "local")

        def _photo_size_key(item: dict[str, Any]) -> int:
            fs = item.get("file_size")
            if isinstance(fs, (int, float)) and fs > 0:
                return int(fs)
            w = int(item.get("width") or 0)
            h = int(item.get("height") or 0)
            return w * h

        under_limit = [
            p
            for p in valid_photos
            if not isinstance(p.get("file_size"), (int, float))
            or int(p["file_size"]) <= MAX_INCOMING_PHOTO_BYTES
        ]
        if not under_limit:
            return (in_label, "Photo 10 MB safety limit se badi hai; chhoti photo bhejo.", "local")

        chosen = max(under_limit, key=_photo_size_key)
        file_id = str(chosen["file_id"])

        tmp_img: Optional[Path] = None
        try:
            file_info = self.api.get_file(file_id)
            remote_path = str(file_info.get("file_path") or "").strip()
            if not remote_path:
                return (in_label, "Photo download path nahi mila.", "local")

            fd, raw_tmp = tempfile.mkstemp(prefix="perla_tg_photo_", suffix=".jpg")
            os.close(fd)
            tmp_img = Path(raw_tmp)

            self.api.download_file(remote_path, tmp_img, max_bytes=MAX_INCOMING_PHOTO_BYTES)
            img_bytes = tmp_img.read_bytes()
            if not img_bytes:
                return (in_label, "Downloaded photo empty thi.", "local")
            if len(img_bytes) > MAX_INCOMING_PHOTO_BYTES:
                return (in_label, "Photo 10 MB safety limit se badi hai.", "local")

            reply, route = self._analyze_image_bytes(img_bytes, caption=clean_cap, mime_type="image/jpeg")
            log_event("telegram_photo_analyzed", bytes=len(img_bytes))
            return (in_label, reply, route)
        except Exception as exc:
            err = redact_secrets(str(exc))
            log_event("telegram_photo_error", level="WARNING", error=err)
            return (in_label, f"Photo analyze karne mein error aaya: {err}", "local")
        finally:
            if tmp_img is not None:
                try:
                    tmp_img.unlink(missing_ok=True)
                except OSError:
                    pass

    def _handle_document_routed(
        self,
        doc_meta: dict[str, Any],
        *,
        caption: str = "",
    ) -> tuple[str, str, str]:
        """Download Telegram document (<=15 MB), extract via Vision or read_local_document, answer, and delete temp."""
        raw_name = str(doc_meta.get("file_name") or "document.txt")
        safe_name, safe_ext = _sanitize_doc_filename(raw_name)
        clean_cap = (caption or "").strip()
        in_label = f"[Document: {safe_name}] {clean_cap}" if clean_cap else f"[Document: {safe_name}]"

        if clean_cap:
            safe, block_reason = check_remote_safety(clean_cap)
            if not safe:
                log_event("telegram_remote_safety_blocked", reason=block_reason)
                return (in_label, block_reason, "local")

        is_image_doc = safe_ext in _IMAGE_DOC_MIME_TYPES
        eff_doc_cap = MAX_INCOMING_PHOTO_BYTES if is_image_doc else MAX_INCOMING_DOC_BYTES
        eff_limit_mb = 10 if is_image_doc else 15

        raw_size = doc_meta.get("file_size")
        if isinstance(raw_size, (int, float)) and int(raw_size) > eff_doc_cap:
            size_mb = round(int(raw_size) / (1024 * 1024), 1)
            return (
                in_label,
                f"Document '{safe_name}' ({size_mb} MB) {eff_limit_mb} MB safety limit se bada hai; reject kar diya.",
                "local",
            )

        if self.api is None:
            return (in_label, "Telegram API client not initialized.", "local")

        file_id = str(doc_meta.get("file_id") or "").strip()
        if not file_id:
            return (in_label, "Document file_id nahi mila.", "local")

        tmp_doc: Optional[Path] = None
        try:
            file_info = self.api.get_file(file_id)
            remote_path = str(file_info.get("file_path") or "").strip()
            if not remote_path:
                return (in_label, "Document download path nahi mila.", "local")

            fd, raw_tmp = tempfile.mkstemp(prefix="perla_tg_doc_", suffix=safe_ext)
            os.close(fd)
            tmp_doc = Path(raw_tmp)

            self.api.download_file(remote_path, tmp_doc, max_bytes=eff_doc_cap)
            actual_size = tmp_doc.stat().st_size
            if actual_size > eff_doc_cap:
                return (
                    in_label,
                    f"Document '{safe_name}' {eff_limit_mb} MB safety limit se bada hai; reject kar diya.",
                    "local",
                )

            # Route image documents (.png/.jpg/.jpeg/.webp) directly to VisionClient
            if is_image_doc:
                img_bytes = tmp_doc.read_bytes()
                reply, route = self._analyze_image_bytes(
                    img_bytes,
                    caption=clean_cap,
                    mime_type=_IMAGE_DOC_MIME_TYPES[safe_ext],
                )
                log_event("telegram_document_vision_analyzed", filename=safe_name, bytes=actual_size)
                return (in_label, reply, route)

            # Extract document locally via zero-heavy-dep read_local_document()
            doc_summary = read_local_document(tmp_doc, max_file_bytes=MAX_INCOMING_DOC_BYTES)
            if doc_summary.error:
                return (in_label, f"Document '{safe_name}' read nahi ho paya: {doc_summary.error}", "local")

            doc_summary.file_name = safe_name
            question = clean_cap or DEFAULT_DOCUMENT_PROMPT
            prompt = build_document_prompt(question, doc_summary, max_chars=6000)

            # Route untrusted external Telegram documents strictly to isolated StandaloneBrain
            # (REMOTE_SAFE_BRAIN_TOOLS) — NEVER inject raw external document text into live agy PTY!
            llm_reply, llm_route = self._answer_prompt_with_llm(prompt, allow_agy=False)
            log_event(
                "telegram_document_analyzed",
                filename=safe_name,
                kind=doc_summary.kind or safe_ext.lstrip("."),
                route=llm_route,
            )
            if llm_reply is not None:
                return (in_label, llm_reply, llm_route)

            # Clean offline fallback if no LLM backend is configured
            preview = (doc_summary.text or "").strip()[:1200]
            return (
                in_label,
                f"Extracted '{safe_name}' ({doc_summary.kind or 'doc'}):\n{preview}",
                "local",
            )
        except Exception as exc:
            err = redact_secrets(str(exc))
            log_event("telegram_document_error", level="WARNING", error=err)
            return (in_label, f"Document '{safe_name}' process karne mein error aaya: {err}", "local")
        finally:
            if tmp_doc is not None:
                try:
                    tmp_doc.unlink(missing_ok=True)
                except OSError:
                    pass

    def _handle_voice_note_routed(
        self,
        file_id: str,
        *,
        chat_id: Optional[str | int] = None,
        _promoted_job_ids: Optional[list[int]] = None,
        _reply_markup_out: Optional[dict[str, Any]] = None,
    ) -> tuple[str, str, str]:
        """Download Telegram `.ogg`, decode via ffmpeg to 16 kHz PCM, transcribe, and process."""
        if self.api is None:
            return ("[Voice note]", "Telegram API client not initialized.", "local")
        if self.transcriber is None:
            return ("[Voice note]", "Voice note transcription engine abhi loaded nahi hai.", "local")

        tmp_ogg: Optional[Path] = None
        try:
            file_info = self.api.get_file(file_id)
            remote_path = str(file_info.get("file_path") or "").strip()
            if not remote_path:
                return ("[Voice note]", "Voice note download path nahi mila.", "local")

            fd, raw_tmp = tempfile.mkstemp(prefix="perla_tg_in_", suffix=".ogg")
            os.close(fd)
            tmp_ogg = Path(raw_tmp)

            self.api.download_file(remote_path, tmp_ogg)
            pcm = self._ogg_decoder(tmp_ogg)
            if pcm is None or pcm.size == 0:
                return ("[Voice note]", "Voice note decode nahi ho paya (ffmpeg check karo).", "local")

            transcript = (self.transcriber(pcm) or "").strip()
            if not transcript:
                return ("[Voice note]", "Voice note mein clear speech samajh nahi aayi.", "local")

            log_event("telegram_voice_transcribed", chars=len(transcript))
            reply, route = self._handle_text_with_async_support(
                transcript,
                chat_id=chat_id,
                _promoted_job_ids=_promoted_job_ids,
                _reply_markup_out=_reply_markup_out,
            )
            return (transcript, reply, route)
        except Exception as exc:
            err = redact_secrets(str(exc))
            log_event("telegram_voice_error", level="WARNING", error=err)
            return ("[Voice note]", f"Voice note process karne mein error aaya: {err}", "local")
        finally:
            if tmp_ogg is not None:
                try:
                    tmp_ogg.unlink(missing_ok=True)
                except OSError:
                    pass

    def _handle_voice_note(self, file_id: str) -> str:
        """Download Telegram `.ogg`, decode via ffmpeg to 16 kHz PCM, transcribe, and process."""
        _transcript, reply, _route = self._handle_voice_note_routed(file_id)
        return reply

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
        if self.api is not None and hasattr(self.api, "set_my_commands"):
            try:
                self.api.set_my_commands(list(BOT_COMMANDS))
            except Exception as exc:
                logger.debug("Telegram setMyCommands skipped: %s", redact_secrets(str(exc)))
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
            maybe_unload = getattr(self.transcriber, "maybe_unload_if_idle", None)
            if callable(maybe_unload):
                try:
                    maybe_unload()
                except Exception:
                    pass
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
        """Stop the background long-polling daemon thread, async jobs, and Brain/MCP resources cleanly."""
        self._stop_event.set()
        self.travel_mode.shutdown()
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
        if hasattr(self, "job_manager") and self.job_manager is not None:
            try:
                self.job_manager.stop(timeout=timeout)
            except Exception:
                pass
        with self._lock:
            cb_threads = list(self._callback_threads)
            self._callback_threads.clear()
        for cbt in cb_threads:
            if cbt.is_alive() and cbt is not threading.current_thread():
                cbt.join(timeout=min(1.0, max(0.1, float(timeout))))
        if (
            self._owns_session_watcher
            and self.session_watcher is not None
            and hasattr(self.session_watcher, "stop")
        ):
            try:
                self.session_watcher.stop()
            except Exception:
                pass
        if self._owns_brain and self.brain is not None and hasattr(self.brain, "close"):
            try:
                self.brain.close()
            except Exception:
                pass
        unload_stt = getattr(self.transcriber, "unload_models", None)
        if callable(unload_stt):
            try:
                unload_stt()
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
                        mlx_cache_limit_mb=config.stt.mlx_cache_limit_mb,
                    )
                state["engine"] = engine
        return engine.transcribe(audio_f32, sample_rate=16000, fast_wake=False)

    def _maybe_unload_if_idle(now: Optional[float] = None) -> bool:
        with init_lock:
            engine = state["engine"]
        if engine is not None and hasattr(engine, "maybe_unload_if_idle"):
            return bool(engine.maybe_unload_if_idle(now=now))
        return False

    def _unload_models() -> bool:
        with init_lock:
            engine = state["engine"]
        if engine is not None and hasattr(engine, "unload_models"):
            return bool(engine.unload_models())
        return False

    _transcribe.maybe_unload_if_idle = _maybe_unload_if_idle  # type: ignore[attr-defined]
    _transcribe.unload_models = _unload_models  # type: ignore[attr-defined]
    return _transcribe


def build_bridge_from_config(
    config: PerlaConfig,
    *,
    memory: Optional[PersonalMemoryManager] = None,
    notes_timers: Optional[NotesAndTimersManager] = None,
    clipboard_memory: Optional[ClipboardMemoryManager] = None,
    github_watchdog: Optional[GitHubWatchdog] = None,
    plugins: Optional[PluginManager] = None,
    brain: Optional[StandaloneBrain] = None,
    vision: Optional[VisionClient] = None,
    automations: Optional[PersonalAutomationManager] = None,
    session_watcher: Optional[Any] = None,
    rag_index: Optional[Any] = None,
    shell_watcher: Optional[Any] = None,
    vault_dir: Optional[str | Path] = None,
    transcriber: Optional[Callable[[np.ndarray], str]] = None,
    agy_responder: Optional[Callable[..., tuple[bool, str]]] = None,
    chat_log_path: Optional[str | Path] = None,
    allow_headless_agy: bool = True,
    mentor_manager: Optional[Any] = None,
    vault_sync: Optional[Any] = None,
    quiz_session: Optional[Any] = None,
    worker_pool: Optional[Any] = None,
    persona_manager: Optional[Any] = None,
    on_persona_change: Optional[Callable[[Any], None]] = None,
) -> TelegramBridge:
    """Create a configured `TelegramBridge` wired to agy (with free Brain fallback), Vision, Automations, and File Delivery."""
    mem = memory or PersonalMemoryManager()
    nt = notes_timers or NotesAndTimersManager()
    owns_brain = brain is None
    eff_shell_watcher = shell_watcher
    if eff_shell_watcher is None and getattr(config, "shell_hook", None) is not None and config.shell_hook.enabled:
        eff_shell_watcher = ShellEventWatcher(
            config.shell_hook.events_path,
            max_events=config.shell_hook.max_events,
        )
    eff_vault_dir = vault_dir if vault_dir is not None else config.memory.vault_dir
    eff_mentor = mentor_manager
    if eff_mentor is None and getattr(config, "mentor", None) is not None and config.mentor.enabled:
        from perla.mentor import MentorManager

        eff_mentor = MentorManager(
            db_path=config.mentor.db_path,
            desired_retention=config.mentor.desired_retention,
            experience_years=config.mentor.experience_years,
        )
    eff_vault_sync = vault_sync
    if eff_vault_sync is None and eff_mentor is not None:
        from perla.mentor import MentorVaultSync

        eff_vault_sync = MentorVaultSync(eff_mentor, vault_dir=eff_vault_dir)
    if brain is None:
        safe_tools = BrainToolRegistry(
            memory=mem,
            notes_timers=nt,
            default_city=config.weather.default_city,
            brain_config=config.brain,
            shell_watcher=eff_shell_watcher,
            mentor=eff_mentor,
            worker_pool=worker_pool,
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
            mentor=eff_mentor,
        )
    else:
        br = brain
    tg_cfg = config.bridge.telegram
    eff_transcriber = transcriber if transcriber is not None else _build_lazy_stt_transcriber(config)

    # Combine explicit Telegram send_file_allowed_dirs with configured rag.folders
    combined_allowed: list[str | Path] = list(tg_cfg.send_file_allowed_dirs or [])
    for rf in config.rag.folders or []:
        if rf and rf not in combined_allowed:
            combined_allowed.append(rf)

    eff_agy_responder = agy_responder
    if eff_agy_responder is None and tg_cfg.route_to_agy and allow_headless_agy:
        agy_spec = config.gateway.backends.get("agy") or {}
        agy_binary = str(agy_spec.get("binary") or "agy")
        agy_extra = list(agy_spec.get("extra_args") or [])
        if _resolve_agy_binary(agy_binary) is not None:

            def _headless_agy(
                prompt: str,
                timeout: float = tg_cfg.agy_timeout_seconds,
                cancel_event: Optional[threading.Event] = None,
            ) -> tuple[bool, str]:
                return run_agy_headless_query(
                    prompt,
                    timeout=timeout,
                    binary=agy_binary,
                    extra_args=agy_extra,
                    cancel_event=cancel_event,
                )

            eff_agy_responder = _headless_agy

    eff_personas = persona_manager
    if eff_personas is None:
        eff_personas = VoicePersonaManager(
            personas_path=config.tts.personas_path,
            state_path=Path(config.tts.personas_path).expanduser().parent / "persona_state.json",
            voices_dir=config.tts.voices_dir,
            default_persona=config.tts.default_persona,
        )

    init_edge_voice = config.tts.edge_voice
    init_edge_rate = config.tts.edge_rate
    if eff_personas is not None and getattr(eff_personas, "active_name", "perla") != "perla":
        active_persona = getattr(eff_personas, "active", None)
        if active_persona is not None:
            init_edge_voice = getattr(active_persona, "edge_voice", None) or init_edge_voice
            init_edge_rate = getattr(active_persona, "rate", None) or init_edge_rate

    return TelegramBridge(
        secrets_path=config.brain.secrets_file,
        memory=mem,
        notes_timers=nt,
        clipboard_memory=clipboard_memory,
        github_watchdog=github_watchdog
        or GitHubWatchdog(
            enabled=config.github_watchdog.enabled,
            repos=config.github_watchdog.repos,
            secrets_path=config.brain.secrets_file,
        ),
        plugins=plugins,
        brain=br,
        brain_config=config.brain,
        vision=vision or VisionClient(config=config.brain),
        automations=automations or PersonalAutomationManager(),
        session_watcher=session_watcher,
        rag_index=rag_index,
        allowed_send_dirs=combined_allowed,
        max_outbound_file_mb=tg_cfg.max_outbound_file_mb,
        agy_responder=eff_agy_responder,
        route_to_agy=tg_cfg.route_to_agy,
        agy_timeout_seconds=tg_cfg.agy_timeout_seconds,
        chat_log_path=chat_log_path,
        transcriber=eff_transcriber,
        voice_replies=tg_cfg.voice_replies,
        edge_voice=init_edge_voice,
        edge_rate=init_edge_rate,
        default_city=config.weather.default_city,
        poll_timeout=tg_cfg.poll_timeout,
        vault_dir=eff_vault_dir,
        inline_controls=tg_cfg.inline_controls,
        approval_timeout_seconds=float(tg_cfg.approval_timeout_seconds),
        mentor_manager=eff_mentor,
        vault_sync=eff_vault_sync,
        quiz_session=quiz_session,
        worker_pool=worker_pool,
        persona_manager=eff_personas,
        on_persona_change=on_persona_change,
        laptop_control=tg_cfg.laptop_control,
        travel_min_battery=tg_cfg.travel_min_battery,
        travel_quit_apps=list(tg_cfg.travel_quit_apps or []),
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
        default=None,
        help="Path to config.yaml (auto-resolved if omitted)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).expanduser() if args.config else resolve_default_config_path()
    cfg = load_config(str(cfg_path))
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
