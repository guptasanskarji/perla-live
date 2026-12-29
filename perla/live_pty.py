"""
perla-live: True two-way live PTY wrapper around real interactive `agy` (or `claude`) TUI.

- Renders the 100% REAL interactive `agy` terminal UI in your window (keyboard works normally).
- Listens hands-free in background for "Hey Perla" (~1% idle CPU) + Silero VAD + macOS Floating HUD.
- Supports Gemini-Live style barge-in (speak anytime to interrupt Perla mid-sentence).
- Hot-reloads `config.yaml` live (change voice, speed, thresholds, or wake word without restarting).
- Watches `transcript.jsonl` in real time and speaks every `agy` reply aloud!
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import json
import logging
import math
import os
import queue
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

if sys.platform != "win32":
    import fcntl
    import pty
    import termios
    import tty
else:
    fcntl = None  # type: ignore[assignment]
    pty = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

import numpy as np

from perla.actions import (
    BrowserActionGuard,
    BrowserConfirmationGate,
    GitHubWatchdog,
    InstantCommandEngine,
    RoutineManager,
    SafetyGate,
    fetch_upcoming_google_calendar_events,
    format_calendar_events_speech,
    is_calendar_query,
    is_diagnostics_request,
    run_voice_diagnostics,
)
from perla.actions.gmail_imap import GmailIMAPClient, is_gmail_inbox_query
from perla.actions.shell_hook import ShellEventWatcher
from perla.audio.barge_in import AdaptiveBargeInDetector, BargeInSettings
from perla.audio.capture import AudioCapture
from perla.audio.cues import AudioCues
from perla.audio.playback import AudioPlayback
from perla.audio.vad import SileroVAD
from perla.audio.voiceprint import VoiceprintRegistry, resolve_voiceprints_dir
from perla.audio.wake_word import StreamingWakeWordDetector
from perla.brain import (
    FastAgyVoiceBrain,
    FastVoiceResult,
    StandaloneBrain,
    classify_voice_turn_route,
    is_standalone_backend,
)
from perla.brain.fast_agy_voice import DEFAULT_FAST_MODEL, _resolve_agy_binary
from perla.brain.providers import load_secrets_env, resolve_provider_chain
from perla.brain.smart_router import SavingsTelemetry
from perla.brain.streaming_client import OpenAICompatStreamingClient
from perla.brain.tools import BrainToolRegistry
from perla.bridge import (
    TelegramBridge,
    build_bridge_from_config,
    is_agy_failure_response,
    resolve_telegram_credentials,
)
from perla.bridge.telegram import run_agy_headless_query
from perla.config import (
    PerlaConfig,
    load_config,
    resolve_base_dir,
    resolve_default_config_path,
)
from perla.dictation import (
    DictationController,
    DictationFormatter,
    PersonalDictionary,
    TextInjector,
    is_undo_dictation_command,
)
from perla.gateway.claude_watcher import (
    ClaudeTranscriptWatcher,
    extract_claude_user_prompt,
    is_claude_turn_end,
    snapshot_claude_session_files,
)
from perla.gateway.multi_cli import MultiCLIGateway
from perla.gateway.session_watcher import MultiSessionManager, _run_subprocess_cancellable
from perla.meetings import MeetingCopilot
from perla.memory import ClipboardMemoryManager, PersonalMemoryManager
from perla.mentor import (
    MentorEvalStreamFilter,
    MentorManager,
    MentorVaultSync,
    TelegramQuizSession,
    WorkFrictionWatcher,
    parse_and_strip_mentor_eval,
)
from perla.orchestrator import (
    OrchestratorCommandHandler,
    OrchestratorNotifier,
    OrchestratorRouter,
    OrchestratorTask,
    RouteDecision,
    WorkerPool,
)
from perla.plugins import PluginManager
from perla.plugins.skill_importer import SkillRegistry
from perla.proactive import SPEAK as PROACTIVE_SPEAK
from perla.proactive import SUPPRESS as PROACTIVE_SUPPRESS
from perla.proactive import (
    LocalEventTriggerBus,
    PersonalAutomationManager,
    ProactiveNotification,
    ProactiveScheduler,
    TriggerAlert,
    build_shell_alert_card,
    evaluate_proactive_gate,
    fetch_important_gmail_summary,
    is_dnd_active,
    register_terminal_callbacks,
)
from perla.proactive.focus_guardian import FocusGuardian
from perla.rag import (
    SecondBrainIndex,
    SecondBrainWatcher,
    format_citations,
    format_rag_speech,
    parse_rag_voice_command,
)
from perla.rag.connectors import LocalConnectorManager, effective_rag_folders
from perla.stt.apple_speech import AppleSpeechSTTEngine
from perla.stt.endpointing import compute_adaptive_silence_timeout
from perla.stt.smart_turn import SmartTurnDetector
from perla.stt.whisper_mlx import WhisperMLXEngine
from perla.tts.backchannels import (
    BackchannelBank,
    BackchannelTimer,
    classify_backchannel_intent,
)
from perla.tts.chatterbox_tts import ChatterboxTTSEngine
from perla.tts.edge_tts_engine import EdgeTTSEngine
from perla.tts.kokoro_tts import KokoroTTSEngine
from perla.tts.macos_fallback import MacOSFallbackTTS
from perla.tts.personas import (
    VoicePersona,
    VoicePersonaManager,
    parse_persona_command,
    validate_voice_ref_path,
)
from perla.tts.qwen3_tts import Qwen3TTSEngine
from perla.tts.sarvam_tts import SarvamFallbackError, SarvamTTSEngine
from perla.tts.sherpa_tts import SherpaOfflineTTSEngine
from perla.tts.text_cleaner import (
    classify_speech_prosody,
    clean_for_speech,
    condense_for_speech,
    split_sentences,
)
from perla.ui import (
    GuidedTeachingRunner,
    PerlaHUD,
    SelfHealingAnchorTracker,
    UIElementCandidate,
    UniversalLessonPlan,
    check_explicit_teaching_privacy,
    discover_live_ui_elements,
    is_visual_teaching_request,
    plan_universal_lesson,
)
from perla.utils.context import (
    build_context_prompt,
    detect_context_kind,
    gather_context,
    get_active_browser_tab,
    get_frontmost_app,
    get_frontmost_window_title,
    read_clipboard,
)
from perla.utils.latency import LatencyProfiler
from perla.utils.logging_manager import (
    LogMaintainer,
    init_logging,
    log_event,
    redact_secrets,
    shutdown_logging,
)
from perla.utils.modes import VOICE_MODES, VoiceModeManager, parse_mode_command
from perla.utils.notes_timers import NotesAndTimersManager
from perla.utils.screen import build_screen_prompt, capture_screen, is_screen_request
from perla.utils.subprocess_utils import reap_popen_async, win_no_window_kwargs
from perla.vision import (
    LowTokenContext,
    LowTokenScreenWatcher,
    VisionClient,
    build_document_prompt,
    capture_vision_image,
    check_active_screen_privacy,
    find_active_document_path,
    read_local_document,
)
from perla.wake.phrase_detector import match_wake_phrase
from perla.web.dashboard import DashboardServer

logger = logging.getLogger("perla_live")

_CONNECTORS_SYNC_RE = re.compile(
    r"^(?:(?:hey\s+)?perla[,\s]+)?(?:please\s+)?"
    r"(?:"
    r"(?:sync|refresh|update)\s+(?:(?:my|local|all)\s+)?(?:(?:notes?\s+)?connectors?|apple\s+notes|obsidian(?:\s+vaults?)?)"
    r"|(?:(?:my|local|all)\s+)?(?:(?:notes?\s+)?connectors?|apple\s+notes|obsidian(?:\s+vaults?)?)\s+(?:sync|refresh|update)\s*(?:karo|kar\s+do|kardo)?"
    r")\s*[.!?]*$",
    re.IGNORECASE,
)


_WAKE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi|yo|a)\s+)?(?:perla|pearla|parla|purla|paula|perler|pearl|pela)\b[\s,.:!?-]+",
    re.IGNORECASE,
)
_WHO_AM_I_HINDI_RE = re.compile(
    r"^(?:main|mein|mai)\s+(?:kaun|kon|korn|khan|kaun\s+sa)\s+(?:hoon|hu|ho)$"
    r"|^(?:kaun|kon)\s+bol\s+raha\s+hai$",
    re.IGNORECASE,
)


def _normalize_quick_phrase(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    cleaned = _WAKE_PREFIX_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"[?!.,।]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_connectors_sync_command(text: str) -> bool:
    return bool(_CONNECTORS_SYNC_RE.match((text or "").strip()))


def _set_pty_winsize(fd: int, rows: int, cols: int) -> None:
    if sys.platform == "win32" or fcntl is None or termios is None:
        return
    try:
        winsize = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)
    except OSError:
        pass


def _get_tty_winsize() -> tuple[int, int]:
    if sys.platform == "win32" or fcntl is None or termios is None:
        size = shutil.get_terminal_size((120, 32))
        return max(1, size.lines), max(1, size.columns)
    try:
        data = fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\x00" * 8)
        rows, cols, _, _ = struct.unpack("HHHH", data)
        if rows > 0 and cols > 0:
            return rows, cols
    except OSError:
        pass
    return 32, 120


def _extract_agy_conversation_id(config: PerlaConfig) -> Optional[str]:
    """Read pinned `agy` conversation ID from `config.yaml` or `PERLA_AGY_CONVERSATION` (env / `~/.perla/secrets.env`)."""
    agy_cfg = config.gateway.backends.get("agy") or {}
    extra = list(agy_cfg.get("extra_args") or [])
    for i, arg in enumerate(extra):
        if arg in ("--conversation", "-r", "--resume") and i + 1 < len(extra):
            val = str(extra[i + 1]).strip()
            if val:
                return val
    env_val = (os.environ.get("PERLA_AGY_CONVERSATION") or "").strip()
    if env_val:
        return env_val
    try:
        sec_val = (load_secrets_env().get("PERLA_AGY_CONVERSATION") or "").strip()
        if sec_val:
            return sec_val
    except Exception:
        pass
    return None


def _strip_agy_conversation_args(extra_args: list[Any]) -> list[str]:
    """Strip live conversation flags (`--conversation`, `-r`, `--resume`) from agy `extra_args`."""
    cleaned: list[str] = []
    args = [str(a) for a in (extra_args or [])]
    i = 0
    while i < len(args):
        tok = args[i].strip()
        if tok in ("--conversation", "-r", "--resume"):
            if i + 1 < len(args) and not args[i + 1].strip().startswith("-"):
                i += 2
            else:
                i += 1
            continue
        if tok.startswith(("--conversation=", "--resume=", "-r=")):
            i += 1
            continue
        cleaned.append(args[i])
        i += 1
    return cleaned


def _discover_latest_agy_transcript(since_epoch: float = 0.0) -> Optional[Path]:
    """Find the most recently modified `agy` transcript.jsonl created/updated after `since_epoch`."""
    brain_dir = Path.home() / ".gemini/antigravity-cli/brain"
    if not brain_dir.is_dir():
        return None
    best_path: Optional[Path] = None
    best_mtime = since_epoch
    try:
        for child in brain_dir.iterdir():
            cand = child / ".system_generated/logs/transcript.jsonl"
            try:
                if cand.is_file():
                    mtime = cand.stat().st_mtime
                    if mtime >= best_mtime:
                        best_mtime = mtime
                        best_path = cand
            except OSError:
                continue
    except OSError:
        return None
    return best_path


def _claude_resume_session_id(config: PerlaConfig) -> Optional[str]:
    """Return the `--resume <id>` / `-r <id>` session pinned in the claude backend's extra_args."""
    extra = list((config.gateway.backends.get("claude") or {}).get("extra_args") or [])
    for i, arg in enumerate(extra):
        if arg in ("--resume", "-r") and i + 1 < len(extra):
            return str(extra[i + 1]).strip() or None
        if isinstance(arg, str) and arg.startswith("--resume="):
            return arg.split("=", 1)[1].strip() or None
    return None


def _claude_uses_continue(config: PerlaConfig) -> bool:
    """Return True if the claude backend is configured with `--continue` / `-c`."""
    extra = list((config.gateway.backends.get("claude") or {}).get("extra_args") or [])
    return any(arg in ("--continue", "-c") for arg in extra)


def _build_interactive_cmd(config: PerlaConfig, backend: str) -> list[str]:
    """Build the interactive CLI command to run inside the live PTY."""
    spec = config.gateway.backends.get(backend) or {}
    binary = spec.get("binary") or backend
    bin_path = shutil.which(binary) or os.path.expanduser(f"~/.local/bin/{binary}")

    if backend == "agy":
        cmd = [bin_path]
        extra = list(spec.get("extra_args") or [])
        has_conv = any(a in ("--conversation", "-r", "--resume") for a in extra)
        # Pass conversation, model, mode — omit print-only flags like --disable-slash-commands
        skip_next = False
        for arg in extra:
            if skip_next:
                skip_next = False
                continue
            if arg in ("--disable-slash-commands", "--print", "-p"):
                continue
            if arg in ("--input-format", "--output-format"):
                skip_next = True
                continue
            cmd.append(arg)
        if not has_conv:
            conv_id = _extract_agy_conversation_id(config)
            if conv_id:
                cmd.extend(["--conversation", conv_id])
        return cmd

    if backend == "claude":
        return [bin_path, *list(spec.get("extra_args") or [])]

    return [bin_path, *list(spec.get("extra_args") or [])]


_STT_SECRETS_ENV_KEYS: tuple[str, ...] = (
    "PERLA_STT_ENGINE",
    "PERLA_STT_MODEL",
)

_TTS_SECRETS_ENV_KEYS: tuple[str, ...] = (
    "PERLA_TTS_ENGINE",
    "PERLA_QWEN3_MODEL",
    "PERLA_QWEN3_VOICE",
    "PERLA_QWEN3_DUAL_SCRIPT_HINGLISH",
    "PERLA_QWEN3_STREAMING_INTERVAL",
)

_WAKE_SECRETS_ENV_KEYS: tuple[str, ...] = (
    "PERLA_VOICEPRINT_ENABLED",
    "PERLA_VOICEPRINT_THRESHOLD",
)

_VOICE_SECRETS_ENV_KEYS: tuple[str, ...] = (
    *_STT_SECRETS_ENV_KEYS,
    *_TTS_SECRETS_ENV_KEYS,
    *_WAKE_SECRETS_ENV_KEYS,
)


def _load_voice_overrides_from_secrets_env(
    secrets_path: Optional[str | Path] = None,
) -> None:
    """Seed `PERLA_STT_*` / `PERLA_TTS_*` / `PERLA_QWEN3_*` / `PERLA_VOICEPRINT_*` from `secrets.env` via `setdefault`.

    Explicit shell environment variables always take precedence over `secrets.env`.
    """
    try:
        secrets = load_secrets_env(secrets_path)
    except Exception:
        return
    for key in _VOICE_SECRETS_ENV_KEYS:
        val = (secrets.get(key) or "").strip()
        if val:
            os.environ.setdefault(key, val)


# Backwards-compatible alias kept for callers/tests importing the original helper name.
_load_tts_overrides_from_secrets_env = _load_voice_overrides_from_secrets_env


def _tts_signature(config: PerlaConfig) -> tuple:
    """Comparable tuple of TTS fields to detect when TTS engine needs live rebuild."""
    t = config.tts
    return (
        t.engine.lower(),
        t.edge_voice,
        t.edge_rate,
        t.dynamic_prosody,
        t.sarvam_model,
        t.sarvam_speaker,
        t.sarvam_language,
        t.chatterbox_model,
        t.chatterbox_ref_audio,
        t.chatterbox_lang_code,
        t.chatterbox_exaggeration,
        t.chatterbox_idle_unload_seconds,
        t.voice,
        t.speed,
        t.lang,
        t.qwen3_model,
        t.qwen3_voice,
        t.qwen3_instruct,
        t.qwen3_lang,
        t.qwen3_idle_unload_seconds,
        t.qwen3_streaming_interval,
        t.qwen3_dual_script_hinglish,
        t.qwen3_temperature,
        t.qwen3_top_p,
        t.qwen3_repetition_penalty,
        t.offline_model_dir,
        t.offline_tts_speaker,
        t.pty_backchannels,
    )


def _resolve_tts_voice_key(config: PerlaConfig) -> str:
    """Return a stable cache key for `BackchannelBank` based on active TTS voice settings."""
    eng = (config.tts.engine or "edge").strip().lower()
    if eng == "edge":
        return config.tts.edge_voice
    if eng == "sarvam":
        return f"sarvam:{config.tts.sarvam_model}:{config.tts.sarvam_speaker}"
    if eng == "chatterbox":
        return f"chatterbox:{config.tts.chatterbox_lang_code}:{config.tts.chatterbox_ref_audio or 'default'}"
    if eng == "qwen3":
        return f"qwen3:{config.tts.qwen3_voice or config.tts.qwen3_model}"
    if eng in ("sherpa", "sherpa-offline", "sherpa_offline"):
        return f"sherpa:{config.tts.offline_tts_speaker or 'default'}"
    return config.tts.voice


_ECHO_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_USER_SHORT_REPLIES = {
    "yes",
    "no",
    "ok",
    "okay",
    "haan",
    "nahi",
    "stop",
    "ruko",
    "commit",
    "go ahead",
    "continue",
    "done",
    "sure",
    "confirm",
    "confirmed",
    "cancel",
    "cancelled",
    "approve",
    "approved",
    "abort",
    "deny",
}


STARTUP_READY_MESSAGE = "Ab main ready hu aapki help ke liye"

_PTY_FIRST_TURN_GROUNDING_PREFIX = (
    "[Perla Assistant: Act as Perla, the user's personal voice assistant. "
    "Help directly with the user's request in warm Roman-Hinglish (or English if they speak English). "
    "Do NOT offer to upgrade, edit, or modify Perla unless the user explicitly asks to upgrade Perla.] "
)


_TOUR_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_ACTIVE_TOUR_MAX_AGE_SECONDS: float = 600.0
_ACTIVE_TOUR_MAX_CHARS: int = 260
_MENTOR_HANDOFF_MAX_AGE_SECONDS: float = 86400.0
_MENTOR_HANDOFF_MAX_CHARS: int = 280

_TOUR_DOUBT_RESUME_REJECT_RE = re.compile(
    r"[?？]|\b(?:"
    r"par|lekin|magar|but|however|except|kya|kyun|kyon|kaise|why|what|how|where|when|explain|batao|samjhao"
    r"|not|don['’]?t|dont|nahi|nahin|mat|wait|ruko|hold|stop|before|pehle"
    r")\b",
    re.IGNORECASE,
)
_TOUR_DOUBT_RESUME_PHRASE_RE = re.compile(
    r"\b(?:"
    r"clear\s+hai"
    r"|haan\s+clear"
    r"|haan\s+aage\s+badh(?:o|ein|en)"
    r"|aage\s+badh(?:o|ein|en)"
    r"|resume(?:\s+(?:the\s+)?lesson)?"
    r"|continue(?:\s+(?:the\s+)?lesson)?"
    r"|next\s+step"
    r"|samajh\s+aa\s+gaya"
    r")\b",
    re.IGNORECASE,
)
_DEICTIC_VISUAL_DOUBT_RE = re.compile(
    r"\b(?:"
    r"this|that|here|highlighted|highlight"
    r"|yeh|ye|yaha|yahan|yahaan|isko|iska|iske|isme|ismein"
    r"|is\s+(?:box|chart|graph|number|line|part|section|cell|value|metric|code|column|row)"
    r"|chart|graph|candlestick|diagram|plot|box|table|figure|curve|spike|dip"
    r")\b",
    re.IGNORECASE,
)


def _is_tour_doubt_resume_phrase(text: str) -> bool:
    """Return True for crisp short Roman-Hinglish/English resume intents (<= 6 words, no follow-up question)."""
    raw = (text or "").strip()
    if not raw or len(raw.split()) > 6:
        return False
    if _TOUR_DOUBT_RESUME_REJECT_RE.search(raw):
        return False
    cleaned = re.sub(r"[,.;:!]+", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return bool(_TOUR_DOUBT_RESUME_PHRASE_RE.search(cleaned))


def _is_deictic_visual_doubt(text: str) -> bool:
    """Return True when a user doubt points at an on-screen visual/highlighted element."""
    raw = (text or "").strip()
    if not raw:
        return False
    return bool(_DEICTIC_VISUAL_DOUBT_RE.search(raw))


def _sanitize_tour_text(value: Any) -> str:
    """Collapse newlines/control chars/whitespace into single spaces for safe PTY injection."""
    if value is None:
        return ""
    cleaned = _TOUR_CTRL_CHAR_RE.sub(" ", str(value))
    return re.sub(r"\s+", " ", cleaned).strip()


def _build_active_tour_context_prefix(
    context_path: Optional[Path] = None,
    *,
    now: Optional[float] = None,
    max_age_seconds: float = _ACTIVE_TOUR_MAX_AGE_SECONDS,
    max_chars: int = _ACTIVE_TOUR_MAX_CHARS,
) -> str:
    """Read `~/.perla/active_tour_context.json` and format a compact 1-line guided-lesson prefix.

    Returns ``""`` when the file is missing, unreadable, invalid JSON, inactive, or stale (>600s).
    """
    path = (
        Path(context_path)
        if context_path is not None
        else (Path.home() / ".perla" / "active_tour_context.json")
    )
    try:
        if not path.is_file():
            return ""
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return ""
    if not isinstance(data, dict) or data.get("active") is not True:
        return ""

    updated_raw = data.get("updated_at")
    if isinstance(updated_raw, bool) or not isinstance(updated_raw, (int, float)):
        return ""
    updated_at = float(updated_raw)
    if not math.isfinite(updated_at) or updated_at <= 0.0:
        return ""
    cur_ts = time.time() if now is None else float(now)
    if (cur_ts - updated_at) > max(0.0, float(max_age_seconds)) or (
        updated_at - cur_ts
    ) > 60.0:
        return ""

    step_idx_raw = data.get("step_index")
    total_raw = data.get("total_steps")
    step_part = ""
    if (
        not isinstance(step_idx_raw, bool)
        and isinstance(step_idx_raw, int)
        and step_idx_raw >= 0
    ):
        step_num = step_idx_raw + 1
        if (
            not isinstance(total_raw, bool)
            and isinstance(total_raw, int)
            and total_raw >= 1
        ):
            step_part = f"Step {step_num}/{total_raw}"
        else:
            step_part = f"Step {step_num}"

    badge = _sanitize_tour_text(data.get("badge"))
    label = _sanitize_tour_text(data.get("label"))
    parts = [p for p in (step_part, badge, label) if p]
    if not parts:
        return ""

    head = "[Guided Lesson Context: "
    tail = "]"
    body = " | ".join(parts)
    limit = int(max_chars)
    if limit <= len(head) + len(tail):
        return ""
    max_body = limit - len(head) - len(tail)
    if len(body) > max_body:
        if max_body == 1:
            body = body[:1]
        else:
            body = body[: max_body - 1].rstrip() + "…"
    else:
        extras: list[str] = []
        beat_idx_raw = data.get("beat_index")
        if (
            not isinstance(beat_idx_raw, bool)
            and isinstance(beat_idx_raw, int)
            and beat_idx_raw >= 0
        ):
            extras.append(f"Beat {beat_idx_raw + 1}")
        concept_id = _sanitize_tour_text(data.get("concept_id"))
        if concept_id:
            extras.append(f"Concept: {concept_id}")
        for extra in extras:
            candidate = f"{body} | {extra}"
            if len(candidate) <= max_body:
                body = candidate
    return f"{head}{body}{tail}"


def _is_external_guided_tour_active(
    context_path: Optional[Path] = None,
    *,
    now: Optional[float] = None,
    current_pid: Optional[int] = None,
    max_age_seconds: float = 120.0,
) -> bool:
    """Return True when a separate live `guided_tour` CLI process is actively narrating.

    Defensive against missing/corrupt JSON, paused/doubt states, stale or far-future timestamps,
    same-process tours, and crashed external processes (POSIX `os.kill(pid, 0)` liveness check).
    """
    path = (
        Path(context_path)
        if context_path is not None
        else (Path.home() / ".perla" / "active_tour_context.json")
    )
    try:
        if not path.is_file():
            return False
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return False

    if not isinstance(data, dict):
        return False
    if data.get("active") is not True:
        return False
    if data.get("paused") is True or data.get("doubt_mode") is True:
        return False

    updated_raw = data.get("updated_at")
    if isinstance(updated_raw, bool) or not isinstance(updated_raw, (int, float)):
        return False
    updated_at = float(updated_raw)
    if not math.isfinite(updated_at) or updated_at <= 0.0:
        return False
    cur_ts = time.time() if now is None else float(now)
    age = cur_ts - updated_at
    if age > max(0.0, float(max_age_seconds)) or (updated_at - cur_ts) > 60.0:
        return False

    pid_raw = data.get("pid")
    if isinstance(pid_raw, bool) or not isinstance(pid_raw, int) or pid_raw <= 0:
        return False
    my_pid = os.getpid() if current_pid is None else int(current_pid)
    if pid_raw == my_pid:
        return False

    if os.name == "posix":
        try:
            os.kill(pid_raw, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        except OSError:
            return False
    return True


def _build_mentor_handoff_prefix(
    handoff_path: Optional[Path] = None,
    *,
    now: Optional[float] = None,
    max_age_seconds: float = _MENTOR_HANDOFF_MAX_AGE_SECONDS,
    max_chars: int = _MENTOR_HANDOFF_MAX_CHARS,
) -> str:
    """Read fresh `~/.perla/mentor_session_handoff.md` and format a compact single-line Study/Drill recap.

    Returns ``""`` when the file is missing, unreadable, empty, or stale (>24h by default).
    """
    path = (
        Path(handoff_path)
        if handoff_path is not None
        else (Path.home() / ".perla" / "mentor_session_handoff.md")
    )
    try:
        if not path.is_file():
            return ""
        mtime = float(path.stat().st_mtime)
        if not math.isfinite(mtime) or mtime <= 0.0:
            return ""
        cur_ts = time.time() if now is None else float(now)
        if (cur_ts - mtime) > max(0.0, float(max_age_seconds)) or (mtime - cur_ts) > 60.0:
            return ""
        raw = path.read_text(encoding="utf-8")
    except (OSError, ValueError, TypeError, UnicodeDecodeError):
        return ""

    if not raw or not raw.strip():
        return ""

    segments: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        stripped = re.sub(r"^[#\-*•]+\s*", "", stripped)
        stripped = stripped.replace("**", "")
        cleaned = _sanitize_tour_text(stripped)
        if cleaned:
            segments.append(cleaned)
    if not segments:
        return ""

    head = "[Recent Study Recap: "
    tail = "]"
    limit = int(max_chars)
    if limit <= len(head) + len(tail):
        return ""
    max_body = limit - len(head) - len(tail)
    body = " | ".join(segments)
    if len(body) > max_body:
        if max_body == 1:
            body = body[:1]
        else:
            body = body[: max_body - 1].rstrip() + "…"
    return f"{head}{body}{tail}"


def _sanitize_pty_prompt(text: str) -> str:
    """Collapse to a clean single line and strip leading '!' so agy never executes it as zsh."""
    clean = " ".join((text or "").strip().splitlines()).strip()
    return clean.lstrip("!¡.,;:- \t").strip()


def build_pty_first_turn_grounding(user_text: str) -> str:
    """Prepend a concise single-line Perla personal-assistant grounding tag to the first PTY turn."""
    clean = _sanitize_pty_prompt(user_text)
    if not clean:
        return ""
    if clean.startswith("[Perla Assistant:"):
        return clean
    return f"{_PTY_FIRST_TURN_GROUNDING_PREFIX}{clean}"


_MAX_TURN_SENT_AGE_SECONDS: float = 180.0
_SUPERSEDE_WINDOW_SECONDS: float = 20.0
_INFLIGHT_MIN_SILENCE_SECONDS: float = 1.8
_MAX_CONSECUTIVE_SUPERSEDES: int = 3

_INFLIGHT_CANCEL_PHRASES: frozenset[str] = frozenset(
    {
        "cancel",
        "cancel that",
        "cancel it",
        "abort",
        "never mind",
        "nevermind",
        "forget it",
        "stop",
        "stop it",
        "stop that",
        "sleep",
        "chodo",
        "chhodo",
        "rehne do",
        "mat karo",
    }
)

_SUPERSEDE_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "yeah",
        "yea",
        "yep",
        "yes",
        "yup",
        "no",
        "nah",
        "nope",
        "hey",
        "hi",
        "hello",
        "yo",
        "uh",
        "uhh",
        "um",
        "umm",
        "hm",
        "hmm",
        "hmmm",
        "mhm",
        "mm",
        "mmm",
        "ah",
        "ahh",
        "oh",
        "ohh",
        "ooh",
        "er",
        "err",
        "ok",
        "okay",
        "k",
        "haan",
        "han",
        "ha",
        "achha",
        "accha",
        "acha",
        "theek",
        "thik",
        "right",
        "sure",
        "alright",
        "fine",
        "well",
        "so",
        "like",
        "actually",
        "basically",
        "literally",
        "just",
        "huh",
        "what",
        "whoa",
        "wow",
        "oof",
        "oops",
        "sorry",
        "please",
        "thanks",
        "thank",
        "you",
        "perla",
        "parla",
        "paula",
        "listen",
        "wait",
        "hold",
        "first",
        "people",
        "bro",
        "bhai",
        "yaar",
        "dude",
        "man",
        "sir",
        "ji",
    }
)

_SUPERSEDE_NOISE_PHRASES: frozenset[str] = frozenset(
    {
        "i mean",
        "i mean to say",
        "i meant to say",
        "first listen",
        "first listen me",
        "first listen to me",
        "listen me",
        "listen to me",
        "listen people",
        "listen perla",
        "hold on",
        "wait a second",
        "wait a minute",
        "one second",
        "one minute",
        "ek second",
        "ek minute",
        "ek min",
        "uh huh",
        "mm hmm",
        "thank you",
        "hey perla",
        "hi perla",
        "hello perla",
    }
)


def is_substantive_supersede(text: str) -> bool:
    """Return True only when ``text`` carries real continuation intent (not filler/noise).

    Explicit cancel/stop/sleep commands are handled beforehand via
    ``match_sleep_command()`` and ``_handle_quick_command()``.
    """
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return False
    words = [w.lower() for w in _ECHO_WORD_RE.findall(cleaned)]
    if not words:
        return False
    joined = " ".join(words)
    if joined in _SUPERSEDE_NOISE_PHRASES:
        return False
    if len(words) == 1:
        return False
    return any(w not in _SUPERSEDE_FILLER_WORDS for w in words)


def compute_inflight_silence_duration(silence_duration: float) -> float:
    """Return a patient silence window for recording in-flight superseding continuations.

    Production configs (``silence_duration >= 0.50s``) get at least
    ``max(silence_duration, 1.8)`` seconds so mid-thought pauses are never cut off;
    tiny synthetic unit-test values (``< 0.50s``) are preserved for deterministic speed.
    """
    base = max(0.10, float(silence_duration))
    if base < 0.50:
        return base
    return max(base, _INFLIGHT_MIN_SILENCE_SECONDS)


def is_inflight_cancel_or_sleep(text: str) -> bool:
    """Return True when ``text`` tells Perla to sleep/stop/cancel while a query is in-flight.

    Checks ``match_sleep_command(..., in_follow_up=True)``, explicit cancel phrases, and
    clear sentence-final sleep commands (e.g. ``"... What do you want to do? Go to sleep."``).
    """
    raw = (text or "").strip()
    if not raw:
        return False
    if match_sleep_command(raw, in_follow_up=True):
        return True
    lower = re.sub(r"[.,!?—-]+", " ", raw.lower())
    lower = re.sub(r"\s+", " ", lower).strip()
    if not lower:
        return False
    words = lower.split()
    stripped_words = _strip_sleep_prefixes(words)
    stripped = " ".join(stripped_words)
    if lower in _INFLIGHT_CANCEL_PHRASES or stripped in _INFLIGHT_CANCEL_PHRASES:
        return True
    # Catch explicit trailing sleep/cancel sentence after sentence punctuation
    # (e.g., ambient chatter + user saying "Go to sleep." in the same utterance).
    parts = [p.strip() for p in re.split(r"[.!?]+", raw) if p.strip()]
    if len(parts) >= 2:
        tail = parts[-1]
        if match_sleep_command(tail, in_follow_up=True):
            return True
        tail_lower = re.sub(r"\s+", " ", tail.lower()).strip()
        if tail_lower in _INFLIGHT_CANCEL_PHRASES:
            return True
    return False


def merge_superseding_query(
    previous_query: str,
    new_query: str,
    max_chars: int = 1500,
) -> str:
    """Merge a superseding continuation utterance with an in-flight unanswered query.

    Trims and normalizes whitespace in both strings. If ``new_query`` already starts with
    or contains ``previous_query`` (case-insensitive), returns ``new_query`` without
    duplication; otherwise returns ``f"{previous_query} {new_query}"`` capped at ``max_chars``.
    """
    prev = " ".join((previous_query or "").strip().split())
    curr = " ".join((new_query or "").strip().split())
    limit = max(1, int(max_chars))
    if not prev:
        return curr[:limit].rstrip()
    if not curr:
        return prev[:limit].rstrip()
    prev_l = prev.lower()
    curr_l = curr.lower()
    prev_stripped = prev_l.rstrip(" .,!?")
    if (
        curr_l.startswith(prev_l)
        or prev_l in curr_l
        or (len(prev_stripped) >= 4 and curr_l.startswith(prev_stripped))
    ):
        merged = curr
    else:
        merged = f"{prev} {curr}"
    if len(merged) > limit:
        merged = merged[:limit].rstrip()
    return merged

_FOLLOW_UP_QUESTION_RE = re.compile(
    r"\b(?:should i|would you like|want me to|do you want|shall i|kya karun|karun|batao|confirm|haan ya)\b[^.!?]*$",
    re.IGNORECASE,
)


def compute_follow_up_timeout(
    last_spoken_text: str,
    base_timeout: float = 12.0,
    *,
    consecutive_empty: int = 0,
    max_consecutive_empty: int = 2,
) -> float:
    """Compute adaptive follow-up listening timeout based on Perla's last reply.

    - Questions ending in '?' (or explicit confirmation prompts) -> normal window (~10-12s).
    - Declarative statements -> shorter window (~5-6s).
    - Decays cleanly to 0.0 (exit to standby) after consecutive empty/ambient/unmatched hits.
    """
    if consecutive_empty >= max(1, int(max_consecutive_empty)):
        return 0.0
    base = max(1.0, float(base_timeout))
    clean = (last_spoken_text or "").strip()
    is_question = clean.endswith("?") or bool(_FOLLOW_UP_QUESTION_RE.search(clean))
    target = min(base, 11.0) if is_question else min(base, 5.5)
    if consecutive_empty > 0:
        target = max(2.5, target * (0.5 ** consecutive_empty))
    return round(target, 2)


_SLEEP_EXACT_PHRASES: frozenset[str] = frozenset(
    {
        "go to sleep",
        "go to sleep perla",
        "sleep perla",
        "perla sleep",
        "sleep mode",
        "standby mode",
        "go to standby",
        "that's all",
        "thats all",
        "stop listening",
        "thank you perla",
        "thanks perla",
        "bye perla",
        "stop",
        "stop speaking",
        "ruko",
        "wait",
        "ek minute",
        "chup",
        "be quiet",
        # Known Whisper phonetic confusions & natural Hinglish sleep phrases
        "go to select",
        "go to slip",
        "go to sleek",
        "so jao",
        "so ja",
        "so joe",
        "good night",
        "goodnight",
        "bas karo",
    }
)

# Multi-word canonical targets for fuzzy SequenceMatcher (never single short words like "stop"/"wait")
_SLEEP_FUZZY_TARGETS: tuple[str, ...] = (
    "go to sleep",
    "sleep perla",
    "perla sleep",
    "sleep mode",
    "standby mode",
    "go to standby",
    "stop listening",
    "stop speaking",
    "thank you perla",
    "thanks perla",
    "bye perla",
    "that's all",
    "be quiet",
    "good night",
    "so jao",
    "so ja",
    "bas karo",
    "ek minute",
)

# Trailing sleep phrases matched at the end of conversational utterances up to 7 words
_SLEEP_TRAILING_PHRASES: frozenset[str] = frozenset(
    {
        "go to sleep",
        "go to sleep perla",
        "sleep perla",
        "perla sleep",
        "sleep mode",
        "standby mode",
        "go to standby",
        "stop listening",
        "stop speaking",
        "be quiet",
        "so jao",
        "so ja",
        "so joe",
        "good night",
        "goodnight",
        "bas karo",
        "go to select",
        "go to slip",
        "go to sleek",
    }
)

# Leading conversational fillers / misheard assistant name prefixes stripped before sleep matching
_SLEEP_LEADING_MULTI_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("theek", "hai"),
    ("thik", "hai"),
)
_SLEEP_LEADING_SINGLE_PREFIXES: frozenset[str] = frozenset(
    {
        "sorry",
        "okay",
        "ok",
        "hey",
        "hi",
        "perla",
        "badla",
        "parla",
        "paula",
        "pearla",
        "alexa",
        "wendy",
        "please",
        "haan",
        "han",
        "accha",
        "acha",
        "actually",
    }
)

_SLEEP_NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "don't",
        "dont",
        "not",
        "never",
        "mat",
    }
)

_CODING_STARTER_WORDS: frozenset[str] = frozenset(
    {
        "select",
        "from",
        "where",
        "insert",
        "update",
        "delete",
        "create",
        "drop",
        "alter",
        "import",
        "def",
        "class",
        "return",
        "git",
        "npm",
        "pytest",
        "python",
        "pip",
        "docker",
        "curl",
        "open",
        "run",
        "build",
        "test",
        "fix",
        "check",
        "debug",
        "explain",
        "print",
    }
)


def _strip_sleep_prefixes(words: list[str]) -> list[str]:
    idx = 0
    n = len(words)
    while idx < n:
        matched_multi = False
        for pref in _SLEEP_LEADING_MULTI_PREFIXES:
            plen = len(pref)
            if idx + plen <= n and tuple(words[idx : idx + plen]) == pref:
                idx += plen
                matched_multi = True
                break
        if matched_multi:
            continue
        if words[idx] in _SLEEP_LEADING_SINGLE_PREFIXES:
            idx += 1
            continue
        break
    return words[idx:]


def match_sleep_command(text: str, *, in_follow_up: bool = False) -> bool:
    """Match sleep/standby commands including prefixes, trailing phrases, and phonetic confusions."""
    lower = re.sub(r"[.,!?—-]+", " ", (text or "").lower())
    lower = re.sub(r"\s+", " ", lower).strip()
    if not lower:
        return False

    if lower in _SLEEP_EXACT_PHRASES:
        return True

    words = lower.split()
    if len(words) > 7:
        return False

    if words[0] in _CODING_STARTER_WORDS:
        return False

    if any(w in _SLEEP_NEGATION_WORDS for w in words):
        return False

    if lower.startswith(("stop the ", "stop my ", "stop a ", "stop this ")):
        return False

    stripped_words = _strip_sleep_prefixes(words)
    if not stripped_words:
        return False

    stripped = " ".join(stripped_words)
    if stripped in _SLEEP_EXACT_PHRASES:
        return True

    if stripped_words[0] in _CODING_STARTER_WORDS:
        return False

    if stripped.startswith(("stop the ", "stop my ", "stop a ", "stop this ")):
        return False

    if in_follow_up and stripped in {"sleep", "slip"}:
        return True

    # Check trailing 2-word and 3-word sleep phrases (e.g. "Sorry badla, go to sleep")
    for k in (4, 3, 2, 1):
        if len(stripped_words) >= k:
            tail = " ".join(stripped_words[-k:])
            if tail in _SLEEP_TRAILING_PHRASES:
                return True

    if len(stripped_words) <= 4:
        for target in _SLEEP_FUZZY_TARGETS:
            if difflib.SequenceMatcher(None, stripped, target).ratio() >= 0.80:
                return True

    return False


def is_using_builtin_speakers() -> bool:
    """Return True when default audio output is built-in speakers (macOS or Windows)."""
    try:
        import sounddevice as sd

        default_out = sd.default.device[1]
        info = sd.query_devices(default_out, kind="output")
        name = str(info.get("name", "")).lower() if isinstance(info, dict) else ""
        if sys.platform == "win32":
            if any(h in name for h in ("headphone", "headset", "earbud", "airpod", "buds", "bluetooth")):
                return False
            return any(
                m in name
                for m in ("speaker", "realtek", "high definition audio", "built-in", "internal")
            )
        return any(m in name for m in ("macbook", "built-in", "imac", "mac mini", "mac studio"))
    except Exception:
        return True


def _adjust_system_volume(action: str) -> None:
    """Adjust system output volume/mute using AppleScript on macOS or PowerShell on Windows."""
    if sys.platform == "darwin":
        scripts = {
            "up": "set volume output volume ((output volume of (get volume settings)) + 15)",
            "down": "set volume output volume ((output volume of (get volume settings)) - 15)",
            "mute": "set volume with output muted",
            "unmute": "set volume without output muted",
        }
        script = scripts.get(action)
        if script:
            MultiCLIGateway._osascript(script)
        return

    if sys.platform == "win32":
        key_cmds = {
            "up": "1..4 | ForEach-Object { $w.SendKeys([char]175) }",
            "down": "1..4 | ForEach-Object { $w.SendKeys([char]174) }",
            "mute": "$w.SendKeys([char]173)",
            "unmute": "$w.SendKeys([char]173)",
        }
        snippet = key_cmds.get(action)
        if not snippet:
            return
        ps_cmd = f"$w = New-Object -ComObject WScript.Shell; {snippet}"
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **win_no_window_kwargs(),
            )
            reap_popen_async(proc, timeout=5.0)
        except Exception as exc:
            logger.debug("Windows volume adjustment failed (%s): %s", action, exc)


def is_self_echo(
    text: str,
    last_spoken: str,
    elapsed_seconds: float,
    window_seconds: float = 4.0,
) -> bool:
    """Detect when mic accidentally picked up Perla's own recent speaker output."""
    if not text or not last_spoken or elapsed_seconds > window_seconds:
        return False
    if match_sleep_command(text):
        return False
    words = [w.lower() for w in _ECHO_WORD_RE.findall(text)]
    if not words or len(words) > 6:
        return False
    joined = " ".join(words)
    if joined in _USER_SHORT_REPLIES:
        return False
    spoken_words = [w.lower() for w in _ECHO_WORD_RE.findall(last_spoken)]
    if not spoken_words:
        return False
    spoken_joined = " ".join(spoken_words)
    return f" {joined} " in f" {spoken_joined} "


def resolve_launch_backend(
    cli_backend: Optional[str],
    config: PerlaConfig,
    *,
    headless: bool = False,
) -> str:
    """Resolve effective backend for CLI launch.

    In ``--headless`` mode, always prefers Standalone Streaming Brain (``config.brain.provider``
    or ``"auto"``) so no interactive terminal PTY is ever attached.
    """
    cleaned = (cli_backend or "").strip().lower()
    if headless:
        if cleaned and is_standalone_backend(cleaned):
            return cleaned
        configured_brain = (config.brain.provider or "auto").strip().lower()
        return configured_brain if is_standalone_backend(configured_brain) else "auto"
    return cleaned or (config.gateway.active_backend or "agy").strip().lower()


class _QueuedSpeech(str):
    """String subclass tagging queued speech with latency & follow-up listening metadata."""

    record_latency: bool
    follow_up: bool

    def __new__(
        cls,
        text: str,
        *,
        record_latency: bool = False,
        follow_up: bool = True,
    ) -> "_QueuedSpeech":
        obj = super().__new__(cls, text)
        obj.record_latency = bool(record_latency)
        obj.follow_up = bool(follow_up)
        return obj


_SpeechItem = _QueuedSpeech


_PROTECTED_PROMPT_RE = re.compile(
    r"(?:confirm\s+browser\s+action|say\s+['\"]?confirm['\"]?\s+or\s+['\"]?cancel['\"]?|"
    r"safety\s+check:|confirm\s+karne\s+ke\s+liye)",
    re.IGNORECASE,
)
_RAW_LIST_LINE_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•+])\s+\S")


def _is_protected_spoken_prompt(text: str) -> bool:
    """Return True for HITL/safety confirmation prompts that must NEVER be clipped."""
    return bool(text and _PROTECTED_PROMPT_RE.search(text))


def _has_structured_block(text: str) -> bool:
    """Return True when `text` contains a multi-item bullet/numbered list block."""
    if not text or "\n" not in text:
        return False
    list_lines = sum(1 for ln in text.splitlines() if _RAW_LIST_LINE_RE.match(ln))
    return list_lines >= 2


class _StreamingSpeechCap:
    """Mode-aware spoken clause limiter for streaming LLM turns (unlimited in Study mode)."""

    def __init__(self, mode_name: str, full_speech: bool = False) -> None:
        self.mode_name = (mode_name or "normal").strip().lower()
        spec = VOICE_MODES.get(self.mode_name, VOICE_MODES["normal"])
        self.allows_detailed = full_speech or spec.allows_detailed_speech
        self.max_sentences = spec.speech_max_sentences
        self.max_chars = spec.speech_max_chars
        self.spoken_sentences = 0
        self.spoken_chars = 0
        self.clauses_emitted = 0
        self.capped = False
        self._line_buf = ""
        self._saw_list_after_intro = False

    def observe_token(self, token: str) -> None:
        """Track raw token lines to detect when the stream enters a bullet/numbered list."""
        if self.allows_detailed or self.capped or not token:
            return
        self._line_buf += token
        if "\n" in self._line_buf:
            lines = self._line_buf.split("\n")
            for ln in lines[:-1]:
                if self.clauses_emitted > 0 and _RAW_LIST_LINE_RE.match(ln):
                    self._saw_list_after_intro = True
            self._line_buf = lines[-1]
        if self.clauses_emitted > 0 and _RAW_LIST_LINE_RE.match(self._line_buf):
            self._saw_list_after_intro = True

    def accept_clause(self, clause: str) -> Optional[str]:
        """Return the clause to speak (cleaned/condensed) or None once the spoken cap is reached."""
        if not clause:
            return None
        if self.allows_detailed:
            self.clauses_emitted += 1
            return clause
        if self.capped:
            return None
        if self._saw_list_after_intro and self.clauses_emitted > 0:
            self.capped = True
            return None

        cleaned = clean_for_speech(clause)
        if not cleaned:
            return None
        if self.clauses_emitted > 0 and re.match(r"^\d+[.)]\s+", cleaned):
            self.capped = True
            return None

        max_s = self.max_sentences or 2
        max_c = self.max_chars or 260

        if self.clauses_emitted > 0:
            if self.spoken_sentences >= max_s or self.spoken_chars >= max_c:
                self.capped = True
                return None

        remaining_chars = max(40, max_c - self.spoken_chars - (1 if self.clauses_emitted > 0 else 0))
        remaining_sents = max(1, max_s - self.spoken_sentences)
        out = condense_for_speech(
            clause,
            mode=self.mode_name,
            max_sentences=remaining_sents,
            max_chars=remaining_chars,
        )
        if not out:
            return None

        if (
            self.clauses_emitted > 0
            and (self.spoken_chars + 1 + len(out)) > max_c
            and (self.spoken_sentences >= 1 or self.spoken_chars >= 60)
        ):
            self.capped = True
            return None

        self.clauses_emitted += 1
        self.spoken_chars += len(out) + (1 if self.clauses_emitted > 1 else 0)
        sent_endings = len(re.findall(r"[.!?।](?:\s|$)", out))
        if sent_endings > 0:
            self.spoken_sentences += sent_endings
        elif self.spoken_chars >= max_c:
            self.spoken_sentences += 1

        if self.spoken_sentences >= max_s or self.spoken_chars >= max_c:
            self.capped = True

        return out


def _iter_tts_stream(
    tts_engine: Any,
    text: str,
    cancel_event: Optional[threading.Event] = None,
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
):
    """Call `tts_engine.synthesize_stream` forwarding supported optional kwargs cleanly."""
    fn = tts_engine.synthesize_stream
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if cancel_event is not None and (has_var_kw or "cancel_event" in params):
            kwargs["cancel_event"] = cancel_event
        if rate is not None and (has_var_kw or "rate" in params):
            kwargs["rate"] = rate
        if pitch is not None and (has_var_kw or "pitch" in params):
            kwargs["pitch"] = pitch
    except (TypeError, ValueError):
        if cancel_event is not None:
            kwargs["cancel_event"] = cancel_event

    try:
        return fn(text, **kwargs)
    except TypeError:
        if cancel_event is not None:
            try:
                return fn(text, cancel_event=cancel_event)
            except TypeError:
                pass
        return fn(text)


def _call_tts_synthesize(
    tts_engine: Any,
    text: str,
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
) -> tuple[np.ndarray, int]:
    """Call `tts_engine.synthesize` forwarding `rate`/`pitch` when supported."""
    fn = tts_engine.synthesize
    kwargs: dict[str, Any] = {}
    if rate is not None or pitch is not None:
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if rate is not None and (has_var_kw or "rate" in params):
                kwargs["rate"] = rate
            if pitch is not None and (has_var_kw or "pitch" in params):
                kwargs["pitch"] = pitch
        except (TypeError, ValueError):
            pass
    try:
        return fn(text, **kwargs)
    except TypeError:
        return fn(text)


class _CompositeCancelEvent:
    """Lightweight threading.Event-compatible wrapper propagating parent cancel & abort predicate."""

    def __init__(
        self,
        local_cancel: threading.Event,
        parent_cancel: Optional[threading.Event] = None,
        should_abort: Any = None,
    ) -> None:
        self._local = local_cancel
        self._parent = parent_cancel
        self._should_abort = should_abort

    def is_set(self) -> bool:
        return (
            self._local.is_set()
            or (self._parent is not None and self._parent.is_set())
            or (self._should_abort is not None and bool(self._should_abort()))
        )

    def set(self) -> None:
        self._local.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self.is_set():
            return True
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        while not self.is_set():
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return self.is_set()
                step = min(0.015, rem)
            else:
                step = 0.015
            self._local.wait(timeout=step)
        return True


class _PrefetchedClauseStream:
    """Background 1-clause streaming lookahead prefetch with instant barge-in invalidation.

    Supports two modes:
    - Concurrent lookahead (default, for thread-safe/network TTS engines).
    - MLX-safe post-synthesis idle-window prefetch when ``wait_for_gate`` / ``synth_lock``
      are supplied: strictly serializes ``synthesize_stream`` calls across clauses while
      still pre-synthesizing clause ``i + 1`` during the idle tail playback of clause ``i``.
    """

    def __init__(
        self,
        pool: ThreadPoolExecutor,
        tts_engine: Any,
        text: str,
        *,
        parent_cancel: threading.Event,
        should_abort: Any,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
        wait_for_gate: Optional[threading.Event] = None,
        synth_lock: Optional[threading.Lock] = None,
        queue_maxsize: int = 32,
    ) -> None:
        self.text = text
        self._local_cancel = threading.Event()
        self._parent_cancel = parent_cancel
        self._should_abort = should_abort
        self._effective_cancel = _CompositeCancelEvent(
            self._local_cancel,
            parent_cancel=self._parent_cancel,
            should_abort=self._should_abort,
        )
        self._queue: "queue.Queue[tuple[str, Any]]" = queue.Queue(
            maxsize=max(1, int(queue_maxsize))
        )
        self._done = threading.Event()
        self.synth_done = threading.Event()
        self._is_cancelled = self._effective_cancel.is_set

        def _worker() -> None:
            src: Any = None
            had_error = False
            try:
                if wait_for_gate is not None:
                    while not wait_for_gate.is_set():
                        if self._effective_cancel.is_set():
                            return
                        wait_for_gate.wait(timeout=0.015)
                if self._effective_cancel.is_set():
                    return

                def _run_synth() -> None:
                    nonlocal src
                    if self._effective_cancel.is_set():
                        return
                    src = _iter_tts_stream(
                        tts_engine,
                        text,
                        cancel_event=self._effective_cancel,  # type: ignore[arg-type]
                        rate=rate,
                        pitch=pitch,
                    )
                    try:
                        for samples, sr in src:
                            if self._effective_cancel.is_set():
                                return
                            while not self._effective_cancel.is_set():
                                try:
                                    self._queue.put(("chunk", (samples, sr)), timeout=0.04)
                                    break
                                except queue.Full:
                                    continue
                    finally:
                        if src is not None and hasattr(src, "close"):
                            try:
                                src.close()
                            except Exception:
                                pass
                            src = None

                if synth_lock is not None:
                    with synth_lock:
                        _run_synth()
                else:
                    _run_synth()
            except BaseException as exc:
                had_error = True
                if not self._effective_cancel.is_set():
                    try:
                        self._queue.put(("error", exc), timeout=0.2)
                    except queue.Full:
                        pass
            finally:
                if src is not None and hasattr(src, "close"):
                    try:
                        src.close()
                    except Exception:
                        pass
                if not had_error and not self._effective_cancel.is_set():
                    self.synth_done.set()
                self._done.set()
                try:
                    self._queue.put_nowait(("eof", None))
                except queue.Full:
                    pass

        self._future = pool.submit(_worker)

    def cancel(self) -> None:
        """Immediately cancel prefetching and discard any buffered chunks."""
        self._local_cancel.set()
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except Exception:
            pass
        try:
            self._queue.put_nowait(("eof", None))
        except queue.Full:
            pass

    def iter_chunks(self):
        """Yield prefetched `(samples, sample_rate)` chunks, aborting immediately on cancel."""
        while True:
            if self._is_cancelled():
                self.cancel()
                return
            try:
                kind, payload = self._queue.get(timeout=0.03)
            except queue.Empty:
                if self._done.is_set() and self._queue.empty():
                    return
                continue
            if kind == "chunk":
                if self._is_cancelled():
                    self.cancel()
                    return
                yield payload
            elif kind == "error":
                if not self._is_cancelled() and isinstance(payload, BaseException):
                    raise payload
                return
            else:
                return


class PerlaLivePTY:
    """Runs real interactive `agy`/`claude` inside a PTY, Standalone Brain, or Headless HUD/Tray mode."""

    def __init__(
        self,
        config: PerlaConfig,
        base_dir: Path,
        backend: str = "agy",
        speak_typed: bool = True,
        config_path: Optional[Path] = None,
        headless: bool = False,
    ) -> None:
        self.config = config
        self.base_dir = base_dir
        self.work_dir: Path = Path.cwd()
        self.config_path = config_path or (base_dir / "config.yaml")
        self.headless = bool(headless)
        self.backend = (
            resolve_launch_backend(backend, config, headless=True)
            if self.headless
            else backend
        )
        self.is_standalone = True if self.headless else is_standalone_backend(self.backend)
        self.speak_typed = speak_typed
        self.conversation_id = _extract_agy_conversation_id(config) if self.backend == "agy" else None

        self._stop_event = threading.Event()
        self._is_speaking = threading.Event()
        self._barge_in_armed = threading.Event()
        self._speech_gen: int = 0
        self._tts_fetching = threading.Event()
        self._barge_in_event = threading.Event()
        self._manual_stop_event = threading.Event()
        self._muted_event = threading.Event()
        self._speaker_muted_event = threading.Event()
        self._capture_needs_restart = threading.Event()
        self._ptt_event = threading.Event()
        self._ptt_hold_lock = threading.Lock()
        self._ptt_hold_gen: int = 0
        self._ptt_hold_active = threading.Event()
        self._ptt_hold_finish_event = threading.Event()
        self._ptt_hold_release_to_auto_event = threading.Event()
        self._ptt_hold_started_at: float = 0.0
        self._ptt_hold_max_seconds: float = 90.0
        self._ptt_hold_tail_seconds: float = 0.15
        self._active_tour_context_path: Path = Path.home() / ".perla" / "active_tour_context.json"
        self._active_tour_lock = threading.Lock()
        self._active_tour_runner: Optional[Any] = None
        self._active_tour_thread: Optional[threading.Thread] = None
        self._active_tour_in_doubt: bool = False
        self._feynman_capture_active = threading.Event()
        self._mentor_handoff_path: Path = Path.home() / ".perla" / "mentor_session_handoff.md"
        self._screen_watcher: Optional[Any] = None
        self._study_watcher_enabled: bool = not bool(os.environ.get("PYTEST_CURRENT_TEST"))
        self._screen_watcher_auto_started: bool = False
        self._fast_voice_brain: Optional[Any] = None
        self._study_voice_brain: Optional[Any] = None
        self._study_voice_session_id: Optional[str] = None
        self._pinned_sessions_path: Optional[Path] = None
        self._fast_voice_lock = threading.Lock()
        self._fast_voice_thread: Optional[threading.Thread] = None
        self._universal_teach_thread: Optional[threading.Thread] = None
        self._fast_voice_enabled: bool = (
            os.environ.get("PERLA_FAST_VOICE_BRAIN", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        self._universal_teach_enabled: bool = True
        self._last_turn_route: str = "pty"
        self._last_turn_tts_ms: float = 0.0
        self._dictate_event = threading.Event()
        self._dictate_stop_event = threading.Event()
        self._follow_up_event = threading.Event()
        self._brain_cancel_event = threading.Event()
        self._stream_turn_active = threading.Event()
        self._barge_in_audio: Optional[list[np.ndarray]] = None
        self._speak_started_at: float = 0.0
        self._tts_audio_started_ts: float = 0.0
        self._current_tts_rms: float = 0.0
        self._last_spoken_text: str = ""
        self._last_spoken_at: float = 0.0
        self._last_written_reply: str = ""
        self._consecutive_empty_follow_ups: int = 0
        self._turn_stt_ms: Optional[float] = None
        self._turn_sent_ts: float = 0.0
        self._inflight_lock = threading.Lock()
        self._inflight_query: str = ""
        self._inflight_ts: float = 0.0
        self._inflight_gen: int = 0
        self._inflight_answered: bool = True
        self._inflight_supersede_count: int = 0
        self._max_consecutive_supersedes: int = _MAX_CONSECUTIVE_SUPERSEDES
        self._pty_cancel_grace_until: float = 0.0
        self._supersede_window_seconds: float = _SUPERSEDE_WINDOW_SECONDS
        self._last_stream_final: Optional[str] = None
        self._last_stream_confidence: Optional[float] = None
        self._last_stream_volatile_churn: Optional[float] = None
        self._last_stream_finalize_ms: Optional[float] = None
        self._active_backchannel: Optional[BackchannelTimer] = None
        self._active_bc_cancel: Optional[threading.Event] = None
        self._last_user_intent: str = "thinking"
        self._pending_inject_intent: Optional[str] = None
        self._backchannel_lock = threading.Lock()
        self._stdout_lock = threading.Lock()
        self._remote_agy_lock = threading.Lock()
        self._remote_reply_lock = threading.Lock()
        self._remote_reply_event = threading.Event()
        self._remote_reply_text: str = ""
        self._remote_reply_active: bool = False
        self._started_epoch: float = time.time()
        self._capture_restart_retry_backoff: float = 3.0
        self._transcript_path: Optional[Path] = None
        self._child_pid: Optional[int] = None

        self.commands = InstantCommandEngine(
            SafetyGate(dry_run=False),
            default_city=config.weather.default_city,
        )
        self.modes = VoiceModeManager(
            initial_mode=config.conversation.default_mode,
            full_speech=config.conversation.full_speech,
        )
        self.notes_timers = NotesAndTimersManager(on_timer_fired=self._on_timer_fired)
        self.memory = PersonalMemoryManager()
        self.clipboard_memory = ClipboardMemoryManager()
        self._dictation_http_client = OpenAICompatStreamingClient()
        self.dictation = DictationController(
            formatter=DictationFormatter(
                dictionary=PersonalDictionary(config.dictation.dictionary_path),
                polish_fn=self._dictation_polish_fn,
                use_llm_cleanup=config.dictation.use_llm_cleanup,
                llm_timeout_s=config.dictation.llm_timeout_s,
            ),
            injector=TextInjector(
                preserve_clipboard=config.dictation.preserve_clipboard,
                restore_clipboard_delay_ms=config.dictation.restore_clipboard_delay_ms,
                suppress_clipboard_memory=self.clipboard_memory.suppress,
            ),
            enabled=config.dictation.enabled,
            on_state_change=self._on_dictation_state_change,
        )
        self.github_watchdog = GitHubWatchdog(
            enabled=config.github_watchdog.enabled,
            repos=config.github_watchdog.repos,
            secrets_path=config.brain.secrets_file,
        )
        self.plugins = PluginManager()
        self._edge_fallback_tts: Optional[EdgeTTSEngine] = None
        self._offline_tts: Optional[SherpaOfflineTTSEngine] = None
        self.rag_index = SecondBrainIndex(
            db_path=config.rag.db_path,
            max_file_mb=config.rag.max_file_mb,
            max_chunks_per_file=config.rag.max_chunks_per_file,
            max_files=config.rag.max_files,
        )
        self.rag_watcher: Optional[SecondBrainWatcher] = (
            SecondBrainWatcher(
                self.rag_index,
                folders=effective_rag_folders(
                    config.rag.folders,
                    rag_index=self.rag_index,
                ),
                poll_interval_seconds=config.rag.poll_interval_seconds,
            )
            if (config.rag.enabled and config.rag.folders)
            else None
        )
        self._rag_sync_lock = threading.Lock()
        self._rag_sync_thread: Optional[threading.Thread] = None
        self._worker_threads_lock = threading.Lock()
        self._worker_threads: list[threading.Thread] = []
        self.routines = RoutineManager()
        self.profiler = LatencyProfiler()
        self.log_maintainer: Optional[LogMaintainer] = (
            LogMaintainer.from_config(config.logging) if config.logging.enabled else None
        )
        self.personas = VoicePersonaManager(
            personas_path=config.tts.personas_path,
            state_path=Path(config.tts.personas_path).expanduser().parent / "persona_state.json",
            voices_dir=config.tts.voices_dir,
            default_persona=config.tts.default_persona,
        )
        voice_key = _resolve_tts_voice_key(config)
        self.backchannels = BackchannelBank(voice_key=voice_key)
        self.browser_gate = BrowserConfirmationGate(timeout_seconds=15.0)
        self.browser_guard = BrowserActionGuard(
            confirmation_gate=self.browser_gate,
            on_prompt=self._on_browser_confirmation_prompt,
        )
        self.shell_watcher: ShellEventWatcher = ShellEventWatcher(
            events_path=config.shell_hook.events_path,
            max_events=config.shell_hook.max_events,
            start_at_end=True,
        )
        self.event_triggers: Optional[LocalEventTriggerBus] = (
            LocalEventTriggerBus(
                long_cmd_threshold_s=config.shell_hook.long_cmd_threshold_s,
                min_fail_duration_s=config.shell_hook.min_fail_duration_s,
                low_battery_percent=config.shell_hook.low_battery_percent,
                eod_git_check_hour=config.shell_hook.eod_git_check_hour,
            )
            if config.shell_hook.enabled
            else None
        )
        self.mentor: Optional[MentorManager] = (
            MentorManager(
                db_path=config.mentor.db_path,
                desired_retention=config.mentor.desired_retention,
                experience_years=config.mentor.experience_years,
            )
            if config.mentor.enabled
            else None
        )
        self.mentor_vault_sync: Optional[MentorVaultSync] = (
            MentorVaultSync(self.mentor, vault_dir=config.memory.vault_dir)
            if self.mentor is not None
            else None
        )
        self.mentor_quiz_session: Optional[TelegramQuizSession] = (
            TelegramQuizSession() if self.mentor is not None else None
        )
        self.mentor_friction_watcher: Optional[WorkFrictionWatcher] = (
            WorkFrictionWatcher(self.mentor.store)
            if (self.mentor is not None and config.mentor.passive_friction_enabled)
            else None
        )
        self.worker_pool: WorkerPool = WorkerPool(
            max_concurrent=config.orchestrator.max_concurrent,
            on_done=self._on_worker_task_done,
        )
        self.orchestrator_commands: OrchestratorCommandHandler = OrchestratorCommandHandler(
            self.worker_pool
        )
        self.skills: SkillRegistry = SkillRegistry(skills_dir=config.connectors.skills_dir)
        self.connectors: LocalConnectorManager = LocalConnectorManager(
            apple_notes_enabled=config.connectors.apple_notes_enabled,
            obsidian_vaults=config.connectors.obsidian_vaults,
        )
        self._connector_sync_lock = threading.Lock()
        self.gmail_imap: GmailIMAPClient = GmailIMAPClient(
            secrets_path=config.brain.secrets_file,
        )
        self.savings_telemetry: SavingsTelemetry = SavingsTelemetry(
            path=config.brain.savings_stats_path,
        )
        self.brain: Optional[StandaloneBrain] = (
            self._create_standalone_brain() if self.is_standalone else None
        )
        self.vision: VisionClient = VisionClient(config=config.brain)
        self.automations: PersonalAutomationManager = PersonalAutomationManager()
        self.meetings: MeetingCopilot = MeetingCopilot(
            meetings_dir=config.meetings.dir,
            chunk_seconds=config.meetings.chunk_seconds,
            transcriber=self._transcribe_meeting_chunk,
            brain=self.brain,
            notes_timers=self.notes_timers,
            mac_audio_binary=base_dir / "ui" / "perla-meeting-audio",
            enabled=config.meetings.enabled,
        )
        self.session_watcher: MultiSessionManager = MultiSessionManager(
            on_update=self._on_watched_session_update,
            live_agy_conversation_id=self.conversation_id,
            live_agy_responder=(
                self.dispatch_remote_agy_query
                if (self.backend == "agy" and not self.is_standalone)
                else None
            ),
        )
        self.telegram_bridge: Optional[TelegramBridge] = (
            build_bridge_from_config(
                config,
                memory=self.memory,
                notes_timers=self.notes_timers,
                clipboard_memory=self.clipboard_memory,
                github_watchdog=self.github_watchdog,
                plugins=self.plugins,
                brain=None,
                vision=self.vision,
                automations=self.automations,
                session_watcher=self.session_watcher,
                rag_index=self.rag_index,
                shell_watcher=self.shell_watcher,
                vault_dir=config.memory.vault_dir,
                transcriber=self._transcribe_meeting_chunk,
                agy_responder=(
                    self.dispatch_remote_agy_query
                    if (self.backend in ("agy", "claude") and not self.is_standalone)
                    else None
                ),
                allow_headless_agy=False,
                mentor_manager=self.mentor,
                vault_sync=self.mentor_vault_sync,
                quiz_session=self.mentor_quiz_session,
                worker_pool=self.worker_pool,
                persona_manager=self.personas,
                on_persona_change=self._apply_persona_live,
            )
            if config.bridge.telegram.enabled
            else None
        )
        self._travel_muted = False
        self._travel_lock = threading.Lock()
        if self.telegram_bridge is not None:
            self.telegram_bridge.travel_mode.on_change = self._on_travel_mode_change
        proactive_brain: Optional[Any] = (
            self.brain
            if self.brain is not None
            else (self.telegram_bridge.brain if self.telegram_bridge is not None else None)
        )
        if self.telegram_bridge is not None:
            register_terminal_callbacks(
                self.telegram_bridge,
                brain=proactive_brain,
                agy_responder=(
                    self.dispatch_remote_agy_query
                    if (self.backend in ("agy", "claude") and not self.is_standalone)
                    else None
                ),
            )
        tg_ready: bool = bool(
            self.telegram_bridge is not None and self.telegram_bridge.is_configured
        )
        fg_cfg = config.focus_guardian
        self.focus_guardian: FocusGuardian = FocusGuardian(
            enabled=fg_cfg.enabled,
            distracting_sites=fg_cfg.distracting_sites,
            nudge_after_seconds=fg_cfg.nudge_after_seconds,
            nudge_cooldown_seconds=fg_cfg.nudge_cooldown_seconds,
            stats_path=fg_cfg.stats_path,
        )
        self.proactive: ProactiveScheduler = ProactiveScheduler(
            enabled=config.proactive.enabled,
            morning_briefing=config.proactive.morning_briefing,
            morning_start_hour=config.proactive.morning_start_hour,
            pre_meeting_minutes=config.proactive.pre_meeting_minutes,
            break_interval_minutes=config.proactive.break_interval_minutes,
            tick_seconds=config.proactive.tick_seconds,
            default_city=config.weather.default_city,
            notes_timers=self.notes_timers,
            on_notify=self._on_proactive_notification,
            mcp_mail_summary_fn=self._fetch_briefing_mail_summary,
            mcp_github_summary_fn=self.github_watchdog.build_briefing_summary,
            gate_context_fn=self._get_proactive_gate_context,
            on_tick=self._on_proactive_tick,
            automations=self.automations,
            on_telegram_push=(self._push_proactive_telegram if tg_ready else None),
            on_telegram_alert=(self._push_terminal_telegram_alert if tg_ready else None),
            shell_watcher=self.shell_watcher if config.shell_hook.enabled else None,
            event_triggers=self.event_triggers,
            watched_repos=[Path.cwd()],
            brain=proactive_brain,
            mentor_manager=self.mentor,
            on_mentor_telegram_push=(self._push_mentor_telegram if tg_ready else None),
            mentor_vault_sync=self.mentor_vault_sync,
            mentor_daily_quiz_time=config.mentor.daily_quiz_time,
            mentor_weekly_report_day=config.mentor.weekly_report_day,
            mentor_passive_friction_enabled=config.mentor.passive_friction_enabled,
            mentor_broker=(
                self.telegram_bridge.approval_broker if tg_ready else None
            ),
            mentor_quiz_session=self.mentor_quiz_session,
            friction_watcher=self.mentor_friction_watcher,
            mentor_telegram_chat_id=(
                self.telegram_bridge.allowed_chat_id if tg_ready else ""
            ),
        )
        self.dashboard: Optional[DashboardServer] = (
            DashboardServer(
                config_path=self.config_path,
                config=config,
                port=config.dashboard.port,
                session_watcher=self.session_watcher,
                automations=self.automations,
                notes_timers=self.notes_timers,
                plugins=self.plugins,
                clipboard_memory=self.clipboard_memory,
                mentor_manager=self.mentor,
                worker_pool=self.worker_pool,
                persona_manager=self.personas,
                on_persona_change=self._apply_persona_live,
            )
            if config.dashboard.enabled
            else None
        )
        if self.dashboard is not None and hasattr(self.dashboard, "set_telemetry_and_skills"):
            self.dashboard.set_telemetry_and_skills(
                savings_telemetry=self.savings_telemetry,
                skill_registry=self.skills,
                connector_manager=self.connectors,
                rag_index=self.rag_index,
            )

        self._master_fd: Optional[int] = None
        self._win_pty: Any = None
        self._pty_grounded_once: bool = False
        self._pty_grounded_backend: Optional[str] = None
        self._write_lock = threading.Lock()
        self._config_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self._speak_queue: queue.Queue[Any] = queue.Queue(maxsize=256)
        self._speak_queue_lock = threading.Lock()
        self._hud_reset_lock = threading.Lock()
        self._hud_reset_timer: Optional[threading.Timer] = None
        self._hud_state_gen: int = 0
        self._hud_action_reset_sec: float = 2.5
        self._config_mtime_ns: int = self._stat_config_mtime()

        # Audio, Silero VAD & UI
        self.capture = AudioCapture(
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
            chunk_size=config.audio.chunk_size,
            device=config.audio.device,
            prefer_builtin_mic=config.audio.prefer_builtin_mic,
            hardware_aec=config.audio.hardware_aec,
            aec_binary=base_dir / "ui" / "perla-aec",
        )
        self.playback = AudioPlayback()
        self.cues = AudioCues(config.cues, self.playback, base_dir)
        self.vad = SileroVAD(base_dir=base_dir, sample_rate=config.audio.sample_rate)
        self.kws = StreamingWakeWordDetector(
            model_path=config.wake.kws_model_path,
            base_dir=base_dir,
            threshold=config.wake.kws_threshold,
            cooldown_seconds=config.wake.kws_cooldown_seconds,
            sample_rate=config.audio.sample_rate,
            frame_samples=config.audio.chunk_size,
            inference_framework=config.wake.inference_framework,
            kws_engine=config.wake.kws_engine,
            keywords_file=config.wake.keywords_file,
            sherpa_model_dir=config.wake.sherpa_kws_model_dir,
        )
        self.voiceprint = VoiceprintRegistry(
            resolve_voiceprints_dir(config.wake.voiceprints_dir, config.wake.voiceprint_path),
            legacy_path=config.wake.voiceprint_path,
            legacy_name=config.wake.voiceprint_owner_name,
            enabled=config.wake.voiceprint_enabled,
            threshold=config.wake.voiceprint_threshold,
            sherpa_model_path=config.wake.voiceprint_model_path,
            sample_rate=config.audio.sample_rate,
        )
        # (embedding, speaker, monotonic ts) of the last clearly-verified clip, learned once it becomes a command
        self._pending_voiceprint_sample: Optional[tuple[np.ndarray, str, float]] = None
        # Name of the last voiceprint-verified speaker ("Hey Perla, main kaun hoon?")
        self._last_speaker: str = ""
        # Active-conversation owner voiceprint grace state (prevents mid-conversation lockouts)
        self._last_owner_verified_at: float = 0.0
        self._last_owner_verified_speaker: str = ""
        self._voiceprint_relax_active_conversation: bool = True
        self._voiceprint_grace_seconds: float = 25.0
        self._voiceprint_grace_margin: float = 0.14
        self.smart_turn = SmartTurnDetector(
            enabled=config.stt.smart_turn_enabled,
            model_path=config.stt.smart_turn_model_path,
            base_dir=base_dir,
            threshold=config.stt.smart_turn_threshold,
            sample_rate=config.audio.sample_rate,
        )
        self.hud = PerlaHUD(
            base_dir=base_dir,
            enabled=config.ui.enabled,
            position=config.ui.position,
            on_action=self.handle_hud_action,
        )
        wake_tokens = config.wake.phrase.strip().split()
        wake_short = f"{config.wake.phrase.strip().title()}, {wake_tokens[-1].title()}." if wake_tokens else "Hey Perla, Perla."
        if sys.platform == "win32":
            from perla.stt.faster_whisper_engine import FasterWhisperEngine

            self.stt: Any = FasterWhisperEngine(
                model=config.stt.model,
                wake_model=config.stt.wake_model,
                batch_size=config.stt.batch_size,
                language=config.stt.language,
                task=config.stt.task,
                romanize_devanagari=config.stt.romanize_devanagari,
                initial_prompt=config.stt.initial_prompt,
                wake_prompt=wake_short,
                idle_unload_seconds=config.stt.idle_unload_seconds,
            )
        else:
            whisper_stt = WhisperMLXEngine(
                model=config.stt.model,
                wake_model=config.stt.wake_model,
                batch_size=config.stt.batch_size,
                language=config.stt.language,
                task=config.stt.task,
                romanize_devanagari=config.stt.romanize_devanagari,
                initial_prompt=config.stt.initial_prompt,
                wake_prompt=wake_short,
                idle_unload_seconds=config.stt.idle_unload_seconds,
                mlx_cache_limit_mb=config.stt.mlx_cache_limit_mb,
            )
            self.stt = AppleSpeechSTTEngine(
                binary_path=base_dir / "ui" / "perla-stt",
                locale=config.stt.apple_locale,
                engine_mode=config.stt.engine,
                streaming_partials=config.stt.streaming_partials,
                smart_hybrid=config.stt.smart_hybrid,
                fallback=whisper_stt,
            )
        self.tts = self._init_tts(config)
        if (
            self.personas.active_name != "perla"
            or self.personas.resolve_ref_audio(self.personas.active_name) is not None
        ):
            self._apply_persona_live(self.personas.active, announce=False, update_hud=False)

    def _format_persona_prompt_prefix(self) -> str:
        """Return `[Perla Persona (...): ...]` prefix when a non-default persona is active."""
        personas = getattr(self, "personas", None)
        if personas is None or personas.active_name == "perla":
            return ""
        active = personas.active
        prefix = (active.prompt_prefix or "").strip()
        if not prefix:
            return ""
        return f"[Perla Persona ({active.display_name}): {prefix}]"

    def _apply_persona_live(
        self,
        persona: VoicePersona,
        *,
        announce: bool = False,
        follow_up: bool = False,
        update_hud: bool = True,
    ) -> None:
        """Apply active Voice Studio persona's TTS tuning live without restarting Perla."""
        if persona is None:
            return
        is_default = persona.name == "perla"
        cfg = self.config
        target_edge_voice = (
            cfg.tts.edge_voice if is_default else (persona.edge_voice or cfg.tts.edge_voice)
        )
        target_edge_rate = (
            cfg.tts.edge_rate if is_default else (persona.rate or cfg.tts.edge_rate)
        )
        target_edge_pitch = "+0Hz" if is_default else (persona.pitch or "+0Hz")
        personas_mgr = getattr(self, "personas", None)
        resolved_ref = (
            personas_mgr.resolve_ref_audio(persona.name)
            if personas_mgr is not None
            else None
        )
        if resolved_ref is None and cfg.tts.chatterbox_ref_audio:
            resolved_ref = (
                validate_voice_ref_path(
                    cfg.tts.chatterbox_ref_audio,
                    voices_dir=personas_mgr.voices_dir,
                )
                if personas_mgr is not None
                else validate_voice_ref_path(cfg.tts.chatterbox_ref_audio)
            )
        target_ref_audio: Optional[str] = (
            str(resolved_ref) if resolved_ref is not None else None
        )
        target_exaggeration = (
            float(cfg.tts.chatterbox_exaggeration)
            if is_default
            else float(persona.chatterbox_exaggeration)
        )
        target_lang_code = (
            cfg.tts.chatterbox_lang_code
            if is_default
            else (persona.chatterbox_lang_code or cfg.tts.chatterbox_lang_code)
        )
        target_qwen_instruct = (
            cfg.tts.qwen3_instruct
            if is_default
            else (persona.qwen3_instruct or cfg.tts.qwen3_instruct)
        )

        new_voice_key: Optional[str] = None
        with self._tts_lock:
            tts_engine = self.tts
            edge_fb = self._edge_fallback_tts
            if isinstance(tts_engine, EdgeTTSEngine):
                tts_engine.voice = target_edge_voice
                tts_engine.rate = target_edge_rate
                tts_engine.pitch = target_edge_pitch
                new_voice_key = target_edge_voice
            elif isinstance(tts_engine, ChatterboxTTSEngine):
                tts_engine.ref_audio = target_ref_audio
                tts_engine.exaggeration = target_exaggeration
                tts_engine.lang_code = target_lang_code
                new_voice_key = f"chatterbox:{target_lang_code}:{target_ref_audio or 'default'}"
            elif isinstance(tts_engine, Qwen3TTSEngine):
                if target_qwen_instruct:
                    tts_engine.instruct = target_qwen_instruct
                new_voice_key = f"qwen3:{tts_engine.voice or cfg.tts.qwen3_model}:{persona.name}"
            if isinstance(edge_fb, EdgeTTSEngine):
                edge_fb.voice = target_edge_voice
                edge_fb.rate = target_edge_rate
                edge_fb.pitch = target_edge_pitch

        voice_key_changed = False
        bc = getattr(self, "backchannels", None)
        if new_voice_key and bc is not None:
            if getattr(bc, "voice_key", None) != new_voice_key:
                bc.set_voice_key(new_voice_key)
                voice_key_changed = True
        if voice_key_changed and update_hud:
            self._warm_backchannels_async()

        tg = getattr(self, "telegram_bridge", None)
        if tg is not None:
            tg.edge_voice = target_edge_voice
            tg.edge_rate = target_edge_rate

        if update_hud and not self._muted_event.is_set() and not self._stop_event.is_set():
            desc = (persona.description or "").strip()[:120]
            self._hud("action", f"Perla · {persona.display_name}", desc)
        if announce and not self._muted_event.is_set() and not self._stop_event.is_set():
            spoken = (
                "Default Warm Perla persona wapas active ho gaya hai."
                if is_default
                else f"{persona.display_name} persona active ho gaya hai."
            )
            self._enqueue_speech(spoken, record_latency=False, follow_up=follow_up)

    def _stat_config_mtime(self) -> int:
        try:
            return self.config_path.stat().st_mtime_ns
        except OSError:
            return 0

    def _init_tts(self, config: Optional[PerlaConfig] = None):
        cfg = config or self.config
        engine = (cfg.tts.engine or "edge").strip().lower()
        if engine == "edge":
            return EdgeTTSEngine(
                voice=cfg.tts.edge_voice,
                rate=cfg.tts.edge_rate,
            )
        if engine == "sarvam":
            try:
                sarvam = SarvamTTSEngine(
                    model=cfg.tts.sarvam_model,
                    speaker=cfg.tts.sarvam_speaker,
                    target_language_code=cfg.tts.sarvam_language,
                    secrets_path=cfg.brain.secrets_file,
                )
                if sarvam.load():
                    return sarvam
            except Exception as exc:
                logger.info("Sarvam TTS unavailable (%s); falling back to EdgeTTSEngine", exc)
            else:
                logger.info(
                    "Sarvam TTS unavailable (missing SARVAM_API_KEY); falling back to EdgeTTSEngine"
                )
            return EdgeTTSEngine(
                voice=cfg.tts.edge_voice,
                rate=cfg.tts.edge_rate,
            )
        if engine == "chatterbox":
            try:
                chatterbox = ChatterboxTTSEngine(
                    model_id=cfg.tts.chatterbox_model,
                    ref_audio=cfg.tts.chatterbox_ref_audio,
                    lang_code=cfg.tts.chatterbox_lang_code,
                    exaggeration=cfg.tts.chatterbox_exaggeration,
                    idle_unload_seconds=cfg.tts.chatterbox_idle_unload_seconds,
                )
                if chatterbox.is_available():
                    return chatterbox
            except Exception as exc:
                logger.info("Chatterbox TTS unavailable (%s); falling back to EdgeTTSEngine", exc)
            else:
                logger.info("Chatterbox MLX unavailable on this host; falling back to EdgeTTSEngine")
            return EdgeTTSEngine(
                voice=cfg.tts.edge_voice,
                rate=cfg.tts.edge_rate,
            )
        if engine == "qwen3":
            return Qwen3TTSEngine(
                model=cfg.tts.qwen3_model,
                voice=cfg.tts.qwen3_voice,
                instruct=cfg.tts.qwen3_instruct,
                lang_code=cfg.tts.qwen3_lang,
                idle_unload_seconds=cfg.tts.qwen3_idle_unload_seconds,
                streaming_interval=cfg.tts.qwen3_streaming_interval,
                dual_script_hinglish=cfg.tts.qwen3_dual_script_hinglish,
                temperature=cfg.tts.qwen3_temperature,
                top_p=cfg.tts.qwen3_top_p,
                repetition_penalty=cfg.tts.qwen3_repetition_penalty,
            )
        if engine == "kokoro":
            return KokoroTTSEngine(
                voice=cfg.tts.voice,
                speed=cfg.tts.speed,
                lang=cfg.tts.lang,
                model_dir=str(self.base_dir / "models"),
            )
        if engine in ("sherpa", "sherpa-offline", "sherpa_offline"):
            return SherpaOfflineTTSEngine(
                model_dir=cfg.tts.offline_model_dir,
                speed=cfg.tts.speed,
                speaker=cfg.tts.offline_tts_speaker,
            )
        return None

    def _get_edge_fallback_tts(self) -> Optional[Any]:
        """Lazily initialize an `EdgeTTSEngine` failover for Sarvam/Chatterbox runtime errors."""
        with self._tts_lock:
            if isinstance(self.tts, EdgeTTSEngine):
                return None
            if self._edge_fallback_tts is None:
                voice = self.config.tts.edge_voice
                rate = self.config.tts.edge_rate
                pitch = "+0Hz"
                if getattr(self, "personas", None) is not None and self.personas.active_name != "perla":
                    active_p = self.personas.active
                    voice = active_p.edge_voice or voice
                    rate = active_p.rate or rate
                    pitch = active_p.pitch or pitch
                self._edge_fallback_tts = EdgeTTSEngine(
                    voice=voice,
                    rate=rate,
                    pitch=pitch,
                )
            engine = self._edge_fallback_tts
        if hasattr(engine, "load") and not getattr(engine, "is_loaded", False):
            try:
                engine.load()
            except Exception as exc:
                logger.warning("Lazy Edge fallback TTS load failed: %s", exc)
                return None
        return engine

    def _warm_backchannels_async(self, cfg: Optional[PerlaConfig] = None) -> None:
        """Warm backchannels asynchronously, using free Edge fallback when active TTS is Sarvam."""
        active_cfg = cfg if cfg is not None else self.config
        should_warm_bc = (
            (self.is_standalone and active_cfg.brain.backchannels_enabled)
            or (not self.is_standalone and active_cfg.tts.pty_backchannels)
        )
        if not should_warm_bc:
            return
        with self._tts_lock:
            tts_engine = self.tts
        if tts_engine is None:
            return
        if isinstance(tts_engine, ChatterboxTTSEngine) and not tts_engine.is_loaded:
            return
        warm_tts = (
            self._get_edge_fallback_tts()
            if isinstance(tts_engine, SarvamTTSEngine)
            else tts_engine
        )
        if warm_tts is not None:
            self.backchannels.warm_async(warm_tts)

    def _speak_with_edge_fallback(
        self,
        cleaned: str,
        *,
        on_level: Optional[Callable[[float], None]] = None,
        expected_gen: Optional[int] = None,
        turn_stream: Any = None,
        record_latency: bool = False,
        tts_t0: Optional[float] = None,
    ) -> bool:
        """Silently fail over to lazy `EdgeTTSEngine` when Sarvam/Chatterbox fails mid-turn."""
        def _aborted() -> bool:
            return (
                self._stop_event.is_set()
                or self._barge_in_event.is_set()
                or self._muted_event.is_set()
                or (expected_gen is not None and self._speech_gen != expected_gen)
            )

        if _aborted():
            return False
        edge = self._get_edge_fallback_tts()
        if edge is None:
            return False

        chunks = split_sentences(cleaned) or [cleaned]
        first_audio_recorded = not record_latency
        t0 = tts_t0 if tts_t0 is not None else time.monotonic()
        edge_sr = int(getattr(edge, "sample_rate", 24000) or 24000)

        try:
            if hasattr(edge, "synthesize_stream") and hasattr(self.playback, "play_pcm_stream"):
                produced_any = False
                local_turn_stream = None
                active_ts = turn_stream
                if active_ts is None and self._can_use_persistent_turn_stream():
                    local_turn_stream = self.playback.begin_turn_stream(
                        sample_rate=edge_sr,
                        cancel_event=self._barge_in_event,
                    )
                    active_ts = local_turn_stream
                try:
                    for chunk in chunks:
                        if _aborted():
                            return self._barge_in_event.is_set()
                        c_rate, c_pitch = self._resolve_clause_prosody(chunk)
                        if active_ts is None:
                            self._disarm_barge_in(fetching=True)
                        self._hud("speaking", "Perla · Speaking", chunk)

                        def _iter_edge_chunks(
                            sentence: str = chunk,
                            r: Optional[str] = c_rate,
                            p: Optional[str] = c_pitch,
                        ):
                            nonlocal produced_any, first_audio_recorded
                            for samples, sr in _iter_tts_stream(
                                edge,
                                sentence,
                                cancel_event=self._barge_in_event,
                                rate=r,
                                pitch=p,
                            ):
                                if _aborted():
                                    return
                                arr = np.asarray(samples)
                                if arr.size > 0:
                                    produced_any = True
                                    if not first_audio_recorded:
                                        first_audio_recorded = True
                                        self._record_turn_latency(t0)
                                yield samples, sr

                        if active_ts is not None:
                            ok = active_ts.feed_clause(
                                _iter_edge_chunks(),
                                on_level=on_level,
                                cancel_event=self._barge_in_event,
                                on_audio_start=self._arm_barge_in,
                                clause_text=chunk,
                            )
                        else:
                            ok = self.playback.play_pcm_stream(
                                _iter_edge_chunks(),
                                sample_rate=edge_sr,
                                on_level=on_level,
                                cancel_event=self._barge_in_event,
                                on_audio_start=self._arm_barge_in,
                            )
                        if not ok or _aborted():
                            return self._barge_in_event.is_set()
                    return produced_any
                finally:
                    if local_turn_stream is not None:
                        local_turn_stream.finish(aborted=_aborted(), on_level=on_level)

            produced_any = False
            for chunk in chunks:
                if _aborted():
                    return self._barge_in_event.is_set()
                c_rate, c_pitch = self._resolve_clause_prosody(chunk)
                self._disarm_barge_in(fetching=True)
                res = _call_tts_synthesize(edge, chunk, rate=c_rate, pitch=c_pitch)
                if res is None:
                    return False
                samples, sr = res
                if np.asarray(samples).size == 0:
                    continue
                produced_any = True
                if not first_audio_recorded:
                    first_audio_recorded = True
                    self._record_turn_latency(t0)
                self._hud("speaking", "Perla · Speaking", chunk)
                if not self._play_interruptible(samples, sr):
                    return self._barge_in_event.is_set()
            return produced_any
        except Exception as exc:
            logger.warning("Edge fallback TTS failed (%s), trying offline neural fallback", exc)
            return False

    def _get_offline_fallback_tts(self) -> Optional[SherpaOfflineTTSEngine]:
        """Lazily load `SherpaOfflineTTSEngine` if an offline neural voice model is provisioned."""
        with self._tts_lock:
            if isinstance(self.tts, SherpaOfflineTTSEngine):
                return None
            if self._offline_tts is None:
                self._offline_tts = SherpaOfflineTTSEngine(
                    model_dir=self.config.tts.offline_model_dir,
                    speed=self.config.tts.speed,
                    speaker=self.config.tts.offline_tts_speaker,
                )
            engine = self._offline_tts
        if not engine.is_loaded:
            if not engine.load():
                return None
        return engine

    def _speak_with_offline_neural_fallback(
        self,
        cleaned: str,
        *,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
        on_level: Optional[Callable[[float], None]] = None,
        expected_gen: Optional[int] = None,
    ) -> bool:
        """Speak via local `SherpaOfflineTTSEngine` when cloud TTS fails offline (before robotic say/SAPI5)."""
        if (
            self._stop_event.is_set()
            or self._barge_in_event.is_set()
            or self._muted_event.is_set()
            or (expected_gen is not None and self._speech_gen != expected_gen)
        ):
            return False
        offline = self._get_offline_fallback_tts()
        if offline is None:
            return False
        try:
            if hasattr(self.playback, "play_pcm_stream"):
                produced_audio = False
                stream_err: Optional[Exception] = None

                def _tracked_stream():
                    nonlocal produced_audio, stream_err
                    try:
                        for item in offline.synthesize_stream(
                            cleaned,
                            cancel_event=self._barge_in_event,
                            rate=rate,
                            pitch=pitch,
                        ):
                            arr = item[0] if isinstance(item, tuple) else item
                            if arr is not None and np.asarray(arr).size > 0:
                                produced_audio = True
                            yield item
                    except Exception as exc:
                        stream_err = exc
                        raise

                ok = self.playback.play_pcm_stream(
                    _tracked_stream(),
                    sample_rate=offline.sample_rate,
                    on_level=on_level,
                    cancel_event=self._barge_in_event,
                    on_audio_start=self._arm_barge_in,
                )
                if self._barge_in_event.is_set():
                    return True
                if stream_err is not None:
                    logger.warning("Sherpa offline neural fallback stream failed (%s)", stream_err)
                    return False
                return bool(ok and produced_audio)
            samples, sr = offline.synthesize(
                cleaned,
                rate=rate,
                pitch=pitch,
                cancel_event=self._barge_in_event,
            )
            if samples.size == 0:
                return self._barge_in_event.is_set()
            return bool(self._play_interruptible(samples, sr) or self._barge_in_event.is_set())
        except Exception as exc:
            logger.warning("Sherpa offline neural fallback failed (%s)", exc)
            return False

    def reload_config(self) -> bool:
        """Hot-reload config.yaml live without restarting perla-live."""
        if not self.config_path.is_file():
            return False
        raw_sec = (self.config.brain.secrets_file or "").strip()
        sec_arg = None if (not raw_sec or raw_sec == "~/.perla/secrets.env") else raw_sec
        _load_voice_overrides_from_secrets_env(sec_arg)
        try:
            new_cfg = load_config(str(self.config_path))
        except Exception as e:
            logger.warning("Hot config reload skipped (invalid YAML): %s", e)
            return False

        old_tts_sig = _tts_signature(self.config)
        new_tts_sig = _tts_signature(new_cfg)

        # Rebuild TTS engine only if TTS settings actually changed
        if new_tts_sig != old_tts_sig:
            new_tts = self._init_tts(new_cfg)
            if new_tts is not None and not isinstance(new_tts, ChatterboxTTSEngine):
                try:
                    new_tts.load()
                except Exception as e:
                    logger.warning("Hot TTS reload failed (%s), keeping previous TTS", e)
                    new_tts = self.tts
            with self._tts_lock:
                old_tts = self.tts
                self.tts = new_tts
                old_offline = self._offline_tts
                self._offline_tts = None
                old_edge_fb = self._edge_fallback_tts
                self._edge_fallback_tts = None
            if old_tts is not None and old_tts is not new_tts and hasattr(old_tts, "close"):
                try:
                    old_tts.close()
                except Exception:
                    pass
            if old_offline is not None and old_offline is not old_tts:
                try:
                    old_offline.close()
                except Exception:
                    pass
            if old_edge_fb is not None and old_edge_fb is not old_tts and hasattr(old_edge_fb, "close"):
                try:
                    old_edge_fb.close()
                except Exception:
                    pass
            voice_key = _resolve_tts_voice_key(new_cfg)
            self.backchannels.set_voice_key(voice_key)

        # Update STT engine/streaming/prompt/language/task dynamically
        if isinstance(self.stt, AppleSpeechSTTEngine):
            old_locale = self.stt.locale
            old_mode = self.stt.engine_mode
            self.stt.engine_mode = (new_cfg.stt.engine or "hybrid").strip().lower()
            self.stt.streaming_partials = bool(new_cfg.stt.streaming_partials)
            self.stt.smart_hybrid = bool(new_cfg.stt.smart_hybrid)
            self.stt.locale = new_cfg.stt.apple_locale
            if (
                self.stt.engine_mode in ("apple", "hybrid")
                and (old_locale != self.stt.locale or old_mode == "whisper")
            ):
                self.stt.check_available()
        self.stt.language = new_cfg.stt.language
        self.stt.task = new_cfg.stt.task
        self.stt.romanize_devanagari = new_cfg.stt.romanize_devanagari
        self.stt.initial_prompt = new_cfg.stt.initial_prompt
        if hasattr(self.stt, "idle_unload_seconds"):
            self.stt.idle_unload_seconds = max(0.0, float(new_cfg.stt.idle_unload_seconds))
        if hasattr(self.stt, "mlx_cache_limit_mb"):
            self.stt.mlx_cache_limit_mb = max(0, int(new_cfg.stt.mlx_cache_limit_mb))
        old_kws_sig = (
            self.config.wake.kws_engine,
            self.config.wake.kws_model_path,
            self.config.wake.sherpa_kws_model_dir,
            self.config.wake.keywords_file,
            self.config.wake.kws_threshold,
        )
        new_kws_sig = (
            new_cfg.wake.kws_engine,
            new_cfg.wake.kws_model_path,
            new_cfg.wake.sherpa_kws_model_dir,
            new_cfg.wake.keywords_file,
            new_cfg.wake.kws_threshold,
        )
        self.kws.threshold = float(new_cfg.wake.kws_threshold)
        self.kws.cooldown_seconds = max(0.0, float(new_cfg.wake.kws_cooldown_seconds))
        self.kws.kws_engine = (new_cfg.wake.kws_engine or "auto").strip().lower()
        if hasattr(self.kws, "model_path"):
            self.kws.model_path = new_cfg.wake.kws_model_path or None
        if hasattr(self.kws, "keywords_file"):
            self.kws.keywords_file = new_cfg.wake.keywords_file or None
        if hasattr(self.kws, "sherpa_model_dir"):
            self.kws.sherpa_model_dir = new_cfg.wake.sherpa_kws_model_dir or None
        if new_kws_sig != old_kws_sig:
            try:
                self.kws.load()
            except Exception as exc:
                logger.warning("Hot KWS reload failed (%s)", exc)
        self.voiceprint.enabled = bool(new_cfg.wake.voiceprint_enabled)
        self.voiceprint.threshold = float(new_cfg.wake.voiceprint_threshold)
        self.smart_turn.enabled = bool(new_cfg.stt.smart_turn_enabled)
        self.smart_turn.threshold = float(new_cfg.stt.smart_turn_threshold)
        new_wake_tokens = new_cfg.wake.phrase.strip().split()
        if new_wake_tokens:
            self.stt.wake_prompt = f"{new_cfg.wake.phrase.strip().title()}, {new_wake_tokens[-1].title()}."

        # Lazily load Silero VAD if it was enabled via hot reload
        if new_cfg.conversation.vad_enabled and not self.vad.is_loaded:
            self.vad.load()

        # Live Second-Brain RAG config reload (index settings & watcher lifecycle)
        old_rag = self.config.rag
        new_rag = new_cfg.rag
        old_rag_index_sig = (
            str(Path(old_rag.db_path).expanduser()),
            float(old_rag.max_file_mb),
            int(old_rag.max_chunks_per_file),
            int(old_rag.max_files),
        )
        new_rag_index_sig = (
            str(Path(new_rag.db_path).expanduser()),
            float(new_rag.max_file_mb),
            int(new_rag.max_chunks_per_file),
            int(new_rag.max_files),
        )
        old_rag_watch_sig = (
            bool(old_rag.enabled),
            tuple(str(f).strip() for f in old_rag.folders if str(f).strip()),
            float(old_rag.poll_interval_seconds),
        )
        new_rag_watch_sig = (
            bool(new_rag.enabled),
            tuple(str(f).strip() for f in new_rag.folders if str(f).strip()),
            float(new_rag.poll_interval_seconds),
        )

        with self._config_lock:
            self.config = new_cfg
        if new_tts_sig != old_tts_sig:
            if getattr(self, "personas", None) is not None and (
                self.personas.active_name != "perla"
                or self.personas.resolve_ref_audio(self.personas.active_name) is not None
            ):
                self._apply_persona_live(self.personas.active, announce=False, update_hud=False)
            self._warm_backchannels_async(new_cfg)
        if getattr(self, "dashboard", None) is not None:
            self.dashboard.config = new_cfg
        if getattr(self, "worker_pool", None) is not None:
            setter = getattr(self.worker_pool, "set_max_concurrent", None)
            if callable(setter):
                setter(new_cfg.orchestrator.max_concurrent)
            else:
                self.worker_pool.max_concurrent = new_cfg.orchestrator.max_concurrent
        self.commands.default_city = new_cfg.weather.default_city
        self.github_watchdog.enabled = bool(new_cfg.github_watchdog.enabled)
        self.github_watchdog._configured_repos = list(new_cfg.github_watchdog.repos)
        if hasattr(self, "focus_guardian") and self.focus_guardian is not None:
            self.focus_guardian.update_config(
                enabled=new_cfg.focus_guardian.enabled,
                distracting_sites=new_cfg.focus_guardian.distracting_sites,
                nudge_after_seconds=new_cfg.focus_guardian.nudge_after_seconds,
                nudge_cooldown_seconds=new_cfg.focus_guardian.nudge_cooldown_seconds,
            )
        if hasattr(self, "dictation") and self.dictation is not None:
            self.dictation.enabled = bool(new_cfg.dictation.enabled)
            self.dictation.formatter.use_llm_cleanup = bool(new_cfg.dictation.use_llm_cleanup)
            self.dictation.formatter.llm_timeout_s = max(0.1, float(new_cfg.dictation.llm_timeout_s))
            new_dict_path = Path(new_cfg.dictation.dictionary_path).expanduser()
            if (
                self.dictation.formatter.dictionary is None
                or self.dictation.formatter.dictionary.path != new_dict_path
            ):
                self.dictation.formatter.dictionary = PersonalDictionary(new_dict_path)
            else:
                self.dictation.formatter.dictionary.reload()
            self.dictation.injector.preserve_clipboard = bool(new_cfg.dictation.preserve_clipboard)
            self.dictation.injector.restore_clipboard_delay_ms = int(
                new_cfg.dictation.restore_clipboard_delay_ms
            )
        if new_rag_index_sig != old_rag_index_sig:
            self.rag_index = SecondBrainIndex(
                db_path=new_rag.db_path,
                max_file_mb=new_rag.max_file_mb,
                max_chunks_per_file=new_rag.max_chunks_per_file,
                max_files=new_rag.max_files,
            )
            if self.dashboard is not None and hasattr(self.dashboard, "set_telemetry_and_skills"):
                self.dashboard.set_telemetry_and_skills(rag_index=self.rag_index)
        if self.brain is not None:
            self.brain.config = new_cfg.brain
            self.brain.tools.default_city = new_cfg.weather.default_city
            self.brain.tools.rag_index = self.rag_index
        if new_rag_watch_sig != old_rag_watch_sig or new_rag_index_sig != old_rag_index_sig:
            if self.rag_watcher is not None:
                try:
                    self.rag_watcher.stop(timeout=2.0)
                except Exception:
                    pass
                self.rag_watcher = None
            if new_rag.enabled and new_rag.folders:
                conn_cache = getattr(getattr(self, "connectors", None), "cache_dir", None)
                self.rag_watcher = SecondBrainWatcher(
                    self.rag_index,
                    folders=effective_rag_folders(
                        new_rag.folders,
                        cache_dir=conn_cache,
                        rag_index=self.rag_index,
                    ),
                    poll_interval_seconds=new_rag.poll_interval_seconds,
                )
                if not self._stop_event.is_set():
                    self.rag_watcher.start()
        self.vision.config = new_cfg.brain

        self._config_mtime_ns = self._stat_config_mtime()
        logger.info("Hot-reloaded config from %s", self.config_path)
        if not self._is_speaking.is_set():
            self._hud("idle", "Perla · Reloaded", "config.yaml updated live")
        return True

    def _config_watcher(self) -> None:
        """Background thread polling config.yaml mtime (~0% CPU) for live hot-reload."""
        while not self._stop_event.is_set():
            try:
                if self.config.conversation.hot_reload and self.config_path.is_file():
                    mtime = self._stat_config_mtime()
                    if mtime and mtime != self._config_mtime_ns:
                        # Short debounce so editors finish writing before we parse
                        time.sleep(0.15)
                        try:
                            self.reload_config()
                        except Exception as exc:
                            self._config_mtime_ns = self._stat_config_mtime()
                            logger.warning("Hot config reload failed (watcher kept alive): %s", exc)
                            log_event("config_hot_reload_error", level="WARNING", error=str(exc))
            except Exception as exc:
                logger.warning("Config watcher tick error (kept alive): %s", exc)
                log_event("config_watcher_error", level="WARNING", error=str(exc))
            self._stop_event.wait(timeout=1.0)

    def _cancel_hud_reset_timer(self) -> None:
        """Cancel any pending transient HUD auto-reset timer cleanly."""
        lock = getattr(self, "_hud_reset_lock", None)
        if lock is None:
            return
        with lock:
            self._hud_state_gen = getattr(self, "_hud_state_gen", 0) + 1
            timer = getattr(self, "_hud_reset_timer", None)
            self._hud_reset_timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _hud(
        self,
        state: str,
        title: str,
        subtitle: str = "",
        *,
        mode: Optional[str] = None,
        speaker_muted: Optional[bool] = None,
    ) -> None:
        muted_ev = getattr(self, "_muted_event", None)
        if state != "muted" and muted_ev is not None and muted_ev.is_set():
            return

        hud_kwargs: dict[str, Any] = {
            "state": state,
            "title": title,
            "subtitle": subtitle,
            "backend": self.backend,
        }
        if mode is not None:
            hud_kwargs["mode"] = mode
        if speaker_muted is not None:
            hud_kwargs["speaker_muted"] = speaker_muted

        lock = getattr(self, "_hud_reset_lock", None)
        gen = 0
        prev_timer: Optional[threading.Timer] = None
        if lock is not None:
            with lock:
                if state != "muted" and muted_ev is not None and muted_ev.is_set():
                    return
                self._hud_state_gen = getattr(self, "_hud_state_gen", 0) + 1
                gen = self._hud_state_gen
                prev_timer = getattr(self, "_hud_reset_timer", None)
                self._hud_reset_timer = None
                self.hud.update(**hud_kwargs)
        else:
            self.hud.update(**hud_kwargs)
        if prev_timer is not None:
            try:
                prev_timer.cancel()
            except Exception:
                pass

        reset_sec = float(getattr(self, "_hud_action_reset_sec", 0.0) or 0.0)
        if state == "action" and lock is not None and reset_sec > 0.0:
            stop_ev = getattr(self, "_stop_event", None)
            if stop_ev is not None and stop_ev.is_set():
                return

            def _reset_if_unchanged(expected_gen: int = gen) -> None:
                with lock:
                    if getattr(self, "_hud_state_gen", 0) != expected_gen:
                        return
                    self._hud_reset_timer = None
                if (
                    (getattr(self, "_stop_event", None) is not None and self._stop_event.is_set())
                    or (getattr(self, "_muted_event", None) is not None and self._muted_event.is_set())
                    or (
                        getattr(self, "_is_speaking", None) is not None
                        and self._is_speaking.is_set()
                    )
                    or (
                        getattr(self, "_follow_up_event", None) is not None
                        and self._follow_up_event.is_set()
                    )
                ):
                    return
                wake_phrase = "Hey Perla"
                cfg = getattr(self, "config", None)
                if cfg is not None and getattr(cfg, "wake", None) is not None:
                    wake_phrase = cfg.wake.phrase.title()
                self._hud("idle", "Perla · Ready", f'Say "{wake_phrase}" · ⌥Space talk')

            timer = threading.Timer(reset_sec, _reset_if_unchanged)
            timer.daemon = True
            timer.name = "perla-hud-reset"
            with lock:
                if getattr(self, "_hud_state_gen", 0) == gen and not (
                    stop_ev is not None and stop_ev.is_set()
                ):
                    self._hud_reset_timer = timer
                    timer.start()

    def _is_speech_chunk(
        self,
        chunk: np.ndarray,
        rms_threshold: float,
        vad_threshold: float,
        use_vad: bool = True,
    ) -> bool:
        """Two-stage gate: continuously feed Silero ONNX VAD so LSTM state stays fresh, gated by RMS floor."""
        f32 = chunk.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(f32 ** 2)))
        if use_vad and self.config.conversation.vad_enabled and self.vad.is_loaded:
            prob = self.vad.speech_prob(chunk, sample_rate=self.config.audio.sample_rate)
            return (rms >= rms_threshold) and (prob >= vad_threshold)
        return rms >= rms_threshold

    def _drain_speak_queue(self) -> None:
        while True:
            try:
                self._speak_queue.get_nowait()
            except queue.Empty:
                break

    def _put_speak_queue(self, item: Any) -> None:
        """Enqueue a speech item without blocking; drop oldest item if the bounded queue is full."""
        lock = getattr(self, "_speak_queue_lock", None)
        if lock is None:
            try:
                self._speak_queue.put_nowait(item)
            except queue.Full:
                try:
                    self._speak_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._speak_queue.put_nowait(item)
                except queue.Full:
                    pass
            return
        with lock:
            try:
                self._speak_queue.put_nowait(item)
            except queue.Full:
                try:
                    self._speak_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._speak_queue.put_nowait(item)
                except queue.Full:
                    pass

    def _play_wake_cue(self, *, blocking: bool = False) -> None:
        """Play wake earcon unless speaker output or global mute is active."""
        if self._speaker_muted_event.is_set() or self._muted_event.is_set():
            return
        self.cues.play_wake(blocking=blocking)

    def _play_send_cue(self) -> None:
        """Play prompt-sent earcon unless speaker output or global mute is active."""
        if self._speaker_muted_event.is_set() or self._muted_event.is_set():
            return
        self.cues.play_send()

    def _enqueue_speech(
        self,
        text: str,
        *,
        record_latency: bool = False,
        follow_up: bool = True,
    ) -> None:
        """Queue a spoken message tagged with latency and follow-up listening metadata."""
        if not text:
            return
        if self._speaker_muted_event.is_set():
            text_no_eval, _eval = parse_and_strip_mentor_eval(str(text))
            cleaned = clean_for_speech(text_no_eval) if text_no_eval else ""
            if cleaned and not self._muted_event.is_set():
                self._last_spoken_text = cleaned
                self._hud("action", "Perla", cleaned)
            return
        self._put_speak_queue(
            _QueuedSpeech(
                str(text),
                record_latency=record_latency,
                follow_up=follow_up,
            )
        )

    def _write_chat_output(self, text: str) -> None:
        """Display full clean structured text in terminal chat (skipped in headless or active raw TUI PTY)."""
        clean = (text or "").strip()
        if not clean:
            return
        self._last_written_reply = clean
        if self.headless or self._has_active_pty():
            return
        with self._stdout_lock:
            try:
                sys.stdout.write(f"\nPerla: {clean}\n")
                sys.stdout.flush()
            except Exception:
                pass

    def _select_spoken_text(
        self,
        full_text: str,
        *,
        spoken_summary: str = "",
        preserve_verbatim: bool = False,
    ) -> str:
        """Choose full detailed speech in Study mode (or protected HITL prompts), or crisp spoken speech otherwise."""
        raw = (full_text or "").strip()
        if not raw:
            return ""
        if (
            preserve_verbatim
            or self.modes.allows_detailed_speech
            or _is_protected_spoken_prompt(raw)
        ):
            return clean_for_speech(raw)
        if spoken_summary and spoken_summary.strip():
            return condense_for_speech(spoken_summary.strip(), mode=self.modes.name)
        return condense_for_speech(raw, mode=self.modes.name)

    def _cancel_backchannel(self) -> None:
        lock = getattr(self, "_backchannel_lock", None)
        if lock is None:
            return
        with lock:
            bc = getattr(self, "_active_backchannel", None)
            self._active_backchannel = None
            bc_cancel = getattr(self, "_active_bc_cancel", None)
            self._active_bc_cancel = None
        if bc_cancel is not None:
            bc_cancel.set()
        if bc is not None:
            bc.cancel()

    def _arm_barge_in(self) -> None:
        """Arm barge-in only when real TTS PCM audio begins playing (never during synthesis fetch)."""
        self._tts_fetching.clear()
        if not self._barge_in_armed.is_set():
            self._tts_audio_started_ts = time.monotonic()
            self._barge_in_armed.set()

    def _disarm_barge_in(self, *, fetching: bool = False) -> None:
        """Disarm barge-in and clear playback onset timestamp."""
        self._barge_in_armed.clear()
        self._tts_audio_started_ts = 0.0
        self._current_tts_rms = 0.0
        if fetching:
            self._tts_fetching.set()
        else:
            self._tts_fetching.clear()

    def _reset_turn_timing(self) -> None:
        """Clear pending turn latency timestamps so stale turns never record bogus outliers."""
        self._turn_sent_ts = 0.0
        self._turn_stt_ms = None

    def _clear_inflight_query(
        self,
        gen: Optional[int] = None,
        *,
        keep_cancel_grace: bool = False,
    ) -> None:
        """Mark the current (or specific-generation) in-flight query as answered/cleared."""
        with self._inflight_lock:
            if gen is None or gen == self._inflight_gen:
                self._inflight_answered = True
                self._inflight_query = ""
                self._inflight_ts = 0.0
                self._inflight_supersede_count = 0
                if gen is None and not keep_cancel_grace:
                    self._pty_cancel_grace_until = 0.0

    def _abort_inflight_and_sleep(self) -> None:
        """Cancel any active in-flight brain/PTY query, stop speech, and return cleanly to standby."""
        self._cancel_backchannel()
        had_inflight = self._has_unanswered_inflight_query()
        self._consecutive_empty_follow_ups = 0
        self._reset_turn_timing()
        self._follow_up_event.clear()
        self._barge_in_audio = None
        if had_inflight or self._stream_turn_active.is_set():
            self._speech_gen += 1
            self._brain_cancel_event.set()
            self._drain_speak_queue()
            self.playback.stop()
            MacOSFallbackTTS.stop()
            sent_pty_cancel = False
            if had_inflight and not self.is_standalone and self._has_active_pty():
                self._cancel_inflight_pty_generation()
                with self._inflight_lock:
                    self._pty_cancel_grace_until = time.monotonic() + 0.6
                sent_pty_cancel = True
            self._clear_inflight_query(keep_cancel_grace=sent_pty_cancel)
            log_event("inflight_cancelled_sleep", backend=self.backend)
        else:
            self._clear_inflight_query()
        if not self._muted_event.is_set():
            self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}"')

    def _restore_inflight_hud(self) -> None:
        """Restore Thinking HUD after dropping noise while a query is still in-flight."""
        if (
            self._stop_event.is_set()
            or self._muted_event.is_set()
            or self._is_speaking.is_set()
            or self._follow_up_event.is_set()
        ):
            return
        if self._has_inflight_query():
            with self._inflight_lock:
                inflight_q = (self._inflight_query or "").strip()
            self._hud(
                "processing",
                "Perla · Thinking...",
                inflight_q[:80] or "Working on your request...",
            )
        else:
            self._hud(
                "idle",
                "Perla · Ready",
                f'Say "{self.config.wake.phrase.title()}" · ⌥Space talk',
            )

    def _has_inflight_query(self) -> bool:
        """Return True when a prior LLM query is still in-flight & unanswered within the supersede window."""
        supersede_window = float(
            getattr(self, "_supersede_window_seconds", _SUPERSEDE_WINDOW_SECONDS)
        )
        with self._inflight_lock:
            return bool(
                not self._inflight_answered
                and self._inflight_query
                and (time.monotonic() - self._inflight_ts) <= supersede_window
            )

    def _has_unanswered_inflight_query(self) -> bool:
        """Return True when an unanswered query is still active (including long-running >20s PTY turns)."""
        max_age = max(float(_MAX_TURN_SENT_AGE_SECONDS), 600.0)
        with self._inflight_lock:
            return bool(
                not self._inflight_answered
                and self._inflight_query
                and (time.monotonic() - self._inflight_ts) <= max_age
            )

    def _has_active_pty(self) -> bool:
        """Return True when a live interactive PTY (agy/claude) is attached and running."""
        if self.is_standalone or self._stop_event.is_set():
            return False
        if self._master_fd is None and self._win_pty is None:
            return False
        if self._win_pty is not None and hasattr(self._win_pty, "isalive"):
            try:
                if not self._win_pty.isalive():
                    return False
            except Exception:
                return False
        if self._child_pid is not None and sys.platform != "win32":
            try:
                os.kill(self._child_pid, 0)
            except OSError:
                return False
        return True

    def _cancel_inflight_pty_generation(self) -> None:
        """Send Escape (0x1b) to cancel active generation in `agy`/`claude` TUI without exiting."""
        if not self._has_active_pty():
            return
        sent = False
        if self._win_pty is not None:
            with self._write_lock:
                try:
                    self._win_pty.write("\x1b")
                    sent = True
                except Exception as exc:
                    logger.debug("Windows ConPTY Escape cancel failed: %s", exc)
        else:
            fd = self._master_fd
            if fd is not None:
                with self._write_lock:
                    try:
                        os.write(fd, b"\x1b")
                        sent = True
                    except OSError as exc:
                        logger.debug("PTY Escape cancel failed: %s", exc)
        if sent:
            time.sleep(0.12)

    def _log_turn_summary(
        self,
        *,
        route: str,
        stt_ms: Optional[float] = None,
        llm_ms: Optional[float] = None,
        tts_ms: Optional[float] = None,
        total_ms: Optional[float] = None,
        preview: str = "",
    ) -> None:
        """Emit a single-line INFO turn_summary for per-turn latency and routing observability."""
        stt_i = max(0, int(round(float(stt_ms or 0.0))))
        llm_i = max(0, int(round(float(llm_ms or 0.0))))
        tts_i = max(0, int(round(float(tts_ms or 0.0))))
        if total_ms is None:
            total_i = stt_i + llm_i + tts_i
        else:
            total_i = max(0, int(round(float(total_ms))))
        clean_preview = re.sub(r"\s+", " ", (preview or "").strip())[:80]
        logger.info(
            "turn_summary route=%s stt_ms=%d llm_ms=%d tts_ms=%d total_ms=%d preview=%r",
            route,
            stt_i,
            llm_i,
            tts_i,
            total_i,
            clean_preview,
        )
        log_event(
            "turn_summary",
            route=route,
            stt_ms=stt_i,
            llm_ms=llm_i,
            tts_ms=tts_i,
            total_ms=total_i,
        )

    def _record_turn_latency(self, tts_t0: float) -> None:
        """Record STT/LLM/TTS latency once per turn, ignoring stale _turn_sent_ts (>180s)."""
        sent_ts = self._turn_sent_ts
        if sent_ts <= 0.0:
            return
        now = time.monotonic()
        age_sec = now - sent_ts
        if age_sec < 0.0 or age_sec > _MAX_TURN_SENT_AGE_SECONDS:
            logger.debug(
                "Resetting stale _turn_sent_ts (age=%.1fs > %.1fs)",
                age_sec,
                _MAX_TURN_SENT_AGE_SECONDS,
            )
            self._reset_turn_timing()
            return
        tts_first_ms = max(0.0, (now - tts_t0) * 1000.0)
        self._last_turn_tts_ms = tts_first_ms
        llm_ms = max(0.0, (self._speak_started_at - sent_ts) * 1000.0)
        if llm_ms > (_MAX_TURN_SENT_AGE_SECONDS * 1000.0):
            self._reset_turn_timing()
            return
        stt_ms = self._turn_stt_ms
        total_ms = (stt_ms or 0.0) + llm_ms + tts_first_ms
        self.profiler.record(
            mode="llm",
            backend=self.backend,
            stt_ms=stt_ms,
            llm_ms=llm_ms,
            tts_first_ms=tts_first_ms,
            total_ms=total_ms,
        )
        lat_parts = []
        if stt_ms is not None:
            lat_parts.append(f"STT {int(stt_ms)}ms")
        lat_parts.append(f"LLM {llm_ms / 1000.0:.1f}s")
        lat_parts.append(f"TTS {int(tts_first_ms)}ms")
        self.hud.update(latency=" · ".join(lat_parts))
        turn_route = str(getattr(self, "_last_turn_route", "") or self.backend or "pty")
        if turn_route != "fast_voice":
            self._log_turn_summary(
                route=turn_route,
                stt_ms=stt_ms,
                llm_ms=llm_ms,
                tts_ms=tts_first_ms,
                total_ms=total_ms,
                preview=self._last_spoken_text,
            )
        self._reset_turn_timing()

    def trigger_barge_in(self, pre_roll: Optional[list[np.ndarray]] = None) -> None:
        """Immediately interrupt active TTS playback and in-flight standalone stream."""
        if pre_roll:
            self._barge_in_audio = list(pre_roll)
        self._disarm_barge_in()
        self._reset_turn_timing()
        self._speech_gen += 1
        self._barge_in_event.set()
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        self.playback.stop()
        MacOSFallbackTTS.stop()
        self._drain_speak_queue()
        log_event("barge_in", backend=self.backend)

    @property
    def is_muted(self) -> bool:
        return self._muted_event.is_set()

    def _reset_wake_detectors(self) -> None:
        """Reset streaming VAD and KWS state cleanly (safe on mock objects)."""
        try:
            self.vad.reset()
        except Exception:
            pass
        if hasattr(self.kws, "reset"):
            try:
                self.kws.reset()
            except Exception:
                pass

    def _restart_capture_safely(self, reason: str) -> bool:
        """Restart microphone capture cleanly on the voice thread (with fallback for mocks)."""
        if self._stop_event.is_set():
            return False
        self._reset_wake_detectors()
        try:
            if hasattr(self.capture, "restart"):
                self.capture.restart()
            else:
                self.capture.stop()
                self.capture.start()
            self.capture.drain()
            if reason == "unmute":
                logger.info("AudioCapture restarted after unmute")
            elif reason == "stalled":
                logger.warning("AudioCapture restarted after stall")
            else:
                logger.info("AudioCapture restarted (%s)", reason)
            log_event("capture_restarted", reason=reason)
            return True
        except Exception as exc:
            logger.warning("AudioCapture restart failed (%s): %s", reason, exc)
            log_event("capture_restart_failed", level="WARNING", reason=reason, error=str(exc))
            return False

    def _on_travel_mode_change(self, enabled: bool) -> None:
        """Travel mode pauses the voice pipeline (mic/wake/STT); only undo a mute that travel mode made."""
        with self._travel_lock:
            if enabled:
                if not self._muted_event.is_set():
                    self.toggle_mute(True)
                    self._travel_muted = True
                    self._hud("muted", "Perla · Travel mode", "Voice paused, Telegram active")
            elif self._travel_muted:
                self._travel_muted = False
                if self._muted_event.is_set():
                    self.toggle_mute(False)

    def toggle_mute(self, muted: Optional[bool] = None) -> bool:
        """Toggle or explicitly set global Perla mute (pauses mic + stops TTS)."""
        target = (not self._muted_event.is_set()) if muted is None else bool(muted)
        if target:
            self._muted_event.set()
            self._capture_needs_restart.clear()
            self._disarm_barge_in()
            self._reset_turn_timing()
            self._clear_inflight_query()
            self._consecutive_empty_follow_ups = 0
            self._follow_up_event.clear()
            self._ptt_event.clear()
            with self._ptt_hold_lock:
                self._ptt_hold_gen += 1
                self._ptt_hold_active.clear()
                self._ptt_hold_finish_event.clear()
                self._ptt_hold_release_to_auto_event.clear()
            self._dictate_event.clear()
            self._barge_in_audio = None
            self._speech_gen += 1
            self._barge_in_event.set()
            self._brain_cancel_event.set()
            self._cancel_backchannel()
            self.playback.stop()
            MacOSFallbackTTS.stop()
            self._drain_speak_queue()
            self.capture.drain()
            self._hud("muted", "Perla · Muted", "Press ⌥⇧M or click menu bar to unmute")
            logger.info("Perla muted")
        else:
            self._barge_in_event.clear()
            self._brain_cancel_event.clear()
            self._follow_up_event.clear()
            self._barge_in_audio = None
            self._consecutive_empty_follow_ups = 0
            self._reset_wake_detectors()
            if (
                self._is_speaking.is_set()
                and not bool(getattr(self.playback, "is_playing", False))
                and not self._tts_fetching.is_set()
            ):
                self._is_speaking.clear()
            self._capture_needs_restart.set()
            self._muted_event.clear()
            self.capture.drain()
            self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}" · ⌥⇧M mute')
            logger.info("Perla unmuted")
        return target

    def toggle_speaker_mute(self, muted: Optional[bool] = None) -> bool:
        """Toggle or explicitly set Perla speaker-only mute (mic stays active, TTS silenced)."""
        target = (not self._speaker_muted_event.is_set()) if muted is None else bool(muted)
        if target:
            was_speaking = (
                self._is_speaking.is_set()
                or self._tts_fetching.is_set()
                or bool(getattr(self.playback, "is_playing", False))
            )
            self._speaker_muted_event.set()
            self._disarm_barge_in()
            self._speech_gen += 1
            if was_speaking:
                self._barge_in_event.set()
            else:
                self._barge_in_event.clear()
            self._cancel_backchannel()
            self.playback.stop()
            MacOSFallbackTTS.stop()
            self._drain_speak_queue()
            self._follow_up_event.clear()
            self._is_speaking.clear()
            if self._muted_event.is_set():
                self.hud.update(speaker_muted=True)
            else:
                self._hud(
                    "action",
                    "Perla · Speaker Muted",
                    "Speaker muted — listening silently",
                    speaker_muted=True,
                )
            logger.info("Perla speaker muted (mic active)")
        else:
            self._speaker_muted_event.clear()
            self._barge_in_event.clear()
            if self._muted_event.is_set():
                self.hud.update(speaker_muted=False)
            else:
                self._hud(
                    "action",
                    "Perla · Speaker Unmuted",
                    "Speaker unmuted",
                    speaker_muted=False,
                )
            logger.info("Perla speaker unmuted")
        return target

    def trigger_push_to_talk(self) -> None:
        """Start listening immediately via ⌥Space hotkey without needing 'Hey Perla'."""
        self.pause_active_tour_for_doubt()
        if self._muted_event.is_set():
            self._reset_wake_detectors()
            self._capture_needs_restart.set()
            self._muted_event.clear()
        if (
            self._is_speaking.is_set()
            and not bool(getattr(self.playback, "is_playing", False))
            and not self._tts_fetching.is_set()
        ):
            self._is_speaking.clear()
        self._disarm_barge_in()
        self._reset_turn_timing()
        self._consecutive_empty_follow_ups = 0
        self._speech_gen += 1
        self._barge_in_event.set()
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        self.playback.stop()
        MacOSFallbackTTS.stop()
        self._drain_speak_queue()
        self._follow_up_event.clear()
        with self._ptt_hold_lock:
            self._ptt_hold_gen += 1
            self._ptt_hold_active.clear()
            self._ptt_hold_finish_event.clear()
            self._ptt_hold_release_to_auto_event.clear()
        self._ptt_event.set()
        self._hud("listening", "Perla · Push-to-Talk", "Bolna shuru karo...")

    def trigger_ptt_hold_start(self) -> None:
        """Begin Hold-to-Talk continuous recording on ⌥Space press (idempotent on key-repeat)."""
        with self._ptt_hold_lock:
            if self._ptt_hold_active.is_set():
                return
            self._ptt_hold_gen += 1
            self._ptt_hold_finish_event.clear()
            self._ptt_hold_release_to_auto_event.clear()
            self._ptt_hold_started_at = time.monotonic()
            self._ptt_hold_active.set()
        self.pause_active_tour_for_doubt()
        if self._muted_event.is_set():
            self._reset_wake_detectors()
            self._capture_needs_restart.set()
            self._muted_event.clear()
        if (
            self._is_speaking.is_set()
            and not bool(getattr(self.playback, "is_playing", False))
            and not self._tts_fetching.is_set()
        ):
            self._is_speaking.clear()
        self._disarm_barge_in()
        self._reset_turn_timing()
        self._consecutive_empty_follow_ups = 0
        self._speech_gen += 1
        self._barge_in_event.set()
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        self.playback.stop()
        MacOSFallbackTTS.stop()
        self._drain_speak_queue()
        self._follow_up_event.clear()
        self._ptt_event.set()
        self._hud(
            "listening",
            "Perla · Hold-to-Talk",
            "Keep holding ⌥Space... release when done",
        )

    def trigger_ptt_hold_end(self) -> None:
        """Finish Hold-to-Talk recording on long ⌥Space release so captured audio transcribes immediately."""
        with self._ptt_hold_lock:
            self._ptt_hold_release_to_auto_event.clear()
            self._ptt_hold_finish_event.set()
            self._ptt_hold_active.clear()

    def trigger_ptt_hold_release_to_auto(self) -> None:
        """Release Hold-to-Talk lock after a quick ⌥Space tap so normal auto-VAD finishes the utterance."""
        with self._ptt_hold_lock:
            self._ptt_hold_finish_event.clear()
            self._ptt_hold_release_to_auto_event.set()
            self._ptt_hold_active.clear()
        if not self._muted_event.is_set() and not self._stop_event.is_set():
            self._hud("listening", "Perla · Push-to-Talk", "Bolna shuru karo...")

    def _on_dictation_state_change(self, hud_state: str, title: str, subtitle: str) -> None:
        if self._muted_event.is_set() or self._stop_event.is_set():
            return
        self._hud(hud_state, title, subtitle)

    def _dictation_polish_fn(
        self,
        raw_text: str,
        system_prompt: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        timeout_s: Optional[float] = None,
    ) -> str:
        """Lightweight fast LLM polish reusing existing configured Brain / AppleFM with shared monotonic deadline."""
        budget = max(0.2, float(timeout_s if timeout_s is not None else self.config.dictation.llm_timeout_s))
        deadline = time.monotonic() + budget
        if cancel_event is not None and cancel_event.is_set():
            return ""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": raw_text},
        ]
        try:
            if self.brain is not None:
                chain = self.brain.get_provider_chain()
            else:
                chain = resolve_provider_chain(
                    self.config.brain,
                    secrets_path=self.config.brain.secrets_file,
                )
        except Exception:
            chain = []

        if not chain:
            return ""

        # Enforce one shared monotonic deadline across the entire provider chain
        for provider in chain:
            if cancel_event is not None and cancel_event.is_set():
                return ""
            rem = deadline - time.monotonic()
            if rem <= 0.05:
                return ""
            if provider.name == "apple-fm":
                if self.brain is not None and self.brain._apple_fm_client is not None:
                    try:
                        res = self.brain._apple_fm_client.stream_chat(
                            messages,
                            timeout=rem,
                            cancel_event=cancel_event,
                        )
                        if res.content and not res.cancelled:
                            return res.content.strip()
                    except Exception:
                        continue
                continue
            try:
                res = self._dictation_http_client.stream_chat(
                    provider,
                    messages,
                    temperature=0.2,
                    max_tokens=256,
                    timeout=rem,
                    cancel_event=cancel_event,
                )
                if res.content and not res.cancelled:
                    return res.content.strip()
            except Exception:
                continue
        return ""

    def trigger_dictation_toggle(self) -> None:
        """Toggle Perla Flow universal voice-to-cursor dictation (⌥D on macOS / Alt+Shift+D on Windows)."""
        if not self.config.dictation.enabled:
            self._hud("action", "Perla · Dictation Off", "Enable dictation in config.yaml")
            return

        # Second press while actively listening finishes recording immediately so text injects right away
        if self.dictation.state == "listening":
            self._dictate_stop_event.set()
            return

        # Second press before the main loop has even started listening cancels the queued toggle cleanly
        if self._dictate_event.is_set() and self.dictation.state == "idle":
            self._dictate_event.clear()
            self._dictate_stop_event.clear()
            if not self._muted_event.is_set():
                self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}" · ⌥D dictate')
            return

        if self.dictation.is_active:
            return

        if self._muted_event.is_set():
            self._reset_wake_detectors()
            self._capture_needs_restart.set()
            self._muted_event.clear()
        if (
            self._is_speaking.is_set()
            and not bool(getattr(self.playback, "is_playing", False))
            and not self._tts_fetching.is_set()
        ):
            self._is_speaking.clear()
        self._disarm_barge_in()
        self._reset_turn_timing()
        self._consecutive_empty_follow_ups = 0
        self._speech_gen += 1
        self._barge_in_event.set()
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        self.playback.stop()
        MacOSFallbackTTS.stop()
        self._drain_speak_queue()
        self._follow_up_event.clear()
        self._ptt_event.clear()
        with self._ptt_hold_lock:
            self._ptt_hold_gen += 1
            self._ptt_hold_active.clear()
            self._ptt_hold_finish_event.clear()
            self._ptt_hold_release_to_auto_event.clear()
        self._dictate_stop_event.clear()
        self._dictate_event.set()
        self._hud("dictating", "Perla · Dictating", "Bolna shuru karo... (⌥D finish)")

    def trigger_stop_now(self) -> None:
        """Emergency stop (⌥⇧S): stop TTS immediately, cancel inflight PTY/brain turn & backchannel, drain queue."""
        had_inflight = self._has_unanswered_inflight_query()
        with self._backchannel_lock:
            had_backchannel = self._active_backchannel is not None
        had_dictation = bool(
            self._dictate_event.is_set()
            or (hasattr(self, "dictation") and self.dictation is not None and self.dictation.is_active)
        )
        had_active = bool(
            had_inflight
            or self._stream_turn_active.is_set()
            or self._is_speaking.is_set()
            or self._tts_fetching.is_set()
            or (getattr(self.playback, "is_playing", False) is True)
            or not self._speak_queue.empty()
            or had_backchannel
            or had_dictation
            or self._ptt_event.is_set()
            or self._ptt_hold_active.is_set()
            or self._follow_up_event.is_set()
            or self.commands.has_pending_confirmation
            or self.browser_gate.has_pending
        )

        self._disarm_barge_in()
        self._reset_turn_timing()
        self._consecutive_empty_follow_ups = 0
        self._speech_gen += 1
        if had_active:
            self._manual_stop_event.set()
        self._barge_in_event.set()
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        self._follow_up_event.clear()
        self._ptt_event.clear()
        with self._ptt_hold_lock:
            self._ptt_hold_gen += 1
            self._ptt_hold_active.clear()
            self._ptt_hold_finish_event.clear()
            self._ptt_hold_release_to_auto_event.clear()
        self._dictate_event.clear()
        self._dictate_stop_event.set()
        if hasattr(self, "dictation") and self.dictation is not None:
            self.dictation.cancel()
        self.playback.stop()
        MacOSFallbackTTS.stop()
        self._drain_speak_queue()

        sent_pty_cancel = False
        if had_inflight:
            had_active_pty = (not self.is_standalone) and self._has_active_pty()
            self._cancel_inflight_pty_generation()
            if had_active_pty:
                with self._inflight_lock:
                    self._pty_cancel_grace_until = time.monotonic() + 0.6
                sent_pty_cancel = True
        self._clear_inflight_query(keep_cancel_grace=sent_pty_cancel)

        if self.commands.has_pending_confirmation:
            self.commands.handle("cancel")
        if self.browser_gate.has_pending:
            self.browser_gate.cancel_pending()
        if not self._muted_event.is_set():
            if had_active:
                self._hud("action", "Perla · Stopped", "Cancelled active response")
            else:
                self._hud("action", "Perla · Ready", "Already idle")

    def set_edge_voice_live(self, voice_name: str) -> None:
        """Switch Edge TTS voice live from the menu bar (and persist in config.yaml)."""
        if not voice_name:
            return
        with self._config_lock:
            self.config.tts.engine = "edge"
            self.config.tts.edge_voice = voice_name
            rate = self.config.tts.edge_rate
        new_tts = EdgeTTSEngine(voice=voice_name, rate=rate)
        try:
            new_tts.load()
        except Exception as e:
            logger.warning("Menu voice switch load failed (%s)", e)
        with self._tts_lock:
            old_tts = self.tts
            self.tts = new_tts
            old_edge_fb = self._edge_fallback_tts
            self._edge_fallback_tts = None
        if old_tts is not None and old_tts is not new_tts and hasattr(old_tts, "close"):
            try:
                old_tts.close()
            except Exception:
                pass
        if old_edge_fb is not None and old_edge_fb is not old_tts and hasattr(old_edge_fb, "close"):
            try:
                old_edge_fb.close()
            except Exception:
                pass
        self.backchannels.set_voice_key(voice_name)
        self._warm_backchannels_async()
        # Persist cleanly to config.yaml if present
        if self.config_path.is_file():
            try:
                raw = self.config_path.read_text(encoding="utf-8")
                updated = re.sub(
                    r'(^\s*edge_voice:\s*)"[^"]*"',
                    rf'\1"{voice_name}"',
                    raw,
                    count=1,
                    flags=re.MULTILINE,
                )
                if updated != raw:
                    self.config_path.write_text(updated, encoding="utf-8")
                    self._config_mtime_ns = self._stat_config_mtime()
            except OSError:
                pass
        self.hud.update(
            state="idle" if not self._muted_event.is_set() else "muted",
            title="Perla · Voice Updated",
            subtitle=voice_name,
            backend=self.backend,
            voice=voice_name,
        )

    def handle_hud_action(self, action: str, value: Optional[str] = None) -> None:
        """Handle actions emitted from hover buttons, menu bar, or global hotkeys."""
        logger.info("HUD action received: %s", action)
        if action == "toggle_mute":
            self.toggle_mute()
        elif action == "toggle_speaker_mute":
            self.toggle_speaker_mute()
        elif action == "push_to_talk":
            self.trigger_push_to_talk()
        elif action == "ptt_hold_start":
            self.trigger_ptt_hold_start()
        elif action == "ptt_hold_end":
            self.trigger_ptt_hold_end()
        elif action == "ptt_hold_release_to_auto":
            self.trigger_ptt_hold_release_to_auto()
        elif action == "dictate_toggle":
            self.trigger_dictation_toggle()
        elif action == "stop_now":
            self.trigger_stop_now()
        elif action == "set_voice" and value:
            self.set_edge_voice_live(value)
        elif action == "set_mode" and value:
            self.set_voice_mode(value, announce=True)
        elif action == "toggle_dry_run":
            self.commands.safety.dry_run = not self.commands.safety.dry_run
            dr = self.commands.safety.dry_run
            self.hud.update(
                state="idle" if not self._muted_event.is_set() else "muted",
                title="Perla · Dry-Run ON" if dr else "Perla · Dry-Run OFF",
                subtitle="Preview mode enabled" if dr else "Live desktop actions enabled",
                backend=self.backend,
                dry_run=dr,
            )
        elif action == "capture_screen":
            if not self._stop_event.is_set():
                self._register_worker_thread(
                    threading.Thread(
                        target=self._handle_screen_request,
                        args=("Check what is on my screen and help with anything important.",),
                        name="perla-screen",
                        daemon=True,
                    )
                ).start()
        elif action == "run_diagnostics":
            if not self._stop_event.is_set():
                self._register_worker_thread(
                    threading.Thread(
                        target=self._handle_diagnostics_request,
                        name="perla-diagnostics",
                        daemon=True,
                    )
                ).start()
        elif action == "quit":
            self._stop_event.set()

    def _handle_diagnostics_request(self) -> str:
        """Run in-process `perla-doctor` checks safely and speak a concise summary aloud."""
        self._hud("processing", "Perla · Diagnostics...", "System aur audio check chal raha hai...")
        report, spoken = run_voice_diagnostics(self.config_path, check_screen=False)
        ok = bool(report.get("ok"))
        log_event("voice_diagnostics", ok=ok, check_count=len(report.get("checks") or []))
        self._hud(
            "action" if ok else "error",
            "Perla · Diagnostics OK" if ok else "Perla · Diagnostics Warning",
            spoken,
        )
        if spoken and not self._muted_event.is_set():
            self._enqueue_speech(spoken, record_latency=False)
        return spoken

    def _on_timer_fired(self, title: str, message: str) -> None:
        """Notify HUD + speak aloud when a hands-free timer/reminder finishes (never wakes Perla)."""
        self._hud("action", title, message)
        if not self._muted_event.is_set() and not self._stop_event.is_set():
            self._enqueue_speech(message, record_latency=False, follow_up=False)

    @property
    def voice_mode(self) -> str:
        """Current active voice mode name (`normal`, `brief`, `study`, `drill`, `focus`)."""
        return self.modes.name

    @voice_mode.setter
    def voice_mode(self, mode_name: str) -> None:
        self.modes.set_mode(mode_name)

    @staticmethod
    def _is_tour_doubt_resume_phrase(text: str) -> bool:
        return _is_tour_doubt_resume_phrase(text)

    @staticmethod
    def _is_deictic_visual_doubt(text: str) -> bool:
        return _is_deictic_visual_doubt(text)

    def start_guided_tour(
        self,
        steps: Sequence[Any],
        *,
        lesson_id: str = "",
        lesson_topic: str = "",
        lesson_url: str = "",
        interactive: bool = True,
        pace: str = "auto",
        allow_clicks: bool = True,
        pointer: Optional[Any] = None,
        anchor_tracker: Optional[Any] = None,
        background: bool = True,
    ) -> Any:
        """Run a synchronized V3 GuidedTeachingRunner in-process sharing TTS, playback & MentorStore."""
        self.stop_active_tour()
        mentor_store = getattr(self.mentor, "store", None) if self.mentor is not None else None
        mentor_vault_sync = (
            getattr(self.mentor, "vault_sync", None) if self.mentor is not None else None
        ) or getattr(self, "mentor_vault_sync", None)
        runner = GuidedTeachingRunner(
            pointer=pointer,
            tts_engine=self.tts,
            playback=self.playback,
            allow_clicks=allow_clicks,
            interactive=interactive,
            pace=pace,
            context_file=self._active_tour_context_path,
            lesson_id=lesson_id,
            lesson_topic=lesson_topic,
            lesson_url=lesson_url,
            mentor_store=mentor_store,
            mentor_vault_sync=mentor_vault_sync,
            handoff_file=self._mentor_handoff_path,
            anchor_tracker=(
                anchor_tracker if anchor_tracker is not None else SelfHealingAnchorTracker()
            ),
            on_feynman_capture=self._capture_feynman_explain_back,
        )

        def _run_tour() -> Any:
            try:
                return runner.run_steps(steps)
            finally:
                close_fn = getattr(runner, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception as exc:
                        logger.debug("Guided tour runner.close() error: %s", exc)
                with self._active_tour_lock:
                    if self._active_tour_runner is runner:
                        self._active_tour_runner = None
                        self._active_tour_in_doubt = False
                        if self._active_tour_thread is threading.current_thread():
                            self._active_tour_thread = None

        with self._active_tour_lock:
            self._active_tour_runner = runner
            self._active_tour_in_doubt = False

        if background:
            def _run_tour_bg() -> None:
                try:
                    _run_tour()
                except Exception as exc:
                    logger.exception("Guided tour background runner failed: %s", exc)

            t = threading.Thread(target=_run_tour_bg, name="perla-guided-tour", daemon=True)
            with self._active_tour_lock:
                self._active_tour_thread = t
            self._register_worker_thread(t).start()
            return runner

        return _run_tour()

    def _is_active_tour_in_doubt(self, runner: Optional[Any] = None) -> bool:
        """Return live doubt state from `runner` (if supported) and sync `_active_tour_in_doubt`."""
        target = runner if runner is not None else self._active_tour_runner
        if target is None:
            self._active_tour_in_doubt = False
            return False
        raw_in_doubt = getattr(target, "is_in_doubt", None)
        if isinstance(raw_in_doubt, bool):
            self._active_tour_in_doubt = raw_in_doubt
            return raw_in_doubt
        doubt_ev = getattr(target, "_doubt_active", None)
        if isinstance(doubt_ev, threading.Event):
            live = doubt_ev.is_set()
            self._active_tour_in_doubt = live
            return live
        return bool(self._active_tour_in_doubt)

    def pause_active_tour_for_doubt(self) -> bool:
        """Pause an active in-process guided tour for a voice doubt (<20ms amber doubt halo)."""
        with self._active_tour_lock:
            runner = self._active_tour_runner
            if runner is None or self._is_active_tour_in_doubt(runner):
                return False
            self._active_tour_in_doubt = True
        try:
            runner.doubt_pause()
        except Exception as exc:
            logger.warning("pause_active_tour_for_doubt failed: %s", exc)
            with self._active_tour_lock:
                if self._active_tour_runner is runner:
                    self._active_tour_in_doubt = False
            return False
        return True

    def resume_active_tour_after_doubt(self, repeat_last_beat: bool = False) -> bool:
        """Resume an active in-process guided tour after a voice doubt is resolved."""
        with self._active_tour_lock:
            runner = self._active_tour_runner
            if runner is None or not self._is_active_tour_in_doubt(runner):
                return False
            self._active_tour_in_doubt = False
        try:
            runner.doubt_resume(repeat_last_beat=repeat_last_beat)
        except Exception as exc:
            logger.warning("resume_active_tour_after_doubt failed: %s", exc)
            return False
        return True

    def stop_active_tour(self, timeout: float = 2.0) -> bool:
        """Cancel and clear any running in-process guided tour cleanly."""
        with self._active_tour_lock:
            runner = self._active_tour_runner
            thread = self._active_tour_thread
            self._active_tour_runner = None
            self._active_tour_thread = None
            self._active_tour_in_doubt = False
        if runner is None and thread is None:
            return False
        if runner is not None:
            try:
                runner.cancel()
            except Exception as exc:
                logger.debug("stop_active_tour cancel error: %s", exc)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.1, float(timeout)))
        return True

    def enable_low_token_screen_watcher(
        self,
        *,
        watcher: Optional[LowTokenScreenWatcher] = None,
        start_polling: bool = True,
        **watcher_kwargs: Any,
    ) -> LowTokenScreenWatcher:
        """Opt-in helper to enable and optionally start the 5-layer LowTokenScreenWatcher."""
        self.stop_low_token_screen_watcher()
        instance = (
            watcher if watcher is not None else LowTokenScreenWatcher(**watcher_kwargs)
        )
        self._screen_watcher = instance
        if start_polling:
            instance.start()
        return instance

    def stop_low_token_screen_watcher(self, timeout: float = 2.0) -> bool:
        """Stop and detach any active LowTokenScreenWatcher cleanly."""
        watcher = self._screen_watcher
        self._screen_watcher = None
        if watcher is None:
            return False
        try:
            watcher.stop(timeout=timeout)
        except Exception as exc:
            logger.debug("stop_low_token_screen_watcher error: %s", exc)
        return True

    def _read_active_tour_roi(self) -> Optional[dict[str, Any]]:
        """Extract live `(x, y, box)` ROI from in-process tour runner or active_tour_context.json."""
        with self._active_tour_lock:
            runner = self._active_tour_runner
        if runner is not None:
            step_lock = getattr(runner, "_step_lock", None)
            coords = None
            if step_lock is not None:
                with step_lock:
                    coords = getattr(runner, "_current_live_coords", None)
            else:
                coords = getattr(runner, "_current_live_coords", None)
            if isinstance(coords, tuple) and len(coords) == 3:
                lx, ly, lbox = coords
                if isinstance(lx, (int, float)) and isinstance(ly, (int, float)):
                    roi: dict[str, Any] = {"x": float(lx), "y": float(ly)}
                    if isinstance(lbox, (tuple, list)) and len(lbox) == 2:
                        roi["box"] = [float(lbox[0]), float(lbox[1])]
                    return roi

        try:
            path = self._active_tour_context_path
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("active") is True:
                    x_val = data.get("x")
                    y_val = data.get("y")
                    if (
                        isinstance(x_val, (int, float))
                        and not isinstance(x_val, bool)
                        and isinstance(y_val, (int, float))
                        and not isinstance(y_val, bool)
                        and math.isfinite(float(x_val))
                        and math.isfinite(float(y_val))
                    ):
                        roi_from_file: dict[str, Any] = {"x": float(x_val), "y": float(y_val)}
                        box_val = data.get("box")
                        if isinstance(box_val, (tuple, list)) and len(box_val) == 2:
                            roi_from_file["box"] = [float(box_val[0]), float(box_val[1])]
                        return roi_from_file
        except Exception:
            pass
        return None

    def _build_low_token_doubt_context(self, query: str) -> Optional[LowTokenContext]:
        """Build low-token screen/ROI context for visual doubts when `_screen_watcher` is enabled."""
        watcher = self._screen_watcher
        if watcher is None:
            return None
        try:
            active_roi = self._read_active_tour_roi()
            return watcher.build_low_token_screen_context(
                query,
                active_roi=active_roi,
            )
        except Exception as exc:
            logger.debug("_build_low_token_doubt_context skipped: %s", exc)
            return None

    def _capture_feynman_explain_back(
        self,
        step_idx: int,
        step: Any,
        feynman_cfg: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Capture a short spoken Feynman explain-back during a guided tour check-in."""
        cfg = feynman_cfg if isinstance(feynman_cfg, dict) else {}
        prompt = str(cfg.get("prompt") or "Explain this concept in your own words!")
        try:
            duration_s = max(5.0, min(60.0, float(cfg.get("duration_s", 25.0))))
        except (TypeError, ValueError):
            duration_s = 25.0

        self._hud("listening", "Perla · Explain Back", prompt[:200])

        if self._stop_event.is_set() or self._muted_event.is_set():
            return None
        capture = getattr(self, "capture", None)
        stt = getattr(self, "stt", None)
        if capture is None or stt is None or not bool(getattr(capture, "is_running", False)):
            return None

        self._feynman_capture_active.set()
        try:
            sr = self.config.audio.sample_rate
            silence_dur = max(float(self.config.conversation.silence_duration), 1.8)
            wait_timeout = min(duration_s, max(float(self.config.conversation.initial_timeout), 6.0))
            audio = self._record_utterance(
                wait_timeout=wait_timeout,
                silence_duration=silence_dur,
                patient_mode=True,
                hud_state="listening",
                hud_title="Perla · Explain Back",
            )
            if audio is None or self._stop_event.is_set() or self._muted_event.is_set():
                return None
            transcript = (self._transcribe_utterance(audio, sample_rate=sr) or "").strip()
            if not transcript:
                return None
            return {"transcript": transcript, "rating": 3}
        except Exception as exc:
            logger.debug("Feynman explain-back capture skipped on step %s: %s", step_idx, exc)
            return None
        finally:
            self._feynman_capture_active.clear()

    def set_voice_mode(self, mode_name: str, announce: bool = True) -> None:
        """Switch Perla voice mode (normal / brief / study / drill / focus) live via voice or menu bar."""
        prev_mode = self.modes.name
        spec = self.modes.set_mode(mode_name)
        spoken_msg = spec.spoken_confirmation

        if self.mentor is not None:
            if spec.name == "drill" and not self.mentor.is_drill_active:
                drill_res = self.mentor.start_drill(limit=3)
                if drill_res.get("started") and drill_res.get("message"):
                    spoken_msg = str(drill_res["message"])
            elif prev_mode == "drill" and spec.name != "drill" and self.mentor.is_drill_active:
                self.mentor.stop_drill()

        if spec.name in ("study", "drill"):
            if (
                getattr(self, "_study_watcher_enabled", False)
                and self._screen_watcher is None
            ):
                try:
                    self.enable_low_token_screen_watcher(start_polling=True)
                    self._screen_watcher_auto_started = True
                except Exception as exc:
                    logger.debug("Study mode screen watcher auto-start skipped: %s", exc)
        elif getattr(self, "_screen_watcher_auto_started", False):
            self._screen_watcher_auto_started = False
            self.stop_low_token_screen_watcher()

        if not spec.allow_follow_up:
            self._follow_up_event.clear()
        self._hud(
            "action" if not self._muted_event.is_set() else "muted",
            f"Perla · {spec.label}",
            spoken_msg[:220],
            mode=spec.name,
        )
        if announce and not self._muted_event.is_set():
            self._enqueue_speech(spoken_msg, record_latency=False)

    def _handle_context_request(self, user_text: str, kind: str) -> None:
        """Read active app / browser tab / YouTube / webpage / selection or clipboard and inject."""
        hud_labels = {
            "tab": "Reading Active Tab...",
            "video": "Reading YouTube Video...",
            "page": "Reading Webpage...",
            "rewrite": "Drafting Rewrite...",
            "clipboard": "Reading Selection / Clipboard...",
        }
        label = hud_labels.get(kind, "Reading Context...")
        self._hud("processing", f"Perla · {label}", user_text)
        ctx = gather_context(kind)

        if kind == "clipboard" and not ctx.snippet:
            self._reset_turn_timing()
            msg = "Clipboard khali hai — pehle text copy kar lo ya screen dekho bol do."
            self._hud("action", "Perla · Clipboard Empty", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        if kind == "rewrite" and not ctx.snippet:
            self._reset_turn_timing()
            msg = "Rewrite ke liye koi text nahi mila — pehle message select ya copy kar lo."
            self._hud("action", "Perla · Nothing to Rewrite", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        if kind == "video" and not (ctx.tab_url or ctx.tab_title or ctx.snippet):
            self._reset_turn_timing()
            msg = "Koi active video tab nahi mila — pehle browser mein YouTube video khol lo."
            self._hud("action", "Perla · No Video Tab", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        if kind == "page" and ctx.privacy_blocked:
            self._reset_turn_timing()
            msg = "Privacy ke liye main banking, password ya login pages ka content read nahi karti."
            self._hud("action", "Perla · Privacy Protected", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        if kind == "page" and not (ctx.tab_url or ctx.tab_title or ctx.snippet):
            self._reset_turn_timing()
            msg = "Koi active webpage nahi mila — pehle browser mein page khol lo."
            self._hud("action", "Perla · No Active Page", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        if kind == "tab" and not (ctx.tab_url or ctx.tab_title or ctx.snippet):
            self._reset_turn_timing()
            msg = "Koi active browser tab nahi mila — agar screen dekhni hai toh screen dekho bol do."
            self._hud("action", "Perla · No Active Tab", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        prompt = self.modes.format_prompt(build_context_prompt(user_text, ctx))
        tour_ctx = _build_active_tour_context_prefix(self._active_tour_context_path)
        if tour_ctx:
            prompt = f"{tour_ctx} {prompt}"
        thinking_title = "Perla · Drafting..." if kind == "rewrite" else "Perla · Thinking..."
        self._hud("processing", thinking_title, user_text)
        self._play_send_cue()
        self._turn_sent_ts = time.monotonic()
        self._last_user_intent = classify_backchannel_intent(user_text)
        self._pending_inject_intent = self._last_user_intent
        try:
            self._inject_prompt(prompt)
        finally:
            self._pending_inject_intent = None

    def _handle_document_request(self, user_text: str) -> None:
        """Read active local PDF/PPTX/XLSX/CSV/text document locally and dispatch bounded prompt."""
        self._hud("processing", "Perla · Reading Document...", user_text)
        doc_path = find_active_document_path(user_text=user_text)
        if doc_path is None:
            self._reset_turn_timing()
            msg = (
                "Koi active local document nahi mila — PDF, Excel, ya slide Preview/Finder mein khol lo "
                "ya file ka path copy karke dobara bolo."
            )
            self._hud("action", "Perla · No Active Document", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        doc = read_local_document(doc_path)
        if doc.error:
            self._reset_turn_timing()
            self._hud("action", "Perla · Document Info", doc.error)
            if not self._muted_event.is_set():
                self._enqueue_speech(doc.error, record_latency=False)
            return

        log_event("document_read", file=doc.file_name, kind=doc.kind, truncated=doc.truncated)
        prompt = self.modes.format_prompt(build_document_prompt(user_text, doc))
        tour_ctx = _build_active_tour_context_prefix(self._active_tour_context_path)
        if tour_ctx:
            prompt = f"{tour_ctx} {prompt}"
        self._hud("processing", f"Perla · Analyzing {doc.file_name}...", user_text)
        self._play_send_cue()
        self._turn_sent_ts = time.monotonic()
        self._last_user_intent = classify_backchannel_intent(user_text)
        self._pending_inject_intent = self._last_user_intent
        try:
            self._inject_prompt(prompt)
        finally:
            self._pending_inject_intent = None

    def _start_standalone_vision_turn(
        self,
        user_text: str,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> None:
        """Stream a multimodal vision answer directly into the clause-by-clause TTS queue."""
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        cancel_event = threading.Event()
        self._brain_cancel_event = cancel_event
        self._barge_in_event.clear()
        self._manual_stop_event.clear()
        self._stream_turn_active.set()

        def _worker() -> None:
            first_clause_seen = False
            turn_end_emitted = False
            speech_cap = _StreamingSpeechCap(self.modes.name, full_speech=self.modes.full_speech)

            def _on_clause(clause: str) -> None:
                nonlocal first_clause_seen, turn_end_emitted
                if cancel_event.is_set() or self._stop_event.is_set() or self._muted_event.is_set():
                    return
                spoken_clause = speech_cap.accept_clause(clause)
                if not spoken_clause:
                    if speech_cap.capped and first_clause_seen and not turn_end_emitted:
                        turn_end_emitted = True
                        self._put_speak_queue(("__turn_end__", ""))
                    return
                first_clause_seen = True
                self._put_speak_queue(("__clause__", spoken_clause))
                if speech_cap.capped and not turn_end_emitted:
                    turn_end_emitted = True
                    self._put_speak_queue(("__turn_end__", ""))

            try:
                tour_ctx = _build_active_tour_context_prefix(self._active_tour_context_path)
                vision_prompt = f"{tour_ctx} {user_text}".strip() if tour_ctx else user_text
                res = self.vision.analyze_image(
                    image_bytes,
                    vision_prompt,
                    mime_type=mime_type,
                    on_clause=_on_clause,
                    cancel_event=cancel_event,
                    provider_override=self.backend if self.is_standalone else "auto",
                )
                if res.text:
                    self._write_chat_output(res.text)
                if res.error:
                    logger.warning("Standalone vision finished with error: %s", res.error)
            except Exception as exc:
                logger.exception("Standalone vision turn crashed: %s", exc)
                log_event("vision_turn_crash", level="ERROR", error=str(exc))
            finally:
                if self._brain_cancel_event is cancel_event:
                    self._stream_turn_active.clear()
                    if (
                        first_clause_seen
                        and not turn_end_emitted
                        and not cancel_event.is_set()
                        and not self._stop_event.is_set()
                    ):
                        self._put_speak_queue(("__turn_end__", ""))
                    elif not first_clause_seen:
                        self._reset_turn_timing()
                        if not self._muted_event.is_set() and not self._stop_event.is_set():
                            self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}"')

        if self._stop_event.is_set():
            self._stream_turn_active.clear()
            return
        self._register_worker_thread(
            threading.Thread(target=_worker, name="perla-vision-turn", daemon=True)
        ).start()

    def _handle_screen_request(self, user_text: str) -> None:
        """Run Vision Privacy Guard first, then inspect screen via multimodal VisionClient or PTY file-path."""
        decision, meta = check_active_screen_privacy()
        if not decision.allowed:
            self._reset_turn_timing()
            log_event(
                "vision_privacy_blocked",
                category=decision.blocked_category,
                app=meta.get("app_name", ""),
            )
            self._hud("action", "Perla · Privacy Protected", decision.reason)
            if decision.reason and not self._muted_event.is_set():
                self._enqueue_speech(decision.reason, record_latency=False)
            return

        self._hud("screen", "Perla · Watching Screen...", "Looking at your screen...")

        if self.is_standalone:
            img_bytes, mime_type, cap_meta = capture_vision_image()
            if not img_bytes:
                self._reset_turn_timing()
                msg = str(cap_meta.get("error") or "Screen capture failed.")
                self._hud("error", "Perla · Screen Error", msg)
                if not self._muted_event.is_set():
                    self._enqueue_speech(msg, record_latency=False)
                return
            self._hud("screen", "Perla · Inspecting Screen...", user_text or "Inspecting screen...")
            self._play_send_cue()
            self._turn_sent_ts = time.monotonic()
            self._start_standalone_vision_turn(user_text, img_bytes, mime_type=mime_type)
            return

        image_path, err = capture_screen()
        if err or image_path is None:
            self._reset_turn_timing()
            msg = err or "Screen capture failed."
            self._hud("error", "Perla · Screen Error", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        prompt = self.modes.format_prompt(build_screen_prompt(user_text, image_path))
        tour_ctx = _build_active_tour_context_prefix(self._active_tour_context_path)
        if tour_ctx:
            prompt = f"{tour_ctx} {prompt}"
        self._hud("screen", "Perla · Inspecting Screen...", user_text or "Inspecting screen...")
        self._play_send_cue()
        self._turn_sent_ts = time.monotonic()
        self._last_user_intent = classify_backchannel_intent(user_text)
        self._pending_inject_intent = self._last_user_intent
        try:
            self._inject_prompt(prompt)
        finally:
            self._pending_inject_intent = None

    def _trigger_morning_briefing_async(self) -> None:
        """Run first-of-day Morning Briefing on a tracked daemon thread so voice turns stay 0ms non-blocking."""
        if self._stop_event.is_set():
            return

        def _run() -> None:
            if self._stop_event.is_set():
                return
            try:
                self.proactive.trigger_morning_briefing(force=False)
            except Exception as exc:
                logger.debug("Async morning briefing trigger failed: %s", exc)

        t = threading.Thread(target=_run, name="perla-morning-briefing", daemon=True)
        self._register_worker_thread(t)
        t.start()

    def _learn_pending_voiceprint(self) -> None:
        """Auto-learn: fold the last verified owner clip into the voiceprint once it became a command."""
        pending, self._pending_voiceprint_sample = self._pending_voiceprint_sample, None
        if pending is None:
            return
        embedding, speaker, captured_at = pending
        if time.monotonic() - captured_at > 30.0:
            return
        try:
            if self.voiceprint.adapt(embedding, speaker):
                logger.info("Voiceprint auto-learned from %s's command", speaker)
                log_event("voiceprint_auto_learned", speaker=speaker)
        except Exception as exc:
            logger.debug("Voiceprint auto-learn skipped: %s", exc)

    def _active_backend_kind(self) -> str:
        """Return normalized active backend name (e.g. 'agy', 'claude', 'ollama')."""
        return str(getattr(self, "backend", "") or "").strip().lower()

    def _should_use_fast_voice_brain(self) -> bool:
        """Return True when conversational voice turns should route through FastAgyVoiceBrain."""
        if not getattr(self, "_fast_voice_enabled", False):
            return False
        if getattr(self, "is_standalone", False) or getattr(self, "standalone_brain", False):
            return False
        if self._active_backend_kind() != "agy":
            return False
        if getattr(self, "_fast_voice_brain", None) is not None:
            return True
        inst_dict = getattr(self, "__dict__", {})
        if "_inject_prompt" in inst_dict or "_write_to_pty" in inst_dict:
            return False
        win_pty = getattr(self, "_win_pty", None)
        win_pid = getattr(win_pty, "pid", None) if win_pty is not None else None
        has_real_win_pid = (
            isinstance(win_pid, int) and not isinstance(win_pid, bool) and win_pid > 0
        )
        if getattr(self, "_child_pid", None) is None and not has_real_win_pid:
            return False
        if not self._has_active_pty():
            return False
        return _resolve_agy_binary("agy") is not None

    def _get_or_create_fast_voice_brain(self) -> Optional[Any]:
        """Lazily initialize the persistent FastAgyVoiceBrain only on first fast_voice turn."""
        existing = getattr(self, "_fast_voice_brain", None)
        if existing is not None:
            return existing
        if not self._should_use_fast_voice_brain():
            return None
        lock = getattr(self, "_fast_voice_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._fast_voice_lock = lock
        with lock:
            if self._fast_voice_brain is not None:
                return self._fast_voice_brain
            model = os.environ.get("PERLA_FAST_VOICE_MODEL", "").strip() or DEFAULT_FAST_MODEL
            self._fast_voice_brain = FastAgyVoiceBrain(model=model)
            return self._fast_voice_brain

    def _resolve_pinned_study_session_id(self) -> Optional[str]:
        """Return the pinned `agy` session_id for category 'study', or None if unpinned/non-agy."""
        try:
            custom_path = getattr(self, "_pinned_sessions_path", None)
            if custom_path is not None:
                mgr = MultiSessionManager(pinned_sessions_path=custom_path)
            else:
                mgr = getattr(self, "session_watcher", None)
                if mgr is None or not hasattr(mgr, "get_pinned_by_category"):
                    mgr = MultiSessionManager()
            pinned = mgr.get_pinned_by_category("study")
            if pinned is None:
                return None
            if str(getattr(pinned, "kind", "") or "").strip().lower() != "agy":
                return None
            sid = str(getattr(pinned, "session_id", "") or "").strip()
            return sid or None
        except Exception as exc:
            logger.debug("Pinned study session lookup skipped: %s", exc)
            return None

    def _get_or_create_study_voice_brain(self, session_id: str) -> Optional[Any]:
        """Return a dedicated FastAgyVoiceBrain bound to the pinned `study` session ID.

        Reuses the warm brain while `session_id` matches; cleanly closes and recreates it if
        the user re-pins `"study"` to a different session ID.
        """
        clean_sid = str(session_id or "").strip()
        if not clean_sid:
            return None
        if self._active_backend_kind() != "agy":
            return None
        lock = getattr(self, "_fast_voice_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._fast_voice_lock = lock
        old_brain: Optional[Any] = None
        with lock:
            existing = getattr(self, "_study_voice_brain", None)
            existing_sid = getattr(self, "_study_voice_session_id", None)
            if existing is not None and existing_sid == clean_sid:
                return existing
            old_brain = existing
            model = os.environ.get("PERLA_FAST_VOICE_MODEL", "").strip() or DEFAULT_FAST_MODEL
            new_brain = FastAgyVoiceBrain(model=model, conversation_id=clean_sid)
            self._study_voice_brain = new_brain
            self._study_voice_session_id = clean_sid
        if old_brain is not None and old_brain is not new_brain and hasattr(old_brain, "close"):
            try:
                old_brain.close()
            except Exception:
                pass
        return new_brain

    def _get_active_window_metadata(self) -> dict[str, Any]:
        """Collect frontmost app, window title, active browser tab URL, window_id & bounds."""
        app_name = ""
        window_title = ""
        tab_url = ""
        window_bounds: Optional[tuple[float, float, float, float]] = None
        window_id: Optional[int] = None
        try:
            app_name = (get_frontmost_app() or "").strip()
        except Exception:
            app_name = ""
        try:
            window_title = (get_frontmost_window_title() or "").strip()
        except Exception:
            window_title = ""
        try:
            _bname, tab_title, url = get_active_browser_tab(
                frontmost_app=app_name,
                only_if_frontmost=True,
            )
            if url:
                tab_url = url.strip()
            if tab_title and not window_title:
                window_title = tab_title.strip()
        except Exception:
            pass
        if sys.platform == "darwin" and app_name:
            try:
                import Quartz  # type: ignore[import-not-found]

                opts = (
                    Quartz.kCGWindowListOptionOnScreenOnly
                    | Quartz.kCGWindowListExcludeDesktopElements
                )
                wins = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
                app_low = app_name.lower()
                for win in wins:
                    owner = str(win.get("kCGWindowOwnerName") or "").strip().lower()
                    layer = int(win.get("kCGWindowLayer") or 0)
                    if layer != 0 or not owner:
                        continue
                    if owner == app_low or app_low in owner:
                        b = win.get("kCGWindowBounds") or {}
                        bw = float(b.get("Width", 0.0))
                        bh = float(b.get("Height", 0.0))
                        if bw >= 80.0 and bh >= 80.0:
                            window_bounds = (
                                float(b.get("X", 0.0)),
                                float(b.get("Y", 0.0)),
                                bw,
                                bh,
                            )
                            wid_raw = win.get("kCGWindowNumber")
                            if isinstance(wid_raw, int) and wid_raw > 0:
                                window_id = wid_raw
                            break
            except Exception:
                pass
        return {
            "app_name": app_name,
            "window_title": window_title,
            "tab_url": tab_url,
            "window_bounds": window_bounds,
            "window_id": window_id,
        }

    def handle_universal_guided_teach(
        self,
        query: str,
        *,
        active_meta: Optional[dict[str, Any]] = None,
        ui_elements: Optional[Sequence[UIElementCandidate]] = None,
        llm_plan_fn: Optional[Callable[[str], Any]] = None,
        background: bool = True,
        stt_ms: Optional[float] = None,
    ) -> UniversalLessonPlan:
        """Handle explicit visual on-screen teaching on ANY app/website with strict privacy gating."""
        t0 = time.monotonic()
        meta = dict(active_meta) if active_meta is not None else self._get_active_window_metadata()
        app_name = str(meta.get("app_name") or "")
        window_title = str(meta.get("window_title") or "")
        tab_url = str(meta.get("tab_url") or "")
        window_bounds = meta.get("window_bounds")
        window_id = meta.get("window_id")

        decision = check_explicit_teaching_privacy(
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
        )
        if not decision.allowed:
            msg = (
                decision.reason
                or "Privacy ke liye main password managers, banking, OTP ya checkout screens par visual guide nahi chalati."
            )
            self._reset_turn_timing()
            self._hud("action", "Perla · Privacy Protected", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            self._log_turn_summary(
                route="guided_teach",
                stt_ms=stt_ms,
                llm_ms=0.0,
                tts_ms=0.0,
                total_ms=(stt_ms or 0.0) + (time.monotonic() - t0) * 1000.0,
                preview=f"privacy_blocked:{app_name or tab_url}",
            )
            return UniversalLessonPlan(
                goal=query,
                app_name=app_name,
                window_title=window_title,
                tab_url=tab_url,
                steps=[],
                planner_mode="privacy_blocked",
                privacy_allowed=False,
                privacy_reason=msg,
            )

        self._hud("processing", "Perla · Visual Guide", f"Scanning {app_name or 'screen'}...")
        discovered = (
            list(ui_elements)
            if ui_elements is not None
            else discover_live_ui_elements(
                app_name=app_name,
                window_title=window_title,
                tab_url=tab_url,
                window_bounds=window_bounds,
                window_id=window_id,
            )
        )

        eff_llm_plan_fn = llm_plan_fn
        if eff_llm_plan_fn is None:
            fast_brain = getattr(self, "_fast_voice_brain", None)
            if fast_brain is not None and hasattr(fast_brain, "generate_structured_json"):
                eff_llm_plan_fn = lambda prompt: fast_brain.generate_structured_json(  # noqa: E731
                    prompt,
                    cancel_event=self._barge_in_event,
                )

        plan = plan_universal_lesson(
            query,
            app_name=app_name,
            window_title=window_title,
            tab_url=tab_url,
            window_bounds=window_bounds,
            ui_elements=discovered,
            llm_plan_fn=eff_llm_plan_fn,
            window_id=window_id,
        )
        if not plan.privacy_allowed:
            msg = plan.privacy_reason or "Privacy ke liye is screen par visual guide blocked hai."
            self._reset_turn_timing()
            self._hud("action", "Perla · Privacy Protected", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return plan

        if plan.steps:
            lesson_id = f"universal_{int(time.time())}"
            self.start_guided_tour(
                plan.steps,
                lesson_id=lesson_id,
                lesson_topic=query,
                lesson_url=tab_url,
                interactive=True,
                background=background,
            )
            self._hud(
                "action",
                "Perla · Visual Guide",
                f"{len(plan.steps)} steps · {query[:140]}",
            )
        else:
            msg = "Is screen par abhi koi matching UI control nahi mila — sahi page khol kar phir bolo."
            self._hud("action", "Perla · Visual Guide", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self._log_turn_summary(
            route="guided_teach",
            stt_ms=stt_ms,
            llm_ms=elapsed_ms,
            tts_ms=0.0,
            total_ms=(stt_ms or 0.0) + elapsed_ms,
            preview=f"{plan.planner_mode}:{len(plan.steps)}steps {query}",
        )
        self._reset_turn_timing()
        return plan

    def _start_universal_guided_teach_async(
        self,
        query: str,
        *,
        stt_ms: Optional[float] = None,
    ) -> threading.Thread:
        """Run handle_universal_guided_teach on a background daemon thread so _voice_worker never blocks."""

        def _run() -> None:
            try:
                self.handle_universal_guided_teach(query, stt_ms=stt_ms)
            except Exception as exc:
                logger.exception("Universal guided teach background worker failed: %s", exc)

        t = threading.Thread(
            target=_run,
            name="perla-universal-teach",
            daemon=True,
        )
        self._universal_teach_thread = t
        self._register_worker_thread(t).start()
        return t

    def _dispatch_to_pty(self, outgoing: str, *, app_name: str = "") -> None:
        """Format prompt for current voice mode/persona and inject into interactive PTY."""
        self._pending_inject_intent = self._last_user_intent
        try:
            formatted_prompt = self.modes.format_prompt(
                outgoing,
                app_name=app_name,
                auto_persona=self.config.conversation.auto_persona,
            )
            persona_tag = self._format_persona_prompt_prefix()
            if persona_tag:
                formatted_prompt = f"{persona_tag} {formatted_prompt}"
            self._inject_prompt(formatted_prompt)
        finally:
            self._pending_inject_intent = None

    def _run_fast_voice_turn(
        self,
        query: str,
        prompt_text: str,
        *,
        turn_gen: Optional[int] = None,
        stt_ms: Optional[float] = None,
        app_name: str = "",
        background: bool = True,
        brain_override: Optional[Any] = None,
        route_label: str = "fast_voice",
    ) -> bool:
        """Stream a conversational voice turn via FastAgyVoiceBrain on a non-blocking worker thread.

        Returns True when the fast-voice turn was launched/handled, or False when no fast brain
        is available and the caller should immediately dispatch to the interactive PTY.
        """
        brain = (
            brain_override
            if brain_override is not None
            else self._get_or_create_fast_voice_brain()
        )
        if brain is None:
            return False

        eff_route = (route_label or "fast_voice").strip() or "fast_voice"

        with self._inflight_lock:
            if turn_gen is None:
                self._inflight_gen += 1
                my_gen = self._inflight_gen
            else:
                my_gen = turn_gen

        # Cancel any prior in-flight fast/standalone stream cleanly before starting this turn
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        turn_cancel = threading.Event()
        self._brain_cancel_event = turn_cancel
        self._barge_in_event.clear()
        self._manual_stop_event.clear()
        self._last_turn_route = eff_route
        self._last_turn_tts_ms = 0.0
        self._stream_turn_active.set()

        def _is_current() -> bool:
            with self._inflight_lock:
                return my_gen == self._inflight_gen

        composite_cancel = _CompositeCancelEvent(
            turn_cancel,
            parent_cancel=self._barge_in_event,
            should_abort=lambda: (
                self._stop_event.is_set()
                or self._muted_event.is_set()
                or not _is_current()
            ),
        )

        def _worker() -> None:
            t0 = time.monotonic()
            voice_mode = str(getattr(self, "voice_mode", "normal") or "normal")
            first_clause_seen = False
            first_clause_ts: Optional[float] = None
            turn_end_emitted = False
            streamed_clauses: list[str] = []
            fallback_triggered = False

            def _on_clause(clause: str) -> None:
                nonlocal first_clause_seen, first_clause_ts
                if composite_cancel.is_set() or not _is_current():
                    return
                clean_clause = (clause or "").strip()
                if not clean_clause:
                    return
                streamed_clauses.append(clean_clause)
                if not first_clause_seen:
                    first_clause_seen = True
                    first_clause_ts = time.monotonic()
                    self._clear_inflight_query(gen=my_gen)
                self._put_speak_queue(("__clause__", clean_clause))
                self._hud(
                    "action" if self._speaker_muted_event.is_set() else "speaking",
                    "Perla" if self._speaker_muted_event.is_set() else "Perla · Speaking",
                    clean_clause[:220],
                )

            try:
                try:
                    res = brain.stream_turn(
                        prompt_text,
                        voice_mode=voice_mode,
                        on_clause=_on_clause,
                        cancel_event=composite_cancel,
                    )
                except Exception as exc:
                    logger.warning("FastAgyVoiceBrain turn failed (%s)", exc)
                    res = FastVoiceResult(
                        text="",
                        ok=False,
                        fallback_to_pty=True,
                        error=str(exc),
                        total_ms=(time.monotonic() - t0) * 1000.0,
                    )

                if res.cancelled or composite_cancel.is_set() or not _is_current():
                    if _is_current():
                        self._clear_inflight_query(gen=my_gen)
                        self._reset_turn_timing()
                    return

                if not res.ok or res.fallback_to_pty:
                    if first_clause_seen:
                        # Already started speaking live clauses: finish cleanly and NEVER double-speak via PTY.
                        logger.info(
                            "FastAgyVoiceBrain ended with error after partial clauses (%s); skipping PTY fallback",
                            res.error or "stream_error",
                        )
                        if not turn_end_emitted and not composite_cancel.is_set():
                            turn_end_emitted = True
                            self._put_speak_queue(("__turn_end__", ""))
                        self._reset_turn_timing()
                        return
                    if res.fallback_to_pty and not composite_cancel.is_set():
                        logger.info(
                            "FastAgyVoiceBrain fallback -> PTY (reason=%s)",
                            res.error or "unavailable",
                        )
                        fallback_triggered = True
                        self._last_turn_route = "deep_coding_fallback"
                        self._stream_turn_active.clear()
                        self._dispatch_to_pty(prompt_text, app_name=app_name)
                        return
                    self._clear_inflight_query(gen=my_gen)
                    self._reset_turn_timing()
                    return

                final_text = (res.text or " ".join(streamed_clauses)).strip()
                if final_text and not composite_cancel.is_set() and _is_current():
                    self._last_written_reply = final_text
                    if not first_clause_seen and not self._muted_event.is_set():
                        first_clause_seen = True
                        first_clause_ts = time.monotonic()
                        self._clear_inflight_query(gen=my_gen)
                        self._put_speak_queue(("__clause__", final_text))
                    self._hud(
                        "action" if self._speaker_muted_event.is_set() else "speaking",
                        "Perla" if self._speaker_muted_event.is_set() else "Perla · Speaking",
                        final_text[:220],
                    )
                if (
                    first_clause_seen
                    and not turn_end_emitted
                    and not composite_cancel.is_set()
                    and _is_current()
                ):
                    turn_end_emitted = True
                    self._put_speak_queue(("__turn_end__", ""))
                elif _is_current():
                    self._clear_inflight_query(gen=my_gen)

                elapsed_ms = (
                    res.total_ms if res.total_ms > 0.0 else (time.monotonic() - t0) * 1000.0
                )
                llm_ms = (
                    float(res.first_delta_ms)
                    if res.first_delta_ms is not None
                    else (
                        (first_clause_ts - t0) * 1000.0
                        if first_clause_ts is not None
                        else elapsed_ms
                    )
                )
                tts_ms = float(getattr(self, "_last_turn_tts_ms", 0.0) or 0.0)
                eff_stt_ms = stt_ms if stt_ms is not None else self._turn_stt_ms
                total_ms = float(eff_stt_ms or 0.0) + elapsed_ms
                self._log_turn_summary(
                    route=eff_route,
                    stt_ms=eff_stt_ms,
                    llm_ms=llm_ms,
                    tts_ms=tts_ms,
                    total_ms=total_ms,
                    preview=final_text or query,
                )
                self._reset_turn_timing()
            finally:
                if _is_current():
                    self._stream_turn_active.clear()
                    if (
                        first_clause_seen
                        and not turn_end_emitted
                        and not composite_cancel.is_set()
                    ):
                        self._put_speak_queue(("__turn_end__", ""))
                    elif not first_clause_seen and not fallback_triggered:
                        if not composite_cancel.is_set():
                            self._clear_inflight_query(gen=my_gen)
                        self._reset_turn_timing()

        if background:
            t = threading.Thread(
                target=_worker,
                name="perla-fast-voice-turn",
                daemon=True,
            )
            self._fast_voice_thread = t
            self._register_worker_thread(t).start()
            return True
        _worker()
        return True

    def _dispatch_user_query(self, text: str, stt_ms: Optional[float] = None) -> None:
        """Route user speech: instant local commands (~1ms) -> screen -> fast context -> live LLM PTY."""
        self._barge_in_event.clear()
        self._manual_stop_event.clear()
        self._learn_pending_voiceprint()
        self._last_user_intent = classify_backchannel_intent(text)
        try:
            with self._active_tour_lock:
                in_doubt_now = self._is_active_tour_in_doubt()
            if in_doubt_now and _is_tour_doubt_resume_phrase(text):
                if self.resume_active_tour_after_doubt():
                    self._reset_turn_timing()
                    self._hud(
                        "action",
                        "Perla · Resuming Lesson",
                        "Continuing from where we paused...",
                    )
                    return

            if self.proactive.is_running:
                self.proactive.record_user_activity(trigger_briefing=False)
                if self.proactive.should_trigger_morning_briefing():
                    self._trigger_morning_briefing_async()
            t0 = time.monotonic()
            cmd_res = self.commands.handle(text)
            if cmd_res.matched:
                self._reset_turn_timing()
                exec_ms = (time.monotonic() - t0) * 1000.0
                self.profiler.record(
                    mode="instant",
                    backend=self.backend,
                    stt_ms=stt_ms,
                    total_ms=(stt_ms or 0.0) + exec_ms,
                    action=cmd_res.action_desc or text[:40],
                )
                if cmd_res.needs_confirmation or cmd_res.dry_run or not cmd_res.executed:
                    self._hud("action", "Perla · Action", cmd_res.message)
                    if cmd_res.message and not self._muted_event.is_set():
                        self._enqueue_speech(cmd_res.message, record_latency=False)
                else:
                    self._hud(
                        "action",
                        "Perla · Done",
                        cmd_res.message if cmd_res.speak else (cmd_res.action_desc or cmd_res.message),
                    )
                    if cmd_res.speak and cmd_res.message and not self._muted_event.is_set():
                        self._enqueue_speech(cmd_res.message, record_latency=False)
                    elif self.config.conversation.continuous_mode and self.modes.allow_follow_up:
                        self._follow_up_event.set()
                return

            if getattr(self, "_universal_teach_enabled", False):
                cur_voice_mode = str(getattr(self, "voice_mode", "normal") or "normal")
                pre_route = classify_voice_turn_route(text, voice_mode=cur_voice_mode)
                if pre_route == "guided_teach" or is_visual_teaching_request(text):
                    self._last_turn_route = "guided_teach"
                    self._turn_stt_ms = stt_ms
                    self._start_universal_guided_teach_async(text, stt_ms=stt_ms)
                    return

            if is_screen_request(text):
                self._turn_stt_ms = stt_ms
                self._handle_screen_request(text)
                return

            ctx_kind = detect_context_kind(text)
            if ctx_kind == "document":
                self._turn_stt_ms = stt_ms
                self._handle_document_request(text)
                return
            if ctx_kind is not None and not (
                ctx_kind == "clipboard"
                and self._screen_watcher is not None
                and in_doubt_now
                and _is_deictic_visual_doubt(text)
            ):
                self._turn_stt_ms = stt_ms
                self._handle_context_request(text, ctx_kind)
                return

            clean_query = (text or "").strip()
            if not clean_query:
                return
            text = clean_query

            if self.config.orchestrator.enabled:
                orch_decision = OrchestratorRouter.classify(
                    text,
                    active_backend=self.backend,
                    auto_delegate=self.config.orchestrator.auto_delegate,
                )
                if orch_decision.route == "orchestrator_cmd":
                    orch_res = self.orchestrator_commands.handle(text)
                    if orch_res.matched:
                        self._write_chat_output(orch_res.message)
                        pill = OrchestratorNotifier.format_hud_pill(self.worker_pool)
                        self._hud(
                            "action",
                            f"Perla · {pill}" if pill else "Perla · Workers",
                            orch_res.message[:220],
                        )
                        if orch_res.message and not self._muted_event.is_set():
                            spoken_text = self._select_spoken_text(orch_res.message)
                            if spoken_text:
                                self._enqueue_speech(spoken_text, record_latency=False)
                        return
                elif orch_decision.route == "delegate_worker" and self._should_delegate_query(
                    text, orch_decision
                ):
                    self._spawn_orchestrator_task(orch_decision, source="voice")
                    return

            now = time.monotonic()
            supersede_window = float(
                getattr(self, "_supersede_window_seconds", _SUPERSEDE_WINDOW_SECONDS)
            )
            max_supersedes = max(
                0,
                int(getattr(self, "_max_consecutive_supersedes", _MAX_CONSECUTIVE_SUPERSEDES)),
            )
            superseded = False
            abort_to_sleep = False
            with self._inflight_lock:
                has_inflight = bool(
                    not self._inflight_answered
                    and self._inflight_query
                    and (now - self._inflight_ts) <= supersede_window
                )
                if has_inflight:
                    if is_inflight_cancel_or_sleep(text):
                        abort_to_sleep = True
                    elif not is_substantive_supersede(text):
                        logger.info(
                            "Ignoring non-substantive fragment while query in-flight: %r",
                            text,
                        )
                        return
                    elif self._inflight_supersede_count >= max_supersedes:
                        logger.info(
                            "Ignoring automatic supersede (cap=%d reached) while query in-flight: %r",
                            max_supersedes,
                            text,
                        )
                        log_event(
                            "query_supersede_capped",
                            backend=self.backend,
                            count=self._inflight_supersede_count,
                        )
                        return
                    else:
                        text = merge_superseding_query(self._inflight_query, text)
                        self._inflight_supersede_count += 1
                        superseded = True
                else:
                    self._inflight_supersede_count = 0
                if not abort_to_sleep:
                    self._inflight_gen += 1
                    turn_gen = self._inflight_gen
                    self._inflight_query = text
                    self._inflight_ts = now
                    self._inflight_answered = False

            if abort_to_sleep:
                self._abort_inflight_and_sleep()
                return

            if superseded:
                self._speech_gen += 1
                self._brain_cancel_event.set()
                self._cancel_backchannel()
                self._drain_speak_queue()
                self.playback.stop()
                MacOSFallbackTTS.stop()
                if not self.is_standalone and self._has_active_pty():
                    self._cancel_inflight_pty_generation()
                    with self._inflight_lock:
                        if turn_gen == self._inflight_gen:
                            self._pty_cancel_grace_until = time.monotonic() + 0.6
                log_event(
                    "query_superseded",
                    backend=self.backend,
                    gen=turn_gen,
                    merged_chars=len(text),
                )
                self._turn_stt_ms = stt_ms
                self._turn_sent_ts = time.monotonic()
                self._hud("processing", "Perla · Updated query...", text)
            else:
                self._turn_stt_ms = stt_ms
                self._turn_sent_ts = time.monotonic()
                self._hud("processing", "Perla · Thinking...", text)

            self._play_send_cue()
            self._warm_tts_connection()
            app_name = ""
            if self.modes.name == "normal" and self.config.conversation.auto_persona:
                app_name = get_frontmost_app()
            tour_ctx = _build_active_tour_context_prefix(self._active_tour_context_path)
            handoff_ctx = (
                _build_mentor_handoff_prefix(self._mentor_handoff_path)
                if self.voice_mode in ("study", "drill")
                else ""
            )
            low_token_ctx_text = ""
            with self._active_tour_lock:
                in_doubt_for_roi = self._is_active_tour_in_doubt()
            if (
                self._screen_watcher is not None
                and (in_doubt_for_roi or bool(tour_ctx))
                and _is_deictic_visual_doubt(text)
            ):
                lt_ctx = self._build_low_token_doubt_context(text)
                if lt_ctx is not None:
                    if (
                        self.is_standalone
                        and lt_ctx.mode == "roi_crop"
                        and bool(lt_ctx.roi_image_bytes)
                        and getattr(self, "vision", None) is not None
                    ):
                        vision_q = (
                            f"{lt_ctx.text_context}\n\n{text}".strip()
                            if lt_ctx.text_context
                            else text
                        )
                        self._start_standalone_vision_turn(
                            vision_q,
                            lt_ctx.roi_image_bytes,
                            mime_type=lt_ctx.roi_mime_type or "image/jpeg",
                        )
                        return
                    if lt_ctx.text_context:
                        low_token_ctx_text = _sanitize_tour_text(lt_ctx.text_context)[:600]

            if self.is_standalone:
                self._last_turn_route = "standalone"
                base_mode_prefix = self.modes.current.prompt_prefix
                prefix_parts = [p for p in (tour_ctx, handoff_ctx, low_token_ctx_text, base_mode_prefix) if p]
                effective_mode_prefix = " ".join(prefix_parts).strip()
                self._start_standalone_turn(
                    text,
                    mode_prefix=effective_mode_prefix,
                    app_name=app_name,
                    turn_gen=turn_gen,
                )
                return
            outgoing = text
            if low_token_ctx_text:
                outgoing = f"[Screen ROI Context: {low_token_ctx_text}] {outgoing}"
            if handoff_ctx:
                outgoing = f"{handoff_ctx} {outgoing}"
            if tour_ctx:
                outgoing = f"{tour_ctx} {outgoing}"
            if getattr(self, "skills", None) is not None and self.backend in ("agy", "claude"):
                try:
                    skill_ctx = self.skills.format_skill_context(text, limit=2, max_chars=900)
                except Exception as exc:
                    logger.debug("Skill context lookup skipped: %s", exc)
                    skill_ctx = ""
                if skill_ctx:
                    outgoing = f"{skill_ctx}\n\n{outgoing}"
            if self.mentor is not None and self.mentor.should_inject_context(
                mode=self.modes.name,
                query=text,
            ):
                mentor_ctx = self.mentor.build_mentor_context_snippet(query=text, limit=2)
                if mentor_ctx:
                    outgoing = f"{mentor_ctx} {outgoing}"
            if self.config.memory.enabled and self.config.memory.auto_inject:
                mem_ctx = self.memory.format_memory_context(
                    text,
                    max_items=self.config.memory.max_context_items,
                    max_chars=self.config.memory.max_context_chars,
                )
                if mem_ctx:
                    outgoing = f"{mem_ctx} {outgoing}"
            cur_voice_mode = str(getattr(self, "voice_mode", "normal") or "normal")
            turn_route = classify_voice_turn_route(
                text,
                active_app=app_name,
                voice_mode=cur_voice_mode,
            )
            self._last_turn_route = turn_route
            if turn_route == "fast_voice":
                study_sid = (
                    self._resolve_pinned_study_session_id()
                    if cur_voice_mode in ("study", "drill")
                    else None
                )
                if study_sid and (
                    self._should_use_fast_voice_brain()
                    or getattr(self, "_study_voice_brain", None) is not None
                ):
                    study_brain = self._get_or_create_study_voice_brain(study_sid)
                    if study_brain is not None and self._run_fast_voice_turn(
                        text,
                        outgoing,
                        turn_gen=turn_gen,
                        stt_ms=stt_ms,
                        app_name=app_name,
                        background=True,
                        brain_override=study_brain,
                        route_label="study_session",
                    ):
                        return
                    self._last_turn_route = "deep_coding_fallback"
                elif self._should_use_fast_voice_brain():
                    if self._run_fast_voice_turn(
                        text,
                        outgoing,
                        turn_gen=turn_gen,
                        stt_ms=stt_ms,
                        app_name=app_name,
                        background=True,
                    ):
                        return
                    self._last_turn_route = "deep_coding_fallback"
            self._dispatch_to_pty(outgoing, app_name=app_name)
        finally:
            self.capture.drain_keep_tail(4)

    def _start_standalone_turn(
        self,
        user_text: str,
        *,
        mode_prefix: str = "",
        app_name: str = "",
        turn_gen: Optional[int] = None,
    ) -> None:
        """Launch a streaming StandaloneBrain turn in background so barge-in stays responsive."""
        if self.brain is None:
            return
        clean = (user_text or "").strip()
        if not clean:
            return

        with self._inflight_lock:
            if turn_gen is None:
                self._inflight_gen += 1
                my_gen = self._inflight_gen
            else:
                my_gen = turn_gen

        # Cancel any previous in-flight standalone stream cleanly
        self._brain_cancel_event.set()
        self._cancel_backchannel()
        self._warm_tts_connection()
        cancel_event = threading.Event()
        self._brain_cancel_event = cancel_event
        self._barge_in_event.clear()
        self._manual_stop_event.clear()
        self._stream_turn_active.set()

        # Subtle 0ms cached Roman-Hinglish backchannel if LLM takes >750ms before first spoken clause
        bc_intent = classify_backchannel_intent(clean)
        self._last_user_intent = bc_intent
        bc_timer: Optional[BackchannelTimer] = None
        bc_cancel_event = threading.Event()
        first_clause_seen = False
        if (
            self.config.brain.backchannels_enabled
            and not self._muted_event.is_set()
            and self.modes.name != "focus"
        ):
            def _should_suppress() -> bool:
                return (
                    first_clause_seen
                    or bc_cancel_event.is_set()
                    or self._muted_event.is_set()
                    or self._speaker_muted_event.is_set()
                    or self._is_external_guided_tour_active()
                    or self._stop_event.is_set()
                    or cancel_event.is_set()
                    or self._barge_in_event.is_set()
                    or self._is_speaking.is_set()
                    or self.modes.name == "focus"
                )

            def _play_bc(samples: np.ndarray, sr: int) -> None:
                with self._backchannel_lock:
                    if (
                        first_clause_seen
                        or bc_cancel_event.is_set()
                        or _should_suppress()
                        or not self._speak_queue.empty()
                    ):
                        return
                    play_cancel = bc_cancel_event
                if play_cancel.is_set() or _should_suppress():
                    return
                self.playback.play_pcm(samples, sr, cancel_event=play_cancel)

            bc_timer = BackchannelTimer(
                bank=self.backchannels,
                play_fn=_play_bc,
                delay_ms=self.config.brain.backchannel_delay_ms,
                should_suppress=_should_suppress,
                intent=bc_intent,
            )
            with self._backchannel_lock:
                self._active_backchannel = bc_timer
                self._active_bc_cancel = bc_cancel_event
            bc_timer.start()

        def _worker() -> None:
            nonlocal first_clause_seen
            printed_header = False
            turn_end_emitted = False
            speech_cap = _StreamingSpeechCap(self.modes.name, full_speech=self.modes.full_speech)
            written_tokens: list[str] = []
            stdout_eval_filter = MentorEvalStreamFilter()
            clause_eval_filter = MentorEvalStreamFilter()

            def _emit_stdout(chunk: str) -> None:
                nonlocal printed_header
                if not chunk:
                    return
                with self._stdout_lock:
                    try:
                        if not printed_header:
                            sys.stdout.write("\nPerla: ")
                            printed_header = True
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                    except Exception:
                        pass

            def _on_token(tok: str) -> None:
                with self._inflight_lock:
                    if my_gen != self._inflight_gen:
                        return
                if cancel_event.is_set() or self._stop_event.is_set():
                    return
                safe_tok = stdout_eval_filter.feed(tok)
                if not safe_tok:
                    return
                speech_cap.observe_token(safe_tok)
                written_tokens.append(safe_tok)
                _emit_stdout(safe_tok)

            def _on_clause(clause: str) -> None:
                nonlocal first_clause_seen, turn_end_emitted
                with self._inflight_lock:
                    is_current = my_gen == self._inflight_gen
                enqueued_first = False
                with self._backchannel_lock:
                    bc_cancel_event.set()
                    if bc_timer is not None:
                        bc_timer.mark_first_clause()
                    if (
                        not is_current
                        or cancel_event.is_set()
                        or self._stop_event.is_set()
                        or self._muted_event.is_set()
                    ):
                        return
                    filtered_clause = clause_eval_filter.feed(clause)
                    if not filtered_clause:
                        return
                    clause_no_eval, _eval = parse_and_strip_mentor_eval(filtered_clause)
                    if not clause_no_eval:
                        return
                    spoken_clause = speech_cap.accept_clause(clause_no_eval)
                    if not spoken_clause:
                        if speech_cap.capped and first_clause_seen and not turn_end_emitted:
                            turn_end_emitted = True
                            self._put_speak_queue(("__turn_end__", ""))
                        return
                    if not first_clause_seen:
                        first_clause_seen = True
                        enqueued_first = True
                    self._put_speak_queue(("__clause__", spoken_clause))
                    if speech_cap.capped and not turn_end_emitted:
                        turn_end_emitted = True
                        self._put_speak_queue(("__turn_end__", ""))
                if enqueued_first:
                    self._clear_inflight_query(gen=my_gen)

            try:
                assert self.brain is not None
                persona_tag = self._format_persona_prompt_prefix()
                brain_prompt = f"{persona_tag} {clean}" if persona_tag else clean
                res = self.brain.respond(
                    brain_prompt,
                    on_token=_on_token,
                    on_clause=_on_clause,
                    cancel_event=cancel_event,
                    mode_prefix=mode_prefix,
                    mode=self.modes.name,
                    app_name=app_name,
                    auto_persona=self.config.conversation.auto_persona,
                    provider_override=self.backend,
                )
                rem_stdout = stdout_eval_filter.flush()
                if rem_stdout:
                    written_tokens.append(rem_stdout)
                    _emit_stdout(rem_stdout)
                rem_clause = clause_eval_filter.flush()
                if rem_clause:
                    _on_clause(rem_clause)

                if res.drill_followup and not cancel_event.is_set() and not self._stop_event.is_set():
                    _emit_stdout(f"\n{res.drill_followup}")
                    if not self._muted_event.is_set():
                        with self._backchannel_lock:
                            bc_cancel_event.set()
                            if not first_clause_seen:
                                first_clause_seen = True
                            self._put_speak_queue(("__clause__", res.drill_followup))
                if res.drill_completed and self.modes.name == "drill":
                    self.set_voice_mode("normal", announce=False)

                if res.text or written_tokens:
                    raw_written = (res.text or "".join(written_tokens)).strip()
                    clean_written, _eval = parse_and_strip_mentor_eval(raw_written)
                    self._last_written_reply = clean_written
                if printed_header:
                    with self._stdout_lock:
                        try:
                            sys.stdout.write("\n")
                            sys.stdout.flush()
                        except Exception:
                            pass
                if res.error:
                    logger.warning("StandaloneBrain turn finished with error: %s", res.error)
            except Exception as exc:
                logger.exception("StandaloneBrain turn crashed: %s", exc)
                log_event("brain_turn_crash", level="ERROR", backend=self.backend, error=str(exc))
            finally:
                bc_cancel_event.set()
                if bc_timer is not None:
                    bc_timer.cancel()
                with self._inflight_lock:
                    is_current = my_gen == self._inflight_gen
                if is_current:
                    self._stream_turn_active.clear()
                    if (
                        first_clause_seen
                        and not turn_end_emitted
                        and not cancel_event.is_set()
                        and not self._stop_event.is_set()
                    ):
                        self._put_speak_queue(("__turn_end__", ""))
                    elif not first_clause_seen:
                        if not cancel_event.is_set():
                            self._clear_inflight_query(gen=my_gen)
                        self._reset_turn_timing()
                        if (
                            not self._muted_event.is_set()
                            and not self._stop_event.is_set()
                            and not self._ptt_event.is_set()
                            and not self._ptt_hold_active.is_set()
                        ):
                            self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}"')

        if self._stop_event.is_set():
            bc_cancel_event.set()
            if bc_timer is not None:
                bc_timer.cancel()
            with self._inflight_lock:
                is_current = my_gen == self._inflight_gen
            if is_current:
                self._stream_turn_active.clear()
                self._clear_inflight_query(gen=my_gen)
            return
        self._register_worker_thread(
            threading.Thread(target=_worker, name="perla-brain-turn", daemon=True)
        ).start()

    def _resolve_agy_transcript_path(self) -> Optional[Path]:
        if self._transcript_path is not None:
            return self._transcript_path
        if self.conversation_id:
            return (
                Path.home()
                / ".gemini/antigravity-cli/brain"
                / self.conversation_id
                / ".system_generated/logs/transcript.jsonl"
            )
        discovered = _discover_latest_agy_transcript(since_epoch=getattr(self, "_started_epoch", 0.0))
        if discovered is not None:
            self._transcript_path = discovered
            sw = getattr(self, "session_watcher", None)
            if sw is not None:
                try:
                    sw.set_live_agy_conversation_id(discovered.parent.parent.parent.name)
                except Exception:
                    pass
        return discovered

    def _is_agy_pty_active(self) -> bool:
        if self.is_standalone or self.backend not in ("agy", "claude") or self._stop_event.is_set():
            return False
        if self._master_fd is None and self._win_pty is None:
            return False
        if self._win_pty is not None and hasattr(self._win_pty, "isalive"):
            try:
                if not self._win_pty.isalive():
                    return False
            except Exception:
                return False
        if self._child_pid is not None and sys.platform != "win32":
            try:
                os.kill(self._child_pid, 0)
            except OSError:
                return False
        return True

    def dispatch_remote_agy_query(
        self,
        text: str,
        timeout: float = 90.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[bool, str]:
        """Thread-safe remote query injector routing a Telegram turn into the live `agy` PTY.

        Serializes concurrent remote queries via ``self._remote_agy_lock``, captures the next
        ``PLANNER_RESPONSE`` from ``transcript.jsonl`` without enqueuing laptop speaker TTS,
        supports cooperative cancellation via ``cancel_event``, and returns ``(False, reason)``
        on timeout/cancel/unavailability so Telegram falls back or terminates promptly.
        """
        clean = _sanitize_pty_prompt(text)
        if not clean:
            return (False, "Empty query")
        if cancel_event is not None and cancel_event.is_set():
            return (False, "agy query cancelled")
        if not self._is_agy_pty_active():
            return (False, "agy PTY not active")
        if self.backend == "agy" and self._resolve_agy_transcript_path() is None:
            return (False, "agy transcript path not configured")

        eff_timeout = max(0.1, float(timeout))
        deadline = time.monotonic() + eff_timeout
        acquired = False
        while not self._stop_event.is_set():
            if cancel_event is not None and cancel_event.is_set():
                return (False, "agy query cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return (False, "agy session timeout/unavailable")
            if self._remote_agy_lock.acquire(timeout=min(0.1, remaining)):
                acquired = True
                break
        if not acquired:
            return (False, "agy session shutting down")

        try:
            if cancel_event is not None and cancel_event.is_set():
                return (False, "agy query cancelled")
            if not self._is_agy_pty_active():
                return (False, "agy PTY not active")

            with self._remote_reply_lock:
                self._remote_reply_text = ""
                self._remote_reply_event.clear()
                self._remote_reply_active = True

            cancelled = False
            try:
                # Subtle non-intrusive HUD indicator (no laptop speaker audio!)
                self._hud("thinking", f"Perla · Telegram → {self.backend}", clean[:80])
                self._inject_prompt(f"[Telegram] {clean}")

                got_reply = False
                while not self._stop_event.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    if self._remote_reply_event.wait(timeout=min(0.1, remaining)):
                        got_reply = True
                        break

                with self._remote_reply_lock:
                    reply = self._remote_reply_text.strip()
                    self._remote_reply_active = False
                    self._remote_reply_text = ""
                    self._remote_reply_event.clear()
            except Exception as exc:
                with self._remote_reply_lock:
                    self._remote_reply_active = False
                    self._remote_reply_text = ""
                    self._remote_reply_event.clear()
                return (False, f"agy inject failed: {exc}")
            finally:
                with self._remote_reply_lock:
                    self._remote_reply_active = False
                    self._remote_reply_text = ""
                    self._remote_reply_event.clear()

            if cancelled or (cancel_event is not None and cancel_event.is_set()):
                return (False, "agy query cancelled")
            if self._stop_event.is_set():
                return (False, "agy session shutting down")
            if not got_reply or not reply or is_agy_failure_response(reply):
                return (False, "agy session timeout/unavailable")

            if not self._muted_event.is_set():
                self._hud("idle", "Perla · Ready", f"Telegram replied via {self.backend}")
            return (True, reply)
        finally:
            self._remote_agy_lock.release()

    def _fetch_briefing_mail_summary(self) -> str:
        """Fetch Morning Briefing email summary via MCP Gmail, falling back to zero-OAuth Gmail IMAP."""
        try:
            mcp_summary = (fetch_important_gmail_summary() or "").strip()
        except Exception:
            mcp_summary = ""
        if mcp_summary:
            return mcp_summary
        if getattr(self, "gmail_imap", None) is not None and self.gmail_imap.is_configured:
            try:
                return (self.gmail_imap.summarize_inbox(limit=5, unread_only=True) or "").strip()
            except Exception as exc:
                logger.debug("Gmail IMAP morning briefing fallback failed: %s", exc)
        return ""

    def _create_standalone_brain(self) -> StandaloneBrain:
        """Instantiate `StandaloneBrain` using the current config and initialized managers."""
        tools = BrainToolRegistry(
            memory=self.memory,
            notes_timers=self.notes_timers,
            default_city=self.config.weather.default_city,
            brain_config=self.config.brain,
            rag_index=self.rag_index,
            shell_watcher=self.shell_watcher,
            mentor=self.mentor,
            browser_guard=self.browser_guard,
            worker_pool=getattr(self, "worker_pool", None),
            delegate_fn=self._delegate_background_task,
            gmail_client=getattr(self, "gmail_imap", None),
        )
        return StandaloneBrain(
            config=self.config.brain,
            tools=tools,
            memory=self.memory,
            notes_timers=self.notes_timers,
            default_city=self.config.weather.default_city,
            memory_enabled=self.config.memory.enabled and self.config.memory.auto_inject,
            max_memory_items=self.config.memory.max_context_items,
            max_memory_chars=self.config.memory.max_context_chars,
            rag_index=self.rag_index,
            shell_watcher=self.shell_watcher,
            mentor=self.mentor,
            browser_guard=self.browser_guard,
            skill_registry=getattr(self, "skills", None),
            savings_telemetry=getattr(self, "savings_telemetry", None),
            gmail_client=getattr(self, "gmail_imap", None),
        )

    @staticmethod
    def _is_slow_session_command(text: str) -> bool:
        """Return True for slow session prompt-sending/relaying commands that should run off `_voice_worker`."""
        raw = (text or "").strip()
        if not raw:
            return False
        return bool(
            re.match(
                r"^(?:please\s+|perla\s+)?"
                r"(?:"
                r"watched\s+session\s+(?:ko\s+)?(?:bolo|bol|bhejo|send\s+karo)\b|"
                r"ask\s+watched\s+session\b|"
                r"send\s+to\s+(?:watched\s+)?session\b|"
                r"session\s+[^\s:]+(?:\s+[^\s:]+){0,3}?\s+(?:ko|se)\s+(?:bolo|bol|bhejo|send\s+karo|poocho|pucho)\b|"
                r"(?:prompt|ask)\s+session\s+#?\S+\s*:?\s*\S+|"
                r"relay\s+(?:session\s+)?.+?\s+to\s+(?:session\s+)?.+"
                r")",
                raw,
                re.IGNORECASE | re.DOTALL,
            )
        )

    def _should_delegate_query(self, text: str, decision: RouteDecision) -> bool:
        """Guard auto-delegation so short single-sentence commands & in-flight supersedes stay direct."""
        if decision.route != "delegate_worker":
            return False
        if decision.reason == "explicit_delegation":
            return True
        if self._has_unanswered_inflight_query():
            return False
        words = text.split()
        if len(words) <= 3 and not re.search(
            r"\b(?:full|suite|codebase|audit|verify\.sh|refactor(?:ing)?|skeptic|research|"
            r"architecture|comparison|pr\s+review|pull\s+request|fix\s+all|deep\s+dive|"
            r"implement(?:ation)?|build\s+(?:a\s+|the\s+)?feature)\b",
            text,
            re.IGNORECASE,
        ):
            return False
        return True

    def _build_worker_runner(
        self, decision: RouteDecision
    ) -> Callable[[OrchestratorTask, Callable[[str], None]], str]:
        """Build a clean, cancellable WorkerPool runner for `decision.worker_type`."""
        worker_type = (decision.worker_type or "brain_deep").strip().lower()

        def _run_brain_deep(
            task: OrchestratorTask,
            report_progress: Callable[[str], None],
        ) -> str:
            if task.cancel_event.is_set():
                return ""
            report_progress("Running deep Brain analysis...")
            temp_brain: Optional[StandaloneBrain] = None
            brain = self.brain
            brain_provider = (
                str(getattr(getattr(brain, "config", None), "provider", "") or "")
                .strip()
                .lower()
            )
            if brain is None or brain_provider == "apple-fm":
                isolated_tools = BrainToolRegistry(
                    memory=self.memory,
                    notes_timers=self.notes_timers,
                    default_city=self.config.weather.default_city,
                    mcp_manager=None,
                    brain_config=self.config.brain,
                    mentor=None,
                    allowed_tools=frozenset(),
                )
                temp_brain = StandaloneBrain(
                    config=self.config.brain,
                    tools=isolated_tools,
                    memory=self.memory,
                    notes_timers=self.notes_timers,
                    default_city=self.config.weather.default_city,
                    memory_enabled=self.config.memory.enabled and self.config.memory.auto_inject,
                    max_memory_items=self.config.memory.max_context_items,
                    max_memory_chars=self.config.memory.max_context_chars,
                    mcp_manager=None,
                    mentor=None,
                )
                brain = temp_brain
            try:
                res = brain.respond(
                    task.prompt,
                    save_to_session=False,
                    cancel_event=task.cancel_event,
                    auto_persona=False,
                    allow_tools=False,
                    strip_mentor_eval=False,
                )
            finally:
                if temp_brain is not None:
                    try:
                        temp_brain.close()
                    except Exception:
                        pass
            if task.cancel_event.is_set() or getattr(res, "cancelled", False):
                return ""
            text_out = str(getattr(res, "text", "") or "").strip()
            err_out = str(getattr(res, "error", "") or "").strip()
            if text_out:
                return text_out
            if err_out:
                raise RuntimeError(redact_secrets(err_out))
            return ""

        if worker_type == "agy_headless":
            def _run_agy(
                task: OrchestratorTask,
                report_progress: Callable[[str], None],
            ) -> str:
                if task.cancel_event.is_set():
                    return ""
                spec = self.config.gateway.backends.get("agy") or {}
                agy_binary = str(spec.get("binary") or "agy")
                agy_extra = _strip_agy_conversation_args(list(spec.get("extra_args") or []))
                timeout_s = float(self.config.orchestrator.worker_timeout_seconds)
                bin_path = shutil.which(agy_binary)
                if not bin_path:
                    cand = Path.home() / ".local" / "bin" / agy_binary
                    if cand.is_file() and os.access(cand, os.X_OK):
                        bin_path = str(cand)
                if not bin_path:
                    report_progress("agy CLI unavailable; using StandaloneBrain...")
                    return _run_brain_deep(task, report_progress)
                report_progress("Running agy headless worker...")
                ok, reply = run_agy_headless_query(
                    task.prompt,
                    timeout=timeout_s,
                    binary=agy_binary,
                    extra_args=agy_extra,
                    cancel_event=task.cancel_event,
                )
                if task.cancel_event.is_set():
                    return ""
                if ok:
                    return reply
                if "not found" in reply.lower() or is_agy_failure_response(reply):
                    try:
                        return _run_brain_deep(task, report_progress)
                    except Exception:
                        pass
                raise RuntimeError(redact_secrets(reply or "agy headless worker failed"))

            return _run_agy

        if worker_type == "claude_headless":
            def _run_claude(
                task: OrchestratorTask,
                report_progress: Callable[[str], None],
            ) -> str:
                if task.cancel_event.is_set():
                    return ""
                spec = self.config.gateway.backends.get("claude") or {}
                claude_binary = str(spec.get("binary") or "claude")
                bin_path = shutil.which(claude_binary)
                if not bin_path:
                    cand = Path.home() / ".local" / "bin" / claude_binary
                    if cand.is_file() and os.access(cand, os.X_OK):
                        bin_path = str(cand)
                if not bin_path:
                    report_progress("claude CLI unavailable; using StandaloneBrain...")
                    return _run_brain_deep(task, report_progress)
                timeout_s = float(self.config.orchestrator.worker_timeout_seconds)
                report_progress("Running Claude headless worker...")
                timed_out, cancelled, rc, stdout, stderr = _run_subprocess_cancellable(
                    [
                        bin_path,
                        "--print",
                        "--output-format",
                        "text",
                        "--disable-slash-commands",
                        "--",
                        task.prompt,
                    ],
                    timeout=timeout_s,
                    cancel_event=task.cancel_event,
                )
                if cancelled or task.cancel_event.is_set():
                    return ""
                if timed_out:
                    raise TimeoutError(f"Claude headless worker timed out after {int(timeout_s)}s")
                if rc != 0:
                    raise RuntimeError(
                        redact_secrets(stderr or stdout or f"claude exited with code {rc}")
                    )
                return stdout

            return _run_claude

        if worker_type == "session_relay":
            def _run_session_relay(
                task: OrchestratorTask,
                report_progress: Callable[[str], None],
            ) -> str:
                if task.cancel_event.is_set():
                    return ""
                report_progress("Routing prompt to session...")
                try:
                    sess_res = self.session_watcher.handle(
                        task.prompt,
                        source="voice",
                        cancel_event=task.cancel_event,
                        on_progress=report_progress,
                    )
                except TypeError:
                    sess_res = self.session_watcher.handle(task.prompt, source="voice")
                if task.cancel_event.is_set():
                    return ""
                msg = str(getattr(sess_res, "message", "") or "").strip()
                action = str(getattr(sess_res, "action", "") or "").strip()
                if not getattr(sess_res, "matched", False) or action.endswith("_error"):
                    raise RuntimeError(redact_secrets(msg or "Session relay failed."))
                return redact_secrets(msg)

            return _run_session_relay

        return _run_brain_deep

    def _spawn_orchestrator_task(
        self,
        decision: RouteDecision,
        *,
        source: str = "voice",
        title: str = "",
        speak_ack: bool = True,
    ) -> OrchestratorTask:
        """Submit a classified task to `self.worker_pool`, update HUD pill, and speak instant ack."""
        prompt = (decision.cleaned_prompt or "").strip()
        runner = self._build_worker_runner(decision)
        task = self.worker_pool.submit(
            prompt,
            runner=runner,
            title=title or prompt,
            kind=decision.kind,
            worker_type=decision.worker_type,
            source=source,
            repo_key=str(self.work_dir),
            needs_write_lock=decision.needs_write_lock,
        )
        pill = OrchestratorNotifier.format_hud_pill(self.worker_pool)
        ack = OrchestratorNotifier.format_spawn_ack(task)
        self._write_chat_output(ack)
        self._hud("action", f"Perla · {pill}" if pill else "Perla · Worker Spawned", ack[:220])
        if speak_ack and not self._muted_event.is_set():
            self._enqueue_speech(ack, record_latency=False, follow_up=False)
        return task

    def _delegate_background_task(
        self,
        prompt: str,
        kind: str = "general",
        title: str = "",
    ) -> dict[str, Any]:
        """Delegate a heavy task from StandaloneBrain tools into `self.worker_pool`."""
        clean = (prompt or "").strip()
        if not clean:
            return {"ok": False, "status": "invalid", "message": "Prompt is required."}
        if not self.config.orchestrator.enabled:
            return {"ok": False, "status": "disabled", "message": "Orchestrator is disabled."}
        eff_kind = (kind or "general").strip().lower()
        if eff_kind not in ("general", "coding", "research", "session_relay"):
            eff_kind = "general"
        if eff_kind == "coding":
            worker_type = "claude_headless" if self.backend == "claude" else "agy_headless"
            needs_write_lock = True
        elif eff_kind == "session_relay":
            worker_type = "session_relay"
            needs_write_lock = False
        else:
            worker_type = "brain_deep"
            needs_write_lock = False
        decision = RouteDecision(
            route="delegate_worker",
            kind=eff_kind,
            worker_type=worker_type,
            reason="brain_delegate_tool",
            cleaned_prompt=clean,
            needs_write_lock=needs_write_lock,
        )
        task = self._spawn_orchestrator_task(
            decision,
            source="brain",
            title=title or clean,
            speak_ack=False,
        )
        return {
            "ok": True,
            "task_id": task.task_id,
            "status": task.status,
            "title": task.title,
            "worker_type": task.worker_type,
            "message": OrchestratorNotifier.format_spawn_ack(task),
        }

    def _on_worker_task_done(self, task: OrchestratorTask) -> None:
        """Handle background worker completion: log, gate HUD/TTS, and push Telegram asynchronously."""
        if self._stop_event.is_set():
            return
        data = task.to_dict()
        log_event(
            "orchestrator_task_done",
            task_id=data["task_id"],
            title=data["title"],
            kind=data["kind"],
            worker_type=data["worker_type"],
            status=data["status"],
            elapsed_seconds=data["elapsed_seconds"],
        )
        if data.get("status") == "cancelled":
            return

        ctx = self._get_proactive_gate_context()
        delivery = evaluate_proactive_gate(
            is_muted=bool(ctx.get("is_muted", False)),
            mode=str(ctx.get("mode", "normal")),
            dnd_active=bool(ctx.get("dnd_active", False)),
            active_app=str(ctx.get("active_app", "")),
            active_title=str(ctx.get("active_title", "")),
            mic_busy=bool(ctx.get("mic_busy", False)),
        )

        if delivery != PROACTIVE_SUPPRESS:
            pill = OrchestratorNotifier.format_hud_pill(self.worker_pool)
            status_label = str(data["status"] or "done").title()
            hud_title = f"Perla · Task #{data['task_id']} {status_label}"
            if pill:
                hud_title = f"{hud_title} ({pill})"
            hud_body = str(data["summary"] or data["error"] or data["title"])
            self._hud("action", hud_title, hud_body[:220])

        if self.config.orchestrator.speak_completions and delivery == PROACTIVE_SPEAK:
            speech = OrchestratorNotifier.format_completion_speech(
                task,
                mode=self.modes.name,
            )
            if speech:
                self._write_chat_output(speech)
                self._enqueue_speech(speech, record_latency=False, follow_up=False)

        if self.config.orchestrator.telegram_notifications:
            bridge = getattr(self, "telegram_bridge", None)
            if bridge is not None and bridge.is_configured:
                tg_msg = OrchestratorNotifier.format_telegram_update(task)
                task_id = data["task_id"]

                def _push_telegram() -> None:
                    if self._stop_event.is_set():
                        return
                    try:
                        bridge.send_proactive_message(tg_msg)
                    except Exception as exc:
                        logger.debug("Orchestrator Telegram notification failed: %s", exc)

                threading.Thread(
                    target=_push_telegram,
                    name=f"perla-orch-tg-{task_id}",
                    daemon=True,
                ).start()

    def switch_backend(self, new_backend: str) -> bool:
        """Switch active backend and reset one-time PTY assistant grounding state."""
        target = (new_backend or "").strip().lower()
        if not target:
            return False
        with self._write_lock:
            changed = target != self.backend
            self.backend = target
            self.is_standalone = True if self.headless else is_standalone_backend(target)
            if self.is_standalone and self.brain is None:
                self.brain = self._create_standalone_brain()
                if getattr(self, "meetings", None) is not None and self.meetings.brain is None:
                    self.meetings.brain = self.brain
            self.conversation_id = (
                _extract_agy_conversation_id(self.config) if target == "agy" else None
            )
            self._pty_grounded_once = False
            self._pty_grounded_backend = None
        return changed

    def _should_ground_pty_turn_locked(self) -> bool:
        """Return True if the next live PTY turn should include one-time assistant grounding."""
        if self.is_standalone:
            return False
        if not getattr(self.config.gateway, "voice_style_prompt", True):
            return False
        if self._pty_grounded_once and self._pty_grounded_backend == self.backend:
            return False
        return True

    def _arm_pty_backchannel(
        self,
        *,
        intent: Optional[str] = None,
        delay_ms: int = 1400,
    ) -> Optional[BackchannelTimer]:
        """Arm a 0ms cached intent-bucketed backchannel for slow voice-initiated live PTY turns."""
        if (
            self.is_standalone
            or not getattr(self.config.tts, "pty_backchannels", False)
            or self._muted_event.is_set()
            or self._stop_event.is_set()
            or self._remote_reply_active
            or self.modes.name == "focus"
        ):
            return None

        self._cancel_backchannel()
        bc_cancel_event = threading.Event()
        bc_intent = (intent or self._last_user_intent or "thinking").strip().lower()

        def _should_suppress() -> bool:
            return (
                bc_cancel_event.is_set()
                or self._muted_event.is_set()
                or self._speaker_muted_event.is_set()
                or self._is_external_guided_tour_active()
                or self._stop_event.is_set()
                or self._barge_in_event.is_set()
                or self._is_speaking.is_set()
                or self._remote_reply_active
                or self.modes.name == "focus"
                or not self._speak_queue.empty()
            )

        def _play_bc(samples: np.ndarray, sr: int) -> None:
            with self._backchannel_lock:
                if bc_cancel_event.is_set() or _should_suppress():
                    return
                play_cancel = bc_cancel_event
            if play_cancel.is_set() or _should_suppress():
                return
            self.playback.play_pcm(samples, sr, cancel_event=play_cancel)

        bc_timer = BackchannelTimer(
            bank=self.backchannels,
            play_fn=_play_bc,
            delay_ms=delay_ms,
            should_suppress=_should_suppress,
            intent=bc_intent,
        )
        with self._backchannel_lock:
            self._active_backchannel = bc_timer
            self._active_bc_cancel = bc_cancel_event
        bc_timer.start()
        return bc_timer

    def _inject_prompt(
        self,
        text: str,
        *,
        is_remote: bool = False,
        intent: Optional[str] = None,
    ) -> None:
        """Type spoken text directly into the live `agy`/`claude` PTY or dispatch to StandaloneBrain."""
        pending_intent = getattr(self, "_pending_inject_intent", None)
        self._pending_inject_intent = None
        if self.is_standalone:
            self._start_standalone_turn(text)
            return
        clean = _sanitize_pty_prompt(text)
        if not clean:
            return
        effective_remote = bool(
            is_remote or self._remote_reply_active or clean.startswith("[Telegram]")
        )
        if intent is not None:
            resolved_intent = intent
        elif pending_intent is not None:
            resolved_intent = pending_intent
        else:
            resolved_intent = classify_backchannel_intent(clean)
        if not effective_remote:
            self._barge_in_event.clear()
            self._manual_stop_event.clear()
            self._last_user_intent = resolved_intent
        if self._win_pty is not None:
            wrote_ok = False
            with self._write_lock:
                should_ground = self._should_ground_pty_turn_locked()
                outbound = build_pty_first_turn_grounding(clean) if should_ground else clean
                try:
                    self._win_pty.write(outbound)
                    time.sleep(0.05)
                    self._win_pty.write("\r")
                    if should_ground:
                        self._pty_grounded_once = True
                        self._pty_grounded_backend = self.backend
                    wrote_ok = True
                except Exception as e:
                    logger.debug("Windows ConPTY inject failed: %s", e)
            if wrote_ok and not effective_remote:
                self._arm_pty_backchannel(intent=resolved_intent, delay_ms=1400)
            return
        fd = self._master_fd
        if fd is None:
            return
        wrote_ok = False
        with self._write_lock:
            should_ground = self._should_ground_pty_turn_locked()
            outbound = build_pty_first_turn_grounding(clean) if should_ground else clean
            try:
                # Write UTF-8 bytes in bounded chunks (<= 512 bytes) over memoryview so
                # large prompts never suffer short-write truncation on macOS PTYs.
                payload = outbound.encode("utf-8")
                view = memoryview(payload)
                offset = 0
                total = len(view)
                while offset < total:
                    chunk = view[offset : min(offset + 512, total)]
                    written = os.write(fd, chunk)
                    if written <= 0:
                        raise OSError("PTY short write returned 0 bytes")
                    offset += written
                    if offset < total:
                        time.sleep(0.005)
                time.sleep(0.05)
                os.write(fd, b"\r")
                if should_ground:
                    self._pty_grounded_once = True
                    self._pty_grounded_backend = self.backend
                wrote_ok = True
            except OSError as e:
                logger.debug("PTY inject failed: %s", e)
        if wrote_ok and not effective_remote:
            self._arm_pty_backchannel(intent=resolved_intent, delay_ms=1400)

    def _play_interruptible(self, samples: np.ndarray, sr: int) -> bool:
        """Play audio asynchronously while streaming real syllable amplitude to the Pearl Orb."""
        self.playback.play_async(samples, sr)
        self._arm_barge_in()
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        win = max(1, int(sr * 0.05))  # 50ms RMS window for lip-sync orb pulsing
        t_start = time.monotonic()

        while self.playback.is_playing:
            if (
                self._stop_event.is_set()
                or self._barge_in_event.is_set()
                or self._speaker_muted_event.is_set()
            ):
                self.playback.stop()
                self._current_tts_rms = 0.0
                return False
            if arr.size > 0:
                idx = int((time.monotonic() - t_start) * sr)
                if 0 <= idx < arr.size:
                    seg = arr[idx : min(idx + win, arr.size)]
                    if seg.size > 0:
                        rms = float(np.sqrt(np.mean(seg ** 2)))
                        self._current_tts_rms = rms
                        self.hud.send_level(min(1.0, rms * 5.0), min_interval=0.04)
            time.sleep(0.025)
        self._current_tts_rms = 0.0
        self.hud.send_level(0.0, min_interval=0.0)
        return not self._barge_in_event.is_set()

    def _current_tts_prosody(self) -> tuple[Optional[str], Optional[str]]:
        """Return active mode/persona baseline `(rate, pitch)` overrides (None = engine/config default)."""
        base_rate, base_pitch = self.modes.tts_rate, self.modes.tts_pitch
        personas = getattr(self, "personas", None)
        if personas is not None and personas.active_name != "perla":
            active_p = personas.active
            if base_rate is None:
                base_rate = active_p.rate
            if base_pitch is None:
                base_pitch = active_p.pitch
        return base_rate, base_pitch

    def _resolve_clause_prosody(self, clause_text: str) -> tuple[Optional[str], Optional[str]]:
        """Compute per-clause `(rate, pitch)` combining mode baseline cadence + context prosody."""
        base_rate, base_pitch = self._current_tts_prosody()
        if not getattr(self.config.tts, "dynamic_prosody", True):
            return base_rate, base_pitch

        cfg_rate = self.config.tts.edge_rate or "+2%"
        eff_base_rate = base_rate if base_rate is not None else cfg_rate
        eff_base_pitch = base_pitch if base_pitch is not None else "+0Hz"
        dyn_rate, dyn_pitch = classify_speech_prosody(
            clause_text,
            base_rate=eff_base_rate,
            base_pitch=eff_base_pitch,
        )
        neutral_rate, neutral_pitch = classify_speech_prosody(
            "",
            base_rate=eff_base_rate,
            base_pitch=eff_base_pitch,
        )
        if dyn_rate == neutral_rate and dyn_pitch == neutral_pitch:
            return base_rate, base_pitch
        # Keep Brief mode (+6% baseline) crisp on routine status updates without stacking +4% upbeat acceleration
        if self.modes.name == "brief":
            try:
                r_delta = int(dyn_rate[:-1]) - int(neutral_rate[:-1])
                p_delta = int(dyn_pitch[:-2]) - int(neutral_pitch[:-2])
                if r_delta >= 4 and p_delta >= 2:
                    return base_rate, base_pitch
            except ValueError:
                pass
        return dyn_rate, dyn_pitch

    def _warm_tts_connection(self) -> None:
        """Warm standby Edge-TTS WebSocket off the critical path while the LLM is thinking."""
        if self._muted_event.is_set() or self._stop_event.is_set():
            return
        with self._tts_lock:
            tts_engine = self.tts
        if tts_engine is None or not getattr(tts_engine, "is_loaded", False):
            return
        warm_fn = getattr(tts_engine, "warm_connection", None)
        if callable(warm_fn):
            try:
                warm_fn()
            except Exception:
                pass

    def _can_use_persistent_turn_stream(self) -> bool:
        """Return True when real `AudioPlayback.begin_turn_stream` is active and not monkeypatched."""
        pb = self.playback
        if pb is None or not hasattr(pb, "begin_turn_stream"):
            return False
        # Respect unit tests that monkeypatch `playback.play_pcm_stream` directly on the instance
        if "play_pcm_stream" in getattr(pb, "__dict__", {}):
            return False
        return True

    def _is_external_guided_tour_active(
        self,
        context_path: Optional[Path] = None,
        *,
        now: Optional[float] = None,
        current_pid: Optional[int] = None,
        max_age_seconds: float = 120.0,
    ) -> bool:
        """Return True when a separate live `guided_tour` CLI process is actively narrating."""
        path = self._active_tour_context_path if context_path is None else context_path
        return _is_external_guided_tour_active(
            path,
            now=now,
            current_pid=current_pid,
            max_age_seconds=max_age_seconds,
        )

    def _speak_text(
        self,
        text: str,
        *,
        record_latency: bool = True,
        allow_follow_up: bool = True,
    ) -> None:
        """Speak cleaned response with zero-disk streaming TTS, 1-clause lookahead & safe barge-in."""
        if self._muted_event.is_set():
            return
        text_no_eval, _eval = parse_and_strip_mentor_eval(text)
        if not text_no_eval:
            return
        if self.modes.allows_detailed_speech or _is_protected_spoken_prompt(text_no_eval):
            cleaned = clean_for_speech(text_no_eval)
        elif record_latency or _has_structured_block(text_no_eval):
            cleaned = condense_for_speech(text_no_eval, mode=self.modes.name)
        else:
            cleaned = clean_for_speech(text_no_eval)
        if not cleaned:
            return
        if self._speaker_muted_event.is_set() or self._is_external_guided_tour_active():
            self._cancel_backchannel()
            self._last_spoken_text = cleaned
            self._hud("action", "Perla", cleaned)
            return

        self._cancel_backchannel()
        self._barge_in_event.clear()
        self._manual_stop_event.clear()
        self._disarm_barge_in(fetching=True)
        self._speak_started_at = time.monotonic()
        self._last_spoken_text = cleaned
        self._speech_gen += 1
        my_speech_gen = self._speech_gen
        self._is_speaking.set()
        self._hud("speaking", "Perla · Speaking", cleaned)
        interrupted = False

        with self._tts_lock:
            tts_engine = self.tts
        cfg = self.config
        eff_rate, eff_pitch = self._resolve_clause_prosody(cleaned)
        fallback_text = cleaned
        first_audio_recorded = False
        tts_t0 = time.monotonic()
        try_edge_fallback = False

        def _on_level(rms: float) -> None:
            self._current_tts_rms = rms
            self.hud.send_level(min(1.0, rms * 5.0), min_interval=0.04)

        def _turn_aborted() -> bool:
            return (
                self._stop_event.is_set()
                or self._barge_in_event.is_set()
                or self._muted_event.is_set()
                or self._speaker_muted_event.is_set()
                or self._speech_gen != my_speech_gen
            )

        try:
            if tts_engine is not None:
                chunks = split_sentences(cleaned) or [cleaned]
                completed_chunks = 0
                tts_sr = int(getattr(tts_engine, "sample_rate", 24000) or 24000)
                try:
                    if isinstance(tts_engine, Qwen3TTSEngine) and not tts_engine.is_loaded:
                        tts_engine.load()
                    tts_t0 = time.monotonic()
                    if hasattr(tts_engine, "synthesize_stream") and hasattr(
                        self.playback, "play_pcm_stream"
                    ):
                        use_turn_stream = self._can_use_persistent_turn_stream()
                        turn_stream = (
                            self.playback.begin_turn_stream(
                                sample_rate=tts_sr,
                                cancel_event=self._barge_in_event,
                            )
                            if use_turn_stream
                            else None
                        )
                        use_lookahead = len(chunks) > 1 and (
                            turn_stream is not None
                            or bool(getattr(self.playback, "supports_lookahead", False))
                        )
                        supports_concurrent = bool(
                            getattr(tts_engine, "supports_concurrent_prefetch", True)
                        )
                        use_idle_window_prefetch = (
                            len(chunks) > 1
                            and (not supports_concurrent)
                            and bool(getattr(tts_engine, "is_loaded", True))
                        )

                        if turn_stream is not None or use_lookahead or use_idle_window_prefetch:
                            pool = ThreadPoolExecutor(
                                max_workers=3 if use_idle_window_prefetch else 2,
                                thread_name_prefix="perla-tts-pre",
                            )
                            idle_synth_lock: Optional[threading.Lock] = (
                                threading.Lock() if use_idle_window_prefetch else None
                            )
                            active_idle_futures: list[Any] = []
                            current_pre: Optional[_PrefetchedClauseStream] = None
                            prefetched: Optional[_PrefetchedClauseStream] = None
                            try:
                                for idx, chunk in enumerate(chunks):
                                    if _turn_aborted():
                                        interrupted = self._barge_in_event.is_set()
                                        break
                                    c_rate, c_pitch = self._resolve_clause_prosody(chunk)
                                    current_pre = prefetched
                                    prefetched = None
                                    if (
                                        use_idle_window_prefetch
                                        and current_pre is None
                                        and not _turn_aborted()
                                    ):
                                        current_pre = _PrefetchedClauseStream(
                                            pool,
                                            tts_engine,
                                            chunk,
                                            parent_cancel=self._barge_in_event,
                                            should_abort=_turn_aborted,
                                            rate=c_rate,
                                            pitch=c_pitch,
                                            synth_lock=idle_synth_lock,
                                            queue_maxsize=256,
                                        )
                                        active_idle_futures.append(current_pre._future)
                                    if (
                                        idx + 1 < len(chunks)
                                        and getattr(tts_engine, "is_loaded", True)
                                        and not _turn_aborted()
                                    ):
                                        if use_idle_window_prefetch and current_pre is not None:
                                            n_rate, n_pitch = self._resolve_clause_prosody(
                                                chunks[idx + 1]
                                            )
                                            prefetched = _PrefetchedClauseStream(
                                                pool,
                                                tts_engine,
                                                chunks[idx + 1],
                                                parent_cancel=self._barge_in_event,
                                                should_abort=_turn_aborted,
                                                rate=n_rate,
                                                pitch=n_pitch,
                                                wait_for_gate=current_pre.synth_done,
                                                synth_lock=idle_synth_lock,
                                                queue_maxsize=256,
                                            )
                                            active_idle_futures.append(prefetched._future)
                                        elif use_lookahead and supports_concurrent:
                                            n_rate, n_pitch = self._resolve_clause_prosody(
                                                chunks[idx + 1]
                                            )
                                            prefetched = _PrefetchedClauseStream(
                                                pool,
                                                tts_engine,
                                                chunks[idx + 1],
                                                parent_cancel=self._barge_in_event,
                                                should_abort=_turn_aborted,
                                                rate=n_rate,
                                                pitch=n_pitch,
                                            )
                                    if turn_stream is None:
                                        self._disarm_barge_in(fetching=True)
                                    self._hud("speaking", "Perla · Speaking", chunk)
                                    chunk_produced_audio = False

                                    def _wrapped_prefetched(
                                        pre_stream: Optional[_PrefetchedClauseStream] = current_pre,
                                        sentence: str = chunk,
                                        r: Optional[str] = c_rate,
                                        p: Optional[str] = c_pitch,
                                    ):
                                        nonlocal first_audio_recorded, chunk_produced_audio
                                        src = (
                                            pre_stream.iter_chunks()
                                            if pre_stream is not None
                                            else _iter_tts_stream(
                                                tts_engine,
                                                sentence,
                                                cancel_event=self._barge_in_event,
                                                rate=r,
                                                pitch=p,
                                            )
                                        )
                                        try:
                                            for samples, sr in src:
                                                if _turn_aborted():
                                                    if pre_stream is not None:
                                                        pre_stream.cancel()
                                                    return
                                                arr = np.asarray(samples)
                                                if arr.size > 0:
                                                    chunk_produced_audio = True
                                                    if record_latency and not first_audio_recorded:
                                                        first_audio_recorded = True
                                                        self._record_turn_latency(tts_t0)
                                                yield samples, sr
                                        finally:
                                            if hasattr(src, "close"):
                                                try:
                                                    src.close()
                                                except Exception:
                                                    pass

                                    if turn_stream is not None:
                                        ok = turn_stream.feed_clause(
                                            _wrapped_prefetched(),
                                            on_level=_on_level,
                                            cancel_event=self._barge_in_event,
                                            on_audio_start=self._arm_barge_in,
                                            clause_text=chunk,
                                        )
                                    else:
                                        ok = self.playback.play_pcm_stream(
                                            _wrapped_prefetched(),
                                            sample_rate=tts_sr,
                                            on_level=_on_level,
                                            cancel_event=self._barge_in_event,
                                            on_audio_start=self._arm_barge_in,
                                        )
                                    if current_pre is not None:
                                        current_pre.cancel()
                                        current_pre = None
                                    if (
                                        isinstance(tts_engine, ChatterboxTTSEngine)
                                        and ok
                                        and not chunk_produced_audio
                                        and not _turn_aborted()
                                    ):
                                        raise RuntimeError("Chatterbox TTS produced no audio")
                                    if not ok or _turn_aborted():
                                        interrupted = self._barge_in_event.is_set()
                                        if prefetched is not None:
                                            prefetched.cancel()
                                            prefetched = None
                                        break
                                    completed_chunks = idx + 1
                            finally:
                                if current_pre is not None:
                                    current_pre.cancel()
                                    current_pre = None
                                if prefetched is not None:
                                    prefetched.cancel()
                                    prefetched = None
                                if turn_stream is not None:
                                    finished_ok = turn_stream.finish(
                                        aborted=interrupted or _turn_aborted(),
                                        on_level=_on_level,
                                    )
                                    if not finished_ok and self._barge_in_event.is_set():
                                        interrupted = True
                                if use_idle_window_prefetch and active_idle_futures:
                                    pending = [f for f in active_idle_futures if not f.done()]
                                    if pending:
                                        try:
                                            wait_futures(pending, timeout=0.6)
                                        except Exception:
                                            pass
                                pool.shutdown(
                                    wait=not (interrupted or _turn_aborted()),
                                    cancel_futures=True,
                                )
                            return

                        for idx, chunk in enumerate(chunks):
                            if _turn_aborted():
                                interrupted = self._barge_in_event.is_set()
                                break
                            c_rate, c_pitch = self._resolve_clause_prosody(chunk)
                            # Disarm barge-in BEFORE every sentence fetch so silent inter-sentence
                            # TTS fetches never trigger phantom tts_rms=0.0 barge-ins (BUG-P1-01).
                            self._disarm_barge_in(fetching=True)
                            self._hud("speaking", "Perla · Speaking", chunk)
                            chunk_produced_audio = False

                            def _wrapped_chunks(
                                sentence: str = chunk,
                                r: Optional[str] = c_rate,
                                p: Optional[str] = c_pitch,
                            ):
                                nonlocal first_audio_recorded, chunk_produced_audio
                                src = _iter_tts_stream(
                                    tts_engine,
                                    sentence,
                                    cancel_event=self._barge_in_event,
                                    rate=r,
                                    pitch=p,
                                )
                                try:
                                    for samples, sr in src:
                                        arr = np.asarray(samples)
                                        if arr.size > 0:
                                            chunk_produced_audio = True
                                            if record_latency and not first_audio_recorded:
                                                first_audio_recorded = True
                                                self._record_turn_latency(tts_t0)
                                        yield samples, sr
                                finally:
                                    if hasattr(src, "close"):
                                        try:
                                            src.close()
                                        except Exception:
                                            pass

                            ok = self.playback.play_pcm_stream(
                                _wrapped_chunks(),
                                sample_rate=tts_sr,
                                on_level=_on_level,
                                cancel_event=self._barge_in_event,
                                on_audio_start=self._arm_barge_in,
                            )
                            if (
                                isinstance(tts_engine, ChatterboxTTSEngine)
                                and ok
                                and not chunk_produced_audio
                                and not _turn_aborted()
                            ):
                                raise RuntimeError("Chatterbox TTS produced no audio")
                            if not ok or _turn_aborted():
                                interrupted = self._barge_in_event.is_set()
                                break
                            completed_chunks = idx + 1
                        return

                    pool = ThreadPoolExecutor(max_workers=1)
                    try:
                        r0, p0 = self._resolve_clause_prosody(chunks[0])
                        next_future = pool.submit(
                            _call_tts_synthesize,
                            tts_engine,
                            chunks[0],
                            rate=r0,
                            pitch=p0,
                        )
                        for idx in range(len(chunks)):
                            if _turn_aborted():
                                interrupted = self._barge_in_event.is_set()
                                break
                            self._disarm_barge_in(fetching=True)
                            res = next_future.result()
                            if res is None:
                                raise RuntimeError("TTS returned empty audio")
                            samples, sr = res
                            if idx == 0 and record_latency:
                                first_audio_recorded = True
                                self._record_turn_latency(tts_t0)
                            if _turn_aborted():
                                interrupted = self._barge_in_event.is_set()
                                break
                            if idx + 1 < len(chunks):
                                nr, np_ = self._resolve_clause_prosody(chunks[idx + 1])
                                next_future = pool.submit(
                                    _call_tts_synthesize,
                                    tts_engine,
                                    chunks[idx + 1],
                                    rate=nr,
                                    pitch=np_,
                                )
                            # Live sentence-by-sentence caption card update
                            self._hud("speaking", "Perla · Speaking", chunks[idx])
                            if not self._play_interruptible(samples, sr):
                                interrupted = self._barge_in_event.is_set()
                                break
                            completed_chunks = idx + 1
                    finally:
                        pool.shutdown(
                            wait=not (interrupted or _turn_aborted()),
                            cancel_futures=True,
                        )
                    return
                except SarvamFallbackError as e:
                    fallback_text = " ".join(chunks[completed_chunks:]).strip() or cleaned
                    eff_rate, eff_pitch = self._resolve_clause_prosody(fallback_text)
                    try_edge_fallback = True
                    logger.info("Sarvam TTS failover -> EdgeTTSEngine (%s)", e)
                except Exception as e:
                    fallback_text = " ".join(chunks[completed_chunks:]).strip() or cleaned
                    eff_rate, eff_pitch = self._resolve_clause_prosody(fallback_text)
                    if isinstance(tts_engine, (SarvamTTSEngine, ChatterboxTTSEngine)):
                        try_edge_fallback = True
                        logger.warning(
                            "%s failed (%s), failing over to EdgeTTSEngine",
                            type(tts_engine).__name__,
                            e,
                        )
                    else:
                        logger.warning("TTS failed (%s), trying offline neural fallback", e)

            if (
                try_edge_fallback
                and not _turn_aborted()
                and self._speak_with_edge_fallback(
                    fallback_text,
                    on_level=_on_level,
                    expected_gen=my_speech_gen,
                    record_latency=record_latency and not first_audio_recorded,
                    tts_t0=tts_t0,
                )
            ):
                interrupted = interrupted or self._barge_in_event.is_set()
                return

            if not _turn_aborted() and self._speak_with_offline_neural_fallback(
                fallback_text,
                rate=eff_rate,
                pitch=eff_pitch,
                on_level=_on_level,
                expected_gen=my_speech_gen,
            ):
                interrupted = interrupted or self._barge_in_event.is_set()
                return

            if sys.platform == "darwin" and cfg.tts.fallback_to_macos_say and not _turn_aborted():
                self._arm_barge_in()
                MacOSFallbackTTS.speak(
                    fallback_text,
                    voice=cfg.tts.macos_voice,
                    rate=cfg.tts.macos_rate,
                    cancel_event=self._barge_in_event,
                )
                interrupted = interrupted or self._barge_in_event.is_set()
        finally:
            if allow_follow_up:
                self._finish_speaking_state(interrupted=interrupted)
            else:
                self._finish_speaking_state(interrupted=interrupted, allow_follow_up=False)

    def _finish_speaking_state(
        self,
        interrupted: bool,
        *,
        allow_follow_up: bool = True,
    ) -> None:
        """Transition cleanly out of speaking state into follow-up listening or idle."""
        manual_stop = self._manual_stop_event.is_set()
        interrupted = interrupted or self._barge_in_event.is_set() or manual_stop
        self._disarm_barge_in()
        self._current_tts_rms = 0.0
        self.hud.send_level(0.0, min_interval=0.0)
        if self._muted_event.is_set():
            self._manual_stop_event.clear()
            self._barge_in_event.clear()
            self._drain_speak_queue()
            self._is_speaking.clear()
            self._follow_up_event.clear()
        elif self._speaker_muted_event.is_set() or self._is_external_guided_tour_active():
            self._manual_stop_event.clear()
            self._barge_in_event.clear()
            self._barge_in_audio = None
            if interrupted:
                self._drain_speak_queue()
            self._is_speaking.clear()
            self._follow_up_event.clear()
        elif manual_stop:
            self._manual_stop_event.clear()
            self._barge_in_event.clear()
            self._barge_in_audio = None
            self._drain_speak_queue()
            self._is_speaking.clear()
            self._follow_up_event.clear()
        elif interrupted:
            self._drain_speak_queue()
            self._is_speaking.clear()
            if not allow_follow_up:
                self._barge_in_audio = None
                self._follow_up_event.clear()
                if (
                    not self._stop_event.is_set()
                    and not self._ptt_event.is_set()
                    and not self._ptt_hold_active.is_set()
                ):
                    self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}"')
            elif not self._stop_event.is_set():
                self._consecutive_empty_follow_ups = 0
                self._follow_up_event.set()
                self._hud("listening", "Perla · Listening...", "Sun rahi hoon...")
        else:
            self._last_spoken_at = time.monotonic()
            self.capture.drain()
            if self.capture.using_hardware_aec:
                drain_delay = 0.15
            elif is_using_builtin_speakers():
                drain_delay = 0.4
            else:
                drain_delay = 0.25
            time.sleep(drain_delay)
            self.capture.drain()
            self._is_speaking.clear()
            follow_timeout = compute_follow_up_timeout(
                self._last_spoken_text,
                self.config.conversation.follow_up_timeout,
                consecutive_empty=self._consecutive_empty_follow_ups,
            )
            if (
                allow_follow_up
                and self.config.conversation.continuous_mode
                and self.modes.allow_follow_up
                and follow_timeout > 0.0
                and not self._stop_event.is_set()
            ):
                self._follow_up_event.set()
                self._hud("listening", "Perla · Follow-up...", "Aage bolo ya 'go to sleep'")
            else:
                self._follow_up_event.clear()
                self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}"')

    def _speak_streaming_clause(
        self,
        clause: str,
        *,
        turn_stream: Any = None,
        prefetched: Optional[_PrefetchedClauseStream] = None,
        expected_gen: Optional[int] = None,
    ) -> bool:
        """Speak one streaming clause using zero-disk streaming TTS + OutputStream playback."""

        def _is_superseded() -> bool:
            return expected_gen is not None and self._speech_gen != expected_gen

        try:
            if (
                self._muted_event.is_set()
                or self._stop_event.is_set()
                or _is_superseded()
            ):
                return False
            clause_no_eval, _eval = parse_and_strip_mentor_eval(clause)
            cleaned = clean_for_speech(clause_no_eval)
            if not cleaned:
                return True
            if self._speaker_muted_event.is_set() or self._is_external_guided_tour_active():
                self._barge_in_event.clear()
                self._last_spoken_text = (
                    f"{self._last_spoken_text} {cleaned}".strip()
                    if self._last_spoken_text
                    else cleaned
                )
                self._hud("action", "Perla", cleaned)
                return True
            if self._barge_in_event.is_set():
                return False

            usable_turn_stream = (
                turn_stream
                if (
                    turn_stream is not None
                    and not getattr(turn_stream, "is_aborted", lambda: False)()
                )
                else None
            )

            with self._backchannel_lock:
                if self._active_bc_cancel is not None:
                    self._active_bc_cancel.set()
                if not self._is_speaking.is_set():
                    self._barge_in_event.clear()
                    self._disarm_barge_in(fetching=True)
                    self._speak_started_at = time.monotonic()
                    self._last_spoken_text = cleaned
                    self._is_speaking.set()
                else:
                    # Disarm barge-in between streaming clauses when not using a gapless persistent turn stream
                    if usable_turn_stream is None:
                        self._disarm_barge_in(fetching=True)
                    self._last_spoken_text = f"{self._last_spoken_text} {cleaned}".strip()

            self._hud("speaking", "Perla · Speaking", cleaned)

            with self._tts_lock:
                tts_engine = self.tts
            cfg = self.config
            eff_rate, eff_pitch = self._resolve_clause_prosody(cleaned)
            try_edge_fallback = False

            def _on_level(rms: float) -> None:
                self._current_tts_rms = rms
                self.hud.send_level(min(1.0, rms * 5.0), min_interval=0.04)

            tts_t0 = time.monotonic()
            recorded_first = False

            def _record_first_audio_latency() -> None:
                nonlocal recorded_first
                if recorded_first:
                    return
                recorded_first = True
                self._record_turn_latency(tts_t0)

            if tts_engine is not None:
                try:
                    if isinstance(tts_engine, Qwen3TTSEngine) and not tts_engine.is_loaded:
                        tts_engine.load()
                    tts_sr = int(getattr(tts_engine, "sample_rate", 24000) or 24000)
                    if hasattr(tts_engine, "synthesize_stream"):
                        produced_audio = False

                        def _wrapped_chunks():
                            nonlocal produced_audio
                            src = (
                                prefetched.iter_chunks()
                                if prefetched is not None
                                else _iter_tts_stream(
                                    tts_engine,
                                    cleaned,
                                    cancel_event=self._barge_in_event,
                                    rate=eff_rate,
                                    pitch=eff_pitch,
                                )
                            )
                            try:
                                for samples, sr in src:
                                    if _is_superseded():
                                        return
                                    arr = np.asarray(samples)
                                    if arr.size > 0:
                                        produced_audio = True
                                        _record_first_audio_latency()
                                    yield samples, sr
                            finally:
                                if hasattr(src, "close"):
                                    try:
                                        src.close()
                                    except Exception:
                                        pass

                        if usable_turn_stream is not None and not getattr(
                            usable_turn_stream, "is_aborted", lambda: False
                        )():
                            ok = usable_turn_stream.feed_clause(
                                _wrapped_chunks(),
                                on_level=_on_level,
                                cancel_event=self._barge_in_event,
                                on_audio_start=self._arm_barge_in,
                                clause_text=cleaned,
                            )
                        else:
                            ok = self.playback.play_pcm_stream(
                                _wrapped_chunks(),
                                sample_rate=tts_sr,
                                on_level=_on_level,
                                cancel_event=self._barge_in_event,
                                on_audio_start=self._arm_barge_in,
                            )
                        if (
                            isinstance(tts_engine, ChatterboxTTSEngine)
                            and ok
                            and not produced_audio
                            and not self._barge_in_event.is_set()
                            and not _is_superseded()
                        ):
                            raise RuntimeError("Chatterbox TTS produced no audio")
                        return (
                            ok
                            and not self._barge_in_event.is_set()
                            and not self._stop_event.is_set()
                            and not _is_superseded()
                        )
                    res = _call_tts_synthesize(
                        tts_engine, cleaned, rate=eff_rate, pitch=eff_pitch
                    )
                    if res is None:
                        raise RuntimeError("TTS returned empty audio")
                    samples, sr = res
                    if _is_superseded():
                        return False
                    _record_first_audio_latency()
                    return self._play_interruptible(samples, sr) and not _is_superseded()
                except SarvamFallbackError as exc:
                    try_edge_fallback = True
                    logger.info("Sarvam streaming TTS failover -> EdgeTTSEngine (%s)", exc)
                except Exception as exc:
                    if isinstance(tts_engine, (SarvamTTSEngine, ChatterboxTTSEngine)):
                        try_edge_fallback = True
                        logger.warning(
                            "%s streaming TTS failed (%s), failing over to EdgeTTSEngine",
                            type(tts_engine).__name__,
                            exc,
                        )
                    else:
                        logger.warning("Streaming TTS failed (%s), trying offline neural fallback", exc)
                    log_event("tts_error", level="WARNING", backend=self.backend, error=str(exc))

            if (
                try_edge_fallback
                and not self._barge_in_event.is_set()
                and not self._speaker_muted_event.is_set()
                and not _is_superseded()
                and self._speak_with_edge_fallback(
                    cleaned,
                    on_level=_on_level,
                    expected_gen=expected_gen,
                    turn_stream=(
                        usable_turn_stream
                        if (
                            usable_turn_stream is not None
                            and not getattr(usable_turn_stream, "is_aborted", lambda: False)()
                        )
                        else None
                    ),
                    record_latency=not recorded_first,
                    tts_t0=tts_t0,
                )
            ):
                return (
                    not self._barge_in_event.is_set()
                    and not self._speaker_muted_event.is_set()
                    and not _is_superseded()
                )

            if (
                not self._barge_in_event.is_set()
                and not self._speaker_muted_event.is_set()
                and not _is_superseded()
                and self._speak_with_offline_neural_fallback(
                    cleaned,
                    rate=eff_rate,
                    pitch=eff_pitch,
                    on_level=_on_level,
                    expected_gen=expected_gen,
                )
            ):
                return (
                    not self._barge_in_event.is_set()
                    and not self._speaker_muted_event.is_set()
                    and not _is_superseded()
                )

            if (
                sys.platform == "darwin"
                and cfg.tts.fallback_to_macos_say
                and not self._barge_in_event.is_set()
                and not self._speaker_muted_event.is_set()
                and not _is_superseded()
            ):
                self._arm_barge_in()
                MacOSFallbackTTS.speak(
                    cleaned,
                    voice=cfg.tts.macos_voice,
                    rate=cfg.tts.macos_rate,
                    cancel_event=self._barge_in_event,
                )
            return (
                not self._barge_in_event.is_set()
                and not self._speaker_muted_event.is_set()
                and not _is_superseded()
            )
        finally:
            if prefetched is not None:
                prefetched.cancel()

    def _speaker_worker(self) -> None:
        """Dedicated background thread speaking queued replies & gapless streaming turns in order."""
        in_streaming_turn = False
        active_turn_gen = 0
        active_turn_stream: Any = None
        prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="perla-clause-pre")
        pending_next: Optional[tuple[str, _PrefetchedClauseStream, int]] = None
        deferred_item: Any = None

        def _close_turn_stream(aborted: bool) -> None:
            nonlocal active_turn_stream, pending_next
            if pending_next is not None:
                pending_next[1].cancel()
                pending_next = None
            if active_turn_stream is not None:
                ts = active_turn_stream
                active_turn_stream = None
                try:
                    ts.finish(
                        aborted=aborted,
                        on_level=lambda rms: self.hud.send_level(min(1.0, rms * 5.0), min_interval=0.04),
                    )
                except Exception:
                    pass

        def _finish_aborted_turn_state(turn_gen: int) -> None:
            superseded = (
                turn_gen != self._speech_gen
                and not self._barge_in_event.is_set()
                and not self._muted_event.is_set()
                and not self._manual_stop_event.is_set()
            )
            if superseded:
                # Leave Turn B's Thinking/Updated-query HUD and speak queue untouched; do NOT arm follow-up!
                self._disarm_barge_in()
                self._current_tts_rms = 0.0
                self.hud.send_level(0.0, min_interval=0.0)
                self._is_speaking.clear()
            else:
                self._finish_speaking_state(interrupted=self._barge_in_event.is_set())

        try:
            while not self._stop_event.is_set():
                if pending_next is not None:
                    clause_txt, pre_stream, pre_gen = pending_next
                    pending_next = None
                    if (
                        pre_gen != self._speech_gen
                        or self._barge_in_event.is_set()
                        or self._muted_event.is_set()
                    ):
                        pre_stream.cancel()
                        if in_streaming_turn:
                            _close_turn_stream(aborted=True)
                            in_streaming_turn = False
                            _finish_aborted_turn_state(pre_gen)
                        continue
                    item: Any = ("__prefetched_clause__", (clause_txt, pre_stream, pre_gen))
                elif deferred_item is not None:
                    item = deferred_item
                    deferred_item = None
                else:
                    try:
                        item = self._speak_queue.get(timeout=0.2)
                    except queue.Empty:
                        if in_streaming_turn and not self._stream_turn_active.is_set():
                            try:
                                superseded = (
                                    active_turn_gen != self._speech_gen
                                    and not self._barge_in_event.is_set()
                                    and not self._muted_event.is_set()
                                )
                                _close_turn_stream(aborted=self._barge_in_event.is_set() or superseded)
                                in_streaming_turn = False
                                _finish_aborted_turn_state(active_turn_gen)
                            except Exception as exc:
                                logger.exception("Speaker worker recovered from idle-finish error: %s", exc)
                                log_event("speaker_worker_error", level="ERROR", error=str(exc))
                                _close_turn_stream(aborted=True)
                                in_streaming_turn = False
                                self._current_tts_rms = 0.0
                                self._disarm_barge_in()
                                self._is_speaking.clear()
                        continue

                try:
                    if isinstance(item, tuple) and len(item) == 2:
                        kind, payload = item
                        if kind in ("__clause__", "__prefetched_clause__"):
                            if kind == "__prefetched_clause__":
                                clause_text, pre_stream, pre_gen = payload
                                if pre_gen != self._speech_gen:
                                    pre_stream.cancel()
                                    if in_streaming_turn:
                                        _close_turn_stream(aborted=True)
                                        in_streaming_turn = False
                                        _finish_aborted_turn_state(pre_gen)
                                    continue
                            else:
                                clause_text = str(payload)
                                pre_stream = None

                            if not in_streaming_turn:
                                in_streaming_turn = True
                                self._speech_gen += 1
                                active_turn_gen = self._speech_gen
                                if (
                                    active_turn_stream is None
                                    and self._can_use_persistent_turn_stream()
                                    and not self._muted_event.is_set()
                                    and not self._speaker_muted_event.is_set()
                                    and not self._is_external_guided_tour_active()
                                ):
                                    with self._tts_lock:
                                        eng_now = self.tts
                                    if eng_now is not None and hasattr(eng_now, "synthesize_stream"):
                                        active_turn_stream = self.playback.begin_turn_stream(
                                            sample_rate=24000,
                                            cancel_event=self._barge_in_event,
                                        )

                            # If another streaming clause is already queued, start 1-clause lookahead prefetch!
                            if (
                                pending_next is None
                                and deferred_item is None
                                and not self._barge_in_event.is_set()
                                and not self._speaker_muted_event.is_set()
                                and not self._is_external_guided_tour_active()
                                and active_turn_gen == self._speech_gen
                            ):
                                try:
                                    nxt = self._speak_queue.get_nowait()
                                except queue.Empty:
                                    nxt = None
                                if nxt is not None:
                                    if isinstance(nxt, tuple) and len(nxt) == 2 and nxt[0] == "__clause__":
                                        with self._tts_lock:
                                            eng_pre = self.tts
                                        nxt_clean = clean_for_speech(str(nxt[1]))
                                        if (
                                            eng_pre is not None
                                            and hasattr(eng_pre, "synthesize_stream")
                                            and getattr(eng_pre, "is_loaded", True)
                                            and getattr(eng_pre, "supports_concurrent_prefetch", True)
                                            and nxt_clean
                                        ):
                                            cur_gen = active_turn_gen
                                            eff_r, eff_p = self._resolve_clause_prosody(nxt_clean)
                                            pending_next = (
                                                nxt_clean,
                                                _PrefetchedClauseStream(
                                                    prefetch_pool,
                                                    eng_pre,
                                                    nxt_clean,
                                                    parent_cancel=self._barge_in_event,
                                                    should_abort=lambda g=cur_gen: (
                                                        self._stop_event.is_set()
                                                        or self._barge_in_event.is_set()
                                                        or self._muted_event.is_set()
                                                        or self._speaker_muted_event.is_set()
                                                        or self._speech_gen != g
                                                    ),
                                                    rate=eff_r,
                                                    pitch=eff_p,
                                                ),
                                                cur_gen,
                                            )
                                        else:
                                            deferred_item = nxt
                                    else:
                                        deferred_item = nxt

                            if (
                                active_turn_stream is not None
                                and getattr(active_turn_stream, "is_aborted", lambda: False)()
                                and not self._barge_in_event.is_set()
                                and not self._stop_event.is_set()
                            ):
                                try:
                                    active_turn_stream.finish(aborted=True)
                                except Exception:
                                    pass
                                active_turn_stream = None

                            ok = self._speak_streaming_clause(
                                clause_text,
                                turn_stream=active_turn_stream,
                                prefetched=pre_stream,
                                expected_gen=active_turn_gen,
                            )
                            if (
                                ok
                                and active_turn_stream is not None
                                and getattr(active_turn_stream, "is_aborted", lambda: False)()
                                and not self._barge_in_event.is_set()
                                and not self._stop_event.is_set()
                            ):
                                try:
                                    active_turn_stream.finish(aborted=True)
                                except Exception:
                                    pass
                                active_turn_stream = None
                            if not ok:
                                deferred_item = None
                                _close_turn_stream(aborted=True)
                                in_streaming_turn = False
                                _finish_aborted_turn_state(active_turn_gen)
                        elif kind == "__turn_end__":
                            if in_streaming_turn or self._is_speaking.is_set():
                                superseded = (
                                    in_streaming_turn
                                    and active_turn_gen != self._speech_gen
                                    and not self._barge_in_event.is_set()
                                    and not self._muted_event.is_set()
                                )
                                _close_turn_stream(aborted=self._barge_in_event.is_set() or superseded)
                                in_streaming_turn = False
                                _finish_aborted_turn_state(active_turn_gen)
                        continue

                    if item:
                        if in_streaming_turn or active_turn_stream is not None:
                            _close_turn_stream(aborted=self._barge_in_event.is_set())
                            in_streaming_turn = False
                        rec_lat = bool(getattr(item, "record_latency", False))
                        allow_fu = bool(getattr(item, "follow_up", True))
                        if allow_fu:
                            self._speak_text(str(item), record_latency=rec_lat)
                        else:
                            self._speak_text(
                                str(item),
                                record_latency=rec_lat,
                                allow_follow_up=False,
                            )
                except Exception as exc:
                    logger.exception("Speaker worker recovered from error: %s", exc)
                    log_event("speaker_worker_error", level="ERROR", error=str(exc))
                    deferred_item = None
                    _close_turn_stream(aborted=True)
                    in_streaming_turn = False
                    self._current_tts_rms = 0.0
                    self._disarm_barge_in()
                    self._is_speaking.clear()
                    continue
        finally:
            _close_turn_stream(aborted=True)
            prefetch_pool.shutdown(wait=True, cancel_futures=True)

    def _process_pty_assistant_reply(self, content: str) -> None:
        """Apply active Voice Drill [MENTOR_EVAL] progression and queue PTY assistant speech."""
        self._cancel_backchannel()
        self._clear_inflight_query()
        final_content = content
        drill_completed = False
        if self.mentor is not None and self.mentor.is_drill_active:
            cleaned, _eval_obj = self.mentor.apply_eval_trailer_if_active(content)
            followup, drill_completed = self.mentor.consume_pending_drill_turn()
            final_content = f"{cleaned} {followup}".strip() if followup else cleaned
        elif "MENTOR_EVAL" in content.upper():
            final_content, _eval_obj = parse_and_strip_mentor_eval(content)

        self._last_written_reply = final_content
        if not self._muted_event.is_set():
            spoken = self._select_spoken_text(final_content)
            if spoken:
                self._enqueue_speech(spoken, record_latency=True)
        if drill_completed and self.modes.name == "drill":
            self.set_voice_mode("normal", announce=False)

    def _transcript_watcher(self) -> None:
        """Tail `agy` transcript.jsonl or `claude` session JSONL from EOF and queue new replies for TTS."""
        if self.is_standalone:
            return

        if self.backend == "claude":
            # Only follow Perla's own Claude session, never other open Claude Code sessions
            pinned_id = _claude_resume_session_id(self.config)
            use_continue = pinned_id is None and _claude_uses_continue(self.config)
            preexisting = getattr(self, "_claude_preexisting_files", None)
            watcher = ClaudeTranscriptWatcher(
                session_id=pinned_id,
                new_sessions_only=(pinned_id is None and not use_continue),
                preexisting_files=preexisting,
            )
            # Per session file: whether the latest user turn is a remote [Telegram] turn,
            # and the newest assistant text seen in that remote turn.
            turn_is_remote: dict[Path, bool] = {}
            remote_reply_text: dict[Path, str] = {}
            while not self._stop_event.is_set():
                for fp, entry, content in watcher.poll_records():
                    prompt = extract_claude_user_prompt(entry)
                    if prompt:
                        turn_is_remote[fp] = "[Telegram]" in prompt
                        remote_reply_text.pop(fp, None)
                        if not turn_is_remote[fp]:
                            with self._inflight_lock:
                                self._pty_cancel_grace_until = 0.0
                        continue
                    if turn_is_remote.get(fp):
                        # Never leak remote Telegram replies to laptop speakers; hand the final one back
                        if content:
                            remote_reply_text[fp] = content
                        if is_claude_turn_end(entry) and remote_reply_text.get(fp):
                            reply = remote_reply_text.pop(fp)
                            with self._remote_reply_lock:
                                if self._remote_reply_active:
                                    self._remote_reply_text = reply
                                    self._remote_reply_active = False
                                    self._remote_reply_event.set()
                        continue
                    if not content:
                        continue
                    with self._inflight_lock:
                        in_cancel_grace = time.monotonic() < self._pty_cancel_grace_until
                    if in_cancel_grace:
                        continue
                    self._process_pty_assistant_reply(content)
                time.sleep(0.25)
            return

        if getattr(self, "_started_epoch", 0.0) <= 0.0:
            self._started_epoch = time.time() - 2.0
        transcript = self._resolve_agy_transcript_path()
        # Wait lazily for brand-new unpinned `agy` sessions to create their first transcript.jsonl
        while transcript is None and not self._stop_event.is_set():
            time.sleep(0.5)
            transcript = self._resolve_agy_transcript_path()
        if transcript is None:
            return
        # Start from end of existing transcript so we don't speak old history
        pos = transcript.stat().st_size if transcript.exists() else 0
        # Track whether the latest USER_INPUT belongs to a remote [Telegram] turn (True),
        # a local voice/terminal turn (False), or hasn't been seen yet (None).
        current_turn_is_remote: Optional[bool] = None

        while not self._stop_event.is_set():
            if transcript.exists():
                try:
                    size = transcript.stat().st_size
                    if size < pos:
                        pos = 0
                    if size > pos:
                        with open(transcript, "rb") as f:
                            f.seek(pos)
                            while True:
                                raw_line = f.readline()
                                if not raw_line:
                                    break
                                if not raw_line.endswith(b"\n"):
                                    # Partial write in progress — leave `pos` before this line for next poll
                                    break
                                pos = f.tell()
                                line = raw_line.decode("utf-8", errors="replace").strip()
                                if not line:
                                    continue
                                try:
                                    entry = json.loads(line)
                                except json.JSONDecodeError:
                                    continue
                                entry_type = entry.get("type")
                                if entry_type == "USER_INPUT":
                                    u_content = str(entry.get("content") or "")
                                    current_turn_is_remote = "[Telegram]" in u_content
                                    if not current_turn_is_remote:
                                        with self._inflight_lock:
                                            self._pty_cancel_grace_until = 0.0
                                    continue
                                if entry_type == "PLANNER_RESPONSE":
                                    content = (entry.get("content") or "").strip()
                                    if not content:
                                        continue
                                    captured_remote = False
                                    with self._remote_reply_lock:
                                        if self._remote_reply_active and current_turn_is_remote is not False:
                                            self._remote_reply_text = content
                                            self._remote_reply_active = False
                                            self._remote_reply_event.set()
                                            captured_remote = True
                                    if captured_remote:
                                        # Route back to Telegram waiter without blaring laptop speakers
                                        continue
                                    if current_turn_is_remote is True:
                                        # Never leak late/multi-step remote Telegram replies to laptop speakers
                                        continue
                                    with self._inflight_lock:
                                        in_cancel_grace = time.monotonic() < self._pty_cancel_grace_until
                                    if in_cancel_grace:
                                        logger.debug(
                                            "Ignoring stale aborted PTY response during supersede grace"
                                        )
                                        continue
                                    self._process_pty_assistant_reply(content)
                except OSError:
                    pass
            time.sleep(0.25)

    def _get_active_title(self, active_app: str) -> str:
        """Safely read active browser tab/window title for call/meeting detection."""
        try:
            if sys.platform == "win32":
                return active_app or ""
            _browser, tab_title, tab_url = get_active_browser_tab(active_app)
            parts = [p.strip() for p in (tab_title, tab_url) if p and p.strip()]
            return " ".join(parts)
        except Exception:
            return ""

    def _get_proactive_gate_context(self) -> dict[str, Any]:
        active_app = get_frontmost_app()
        active_title = self._get_active_title(active_app)
        return {
            "is_muted": self._muted_event.is_set(),
            "mode": self.modes.name,
            "dnd_active": is_dnd_active(),
            "active_app": active_app,
            "active_title": active_title,
            "mic_busy": (
                self._is_speaking.is_set()
                or self._stream_turn_active.is_set()
                or self.meetings.is_recording
            ),
        }

    def _on_proactive_tick(self) -> None:
        """Background proactive tick hooks: meeting suggestion pill + Focus Guardian."""
        self._check_meeting_suggestion()
        self._check_focus_guardian()

    def _check_focus_guardian(self) -> None:
        """Track focus vs distraction and speak a short nudge when a distraction streak runs long."""
        if not self.focus_guardian.enabled:
            return
        active_app = get_frontmost_app()
        title = ""
        try:
            # Only the frontmost browser counts — a YouTube tab behind the editor is not a distraction
            _browser, tab_title, tab_url = get_active_browser_tab(active_app, only_if_frontmost=True)
            title = f"{tab_title} {tab_url}".strip()
        except Exception as exc:
            logger.debug("Focus Guardian tab lookup skipped: %s", exc)
        ctx = self._get_proactive_gate_context()
        delivery = evaluate_proactive_gate(
            is_muted=bool(ctx.get("is_muted", False)),
            mode=str(ctx.get("mode", "normal")),
            dnd_active=bool(ctx.get("dnd_active", False)),
            active_app=str(ctx.get("active_app", active_app)),
            active_title=str(ctx.get("active_title", title)),
            mic_busy=bool(ctx.get("mic_busy", False)),
        )
        nudge = self.focus_guardian.tick(
            active_app,
            title,
            allow_nudge=(delivery != PROACTIVE_SUPPRESS),
        )
        if not nudge or delivery == PROACTIVE_SUPPRESS:
            return
        log_event("focus_guardian_nudge", app=active_app, delivery=delivery)
        self._hud("action", "Perla · Focus Guardian", nudge)
        if delivery != PROACTIVE_SPEAK:
            return
        self._enqueue_speech(nudge, record_latency=False, follow_up=False)

    def _check_meeting_suggestion(self) -> None:
        """30s background tick: show a subtle HUD pill when a meeting app is open (NEVER auto-records)."""
        if not self.meetings.enabled or self.meetings.is_recording or self._muted_event.is_set():
            return
        try:
            active_app = get_frontmost_app()
            active_title = self._get_active_title(active_app)
            suggestion = self.meetings.suggest_recording_if_meeting(active_app, active_title)
            if suggestion:
                self._hud("action", "Perla · Meeting Detected", suggestion)
                log_event("meeting_suggestion_pill", app=active_app)
        except Exception as exc:
            logger.debug("Meeting suggestion check skipped: %s", exc)

    def _transcribe_meeting_chunk(self, audio_f32: np.ndarray) -> str:
        """Transcribe a meeting audio chunk via the loaded local STT engine."""
        if getattr(self, "stt", None) is None:
            return ""
        try:
            return self.stt.transcribe(audio_f32)
        except Exception:
            return ""

    def _on_proactive_notification(self, note: ProactiveNotification) -> None:
        self._hud("action", note.title, note.message)
        if note.delivery == PROACTIVE_SPEAK and not self._muted_event.is_set():
            self._enqueue_speech(note.message, record_latency=False, follow_up=False)

    def _push_proactive_telegram(self, text: str) -> bool:
        """Push a scheduled automation message to Telegram if the bridge is active."""
        bridge = getattr(self, "telegram_bridge", None)
        if bridge is None:
            return False
        return bridge.send_proactive_message(text)

    def _push_mentor_telegram(
        self,
        text: str,
        reply_markup: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Push a Senior SWE Mentor quiz, radar, or friction card to Telegram if configured."""
        bridge = getattr(self, "telegram_bridge", None)
        if bridge is None or not bridge.is_configured:
            return False
        return bridge.send_proactive_message(text, reply_markup=reply_markup)

    def _handle_mentor_code_roast(self) -> None:
        """Privacy-checked, non-blocking clipboard 5-YoE Code Review Roast reflex."""
        from perla.mentor.code_roast import (
            CODE_ROAST_SECRET_REFUSAL_MESSAGE,
            contains_roast_secret,
            roast_code,
        )

        decision, meta = check_active_screen_privacy()
        if not decision.allowed:
            msg = decision.reason
            self._write_chat_output(msg)
            self._hud("action", "Perla · Privacy Guard", msg[:220])
            if msg and not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        clip_code = (read_clipboard() or "").strip()
        if not clip_code:
            msg = "Clipboard khali hai — pehle apna code snippet copy karo, phir bolo 'code roast karo'."
            self._write_chat_output(msg)
            self._hud("action", "Perla · Code Roast", msg[:220])
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        if contains_roast_secret(clip_code):
            msg = CODE_ROAST_SECRET_REFUSAL_MESSAGE
            self._write_chat_output(msg)
            self._hud("action", "Perla · Privacy Guard", msg[:220])
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return

        if self._stop_event.is_set():
            return

        self._brain_cancel_event.set()
        cancel_event = threading.Event()
        self._brain_cancel_event = cancel_event
        self._hud("processing", "Perla · Roasting Code...", "5-YoE Senior SWE review chal raha hai...")

        meta_copy = dict(meta)

        def _worker() -> None:
            try:
                if cancel_event.is_set() or self._stop_event.is_set():
                    return

                brain_fn = None
                if self.brain is not None:
                    try:
                        has_chain = bool(self.brain.get_provider_chain())
                    except Exception:
                        has_chain = False
                    if has_chain:
                        def _brain_roast(prompt: str) -> Optional[str]:
                            if cancel_event.is_set() or self._stop_event.is_set():
                                return None
                            assert self.brain is not None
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
                                res = self.brain.respond(
                                    prompt,
                                    auto_persona=False,
                                    save_to_session=False,
                                    strip_mentor_eval=False,
                                    allow_tools=False,
                                )
                            if getattr(res, "cancelled", False) or cancel_event.is_set():
                                return None
                            return str(getattr(res, "text", res) or "").strip() or None

                        brain_fn = _brain_roast

                roast_res = roast_code(
                    clip_code,
                    app_name=meta_copy.get("app_name", ""),
                    window_title=meta_copy.get("window_title", ""),
                    url=meta_copy.get("tab_url", ""),
                    mentor_manager=self.mentor,
                    brain_fn=brain_fn,
                    log_weak_points=True,
                )
                if cancel_event.is_set() or self._stop_event.is_set():
                    return
                reply_text = str(roast_res.get("roast") or "Code roast unavailable.")
                self._write_chat_output(reply_text)
                self._hud("action", "Perla · Code Roast", reply_text[:220])
                if reply_text and not self._muted_event.is_set():
                    spoken = condense_for_speech(reply_text, max_chars=420) or reply_text[:420]
                    self._enqueue_speech(spoken, record_latency=False)
            except Exception as exc:
                logger.exception("Mentor code roast worker failed: %s", exc)
                log_event("mentor_code_roast_error", level="ERROR", error=redact_secrets(str(exc)))
                if not self._muted_event.is_set() and not self._stop_event.is_set():
                    self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}"')

        self._register_worker_thread(
            threading.Thread(target=_worker, name="perla-mentor-roast", daemon=True)
        ).start()

    def _push_terminal_telegram_alert(self, alert: TriggerAlert) -> bool:
        """Push a local event trigger alert to Telegram (with inline Explain/agy buttons on build fail)."""
        bridge = getattr(self, "telegram_bridge", None)
        if bridge is None or not bridge.is_configured:
            return False
        if alert.event is not None and alert.kind == "on_build_fail" and bridge.inline_controls:
            card_text, reply_markup = build_shell_alert_card(
                alert.event,
                bridge.approval_broker,
            )
            return bridge.send_proactive_message(card_text, reply_markup=reply_markup)
        return bridge.send_proactive_message(f"{alert.title}\n{alert.message}")

    def _on_watched_session_update(self, session: Any, summary: str) -> None:
        """Show a subtle laptop HUD pill and push concise redacted updates to Telegram."""
        clean = redact_secrets((summary or "").strip())
        if not clean:
            return
        title = f"Perla · Session #{session.index} ({session.kind})"
        self._hud("action", title, clean[:220])
        self._push_proactive_telegram(clean)
        log_event(
            "session_watcher_update_pushed",
            kind=session.kind,
            session_id=str(session.session_id)[:16],
            chars=len(clean),
        )

    def _on_browser_confirmation_prompt(self, prompt_text: str) -> None:
        """Show HUD pill & speak HITL confirmation prompt for high-stakes browser actions."""
        self._hud("action", "Perla · Confirm Browser Action", prompt_text)
        if prompt_text and not self._muted_event.is_set():
            self._enqueue_speech(prompt_text, record_latency=False)

    def _handle_quick_command(self, text: str) -> bool:
        """Handle instant local sleep/volume/mode commands without cluttering agy."""
        if self.browser_gate.has_pending:
            decision = self.browser_gate.resolve_voice_reply(text)
            if decision is not None:
                msg = (
                    "Browser action confirmed."
                    if decision
                    else "Browser action cancelled."
                )
                self._hud("action", "Perla · Browser HITL", msg)
                if not self._muted_event.is_set():
                    self._enqueue_speech(msg, record_latency=False)
                return True

        if (
            self.config.orchestrator.enabled
            and getattr(self, "orchestrator_commands", None) is not None
        ):
            orch_res = self.orchestrator_commands.handle(text)
            if orch_res.matched:
                self._write_chat_output(orch_res.message)
                pill = OrchestratorNotifier.format_hud_pill(self.worker_pool)
                hud_title = f"Perla · {pill}" if pill else "Perla · Workers"
                self._hud("action", hud_title, orch_res.message[:220])
                if orch_res.message and not self._muted_event.is_set():
                    spoken_text = self._select_spoken_text(orch_res.message)
                    if spoken_text:
                        self._enqueue_speech(spoken_text, record_latency=False)
                return True

        if is_undo_dictation_command(text):
            undo_res = self.dictation.undo_last()
            if undo_res.success:
                msg = "Last dictation undo kar diya hai."
            else:
                msg = "Abhi undo karne ke liye koi recent dictation nahi hai."
            self._hud("action", "Perla · Dictation Undo", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True

        if is_diagnostics_request(text):
            self._handle_diagnostics_request()
            return True

        auto_res = self.automations.handle(text, source="voice")
        if auto_res.matched:
            self._hud("action", auto_res.title or "Perla · Automations", auto_res.message)
            if auto_res.speak and auto_res.message and not self._muted_event.is_set():
                self._enqueue_speech(auto_res.message, record_latency=False)
            return True

        if self.config.orchestrator.enabled and self._is_slow_session_command(text):
            decision = RouteDecision(
                route="delegate_worker",
                kind="session_relay",
                worker_type="session_relay",
                reason="session_relay_async",
                cleaned_prompt=text,
                needs_write_lock=False,
            )
            self._spawn_orchestrator_task(decision, source="voice", speak_ack=True)
            return True

        sess_res = self.session_watcher.handle(text, source="voice")
        if sess_res.matched:
            self._write_chat_output(sess_res.message)
            self._hud("action", "Perla · Sessions", sess_res.message[:220])
            if sess_res.speak and sess_res.message and not self._muted_event.is_set():
                spoken_text = self._select_spoken_text(
                    sess_res.message,
                    spoken_summary=sess_res.spoken_summary,
                )
                if spoken_text:
                    self._enqueue_speech(spoken_text, record_latency=False)
            return True

        if is_calendar_query(text):
            ok, events, err = fetch_upcoming_google_calendar_events(hours_ahead=24.0)
            msg = format_calendar_events_speech(events) if ok else err
            self._hud("action", "Perla · Google Calendar", msg)
            if msg and not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True

        if (
            getattr(self, "gmail_imap", None) is not None
            and self.gmail_imap.is_configured
            and is_gmail_inbox_query(text)
        ):
            if not self._muted_event.is_set():
                self._hud("processing", "Perla · Gmail", "Checking inbox...")

            def _fetch_and_speak_gmail() -> None:
                try:
                    digest = self.gmail_imap.summarize_inbox(limit=5, unread_only=True)
                except Exception as exc:
                    digest = f"Gmail check nahi ho paya: {redact_secrets(str(exc))}"
                if self._stop_event.is_set():
                    return
                self._write_chat_output(digest)
                if not self._muted_event.is_set():
                    self._hud("action", "Perla · Gmail", digest[:220])
                    if digest:
                        self._enqueue_speech(digest, record_latency=False, follow_up=False)

            gmail_thread = threading.Thread(
                target=_fetch_and_speak_gmail,
                name="perla-gmail-inbox",
                daemon=True,
            )
            self._register_worker_thread(gmail_thread).start()
            return True

        if getattr(self, "connectors", None) is not None and _is_connectors_sync_command(text):
            if not self._muted_event.is_set():
                self._hud("processing", "Perla · Connectors", "Syncing local notes into Second Brain...")

            def _sync_connectors_async() -> None:
                if not self._connector_sync_lock.acquire(blocking=False):
                    if self._stop_event.is_set():
                        return
                    msg = "Local connectors sync pehle se chal raha hai."
                    if not self._muted_event.is_set():
                        self._hud("action", "Perla · Connectors", msg)
                        self._enqueue_speech(msg, record_latency=False, follow_up=False)
                    return
                try:
                    res = self.connectors.sync_into_second_brain(self.rag_index)
                    if self.rag_watcher is not None:
                        self.rag_watcher.folders = effective_rag_folders(
                            self.config.rag.folders,
                            cache_dir=self.connectors.cache_dir,
                            rag_index=self.rag_index,
                        )
                    synced = int(res.get("synced_docs", 0))
                    chunks = int(res.get("indexed_chunks", 0))
                    total_files = int(res.get("total_indexed_files", 0))
                    total_chunks = int(res.get("total_indexed_chunks", 0))
                    if synced > 0:
                        msg = (
                            f"Connectors sync done — {synced} note(s) update aur "
                            f"{chunks} chunk(s) Second Brain mein index ho gaye."
                        )
                    else:
                        msg = (
                            f"Connectors up to date hain — Second Brain mein total "
                            f"{total_files} files aur {total_chunks} chunks indexed hain."
                        )
                except Exception as exc:
                    msg = f"Connectors sync nahi ho paya: {redact_secrets(str(exc))}"
                finally:
                    self._connector_sync_lock.release()
                if self._stop_event.is_set():
                    return
                self._write_chat_output(msg)
                if not self._muted_event.is_set():
                    self._hud("action", "Perla · Connectors", msg[:220])
                    if msg:
                        self._enqueue_speech(msg, record_latency=False, follow_up=False)

            conn_thread = threading.Thread(
                target=_sync_connectors_async,
                name="perla-connectors-sync",
                daemon=True,
            )
            self._register_worker_thread(conn_thread).start()
            return True

        if self.mentor is not None:
            m_matched, m_reply, m_target_mode = self.mentor.handle_mentor_reflex(text)
            if m_matched:
                if m_target_mode == "code_roast":
                    self._handle_mentor_code_roast()
                    return True
                if m_target_mode is not None:
                    self.set_voice_mode(m_target_mode, announce=False)
                from perla.mentor.engine import _CODE_ROAST_RE

                is_inline_roast = bool(
                    m_reply
                    and (
                        "5-YoE Senior SWE Code Review Roast" in m_reply
                        or _CODE_ROAST_RE.match((text or "").strip())
                    )
                )
                if is_inline_roast:
                    self._write_chat_output(m_reply)
                    self._hud("action", "Perla · Code Roast", m_reply[:220])
                    if not self._muted_event.is_set():
                        spoken = condense_for_speech(m_reply, max_chars=420) or m_reply[:420]
                        self._enqueue_speech(spoken, record_latency=False)
                    return True
                self._hud("action", "Perla · Senior SWE Mentor", m_reply[:220])
                if m_reply and not self._muted_event.is_set():
                    self._enqueue_speech(m_reply, record_latency=False)
                return True

        target_mode, is_mode_query = parse_mode_command(text)
        if is_mode_query:
            msg = self.modes.status_message()
            self._hud("action", f"Perla · {self.modes.current.label}", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True
        if target_mode is not None:
            self.set_voice_mode(target_mode, announce=True)
            return True

        personas = getattr(self, "personas", None)
        if personas is not None:
            pcmd = parse_persona_command(
                text,
                available_names=[p.name for p in personas.list_personas()],
            )
            if pcmd is not None:
                if pcmd.action == "list":
                    msg = personas.format_list_reply()
                    self._hud("action", f"Perla · {personas.active.display_name}", msg[:220])
                    if not self._muted_event.is_set():
                        self._enqueue_speech(msg, record_latency=False)
                    return True
                if pcmd.action == "reset":
                    p = personas.reset()
                    self._apply_persona_live(p, announce=True, follow_up=True)
                    return True
                if pcmd.action == "switch":
                    try:
                        p = personas.set_active(pcmd.persona_name)
                    except ValueError:
                        avail = ", ".join(item.name for item in personas.list_personas())
                        err_msg = (
                            f"'{pcmd.persona_name}' naam ka persona nahi mila. "
                            f"Available personas: {avail}."
                        )
                        self._hud("action", "Perla · Voice Studio", err_msg[:220])
                        if not self._muted_event.is_set():
                            self._enqueue_speech(err_msg, record_latency=False)
                        return True
                    self._apply_persona_live(p, announce=True, follow_up=True)
                    return True

        pro_res = self.proactive.handle_voice_command(text)
        if pro_res.matched:
            self._hud("action", pro_res.title or "Perla · Proactive", pro_res.message)
            if pro_res.speak and pro_res.message and not self._muted_event.is_set():
                self._enqueue_speech(pro_res.message, record_latency=False)
            return True

        mtg_res = self.meetings.handle_voice_command(text)
        if mtg_res.matched:
            self._hud("action", mtg_res.title or "Perla · Meeting Copilot", mtg_res.message)
            if mtg_res.speak and mtg_res.message and not self._muted_event.is_set():
                self._enqueue_speech(mtg_res.message, record_latency=False)
            return True

        nt_res = self.notes_timers.handle(text)
        if nt_res.matched:
            self._hud("action", nt_res.title or "Perla", nt_res.message)
            if nt_res.speak and nt_res.message and not self._muted_event.is_set():
                self._enqueue_speech(nt_res.message, record_latency=False)
            return True

        if self.config.memory.enabled:
            mem_res = self.memory.handle(text)
            if mem_res.matched:
                self._hud("action", mem_res.title or "Perla · Memory", mem_res.message)
                if mem_res.speak and mem_res.message and not self._muted_event.is_set():
                    self._enqueue_speech(mem_res.message, record_latency=False)
                return True

        clip_res = self.clipboard_memory.handle(text, source="voice")
        if clip_res.matched:
            self._hud("action", clip_res.title or "Perla · Clipboard", clip_res.message)
            if clip_res.speak and clip_res.message and not self._muted_event.is_set():
                self._enqueue_speech(clip_res.message, record_latency=False)
            return True

        gh_res = self.github_watchdog.handle(text, source="voice")
        if gh_res.matched:
            self._hud("action", gh_res.title or "Perla · GitHub", gh_res.message)
            if gh_res.speak and gh_res.message and not self._muted_event.is_set():
                self._enqueue_speech(gh_res.message, record_latency=False)
            return True

        if self._handle_rag_command(text):
            return True

        routine_res = self.routines.handle(
            text,
            set_mode=self.set_voice_mode,
            run_command=self.commands.handle,
            set_timer=self.notes_timers.set_timer,
            get_pending_todos=self.notes_timers.pending_todo_count,
        )
        if routine_res.matched:
            self._hud("action", routine_res.title or "Perla · Routine", routine_res.message)
            if routine_res.speak and routine_res.message and not self._muted_event.is_set():
                self._enqueue_speech(routine_res.message, record_latency=False)
            return True

        lower = text.lower().strip(" .,!?")
        clean_quick = _normalize_quick_phrase(text)
        if lower in (
            "dashboard kholo",
            "open dashboard",
            "perla dashboard",
            "open perla dashboard",
            "open control center",
            "control center kholo",
            "perla settings kholo",
        ):
            if self.dashboard is not None and self.dashboard.is_running:
                url = self.dashboard.url
                try:
                    webbrowser.open(url)
                except Exception as exc:
                    logger.warning("Failed to open dashboard URL %s: %s", url, exc)
                msg = f"Perla Control Center browser mein khol diya hai ({url})."
            else:
                url = f"http://127.0.0.1:{self.config.dashboard.port}"
                msg = (
                    f"Dashboard abhi chal nahi raha. Terminal mein perla-dashboard ya "
                    f"perla-live --dashboard run karo ({url})."
                )
            self._hud("action", "Perla · Control Center", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True
        if clean_quick in (
            "voiceprint status",
            "voice print status",
            "voice lock status",
            "check voiceprint",
            "mera voiceprint",
            "owner voiceprint status",
        ):
            vp = self.voiceprint.status_summary()
            people = ", ".join(
                sp["name"].title()
                + (f" ({sp['adapted_count']} baar auto-learn)" if sp.get("adapted_count") else "")
                for sp in vp.get("speakers", [])
            )
            if vp["active"]:
                msg = (
                    f"Voiceprint lock active hai, threshold {vp['threshold']:.2f}. "
                    f"{len(vp['speakers'])} log enrolled hain: {people}."
                )
            elif vp["enrolled"]:
                msg = (
                    f"Voiceprint enrolled hai ({people}), par abhi config mein "
                    "voiceprint_enabled false hai."
                )
            else:
                msg = (
                    "Abhi owner voiceprint enrolled nahi hai. Terminal mein perla-doctor --enroll-voice "
                    "run karke enroll kar sakte ho."
                )
            self._hud("action", "Perla · Voiceprint", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True
        if clean_quick == "who am i" or bool(_WHO_AM_I_HINDI_RE.match(clean_quick)):
            if self._last_speaker:
                msg = f"Aap {self._last_speaker.title()} ho, maine aapki awaaz pehchaan li."
            elif self.voiceprint.enabled and self.voiceprint.is_enrolled():
                msg = "Abhi tak aapki awaaz kisi enrolled voiceprint se match nahi hui."
            else:
                msg = "Voiceprint lock band hai, isliye main awaaz se pehchaan nahi kar rahi."
            self._hud("action", "Perla · Voiceprint", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True
        if clean_quick in (
            "focus score",
            "focus report",
            "mera focus score",
            "aaj ka focus",
            "aaj ka focus score",
            "focus score batao",
            "today's focus score",
        ):
            msg = self.focus_guardian.report()
            self._hud("action", "Perla · Focus Guardian", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True
        if match_sleep_command(text):
            self._abort_inflight_and_sleep()
            return True
        if lower in ("volume up", "increase volume", "louder"):
            _adjust_system_volume("up")
            return True
        if lower in ("volume down", "decrease volume", "quieter", "lower volume"):
            _adjust_system_volume("down")
            return True
        if lower in ("mute perla", "perla mute"):
            self.toggle_mute(True)
            return True
        if lower in ("mute", "mute volume"):
            _adjust_system_volume("mute")
            return True
        if lower in ("unmute", "unmute volume"):
            _adjust_system_volume("unmute")
            return True

        # Custom opt-in plugins run LAST so they can never override core safety/sleep/mute/stop commands
        # or shadow a pending desktop SafetyGate confirmation.
        if not self.commands.has_pending_confirmation:
            plugin_res = self.plugins.handle(
                text,
                source="voice",
                context={"mode": self.modes.name, "backend": self.backend},
            )
            if plugin_res.matched:
                self._hud("action", plugin_res.title or "Perla · Plugin", plugin_res.message)
                if plugin_res.speak and plugin_res.message and not self._muted_event.is_set():
                    self._enqueue_speech(plugin_res.message, record_latency=False)
                return True

        return False

    def _handle_rag_command(self, text: str) -> bool:
        """Handle Local Second-Brain Folder RAG search and re-index voice triggers."""
        action, query = parse_rag_voice_command(text)
        if action is None:
            return False

        if not self.config.rag.enabled:
            msg = "Second Brain abhi config mein disabled hai (rag.enabled: false)."
            self._hud("action", "Perla · Second Brain", msg)
            if not self._muted_event.is_set():
                self._enqueue_speech(msg, record_latency=False)
            return True

        if action == "reindex":
            conn_cache = getattr(getattr(self, "connectors", None), "cache_dir", None)
            folders = effective_rag_folders(
                self.config.rag.folders,
                cache_dir=conn_cache,
                rag_index=self.rag_index,
            )
            if not folders:
                msg = (
                    "Abhi koi Second Brain folder configured nahi hai. Terminal mein "
                    "perla-doctor --index-folder ~/Documents/Notes run karke folder add karo."
                )
                self._hud("action", "Perla · Second Brain", msg)
                if not self._muted_event.is_set():
                    self._enqueue_speech(msg, record_latency=False)
                return True

            with self._rag_sync_lock:
                if self._rag_sync_thread is not None and self._rag_sync_thread.is_alive():
                    busy_msg = "Second Brain indexing pehle se background mein chal rahi hai."
                    self._hud("processing", "Perla · Second Brain", busy_msg)
                    if not self._muted_event.is_set():
                        self._enqueue_speech(busy_msg, record_latency=False)
                    return True

                rag_idx = self.rag_index

                def _bg_rag_sync() -> None:
                    try:
                        stats = rag_idx.index_folders(folders, cancel_event=self._stop_event)
                        if self._stop_event.is_set():
                            return
                        done_msg = (
                            f"Second Brain sync complete: {stats.total_files} files aur {stats.total_chunks} "
                            f"chunks indexed hain ({stats.indexed_files} updated, {stats.pruned_files} pruned)."
                        )
                        self._hud("action", "Perla · Second Brain", done_msg)
                        if not self._muted_event.is_set():
                            self._enqueue_speech(done_msg, record_latency=False)
                    except Exception as exc:
                        logger.warning("Background Second Brain sync failed: %s", exc)
                        log_event("rag_manual_sync_error", level="WARNING", error=str(exc))
                    finally:
                        with self._rag_sync_lock:
                            if self._rag_sync_thread is threading.current_thread():
                                self._rag_sync_thread = None

                self._hud("processing", "Perla · Indexing Second Brain...", "Syncing local folders")
                t = threading.Thread(target=_bg_rag_sync, name="perla-rag-sync", daemon=True)
                self._rag_sync_thread = t
                t.start()
            return True

        # action == "search"
        stats = self.rag_index.get_stats()
        if stats.get("file_count", 0) == 0:
            conn_cache = getattr(getattr(self, "connectors", None), "cache_dir", None)
            eff_folders = effective_rag_folders(
                self.config.rag.folders,
                cache_dir=conn_cache,
                rag_index=self.rag_index,
            )
            if eff_folders:
                self.rag_index.index_folders(eff_folders, cancel_event=self._stop_event)
                stats = self.rag_index.get_stats()
            if stats.get("file_count", 0) == 0:
                msg = (
                    "Abhi koi Second Brain folder indexed nahi hai. Terminal mein "
                    "perla-doctor --index-folder ~/Documents/Notes run karke apna folder add karo."
                )
                self._hud("action", "Perla · Second Brain", msg)
                if not self._muted_event.is_set():
                    self._enqueue_speech(msg, record_latency=False)
                return True

        hits = self.rag_index.search(query, top_k=5)
        log_event("rag_voice_search", query_len=len(query), hit_count=len(hits))
        msg = format_rag_speech(query, hits)
        title = f"Perla · Second Brain ({format_citations(hits, max_items=2)})" if hits else "Perla · Second Brain"
        self._hud("action", title, msg)
        if not self._muted_event.is_set():
            self._enqueue_speech(msg, record_latency=False)
        return True

    def _resolve_one_breath_remainder(
        self,
        audio: np.ndarray,
        sample_rate: int,
        fast_remainder: str,
    ) -> tuple[str, float]:
        """Re-decode non-instant one-breath remainders on the primary Hinglish model when wake_model differs."""
        if not fast_remainder or self.commands.is_instant_command(fast_remainder):
            return fast_remainder, 0.0

        primary_model = getattr(self.stt, "model", None)
        wake_model = getattr(self.stt, "wake_model", None)
        if not wake_model or not primary_model or wake_model == primary_model:
            return fast_remainder, 0.0

        wake_cfg = self.config.wake
        t0 = time.monotonic()
        try:
            primary_text = self.stt.transcribe(audio, sample_rate=sample_rate, fast_wake=False)
        except Exception as exc:
            logger.debug("One-breath primary re-decode skipped: %s", exc)
            return fast_remainder, 0.0
        extra_ms = (time.monotonic() - t0) * 1000.0
        if not primary_text:
            return fast_remainder, extra_ms

        p_matched, p_remainder = match_wake_phrase(
            primary_text, phrase=wake_cfg.phrase, aliases=wake_cfg.aliases
        )
        if p_matched and p_remainder:
            return p_remainder, extra_ms
        return fast_remainder, extra_ms

    def _check_owner_voiceprint(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        context: str = "follow_up",
    ) -> bool:
        """Gate utterances against the enrolled owner voiceprint when enabled & enrolled."""
        if not self.voiceprint.enabled or not self.voiceprint.is_enrolled():
            return True
        res = self.voiceprint.verify(audio, sr=sample_rate)
        if res.matched:
            wake_cfg = self.config.wake
            if (
                wake_cfg.voiceprint_auto_learn
                and res.embedding is not None
                and res.score >= float(wake_cfg.voiceprint_learn_min_score)
            ):
                self._pending_voiceprint_sample = (res.embedding, res.speaker, time.monotonic())
            self._last_speaker = res.speaker
            self._last_owner_verified_at = time.monotonic()
            self._last_owner_verified_speaker = res.speaker
            logger.info(
                "Voiceprint gate accepted %s (context=%s, score=%.3f, engine=%s)",
                res.speaker or "owner",
                context,
                res.score,
                res.engine,
            )
            log_event(
                "voiceprint_accepted",
                context=context,
                speaker=res.speaker,
                score=round(res.score, 3),
                engine=res.engine,
            )
            return True
        if res.reason in ("too_short", "not_enrolled", "disabled"):
            return True
        now_mono = time.monotonic()
        last_verified_at = float(getattr(self, "_last_owner_verified_at", 0.0) or 0.0)
        relax_enabled = bool(getattr(self, "_voiceprint_relax_active_conversation", True))
        grace_window = float(getattr(self, "_voiceprint_grace_seconds", 25.0))
        grace_margin = float(getattr(self, "_voiceprint_grace_margin", 0.14))
        if (
            relax_enabled
            and context in ("follow_up", "inflight_continuation")
            and res.reason == "speaker_mismatch"
            and last_verified_at > 0.0
            and (now_mono - last_verified_at) <= grace_window
        ):
            base_threshold = float(
                getattr(self.voiceprint, "threshold", self.config.wake.voiceprint_threshold)
            )
            relaxed_threshold = max(0.22, base_threshold - grace_margin)
            if res.score >= relaxed_threshold:
                speaker_name = (
                    res.speaker
                    or getattr(self, "_last_owner_verified_speaker", "")
                    or self._last_speaker
                )
                self._last_speaker = speaker_name
                self._last_owner_verified_at = now_mono
                logger.info(
                    "Voiceprint gate accepted %s via active-conversation grace (context=%s, score=%.3f >= %.3f, base=%.3f, engine=%s)",
                    speaker_name or "owner",
                    context,
                    res.score,
                    relaxed_threshold,
                    base_threshold,
                    res.engine,
                )
                log_event(
                    "voiceprint_accepted",
                    context=context,
                    speaker=speaker_name,
                    score=round(res.score, 3),
                    engine=res.engine,
                    grace=True,
                )
                return True
        logger.info(
            "Voiceprint gate ignored non-owner audio (context=%s, score=%.3f, closest=%s, reason=%s, engine=%s)",
            context,
            res.score,
            res.speaker or "-",
            res.reason,
            res.engine,
        )
        log_event(
            "voiceprint_rejected",
            context=context,
            closest=res.speaker,
            score=round(res.score, 3),
            reason=res.reason,
            engine=res.engine,
        )
        return False

    def _prepare_kws_and_wake_model(self) -> bool:
        """Initialize optional streaming KWS model; skip 480MB wake_model when KWS is active."""
        ready = self.kws.load()
        skipped_wake_model = False
        if ready and self.config.wake.skip_wake_model_when_kws_ready:
            if hasattr(self.stt, "wake_model"):
                self.stt.wake_model = None
                skipped_wake_model = True
            logger.info(
                "Streaming KWS active (%s); skipped loading secondary whisper wake_model to save ~480MB RAM",
                self.kws.status_detail,
            )
        log_event(
            "kws_init",
            ready=ready,
            skipped_wake_model=skipped_wake_model,
            detail=self.kws.status_detail,
        )
        return ready

    def _transcribe_utterance(
        self,
        audio: np.ndarray,
        sample_rate: int,
        stream_final: Optional[str] = None,
        stream_confidence: Optional[float] = None,
        stream_volatile_churn: Optional[float] = None,
    ) -> str:
        """Transcribe recorded audio, passing any live-streamed Apple Speech final when supported."""
        if isinstance(self.stt, AppleSpeechSTTEngine):
            conf = self._last_stream_confidence if stream_confidence is None else stream_confidence
            churn = (
                self._last_stream_volatile_churn
                if stream_volatile_churn is None
                else stream_volatile_churn
            )
            return self.stt.transcribe(
                audio,
                sample_rate=sample_rate,
                fast_wake=False,
                stream_final=stream_final,
                stream_confidence=conf,
                stream_volatile_churn=churn,
            )
        return self.stt.transcribe(audio, sample_rate=sample_rate)

    def _record_utterance(
        self,
        wait_timeout: float,
        silence_duration: float,
        initial_chunks: Optional[list[np.ndarray]] = None,
        pre_roll_chunks: Optional[list[np.ndarray]] = None,
        *,
        patient_mode: bool = False,
        stop_recording_event: Optional[threading.Event] = None,
        hud_state: str = "listening",
        hud_title: str = "Perla · Listening",
        hold_to_talk: bool = False,
        max_hold_seconds: Optional[float] = None,
        hold_tail_seconds: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Record speech until user pauses (or releases Hold-to-Talk); streams live partial words to HUD."""
        cfg = self.config
        sr = cfg.audio.sample_rate
        chunk_sec = cfg.audio.chunk_size / sr
        thresh = cfg.conversation.silence_threshold
        vad_thresh = cfg.conversation.vad_threshold
        max_sec = cfg.conversation.max_listen_seconds

        with self._ptt_hold_lock:
            my_hold_gen = self._ptt_hold_gen
            hold_mode = bool(
                hold_to_talk
                or self._ptt_hold_active.is_set()
                or self._ptt_hold_finish_event.is_set()
            )
        entered_hold_mode = hold_mode
        active_hud_title = hud_title
        hold_max_sec = max(
            0.1,
            float(
                max_hold_seconds
                if max_hold_seconds is not None
                else self._ptt_hold_max_seconds
            ),
        )
        hold_tail_sec = max(
            0.0,
            float(
                hold_tail_seconds
                if hold_tail_seconds is not None
                else self._ptt_hold_tail_seconds
            ),
        )
        effective_max_sec = hold_max_sec if hold_mode else max_sec
        hold_released_at: Optional[float] = None
        hold_tail_elapsed = 0.0
        hold_saw_voice = bool(initial_chunks)

        self._last_stream_final = None
        self._last_stream_confidence = None
        self._last_stream_volatile_churn = None
        self._last_stream_finalize_ms = None

        self.vad.reset()
        speech_started = bool(initial_chunks) or hold_mode
        onset_frames = 0
        recorded: list[np.ndarray] = list(initial_chunks) if initial_chunks else []
        max_pre_roll = max(1, int(0.4 / chunk_sec))
        pre_roll: list[np.ndarray] = list(pre_roll_chunks[-max_pre_roll:]) if pre_roll_chunks else []
        wait_elapsed = 0.0
        silence_elapsed = 0.0
        speech_elapsed = len(recorded) * chunk_sec

        recording_active = [True]
        last_partial_sent = [""]
        last_smart_turn_eval_silence = -1.0
        last_smart_turn_partial = ""
        cached_smart_turn_silence: Optional[float] = None
        max_tail_chunks = max(1, int(8.0 / chunk_sec))

        def _on_live_partial(partial_text: str) -> None:
            clean = (partial_text or "").strip()
            if (
                not clean
                or not recording_active[0]
                or self._stop_event.is_set()
                or self._muted_event.is_set()
                or clean == last_partial_sent[0]
            ):
                return
            last_partial_sent[0] = clean
            self._hud(hud_state, active_hud_title, clean)

        stream_session = None
        if hasattr(self.stt, "start_stream"):
            try:
                stream_session = self.stt.start_stream(on_partial=_on_live_partial, sample_rate=sr)
            except Exception as exc:
                logger.debug("Streaming STT session start skipped: %s", exc)
                stream_session = None

        if stream_session is not None and recorded:
            for init_chunk in recorded:
                stream_session.feed(init_chunk, sample_rate=sr)

        def _transition_hold_to_auto() -> None:
            nonlocal hold_mode, effective_max_sec, hold_released_at, hold_tail_elapsed
            nonlocal speech_started, onset_frames, wait_elapsed, silence_elapsed, speech_elapsed
            nonlocal active_hud_title
            with self._ptt_hold_lock:
                if self._ptt_hold_gen == my_hold_gen:
                    self._ptt_hold_release_to_auto_event.clear()
            hold_mode = False
            effective_max_sec = max_sec
            hold_released_at = None
            hold_tail_elapsed = 0.0
            active_hud_title = "Perla · Push-to-Talk"
            if not self._muted_event.is_set() and not self._stop_event.is_set():
                self._hud(
                    hud_state,
                    active_hud_title,
                    last_partial_sent[0] or "Bolna shuru karo...",
                )
            if hold_saw_voice:
                speech_started = True
                silence_elapsed = 0.0
            else:
                if recorded:
                    pre_roll.extend(recorded[-max_pre_roll:])
                    if len(pre_roll) > max_pre_roll:
                        del pre_roll[:-max_pre_roll]
                    recorded.clear()
                speech_started = False
                onset_frames = 0
                wait_elapsed = 0.0
                silence_elapsed = 0.0
                speech_elapsed = 0.0

        def _clear_hold_if_same_gen() -> None:
            with self._ptt_hold_lock:
                if self._ptt_hold_gen == my_hold_gen:
                    self._ptt_hold_active.clear()
                    self._ptt_hold_finish_event.clear()
                    self._ptt_hold_release_to_auto_event.clear()

        completed_speech = False
        wall_start = time.monotonic()
        last_chunk_ts = wall_start
        restart_attempted = False
        try:
            while (
                not self._stop_event.is_set()
                and not self._muted_event.is_set()
                and not (stop_recording_event is not None and stop_recording_event.is_set())
                and (speech_started or hold_mode or not self._is_speaking.is_set())
            ):
                if hold_mode:
                    if self._ptt_hold_release_to_auto_event.is_set():
                        _transition_hold_to_auto()
                    else:
                        now_hold = time.monotonic()
                        if hold_released_at is None and (
                            self._ptt_hold_finish_event.is_set()
                            or not self._ptt_hold_active.is_set()
                        ):
                            hold_released_at = now_hold
                        if hold_released_at is not None and (
                            hold_tail_sec <= 0.0
                            or (hold_tail_elapsed + 1e-6) >= hold_tail_sec
                            or (now_hold - hold_released_at) >= hold_tail_sec
                        ):
                            break
                        if (speech_elapsed + 1e-6) >= effective_max_sec or (
                            now_hold - wall_start
                        ) >= effective_max_sec:
                            logger.info(
                                "Hold-to-Talk safety cap reached (%.1fs); finishing with %d chunks",
                                effective_max_sec,
                                len(recorded),
                            )
                            _clear_hold_if_same_gen()
                            break
                elif (
                    not speech_started
                    and self._ptt_hold_gen != my_hold_gen
                    and self._ptt_hold_active.is_set()
                ):
                    return None

                chunk = self.capture.read_chunk()
                if chunk is None:
                    now = time.monotonic()
                    no_chunk_sec = now - last_chunk_ts
                    wall_elapsed = now - wall_start
                    if hold_mode:
                        if self._ptt_hold_release_to_auto_event.is_set():
                            _transition_hold_to_auto()
                        else:
                            if hold_released_at is None and (
                                self._ptt_hold_finish_event.is_set()
                                or not self._ptt_hold_active.is_set()
                            ):
                                hold_released_at = now
                            if hold_released_at is not None and (
                                now - hold_released_at
                            ) >= hold_tail_sec:
                                break
                            if wall_elapsed >= effective_max_sec:
                                logger.warning(
                                    "Hold-to-Talk safety cap reached while awaiting audio (wall=%.2fs); finishing with %d chunks",
                                    wall_elapsed,
                                    len(recorded),
                                )
                                _clear_hold_if_same_gen()
                                break
                    capture_stalled = (
                        hasattr(self.capture, "is_stalled")
                        and self.capture.is_stalled(max_silence_seconds=2.0)
                    )
                    if capture_stalled or no_chunk_sec >= 2.0:
                        if (
                            not restart_attempted
                            and not self._muted_event.is_set()
                            and not self._stop_event.is_set()
                        ):
                            restart_attempted = True
                            self._restart_capture_safely(reason="record_stalled")
                            last_chunk_ts = time.monotonic()
                            no_chunk_sec = 0.0
                    if not speech_started and wall_elapsed >= (wait_timeout + 1.0):
                        logger.warning(
                            "Capture starved in _record_utterance before speech onset (wall=%.2fs, no_chunk=%.2fs)",
                            wall_elapsed,
                            no_chunk_sec,
                        )
                        return None
                    if speech_started and (
                        no_chunk_sec >= 3.0 or wall_elapsed >= (effective_max_sec + 3.0)
                    ):
                        logger.warning(
                            "Capture starved mid-utterance in _record_utterance (wall=%.2fs, no_chunk=%.2fs); finishing with %d chunks",
                            wall_elapsed,
                            no_chunk_sec,
                            len(recorded),
                        )
                        break
                    time.sleep(0.01)
                    continue

                last_chunk_ts = time.monotonic()
                restart_attempted = False

                # Stream real-time mic amplitude to HUD waveform bars (~16 Hz throttled)
                f32_lvl = chunk.astype(np.float32) / 32768.0
                rms_lvl = float(np.sqrt(np.mean(f32_lvl ** 2)))
                self.hud.send_level(min(1.0, rms_lvl * 16.0))

                if hold_mode:
                    recorded.append(chunk)
                    if stream_session is not None:
                        stream_session.feed(chunk, sample_rate=sr)
                    speech_elapsed += chunk_sec
                    if not hold_saw_voice and self._is_speech_chunk(
                        chunk,
                        rms_threshold=thresh,
                        vad_threshold=vad_thresh,
                        use_vad=True,
                    ):
                        hold_saw_voice = True
                    if self._ptt_hold_release_to_auto_event.is_set():
                        _transition_hold_to_auto()
                        continue
                    now_after = time.monotonic()
                    if hold_released_at is None:
                        if (
                            self._ptt_hold_finish_event.is_set()
                            or not self._ptt_hold_active.is_set()
                        ):
                            hold_released_at = now_after
                            if hold_tail_sec <= 0.0:
                                break
                    else:
                        hold_tail_elapsed += chunk_sec
                        if (hold_tail_elapsed + 1e-6) >= hold_tail_sec or (
                            now_after - hold_released_at
                        ) >= hold_tail_sec:
                            break
                    if (speech_elapsed + 1e-6) >= effective_max_sec or (
                        now_after - wall_start
                    ) >= effective_max_sec:
                        logger.info(
                            "Hold-to-Talk max duration safety cap reached (%.1fs); finishing recording",
                            effective_max_sec,
                        )
                        _clear_hold_if_same_gen()
                        break
                    continue

                is_voice = self._is_speech_chunk(
                    chunk,
                    rms_threshold=thresh,
                    vad_threshold=vad_thresh,
                    use_vad=True,
                )

                if not speech_started:
                    pre_roll.append(chunk)
                    if len(pre_roll) > max_pre_roll:
                        pre_roll.pop(0)
                    if is_voice:
                        onset_frames += 1
                        # 1 speech chunk (~80ms) preserves crisp 1-word answers ("yes", "haan", "ok", "krdo")
                        if onset_frames >= 1:
                            speech_started = True
                            recorded.extend(pre_roll)
                            if stream_session is not None:
                                for pr_chunk in pre_roll:
                                    stream_session.feed(pr_chunk, sample_rate=sr)
                            silence_elapsed = 0.0
                            speech_elapsed = len(pre_roll) * chunk_sec
                    else:
                        onset_frames = 0
                        wait_elapsed += chunk_sec
                        if wait_elapsed >= wait_timeout:
                            return None
                else:
                    recorded.append(chunk)
                    if stream_session is not None:
                        stream_session.feed(chunk, sample_rate=sr)
                    speech_elapsed += chunk_sec
                    if is_voice:
                        silence_elapsed = 0.0
                        last_smart_turn_eval_silence = -1.0
                        cached_smart_turn_silence = None
                    else:
                        silence_elapsed += chunk_sec
                    base_short = silence_duration if patient_mode else min(silence_duration, 0.80)
                    if (
                        not is_voice
                        and self.smart_turn.enabled
                        and silence_elapsed >= 0.24
                    ):
                        partial_now = last_partial_sent[0]
                        if (
                            cached_smart_turn_silence is None
                            or partial_now != last_smart_turn_partial
                            or (silence_elapsed - last_smart_turn_eval_silence) >= 0.24
                        ):
                            audio_tail = np.concatenate(recorded[-max_tail_chunks:])
                            cached_smart_turn_silence = compute_adaptive_silence_timeout(
                                partial_text=partial_now,
                                speech_duration=speech_elapsed,
                                base_short=base_short,
                                base_long=silence_duration,
                                smart_turn=self.smart_turn,
                                audio_tail=audio_tail,
                                sample_rate=sr,
                                silence_elapsed=silence_elapsed,
                            )
                            last_smart_turn_eval_silence = silence_elapsed
                            last_smart_turn_partial = partial_now
                        effective_silence = cached_smart_turn_silence
                    else:
                        effective_silence = compute_adaptive_silence_timeout(
                            partial_text=last_partial_sent[0],
                            speech_duration=speech_elapsed,
                            base_short=base_short,
                            base_long=silence_duration,
                        )
                    if patient_mode and silence_duration >= 0.50:
                        effective_silence = max(effective_silence, silence_duration)
                    if (silence_elapsed + 1e-6) >= effective_silence or speech_elapsed >= max_sec:
                        break

            if not recorded:
                return None

            if self._muted_event.is_set() or (entered_hold_mode and self._stop_event.is_set()):
                return None

            audio = np.concatenate(recorded)
            # Final Silero VAD utterance check so non-speech noise never reaches STT
            if cfg.conversation.vad_enabled and self.vad.is_loaded:
                if not self.vad.has_speech(audio, threshold=vad_thresh, min_speech_ms=96, sample_rate=sr):
                    logger.warning(
                        "Dropped utterance (%s)",
                        f"record_vad_below_96ms audio_sec={len(audio) / sr:.2f}",
                    )
                    return None
            completed_speech = True
            return audio
        finally:
            recording_active[0] = False
            if entered_hold_mode:
                _clear_hold_if_same_gen()
            if stream_session is not None:
                engine_mode = (cfg.stt.engine or "hybrid").strip().lower()
                if completed_speech and engine_mode == "apple":
                    t_fin = time.monotonic()
                    self._last_stream_final = stream_session.finish(timeout=2.5) or None
                    self._last_stream_confidence = getattr(stream_session, "final_confidence", None)
                    self._last_stream_volatile_churn = getattr(stream_session, "volatile_churn", None)
                    self._last_stream_finalize_ms = (time.monotonic() - t_fin) * 1000.0
                elif completed_speech and engine_mode == "hybrid" and cfg.stt.smart_hybrid:
                    # Smart hybrid: finalize Apple Speech (~120ms) so clean English skips ~1.8s Whisper pass
                    t_fin = time.monotonic()
                    fin_text = stream_session.finish(timeout=0.5)
                    self._last_stream_final = (fin_text or stream_session.latest_partial or "").strip() or None
                    self._last_stream_confidence = getattr(stream_session, "final_confidence", None)
                    self._last_stream_volatile_churn = getattr(stream_session, "volatile_churn", None)
                    self._last_stream_finalize_ms = (time.monotonic() - t_fin) * 1000.0
                else:
                    # Non-smart hybrid / cancelled: keep latest live partial as fallback & abort immediately
                    if completed_speech and stream_session.latest_partial:
                        self._last_stream_final = stream_session.latest_partial
                    stream_session.abort()

    def _build_barge_in_detector(self) -> AdaptiveBargeInDetector:
        conv = self.config.conversation
        speaker_mode = (
            "off"
            if conv.barge_in_headphones_only
            else (conv.barge_in_speaker_mode or "adaptive")
        )
        return AdaptiveBargeInDetector(
            BargeInSettings(
                enabled=conv.barge_in,
                speaker_mode=speaker_mode,
                headphone_rms_threshold=conv.barge_in_rms_threshold,
                headphone_vad_threshold=conv.barge_in_vad_threshold,
                speaker_min_rms=conv.barge_in_speaker_min_rms,
                speaker_vad_threshold=conv.barge_in_speaker_vad_threshold,
                speaker_spike_ratio=conv.barge_in_speaker_spike_ratio,
                required_frames=conv.barge_in_frames,
                grace_seconds=conv.barge_in_grace_seconds,
            )
        )

    def _monitor_barge_in(self, *, stale_timeout: float = 2.0) -> None:
        """While Perla speaks, watch mic for user speech (adaptive echo-safe on MacBook Speakers)."""
        if self._barge_in_event.is_set() or self._muted_event.is_set():
            return
        conv = self.config.conversation
        on_speakers = is_using_builtin_speakers()
        detector = self._build_barge_in_detector()

        if not conv.barge_in or (on_speakers and detector.settings.speaker_mode == "off"):
            self.capture.drain()
            time.sleep(0.05)
            return

        pre_roll: list[np.ndarray] = []
        max_pre_roll = max(4, conv.barge_in_frames + 3)
        self.vad.reset()
        inactive_since: Optional[float] = None
        stale_limit = max(0.0, float(stale_timeout))
        last_barge_chunk_ts = time.monotonic()
        barge_restart_attempted = False

        while (
            self._is_speaking.is_set()
            and not self._stop_event.is_set()
            and not self._barge_in_event.is_set()
            and not self._muted_event.is_set()
        ):
            is_inactive = (
                not self._barge_in_armed.is_set()
                and not self._tts_fetching.is_set()
                and self._current_tts_rms <= 0.0
                and not bool(getattr(self.playback, "is_playing", False))
            )
            if is_inactive:
                now_ts = time.monotonic()
                if inactive_since is None:
                    inactive_since = now_ts
                elif (now_ts - inactive_since) > stale_limit:
                    elapsed_inactive = now_ts - inactive_since
                    logger.warning(
                        "Clearing stale _is_speaking state in barge-in monitor after %.2fs of inactive playback",
                        elapsed_inactive,
                    )
                    log_event(
                        "stale_speaking_cleared",
                        level="WARNING",
                        elapsed_s=round(elapsed_inactive, 2),
                    )
                    self._is_speaking.clear()
                    return
            else:
                inactive_since = None

            chunk = self.capture.read_chunk()
            if chunk is None:
                if (
                    not barge_restart_attempted
                    and not self._muted_event.is_set()
                    and not self._stop_event.is_set()
                    and hasattr(self.capture, "is_stalled")
                    and self.capture.is_stalled(max_silence_seconds=3.0)
                ):
                    barge_restart_attempted = True
                    logger.warning(
                        "Capture stalled during barge-in monitor (no_chunk=%.2fs); restarting capture",
                        time.monotonic() - last_barge_chunk_ts,
                    )
                    self._restart_capture_safely(reason="barge_in_stalled")
                    last_barge_chunk_ts = time.monotonic()
                time.sleep(0.01)
                continue

            last_barge_chunk_ts = time.monotonic()
            barge_restart_attempted = False

            # Do NOT evaluate barge-in before real TTS audio starts playing (prevents phantom tts_rms=0.0 triggers)
            if self._barge_in_armed.is_set() and self._tts_audio_started_ts > 0.0:
                audio_started = True
                elapsed = time.monotonic() - self._tts_audio_started_ts
            elif (
                not self._tts_fetching.is_set()
                and self._current_tts_rms > 0.0
                and self._speak_started_at > 0.0
            ):
                audio_started = True
                elapsed = time.monotonic() - self._speak_started_at
            else:
                detector.consecutive_frames = 0
                continue

            pre_roll.append(chunk)
            if len(pre_roll) > max_pre_roll:
                pre_roll.pop(0)

            f32 = chunk.astype(np.float32) / 32768.0
            mic_rms = float(np.sqrt(np.mean(f32 ** 2)))
            vad_prob = (
                self.vad.speech_prob(chunk, sample_rate=self.config.audio.sample_rate)
                if (conv.vad_enabled and self.vad.is_loaded)
                else 1.0
            )

            if detector.evaluate(
                mic_rms=mic_rms,
                vad_prob=vad_prob,
                tts_rms=self._current_tts_rms,
                elapsed_since_speak=elapsed,
                using_speakers=on_speakers,
                audio_started=audio_started,
            ):
                if self._barge_in_event.is_set():
                    return
                logger.info(
                    "Barge-in detected (speakers=%s, mic_rms=%.4f, echo_ema=%.4f, tts_rms=%.4f)",
                    on_speakers,
                    mic_rms,
                    detector.echo_rms_ema,
                    self._current_tts_rms,
                )
                self.trigger_barge_in(pre_roll=pre_roll)
                deadline = time.monotonic() + 0.35
                while self._is_speaking.is_set() and time.monotonic() < deadline:
                    time.sleep(0.01)
                return

    def _maybe_unload_idle_stt(
        self,
        *,
        now: Optional[float] = None,
        force_primary: bool = False,
    ) -> bool:
        """Non-blocking STT memory hygiene check for standby, active wait, and mute states."""
        stt = getattr(self, "stt", None)
        if stt is None:
            return False
        unloaded = False
        if force_primary and hasattr(stt, "unload_primary_model"):
            try:
                unloaded = bool(stt.unload_primary_model()) or unloaded
            except Exception as exc:
                logger.debug("STT primary model unload skipped: %s", exc)
        if hasattr(stt, "maybe_unload_if_idle"):
            try:
                unloaded = bool(stt.maybe_unload_if_idle(now=now)) or unloaded
            except Exception as exc:
                logger.debug("STT idle unload check skipped: %s", exc)
        return unloaded

    def _maybe_unload_idle_tts(
        self,
        *,
        now: Optional[float] = None,
    ) -> bool:
        """Non-blocking TTS memory hygiene check for standby and mute (Chatterbox / Qwen3 MLX)."""
        if self._is_speaking.is_set() or self._stream_turn_active.is_set():
            return False
        with self._tts_lock:
            tts_engine = self.tts
        if tts_engine is None or not hasattr(tts_engine, "maybe_unload_if_idle"):
            return False
        try:
            return bool(tts_engine.maybe_unload_if_idle(now=now))
        except Exception as exc:
            logger.debug("TTS idle unload check skipped: %s", exc)
            return False

    def _voice_worker(self) -> None:
        """Background voice loop: standby (~1% CPU) -> Hey Perla -> inject into live PTY."""
        self._hud(
            "idle",
            "Perla · Ready",
            f'{STARTUP_READY_MESSAGE} · Say "{self.config.wake.phrase.title()}"',
        )
        wake_pre_roll: list[np.ndarray] = []
        idle_silence_chunks = 0
        was_muted = False
        last_capture_restart_ts = -1e9
        next_restart_retry_ts = 0.0
        last_idle_check_ts = time.monotonic()
        idle_check_interval = max(0.05, float(getattr(self, "_stt_idle_check_interval", 2.0)))

        while not self._stop_event.is_set():
            try:
                if self._muted_event.is_set():
                    if not was_muted:
                        was_muted = True
                        next_restart_retry_ts = 0.0
                        wake_pre_roll.clear()
                        idle_silence_chunks = 0
                        self._reset_wake_detectors()
                        try:
                            self.capture.stop()
                        except Exception as exc:
                            logger.debug("AudioCapture stop on mute ignored error: %s", exc)
                        # Immediately release heavy primary STT weights on mute without hurting wake latency
                        self._maybe_unload_idle_stt(force_primary=True)
                        self._maybe_unload_idle_tts()
                        last_idle_check_ts = time.monotonic()
                    else:
                        now_m = time.monotonic()
                        if (now_m - last_idle_check_ts) >= idle_check_interval:
                            last_idle_check_ts = now_m
                            self._maybe_unload_idle_stt()
                            self._maybe_unload_idle_tts()
                    time.sleep(0.08)
                    continue

                if self._feynman_capture_active.is_set():
                    wake_pre_roll.clear()
                    idle_silence_chunks = 0
                    time.sleep(0.05)
                    continue

                restarted_this_iter = False
                if was_muted or (
                    self._capture_needs_restart.is_set()
                    and time.monotonic() >= next_restart_retry_ts
                ):
                    was_muted = False
                    self._capture_needs_restart.clear()
                    wake_pre_roll.clear()
                    idle_silence_chunks = 0
                    if self._restart_capture_safely(reason="unmute"):
                        last_capture_restart_ts = time.monotonic()
                        next_restart_retry_ts = 0.0
                    else:
                        self._capture_needs_restart.set()
                        backoff = max(0.05, float(getattr(self, "_capture_restart_retry_backoff", 3.0)))
                        next_restart_retry_ts = time.monotonic() + backoff
                    restarted_this_iter = True

                cfg = self.config
                wake_cfg = cfg.wake
                conv_cfg = cfg.conversation
                sr = cfg.audio.sample_rate
                chunk_sec = cfg.audio.chunk_size / sr
                max_wake_pre_roll = max(1, int(0.32 / chunk_sec))
                vad_reset_chunks = max(10, int(2.0 / chunk_sec))

                if self._is_speaking.is_set():
                    wake_pre_roll.clear()
                    idle_silence_chunks = 0
                    self._monitor_barge_in()
                    continue

                # 0a) Perla Flow universal voice-to-cursor dictation hotkey (⌥D / Alt+Shift+D)
                if self._dictate_event.is_set():
                    wake_pre_roll.clear()
                    idle_silence_chunks = 0
                    self._dictate_event.clear()
                    self._dictate_stop_event.clear()
                    self._barge_in_event.clear()
                    if not restarted_this_iter and (
                        self._capture_needs_restart.is_set()
                        or (hasattr(self.capture, "is_running") and not self.capture.is_running)
                    ):
                        self._capture_needs_restart.clear()
                        if self._restart_capture_safely(reason="dictation"):
                            last_capture_restart_ts = time.monotonic()
                            next_restart_retry_ts = 0.0
                        else:
                            self._capture_needs_restart.set()
                            backoff = max(0.05, float(getattr(self, "_capture_restart_retry_backoff", 3.0)))
                            next_restart_retry_ts = time.monotonic() + backoff
                    if not self.dictation.begin_listening():
                        continue
                    if not is_using_builtin_speakers():
                        self._play_wake_cue(blocking=False)
                    self.capture.drain()
                    audio = self._record_utterance(
                        wait_timeout=conv_cfg.initial_timeout,
                        silence_duration=max(conv_cfg.silence_duration, 1.5),
                        patient_mode=True,
                        stop_recording_event=self._dictate_stop_event,
                        hud_state="dictating",
                        hud_title="Perla · Dictating",
                    )
                    self._dictate_stop_event.clear()
                    if self._muted_event.is_set():
                        self.dictation.cancel()
                        continue
                    if audio is None:
                        self.dictation.cancel()
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥D dictate')
                        continue
                    preview = self._last_stream_final
                    self._hud("processing", "Perla · Polishing Dictation...", "Formatting for active app...")
                    raw_text = self._transcribe_utterance(audio, sample_rate=sr, stream_final=preview)
                    if self._muted_event.is_set():
                        self.dictation.cancel()
                        continue
                    if not raw_text:
                        self.dictation.cancel()
                        self._hud("action", "Perla · Dictation Empty", "Kuch sunai nahi diya")
                        continue
                    res = self.dictation.process_and_inject(raw_text)
                    if res.success and res.undone:
                        self._hud("action", "Perla · Dictation Undone", f"Undid {res.char_count} chars")
                    elif res.success:
                        self._hud(
                            "action",
                            f"Perla · Dictated ({res.persona})",
                            f"Injected {res.char_count} chars ({int(res.latency_ms)}ms)",
                        )
                    elif res.blocked_reason:
                        self._hud(
                            "action",
                            "Perla · Dictation Blocked",
                            f"Blocked ({res.blocked_reason})",
                        )
                    continue

                # 0) Push-to-Talk / Hold-to-Talk hotkey (⌥Space): listen directly without needing "Hey Perla"
                if self._ptt_event.is_set():
                    wake_pre_roll.clear()
                    idle_silence_chunks = 0
                    self._ptt_event.clear()
                    self._barge_in_event.clear()
                    if not restarted_this_iter and (
                        self._capture_needs_restart.is_set()
                        or (hasattr(self.capture, "is_running") and not self.capture.is_running)
                    ):
                        self._capture_needs_restart.clear()
                        if self._restart_capture_safely(reason="ptt"):
                            last_capture_restart_ts = time.monotonic()
                            next_restart_retry_ts = 0.0
                        else:
                            self._capture_needs_restart.set()
                            backoff = max(0.05, float(getattr(self, "_capture_restart_retry_backoff", 3.0)))
                            next_restart_retry_ts = time.monotonic() + backoff
                    if not is_using_builtin_speakers():
                        self._play_wake_cue(blocking=False)
                    with self._ptt_hold_lock:
                        if self._ptt_hold_release_to_auto_event.is_set():
                            self._ptt_hold_release_to_auto_event.clear()
                            is_hold_mode = False
                            hold_already_ended = False
                        else:
                            hold_already_ended = (
                                self._ptt_hold_finish_event.is_set()
                                and not self._ptt_hold_active.is_set()
                            )
                            is_hold_mode = self._ptt_hold_active.is_set() or hold_already_ended
                    if not hold_already_ended:
                        self.capture.drain()
                    if is_hold_mode and not hold_already_ended:
                        self._hud(
                            "listening",
                            "Perla · Hold-to-Talk",
                            "Keep holding ⌥Space... release when done",
                        )
                    elif not hold_already_ended:
                        self._hud("listening", "Perla · Push-to-Talk", "Bolna shuru karo...")
                    audio = self._record_utterance(
                        wait_timeout=conv_cfg.initial_timeout,
                        silence_duration=conv_cfg.silence_duration,
                        hold_to_talk=is_hold_mode,
                        hud_title="Perla · Hold-to-Talk" if is_hold_mode else "Perla · Push-to-Talk",
                    )
                    if self._muted_event.is_set():
                        continue
                    if audio is None:
                        logger.warning(
                            "Dropped utterance (%s)",
                            "ptt_hold_no_speech_recorded" if is_hold_mode else "ptt_no_speech_recorded",
                        )
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    if not self._check_owner_voiceprint(
                        audio,
                        sr,
                        context="ptt_hold" if is_hold_mode else "ptt",
                    ):
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    if self._muted_event.is_set():
                        continue
                    preview = self._last_stream_final
                    fin_ms = self._last_stream_finalize_ms or 0.0
                    self._hud("processing", "Perla · Transcribing...", preview or "Typing your prompt...")
                    stt_t0 = time.monotonic()
                    query = self._transcribe_utterance(audio, sample_rate=sr, stream_final=preview)
                    stt_ms = fin_ms + (time.monotonic() - stt_t0) * 1000.0
                    if self._muted_event.is_set():
                        continue
                    if not query:
                        logger.warning(
                            "Dropped utterance (%s)",
                            f"ptt_empty_stt stt_ms={int(stt_ms)} audio_sec={len(audio) / sr:.2f}",
                        )
                        if not self._muted_event.is_set():
                            self._hud("action", "Perla · Didn't catch that", "Dobara bol do...")
                        continue
                    if self._handle_quick_command(query):
                        continue
                    self._dispatch_user_query(query, stt_ms=stt_ms)
                    continue

                # 1) Continuous Gemini-Live follow-up (or seamless post-barge-in capture)
                if self._follow_up_event.is_set():
                    wake_pre_roll.clear()
                    idle_silence_chunks = 0
                    barge_chunks = self._barge_in_audio
                    self._barge_in_audio = None
                    self._barge_in_event.clear()

                    if barge_chunks:
                        self._consecutive_empty_follow_ups = 0
                        follow_wait = min(float(conv_cfg.follow_up_timeout), 11.0)
                    else:
                        follow_wait = compute_follow_up_timeout(
                            self._last_spoken_text,
                            conv_cfg.follow_up_timeout,
                            consecutive_empty=self._consecutive_empty_follow_ups,
                        )
                    if follow_wait <= 0.0:
                        self._follow_up_event.clear()
                        self._consecutive_empty_follow_ups = 0
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue

                    audio = self._record_utterance(
                        wait_timeout=follow_wait,
                        silence_duration=conv_cfg.silence_duration,
                        initial_chunks=barge_chunks,
                    )
                    self._follow_up_event.clear()
                    if self._muted_event.is_set():
                        continue
                    if audio is None:
                        self._consecutive_empty_follow_ups += 1
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    if not self._check_owner_voiceprint(audio, sr, context="follow_up"):
                        self._consecutive_empty_follow_ups += 1
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    if self._muted_event.is_set():
                        continue
                    preview = self._last_stream_final
                    fin_ms = self._last_stream_finalize_ms or 0.0
                    self._hud("processing", "Perla · Transcribing...", preview or "Typing your prompt...")
                    stt_t0 = time.monotonic()
                    text = self._transcribe_utterance(audio, sample_rate=sr, stream_final=preview)
                    stt_ms = fin_ms + (time.monotonic() - stt_t0) * 1000.0
                    if self._muted_event.is_set():
                        continue
                    if not text:
                        self._consecutive_empty_follow_ups += 1
                        logger.warning(
                            "Dropped utterance (%s)",
                            f"follow_up_empty_stt stt_ms={int(stt_ms)} audio_sec={len(audio) / sr:.2f}",
                        )
                        if not self._muted_event.is_set():
                            self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    # Always check sleep commands BEFORE self-echo so "Go to sleep." is never dropped!
                    if match_sleep_command(text, in_follow_up=True) or (
                        self._has_inflight_query() and is_inflight_cancel_or_sleep(text)
                    ):
                        self._abort_inflight_and_sleep()
                        continue
                    pending_hitl = bool(
                        getattr(self.browser_gate, "has_pending", False)
                        or getattr(self.commands, "has_pending_confirmation", False)
                    )
                    if not pending_hitl and is_self_echo(
                        text,
                        self._last_spoken_text,
                        time.monotonic() - self._last_spoken_at,
                    ):
                        self._consecutive_empty_follow_ups += 1
                        logger.warning("Dropped utterance (%s)", f"self_echo text={text!r}")
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    self._consecutive_empty_follow_ups = 0
                    if self._handle_quick_command(text):
                        continue
                    self._dispatch_user_query(text, stt_ms=stt_ms)
                    continue

                # 2) Ultra-low-CPU standby waiting for "Hey Perla"
                #    Mode A: Hybrid Streaming KWS (.onnx) -> instant 80ms frame fast-path + Silero VAD/STT safety-net fallback
                #    Mode B: Pure Silero VAD + fast Whisper/Apple Speech wake check (~0.3% idle CPU)
                chunk = self.capture.read_chunk()
                if chunk is None:
                    now_idle = time.monotonic()
                    if (now_idle - last_idle_check_ts) >= idle_check_interval:
                        last_idle_check_ts = now_idle
                        self._maybe_unload_idle_stt()
                        self._maybe_unload_idle_tts()
                    if (
                        hasattr(self.capture, "is_stalled")
                        and self.capture.is_stalled(max_silence_seconds=5.0)
                        and (now_idle - last_capture_restart_ts) >= 8.0
                    ):
                        logger.warning("AudioCapture stalled in standby; restarting capture")
                        last_capture_restart_ts = now_idle
                        wake_pre_roll.clear()
                        idle_silence_chunks = 0
                        if not self._restart_capture_safely(reason="stalled"):
                            self._capture_needs_restart.set()
                            backoff = max(0.05, float(getattr(self, "_capture_restart_retry_backoff", 3.0)))
                            next_restart_retry_ts = time.monotonic() + backoff
                    time.sleep(0.01)
                    continue

                wake_pre_roll.append(chunk)
                if len(wake_pre_roll) > max_wake_pre_roll:
                    wake_pre_roll.pop(0)

                kws_triggered_res = None
                kws_handoff_pre_roll: Optional[list[np.ndarray]] = None
                wake_starved = False
                recorded: list[np.ndarray] = []
                speech_elapsed = 0.0
                silence_elapsed = 0.0

                if self.kws.is_ready:
                    kws_res = self.kws.process_frame_detailed(chunk)
                    if kws_res.triggered:
                        kws_triggered_res = kws_res
                        kws_handoff_pre_roll = list(wake_pre_roll)
                        wake_pre_roll.clear()

                if kws_triggered_res is None:
                    if not self._is_speech_chunk(
                        chunk,
                        rms_threshold=wake_cfg.speech_threshold,
                        vad_threshold=conv_cfg.vad_threshold,
                        use_vad=True,
                    ):
                        idle_silence_chunks += 1
                        if idle_silence_chunks >= vad_reset_chunks:
                            self.vad.reset()
                            idle_silence_chunks = 0
                            last_idle_check_ts = time.monotonic()
                            self._maybe_unload_idle_stt()
                            self._maybe_unload_idle_tts()
                        continue

                    idle_silence_chunks = 0
                    if (
                        self._has_inflight_query()
                        and conv_cfg.continuous_mode
                        and self.modes.allow_follow_up
                        and not bool(getattr(self.playback, "is_playing", False))
                        and (self.kws.is_ready or conv_cfg.silence_duration >= 0.50)
                    ):
                        handoff_pre_roll = list(wake_pre_roll)
                        wake_pre_roll.clear()
                        inflight_silence = compute_inflight_silence_duration(
                            conv_cfg.silence_duration
                        )
                        audio = self._record_utterance(
                            wait_timeout=inflight_silence,
                            silence_duration=inflight_silence,
                            initial_chunks=handoff_pre_roll,
                            patient_mode=True,
                        )
                        if self._muted_event.is_set():
                            continue
                        if audio is None:
                            continue
                        if not self._check_owner_voiceprint(
                            audio, sr, context="inflight_continuation"
                        ):
                            continue
                        if self._muted_event.is_set():
                            continue
                        preview = self._last_stream_final
                        fin_ms = self._last_stream_finalize_ms or 0.0
                        self._hud(
                            "processing",
                            "Perla · Transcribing...",
                            preview or "Typing your prompt...",
                        )
                        stt_t0 = time.monotonic()
                        query = self._transcribe_utterance(
                            audio, sample_rate=sr, stream_final=preview
                        )
                        query_stt_ms = fin_ms + (time.monotonic() - stt_t0) * 1000.0
                        if self._muted_event.is_set():
                            continue
                        if not query:
                            self._restore_inflight_hud()
                            continue
                        if is_inflight_cancel_or_sleep(query):
                            self._abort_inflight_and_sleep()
                            continue
                        if is_self_echo(
                            query,
                            self._last_spoken_text,
                            time.monotonic() - self._last_spoken_at,
                        ):
                            self._restore_inflight_hud()
                            continue
                        w_matched, w_rem = match_wake_phrase(
                            query, phrase=wake_cfg.phrase, aliases=wake_cfg.aliases
                        )
                        if w_matched:
                            query = w_rem
                        if not query:
                            self._restore_inflight_hud()
                            continue
                        if is_inflight_cancel_or_sleep(query):
                            self._abort_inflight_and_sleep()
                            continue
                        if self._handle_quick_command(query):
                            continue
                        if not is_substantive_supersede(query):
                            logger.debug(
                                "Dropped non-substantive in-flight fragment: %r",
                                query,
                            )
                            self._restore_inflight_hud()
                            continue
                        self._dispatch_user_query(query, stt_ms=query_stt_ms)
                        continue

                    recorded = list(wake_pre_roll)
                    wake_pre_roll.clear()
                    speech_elapsed = len(recorded) * chunk_sec
                    silence_elapsed = 0.0
                    wake_wall_start = time.monotonic()
                    last_nxt_ts = wake_wall_start
                    while (
                        not self._stop_event.is_set()
                        and not self._muted_event.is_set()
                        and not self._ptt_event.is_set()
                        and not self._dictate_event.is_set()
                        and not self._is_speaking.is_set()
                        and speech_elapsed < 12.0
                    ):
                        nxt = self.capture.read_chunk()
                        if nxt is None:
                            now_w = time.monotonic()
                            if (now_w - last_nxt_ts) >= 2.5 or (now_w - wake_wall_start) >= 14.0:
                                logger.warning(
                                    "Capture starved in standby wake recording (no_chunk=%.2fs, wall=%.2fs); returning to standby",
                                    now_w - last_nxt_ts,
                                    now_w - wake_wall_start,
                                )
                                wake_starved = True
                                break
                            time.sleep(0.01)
                            continue
                        last_nxt_ts = time.monotonic()
                        recorded.append(nxt)
                        speech_elapsed += chunk_sec
                        # Keep feeding streaming KWS during speech capture so instant 80ms
                        # wake/sleep/stop triggers immediately without waiting for end-silence!
                        if self.kws.is_ready:
                            mid_kws = self.kws.process_frame_detailed(nxt)
                            if mid_kws.triggered:
                                kws_triggered_res = mid_kws
                                kws_handoff_pre_roll = recorded[-max_wake_pre_roll:]
                                break
                        if self._is_speech_chunk(
                            nxt,
                            rms_threshold=wake_cfg.speech_threshold,
                            vad_threshold=conv_cfg.vad_threshold,
                            use_vad=True,
                        ):
                            silence_elapsed = 0.0
                        else:
                            silence_elapsed += chunk_sec
                            if silence_elapsed >= wake_cfg.end_silence_seconds:
                                break

                    self.vad.reset()

                if kws_triggered_res is not None:
                    idle_silence_chunks = 0
                    self._consecutive_empty_follow_ups = 0
                    self._reset_turn_timing()
                    handoff_pre_roll = list(kws_handoff_pre_roll or [])
                    logger.info(
                        "Streaming KWS triggered (engine=%s, action=%s, keyword=%r, score=%.3f)",
                        self.kws.active_engine,
                        kws_triggered_res.action,
                        kws_triggered_res.keyword,
                        kws_triggered_res.score,
                    )
                    log_event(
                        "kws_wake",
                        engine=self.kws.active_engine,
                        action=kws_triggered_res.action,
                        keyword=kws_triggered_res.keyword,
                        score=round(kws_triggered_res.score, 3),
                    )
                    if kws_triggered_res.action in ("sleep", "stop"):
                        if handoff_pre_roll and self.voiceprint.enabled:
                            if not self._check_owner_voiceprint(
                                np.concatenate(handoff_pre_roll),
                                sr,
                                context=f"kws_{kws_triggered_res.action}",
                            ):
                                continue
                        if kws_triggered_res.action == "sleep":
                            self._abort_inflight_and_sleep()
                        else:
                            self.trigger_stop_now()
                            self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}"')
                        continue
                    self.pause_active_tour_for_doubt()
                    if not is_using_builtin_speakers():
                        self._play_wake_cue(blocking=False)
                        self.capture.drain()
                    self._hud("listening", "Perla · Listening...", "Bolna shuru karo...")
                    audio = self._record_utterance(
                        wait_timeout=conv_cfg.initial_timeout,
                        silence_duration=conv_cfg.silence_duration,
                        pre_roll_chunks=handoff_pre_roll,
                    )
                    if self._muted_event.is_set():
                        continue
                    if audio is None:
                        logger.warning("Dropped utterance (%s)", "kws_post_wake_no_speech")
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    if not self._check_owner_voiceprint(audio, sr, context="kws_wake"):
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    if self._muted_event.is_set():
                        continue
                    preview = self._last_stream_final
                    fin_ms = self._last_stream_finalize_ms or 0.0
                    self._hud("processing", "Perla · Transcribing...", preview or "Typing your prompt...")
                    stt_t0 = time.monotonic()
                    query = self._transcribe_utterance(audio, sample_rate=sr, stream_final=preview)
                    query_stt_ms = fin_ms + (time.monotonic() - stt_t0) * 1000.0
                    if self._muted_event.is_set():
                        continue
                    if not query:
                        if not self._muted_event.is_set():
                            self._hud("action", "Perla · Didn't catch that", "Dobara bol do...")
                        continue
                    # Strip leading wake phrase if rolling pre-roll included the tail of "Hey Perla"
                    w_matched, w_rem = match_wake_phrase(
                        query, phrase=wake_cfg.phrase, aliases=wake_cfg.aliases
                    )
                    if w_matched:
                        query = w_rem
                    if not query:
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    if self._handle_quick_command(query):
                        continue
                    self._dispatch_user_query(query, stt_ms=query_stt_ms)
                    continue

                if wake_starved:
                    if (
                        not self._muted_event.is_set()
                        and not self._stop_event.is_set()
                        and hasattr(self.capture, "is_stalled")
                        and self.capture.is_stalled(max_silence_seconds=2.0)
                    ):
                        if self._restart_capture_safely(reason="wake_record_stalled"):
                            last_capture_restart_ts = time.monotonic()
                    continue
                if (
                    self._stop_event.is_set()
                    or self._muted_event.is_set()
                    or self._ptt_event.is_set()
                    or self._dictate_event.is_set()
                    or self._is_speaking.is_set()
                ):
                    continue
                if (speech_elapsed - silence_elapsed) < wake_cfg.min_speech_seconds:
                    logger.warning(
                        "Dropped utterance (%s)",
                        f"wake_too_short speech_sec={max(0.0, speech_elapsed - silence_elapsed):.2f}",
                    )
                    continue

                audio = np.concatenate(recorded)
                if conv_cfg.vad_enabled and self.vad.is_loaded:
                    if not self.vad.has_speech(
                        audio, threshold=conv_cfg.vad_threshold, min_speech_ms=160, sample_rate=sr
                    ):
                        logger.warning(
                            "Dropped utterance (%s)",
                            f"wake_vad_rejected audio_sec={len(audio) / sr:.2f}",
                        )
                        continue

                if not self._check_owner_voiceprint(audio, sr, context="standby"):
                    continue

                stt_t0 = time.monotonic()
                text = self.stt.transcribe(audio, sample_rate=sr, fast_wake=True)
                wake_stt_ms = (time.monotonic() - stt_t0) * 1000.0
                if self._muted_event.is_set():
                    continue
                if not text:
                    logger.warning("Dropped utterance (%s)", f"wake_empty_stt stt_ms={int(wake_stt_ms)}")
                    if wake_stt_ms > 400:
                        self.capture.drain_keep_tail(4)
                    continue

                matched, remainder = match_wake_phrase(
                    text, phrase=wake_cfg.phrase, aliases=wake_cfg.aliases
                )
                if not matched:
                    if (
                        self._has_inflight_query()
                        and conv_cfg.continuous_mode
                        and self.modes.allow_follow_up
                        and not bool(getattr(self.playback, "is_playing", False))
                    ):
                        if is_inflight_cancel_or_sleep(text):
                            self._abort_inflight_and_sleep()
                            continue
                        if is_self_echo(
                            text,
                            self._last_spoken_text,
                            time.monotonic() - self._last_spoken_at,
                        ):
                            continue
                        if self._handle_quick_command(text):
                            continue
                        if not is_substantive_supersede(text):
                            logger.debug(
                                "Dropped non-substantive in-flight fragment: %r",
                                text,
                            )
                            continue
                        self._dispatch_user_query(text, stt_ms=wake_stt_ms)
                        continue
                    logger.warning(
                        "Dropped utterance (%s)",
                        f"wake_unmatched stt_ms={int(wake_stt_ms)} text={text!r}",
                    )
                    if wake_stt_ms > 400:
                        self.capture.drain_keep_tail(4)
                    continue

                if self.kws.is_ready:
                    logger.info(
                        "Hybrid wake fallback caught %r via STT (kws_engine=%s missed)",
                        wake_cfg.phrase,
                        self.kws.active_engine,
                    )
                    log_event(
                        "kws_speech_fallback_wake",
                        engine=self.kws.active_engine,
                        stt_ms=round(wake_stt_ms, 1),
                        one_breath=bool(remainder),
                    )
                    if hasattr(self.kws, "reset"):
                        self.kws.reset()

                if remainder:
                    self.pause_active_tour_for_doubt()
                    self._consecutive_empty_follow_ups = 0
                    self._reset_turn_timing()
                    # One-breath command: "Hey Perla, Chrome khol do"
                    if not is_using_builtin_speakers():
                        self._play_wake_cue(blocking=False)
                    if self._handle_quick_command(remainder):
                        continue
                    refined_remainder, extra_ms = self._resolve_one_breath_remainder(
                        audio, sample_rate=sr, fast_remainder=remainder
                    )
                    wake_stt_ms += extra_ms
                    if self._muted_event.is_set():
                        continue
                    if refined_remainder != remainder and self._handle_quick_command(refined_remainder):
                        continue
                    self._dispatch_user_query(refined_remainder, stt_ms=wake_stt_ms)
                else:
                    self.pause_active_tour_for_doubt()
                    self._consecutive_empty_follow_ups = 0
                    self._reset_turn_timing()
                    # On MacBook Speakers (no chime played), DO NOT drain capture buffer so words
                    # spoken right after "Hey Perla" during the ~180ms wake check are preserved!
                    if not is_using_builtin_speakers():
                        self._play_wake_cue(blocking=False)
                        self.capture.drain()
                    self._hud("listening", "Perla · Listening...", "Bolna shuru karo...")
                    audio = self._record_utterance(
                        wait_timeout=conv_cfg.initial_timeout,
                        silence_duration=conv_cfg.silence_duration,
                    )
                    if self._muted_event.is_set():
                        continue
                    if audio is None:
                        logger.warning("Dropped utterance (%s)", "post_wake_no_speech_recorded")
                        self._hud("idle", "Perla · Ready", f'Say "{wake_cfg.phrase.title()}" · ⌥Space talk')
                        continue
                    preview = self._last_stream_final
                    fin_ms = self._last_stream_finalize_ms or 0.0
                    self._hud("processing", "Perla · Transcribing...", preview or "Typing your prompt...")
                    stt_t0 = time.monotonic()
                    query = self._transcribe_utterance(audio, sample_rate=sr, stream_final=preview)
                    query_stt_ms = fin_ms + (time.monotonic() - stt_t0) * 1000.0
                    if self._muted_event.is_set():
                        continue
                    if not query:
                        logger.warning(
                            "Dropped utterance (%s)",
                            f"post_wake_empty_stt stt_ms={int(query_stt_ms)} audio_sec={len(audio) / sr:.2f}",
                        )
                        if not self._muted_event.is_set():
                            self._hud("action", "Perla · Didn't catch that", "Dobara bol do...")
                        continue
                    if self._handle_quick_command(query):
                        continue
                    self._dispatch_user_query(query, stt_ms=query_stt_ms)
            except Exception as exc:
                logger.exception("Voice worker recovered from error: %s", exc)
                self.vad.reset()
                wake_pre_roll.clear()
                if not self._muted_event.is_set() and not self._stop_event.is_set():
                    self._hud("idle", "Perla · Ready", f'Say "{self.config.wake.phrase.title()}" · ⌥Space talk')
                time.sleep(0.2)

    def _register_worker_thread(self, thread: threading.Thread) -> threading.Thread:
        """Track daemon worker threads so `_cleanup_runtime()` joins them before `Py_FinalizeEx`."""
        with self._worker_threads_lock:
            self._worker_threads = [t for t in self._worker_threads if t.is_alive()]
            self._worker_threads.append(thread)
        return thread

    def _start_voice_stack(self) -> None:
        """Load MLX Whisper, Silero VAD, TTS, CoreAudio mic, HUD, and worker threads AFTER pty.fork()."""
        if self._stop_event.is_set():
            return
        try:
            init_logging(self.config.logging)
            if self.log_maintainer is not None:
                self.log_maintainer.start()
            log_event(
                "startup",
                backend=self.backend,
                mode="headless" if self.headless else ("standalone" if self.is_standalone else "pty"),
                headless=self.headless,
                tts_engine=self.config.tts.engine,
                stt_engine=self.config.stt.engine,
            )

            self.hud.start()
            self.hud.update(
                state="processing",
                title="Perla · Starting...",
                subtitle="Loading Whisper + Silero VAD...",
                backend=self.backend,
                voice=self.config.tts.edge_voice,
                dry_run=self.commands.safety.dry_run,
                mode=self.modes.name,
            )

            self._prepare_kws_and_wake_model()
            self.stt.load()
            if self.config.conversation.vad_enabled:
                self.vad.load()
            if self.tts is not None:
                try:
                    if not isinstance(self.tts, ChatterboxTTSEngine):
                        self.tts.load()
                    self._warm_backchannels_async()
                except Exception as e:
                    logger.warning("TTS init failed (%s), using macOS voice", e)
                    log_event("tts_init_error", level="WARNING", error=str(e))
                    self.tts = None

            if self._stop_event.is_set():
                return

            restored_timers = self.notes_timers.restore_pending()
            if restored_timers > 0:
                logger.info("Restored %d pending alarm(s)/timer(s) from disk", restored_timers)

            if self.config.proactive.enabled:
                self.proactive.start()
            if self.rag_watcher is not None:
                self.rag_watcher.start()
            clip_thread = self.clipboard_memory.start()
            if clip_thread is not None:
                self._register_worker_thread(clip_thread)

            if self._stop_event.is_set():
                return

            # Start transcript watcher BEFORE telegram_bridge so incoming remote Telegram
            # queries can never race ahead of agy transcript discovery/tailing.
            self._register_worker_thread(
                threading.Thread(target=self._transcript_watcher, name="perla-watch", daemon=True)
            ).start()

            if self._stop_event.is_set():
                return

            if self.telegram_bridge is not None:
                self.telegram_bridge.start()
            if self.dashboard is not None:
                try:
                    self.dashboard.start(background=True)
                except OSError as exc:
                    logger.warning("Local dashboard failed to bind 127.0.0.1:%s (%s)", self.config.dashboard.port, exc)

            if self._stop_event.is_set():
                return

            self.capture.start()

            threads = [
                threading.Thread(target=self._speaker_worker, name="perla-tts", daemon=True),
                threading.Thread(target=self._voice_worker, name="perla-voice", daemon=True),
                threading.Thread(target=self._config_watcher, name="perla-config", daemon=True),
            ]
            for t in threads:
                if self._stop_event.is_set():
                    return
                self._register_worker_thread(t).start()
        except Exception as e:
            logger.warning("Perla voice stack startup failed: %s", e)
            log_event("startup_error", level="ERROR", backend=self.backend, error=str(e))

    def _cleanup_runtime(self) -> None:
        """Cleanly shut down and join all background workers before Python finalizes C extensions."""
        self._stop_event.set()
        self._barge_in_event.set()
        self._brain_cancel_event.set()
        self.stop_active_tour()
        self.stop_low_token_screen_watcher()
        self._cancel_backchannel()
        self._cancel_hud_reset_timer()
        if hasattr(self, "worker_pool") and self.worker_pool is not None:
            try:
                self.worker_pool.shutdown(timeout=2.0)
            except Exception:
                pass
        if hasattr(self, "browser_gate") and hasattr(self.browser_gate, "cancel_pending"):
            try:
                self.browser_gate.cancel_pending()
            except Exception:
                pass
        self.proactive.stop()
        if hasattr(self, "clipboard_memory") and self.clipboard_memory is not None:
            try:
                self.clipboard_memory.stop(timeout=2.0)
            except Exception:
                pass
        if hasattr(self, "dictation") and self.dictation is not None:
            try:
                self.dictation.close()
            except Exception:
                pass
        if self.rag_watcher is not None:
            self.rag_watcher.stop(timeout=2.0)
        with self._rag_sync_lock:
            rag_sync_t = self._rag_sync_thread
        if rag_sync_t is not None and rag_sync_t.is_alive():
            rag_sync_t.join(timeout=1.5)
        self.session_watcher.stop(timeout=2.0)
        if self.telegram_bridge is not None:
            self.telegram_bridge.stop()
        if self.dashboard is not None:
            self.dashboard.stop()
        self.meetings.shutdown()
        if self.brain is not None and hasattr(self.brain, "close"):
            try:
                self.brain.close()
            except Exception:
                pass
        fast_brain = getattr(self, "_fast_voice_brain", None)
        self._fast_voice_brain = None
        if fast_brain is not None and hasattr(fast_brain, "close"):
            try:
                fast_brain.close()
            except Exception:
                pass
        study_brain = getattr(self, "_study_voice_brain", None)
        self._study_voice_brain = None
        self._study_voice_session_id = None
        if (
            study_brain is not None
            and study_brain is not fast_brain
            and hasattr(study_brain, "close")
        ):
            try:
                study_brain.close()
            except Exception:
                pass
        self.notes_timers.shutdown()
        self.capture.stop()
        self.playback.stop()
        MacOSFallbackTTS.stop()
        with self._tts_lock:
            tts_engine = self.tts
            offline_tts = self._offline_tts
            self._offline_tts = None
            edge_fb_tts = self._edge_fallback_tts
            self._edge_fallback_tts = None
        if tts_engine is not None and hasattr(tts_engine, "close"):
            try:
                tts_engine.close()
            except Exception:
                pass
        if offline_tts is not None and offline_tts is not tts_engine:
            try:
                offline_tts.close()
            except Exception:
                pass
        if edge_fb_tts is not None and edge_fb_tts is not tts_engine and hasattr(edge_fb_tts, "close"):
            try:
                edge_fb_tts.close()
            except Exception:
                pass
        self.hud.stop()

        # Join worker threads BEFORE returning to Py_FinalizeEx / sounddevice Pa_Terminate()
        # so no background thread can invoke PortAudio/cffi after C library teardown (SIGSEGV).
        # Drain in up to 3 bounded passes so workers spawned mid-teardown are also joined.
        cur = threading.current_thread()
        for _ in range(3):
            with self._worker_threads_lock:
                workers = [t for t in self._worker_threads if t is not cur]
                self._worker_threads.clear()
            live_workers = [t for t in workers if t.is_alive()]
            if not live_workers:
                break
            for t in live_workers:
                if t is not cur and t.is_alive():
                    t.join(timeout=1.5)

        # Final post-join audio teardown: guarantees no worker thread reopened PortAudio
        # between the initial stop() and worker exit before Py_FinalizeEx / Pa_Terminate().
        try:
            self.capture.stop()
        except Exception:
            pass
        try:
            self.playback.stop()
        except Exception:
            pass
        MacOSFallbackTTS.stop()
        stt = getattr(self, "stt", None)
        if stt is not None and hasattr(stt, "unload_models"):
            try:
                stt.unload_models()
            except Exception:
                pass

        if self.log_maintainer is not None:
            self.log_maintainer.stop()
        shutdown_logging()

    def _run_standalone(self) -> int:
        """Run Perla's built-in Standalone Streaming Brain or Headless Menu-Bar/Tray mode."""
        providers = self.brain.get_provider_chain(provider_override=self.backend) if self.brain else []
        chain_desc = ", ".join(f"{p.name} ({p.model})" for p in providers) if providers else "none configured"

        if not self.headless:
            with self._stdout_lock:
                sys.stdout.write(
                    f"\nPerla Live · Standalone Streaming Brain (backend={self.backend})\n"
                    f"Status    : {STARTUP_READY_MESSAGE}!\n"
                    f"Providers : {chain_desc}\n"
                    f'Voice     : Say "{self.config.wake.phrase.title()}" or press ⌥Space (type below anytime; "exit" or Ctrl+C to quit)\n'
                    f"Logs      : {Path(self.config.logging.dir).expanduser()} (auto-cleaned every {self.config.logging.cleanup_interval_minutes}m)\n\n"
                )
                sys.stdout.flush()

        prev_sigterm = None
        if self.headless and hasattr(signal, "SIGTERM"):
            try:
                prev_sigterm = signal.signal(signal.SIGTERM, lambda _s, _f: self._stop_event.set())
            except Exception:
                prev_sigterm = None

        self._register_worker_thread(
            threading.Thread(
                target=self._start_voice_stack,
                name="perla-startup",
                daemon=True,
            )
        ).start()

        try:
            if not self.headless and sys.stdin.isatty():
                prompt_shown = False
                while not self._stop_event.is_set():
                    if not prompt_shown:
                        with self._stdout_lock:
                            sys.stdout.write("You> ")
                            sys.stdout.flush()
                        prompt_shown = True
                    if sys.platform != "win32":
                        try:
                            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
                        except (OSError, ValueError):
                            break
                        if not ready:
                            continue
                        line = sys.stdin.readline()
                        if line == "":
                            break
                    else:
                        try:
                            import msvcrt as _msvcrt

                            if not _msvcrt.kbhit():
                                self._stop_event.wait(timeout=0.1)
                                continue
                        except Exception:
                            pass
                        try:
                            line = sys.stdin.readline()
                            if line == "":
                                break
                        except EOFError:
                            break
                    prompt_shown = False
                    if self._stop_event.is_set():
                        break
                    cleaned = (line or "").strip()
                    if not cleaned:
                        continue
                    if cleaned.lower() in ("exit", "quit", "/exit", "/quit"):
                        break
                    if self._handle_quick_command(cleaned):
                        continue
                    self._dispatch_user_query(cleaned)
            else:
                while not self._stop_event.is_set():
                    self._stop_event.wait(timeout=0.25)
        except KeyboardInterrupt:
            pass
        finally:
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except Exception:
                    pass
            self._cleanup_runtime()
        return 0

    def _run_windows_pty(self, cmd: list[str]) -> int:
        """Run interactive `agy`/`claude` inside Windows ConPTY (`pywinpty`) with live voice I/O."""
        try:
            import winpty
        except ImportError:
            sys.stderr.write(
                "ERROR: pywinpty is required on Windows for live PTY mode. "
                "Install with: uv pip install pywinpty\n"
            )
            return 1

        rows, cols = _get_tty_winsize()
        self._started_epoch = time.time()
        if self.backend == "claude":
            self._claude_preexisting_files = snapshot_claude_session_files()
        try:
            proc = winpty.PtyProcess.spawn(cmd, dimensions=(rows, cols))
        except TypeError:
            proc = winpty.PtyProcess.spawn(cmd)

        self._win_pty = proc
        self._register_worker_thread(
            threading.Thread(
                target=self._start_voice_stack,
                name="perla-startup",
                daemon=True,
            )
        ).start()

        def _read_pty_output() -> None:
            while not self._stop_event.is_set():
                try:
                    data = proc.read(4096)
                except EOFError:
                    break
                except Exception:
                    if not proc.isalive():
                        break
                    time.sleep(0.01)
                    continue
                if not data:
                    if not proc.isalive():
                        break
                    continue
                try:
                    if isinstance(data, bytes):
                        sys.stdout.buffer.write(data)
                        sys.stdout.buffer.flush()
                    else:
                        sys.stdout.write(data)
                        sys.stdout.flush()
                except Exception:
                    break

        reader = threading.Thread(target=_read_pty_output, name="perla-winpty-out", daemon=True)
        reader.start()

        special_keys = {
            "H": "\x1b[A",  # Up
            "P": "\x1b[B",  # Down
            "M": "\x1b[C",  # Right
            "K": "\x1b[D",  # Left
            "G": "\x1b[H",  # Home
            "O": "\x1b[F",  # End
            "S": "\x1b[3~",  # Delete
        }

        exit_code = 0
        try:
            is_tty = sys.stdin.isatty()
            msvcrt_mod: Any = None
            if is_tty:
                try:
                    import msvcrt as msvcrt_mod
                except ImportError:
                    msvcrt_mod = None

            while proc.isalive() and not self._stop_event.is_set():
                if msvcrt_mod is not None and msvcrt_mod.kbhit():
                    ch = msvcrt_mod.getwch()
                    if ch in ("\x00", "\xe0"):
                        code = msvcrt_mod.getwch()
                        seq = special_keys.get(code, "")
                        if seq:
                            with self._write_lock:
                                proc.write(seq)
                    else:
                        with self._write_lock:
                            proc.write(ch)
                else:
                    time.sleep(0.01)
        except KeyboardInterrupt:
            pass
        finally:
            self._stop_event.set()
            try:
                if proc.isalive():
                    proc.terminate()
            except Exception:
                pass
            try:
                proc.close()
            except Exception:
                pass
            self._win_pty = None
            raw_exit = getattr(proc, "exitstatus", None)
            exit_code = int(raw_exit) if isinstance(raw_exit, int) else 0
            self._cleanup_runtime()

        return exit_code

    def run(self) -> int:
        """Run Standalone Streaming Brain OR fork real interactive `agy`/`claude` in PTY."""
        if self.is_standalone:
            return self._run_standalone()

        cmd = _build_interactive_cmd(self.config, self.backend)

        if sys.platform == "win32":
            return self._run_windows_pty(cmd)

        # Fork BEFORE initializing CoreAudio, Metal/MLX, ONNX, or threads!
        # This prevents macOS AUHAL err='-50' and multiprocessing leaked-semaphore warnings.
        self._started_epoch = time.time()
        if self.backend == "claude":
            self._claude_preexisting_files = snapshot_claude_session_files()
        pid, master_fd = pty.fork()
        if pid == 0:
            os.execvp(cmd[0], cmd)

        # Redirect parent's C-level stderr (fd 2) to a log file so PortAudio/CoreAudio/MLX
        # C warnings can never corrupt the interactive child TUI rendered on stdout.
        try:
            log_dir = Path.home() / ".cache" / "perla"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_fd = os.open(
                str(log_dir / "perla-live.log"),
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o644,
            )
            os.dup2(log_fd, 2)
            os.close(log_fd)
        except OSError:
            pass

        self._child_pid = pid
        self._master_fd = master_fd
        rows, cols = _get_tty_winsize()
        _set_pty_winsize(master_fd, rows, cols)

        # Start voice stack in background so interactive TUI renders immediately
        self._register_worker_thread(
            threading.Thread(
                target=self._start_voice_stack,
                name="perla-startup",
                daemon=True,
            )
        ).start()

        # Forward terminal resize (SIGWINCH) so TUI layout stays crisp
        def _on_winch(signum, frame):
            r, c = _get_tty_winsize()
            _set_pty_winsize(master_fd, r, c)

        signal.signal(signal.SIGWINCH, _on_winch)

        stdin_fd = sys.stdin.fileno()
        stdout_fd = sys.stdout.fileno()
        is_tty = sys.stdin.isatty()
        old_termios = termios.tcgetattr(stdin_fd) if is_tty else None

        exit_code = 0
        try:
            if is_tty:
                tty.setraw(stdin_fd)

            while not self._stop_event.is_set():
                watch_fds = [master_fd]
                if is_tty:
                    watch_fds.append(stdin_fd)
                try:
                    ready, _, _ = select.select(watch_fds, [], [], 0.1)
                except InterruptedError:
                    continue

                if master_fd in ready:
                    try:
                        data = os.read(master_fd, 4096)
                    except OSError:
                        break
                    if not data:
                        break
                    os.write(stdout_fd, data)

                if is_tty and stdin_fd in ready:
                    try:
                        user_bytes = os.read(stdin_fd, 1024)
                    except OSError:
                        break
                    if not user_bytes:
                        break
                    with self._write_lock:
                        os.write(master_fd, user_bytes)
        finally:
            if old_termios is not None:
                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_termios)
            quit_requested = self._stop_event.is_set()
            self._stop_event.set()
            self._master_fd = None
            self._child_pid = None
            try:
                os.close(master_fd)
            except OSError:
                pass
            if quit_requested:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except OSError:
                    pass
            try:
                deadline = time.monotonic() + 1.5
                while True:
                    waited_pid, status = os.waitpid(pid, os.WNOHANG)
                    if waited_pid == pid:
                        exit_code = os.waitstatus_to_exitcode(status)
                        break
                    if time.monotonic() >= deadline:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except OSError:
                            pass
                        _, status = os.waitpid(pid, 0)
                        exit_code = os.waitstatus_to_exitcode(status)
                        break
                    time.sleep(0.02)
            except ChildProcessError:
                pass
            self._cleanup_runtime()

        return exit_code


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "perla-live — Hands-free 'Hey Perla' voice + HUD wrapping interactive agy/claude PTY "
            "or running the built-in Standalone Streaming Brain (auto/groq/gemini/nvidia/ollama/apple-fm)"
        ),
        prog="perla-live",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (auto-resolved if omitted)",
    )
    parser.add_argument(
        "--backend",
        "-b",
        default=None,
        help=(
            "Backend to use: PTY CLI ('agy', 'claude') or Standalone Streaming Brain "
            "('auto', 'groq', 'gemini', 'nvidia', 'ollama', 'openai-compat', 'apple-fm'; default from config.yaml: agy)"
        ),
    )
    parser.add_argument(
        "--position",
        choices=["top-right", "right-center", "bottom-right", "top-left", "left-center", "bottom-left"],
        default=None,
        help="Floating HUD position",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Disable floating HUD",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless menu-bar / tray voice assistant without attaching an interactive terminal PTY",
    )
    parser.add_argument(
        "--telegram-bridge",
        dest="telegram_bridge",
        action="store_true",
        default=None,
        help="Enable zero-port single-user Telegram phone bridge (requires TELEGRAM_BOT_TOKEN & TELEGRAM_ALLOWED_CHAT_ID in env or ~/.perla/secrets.env)",
    )
    parser.add_argument(
        "--no-telegram-bridge",
        dest="telegram_bridge",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable Telegram phone bridge for this run even if enabled in config.yaml",
    )
    parser.add_argument(
        "--dashboard",
        dest="dashboard",
        action="store_true",
        default=None,
        help="Enable the zero-dependency localhost Visual Control Center on 127.0.0.1:7788 (enabled by default)",
    )
    parser.add_argument(
        "--no-dashboard",
        dest="dashboard",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable the localhost Visual Control Center for this run",
    )
    return parser


def apply_cli_overrides(config: PerlaConfig, args: argparse.Namespace) -> PerlaConfig:
    """Apply CLI flag overrides from `perla-live` onto a loaded `PerlaConfig`."""
    if args.position:
        config.ui.position = args.position
    if args.no_ui:
        config.ui.enabled = False
    if args.telegram_bridge is not None:
        config.bridge.telegram.enabled = bool(args.telegram_bridge)
    if args.dashboard is not None:
        config.dashboard.enabled = bool(args.dashboard)
    return config


def auto_enable_configured_telegram(
    config: PerlaConfig,
    args: argparse.Namespace,
    *,
    credentials_fn: Callable[..., tuple[str, str]] = resolve_telegram_credentials,
) -> PerlaConfig:
    """Auto-enable Telegram bridge on plain `perla-live` launch when credentials exist.

    Respects `--no-telegram-bridge` (`args.telegram_bridge is False`) strictly, and leaves
    explicit `--telegram-bridge` or already-enabled config untouched.
    """
    if getattr(args, "telegram_bridge", None) is not None or config.bridge.telegram.enabled:
        return config
    try:
        sig = inspect.signature(credentials_fn)
        accepts_secrets_path = "secrets_path" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_secrets_path:
            bot_token, allowed_chat_id = credentials_fn(
                secrets_path=config.brain.secrets_file
            )
        else:
            bot_token, allowed_chat_id = credentials_fn()
    except Exception as exc:
        logger.debug("Skipping Telegram credential auto-detect: %s", exc)
        return config
    if str(bot_token or "").strip() and str(allowed_chat_id or "").strip():
        config.bridge.telegram.enabled = True
        logger.info(
            "Auto-enabled Telegram bridge from configured credentials "
            "(pass --no-telegram-bridge to disable for this run)."
        )
    return config


def main() -> None:
    args = _build_arg_parser().parse_args()

    logging.basicConfig(level=logging.WARNING)
    config_path = (
        Path(args.config).expanduser() if args.config else resolve_default_config_path()
    )
    base_dir = resolve_base_dir(config_path)
    _load_voice_overrides_from_secrets_env()
    config = apply_cli_overrides(load_config(str(config_path)), args)
    config = auto_enable_configured_telegram(config, args)

    backend = resolve_launch_backend(args.backend, config, headless=bool(args.headless))
    app = PerlaLivePTY(
        config,
        base_dir,
        backend=backend,
        config_path=config_path,
        headless=bool(args.headless),
    )
    sys.exit(app.run())


if __name__ == "__main__":
    main()
