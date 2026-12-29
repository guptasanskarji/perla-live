"""Zero-Key Fast Streaming Front-Brain backed by persistent `agy --input-format stream-json`.

Routes ~80-90% of conversational voice turns away from heavy non-streaming `agy` coding sessions
onto a warm, persistent `agy --input-format stream-json --output-format stream-json` worker
(default model `gemini-4-carbon-low`), streaming `step_update` `text_delta` tokens directly
through `ClauseSplitter` for immediate clause-by-clause TTS playback.

Also provides:
- `classify_voice_turn_route`: crisp 3-lane voice intent classifier (`guided_teach`,
  `deep_coding`, `fast_voice`).
- `FastAgyVoiceBrain.generate_structured_json`: zero-key structured JSON generator reusable by
  planners such as `UniversalLessonPlanner`.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Union

from perla.brain.clause_splitter import ClauseSplitter

logger = logging.getLogger(__name__)

VoiceTurnRoute = Literal["guided_teach", "deep_coding", "fast_voice"]

DEFAULT_FAST_MODEL = "gemini-4-carbon-low"
DEFAULT_TURN_TIMEOUT_S = 35.0
DEFAULT_INIT_TIMEOUT_S = 18.0
DEFAULT_JSON_TIMEOUT_S = 20.0

FAST_VOICE_SYSTEM_HINT = (
    "[Perla Fast Voice Mode — CRITICAL INSTRUCTIONS]\n"
    "You are Perla, a warm, sharp, friendly female AI voice companion speaking live in natural "
    "Roman Hinglish (English + conversational Hindi written ONLY in Latin/Roman script; NEVER use "
    "Devanagari script). Keep answers crisp and directly speakable: 2 to 4 short sentences max. "
    "Use ZERO markdown code fences, ZERO bullet walls, ZERO tables, ZERO headings, and ZERO "
    "preamble. Do NOT call filesystem, shell, browser, or MCP tools — answer directly from "
    "knowledge as natural spoken conversation."
)

FAST_VOICE_BRIEF_HINT = (
    "[Perla Brief Voice Mode — CRITICAL INSTRUCTIONS]\n"
    "You are Perla, a warm female AI voice companion speaking live in natural Roman Hinglish "
    "(Latin script ONLY, zero Devanagari). Reply in 1 to 2 ultra-crisp spoken sentences. "
    "ZERO markdown, ZERO bullets, ZERO code fences, ZERO tool calls."
)

FAST_VOICE_STUDY_HINT = (
    "[Perla Study Mentor Voice Mode — CRITICAL INSTRUCTIONS]\n"
    "You are Perla, a warm, encouraging Senior SWE female voice mentor speaking live in natural "
    "Roman Hinglish (Latin script ONLY, zero Devanagari). Explain concepts clearly with a crisp "
    "intuition, a quick real-world analogy or memory hook, and conversational pacing suitable for "
    "voice playback. Use ZERO markdown code fences, ZERO bullet walls, ZERO tables, and ZERO tool "
    "calls."
)

# ---------------------------------------------------------------------------
# Voice Turn Intent Classifier
# ---------------------------------------------------------------------------

# Tier 1: Unambiguous visual / on-screen pointer / guided walkthrough requests
_GUIDED_TEACH_STRONG_RE = re.compile(
    r"(?:"
    r"\b(?:pointer|cursor|arrow|mouse)\s+(?:se|ke\s+saath|use\s+karke|dikha(?:\s*ke|\s*kar)?)\b|"
    r"\bguided\s+tour\b|"
    r"\bvisual\s+(?:tour|walkthrough|guide)\b|"
    r"\b(?:on\s+(?:my\s+|the\s+)?screen|screen\s+(?:pe|par|mein|me))\b.{0,45}\b(?:teach|show|guide|walk\s+me\s+through|sikha(?:o|na|do)?|samjha(?:o|na|do)?|dikha(?:o|ke|kar)?|bata(?:o|na|do)?)\b|"
    r"\b(?:teach|show|guide|walk\s+me\s+through|sikha(?:o|na|do)?|samjha(?:o|na|do)?|dikha(?:o|ke|kar)?)\b.{0,45}\b(?:on\s+(?:my\s+|the\s+)?screen|screen\s+(?:pe|par|mein|me))\b|"
    r"\bdikha\s*(?:ke|kar)\s+(?:sikha(?:o|na|do)?|samjha(?:o|na|do)?|bata(?:o|na|do)?)\b|"
    r"\b(?:show\s+me\s+where\s+to\s+click|where\s+(?:do\s+i|to)\s+click|kahan\s+click\s+kar(?:u|un|na|ein|en|o)?)\b|"
    r"\b(?:walk\s+me\s+through|guide\s+me\s+(?:through|on))\s+(?:this|the)\s+(?:page|site|website|app|screen|tab|dashboard|ui|form)\b|"
    r"\bhighlight\s+kar(?:ke|ke\s+dikhao|o)?\b"
    r")",
    re.IGNORECASE,
)

# Tier 2: On-screen page/site/app target + UI how-to/teaching cue
_GUIDED_SURFACE_RE = re.compile(
    r"(?:"
    r"\b(?:is|iss|this|current)\s+(?:page|site|website|app|screen|tab|window|form|dashboard)\s*(?:pe|par|mein|me|on)?\b|"
    r"\b(?:yahan|idhar)\s+(?:pe|par)\b|"
    r"\b(?:website|site|webpage|app)\s+(?:pe|par|mein|me)\b|"
    r"\b(?:whatsapp|youtube|gmail|instagram|linkedin|notion|slack|figma|screener|zerodha|"
    r"groww|kite|chrome|safari|arc|finder|system\s+settings|settings|github|twitter|x\.com|"
    r"canva|jira|linear|trello|excel|google\s+sheets|google\s+docs|calendar|zoom|meet|"
    r"telegram|discord|spotify|amazon|flipkart)\s+(?:pe|par|mein|me)\b"
    r")",
    re.IGNORECASE,
)

_GUIDED_HOWTO_RE = re.compile(
    r"(?:"
    r"\bkaise\s+(?:laga(?:ye|yein|yen|u|un|o|te|na)|kar(?:e|ein|en|u|un|o|te|na)|"
    r"bana(?:ye|yein|yen|u|un|o|te|na)|bhej(?:e|ein|en|u|un|o|te|na)|"
    r"set\s+kar(?:e|ein|en|u|un|o|na)?|khol(?:e|ein|en|u|un|o|na)|"
    r"chala(?:ye|yein|yen|u|un|o|te|na)|use\s+kar(?:e|ein|en|u|un|o|na)?|"
    r"add\s+kar(?:e|ein|en|u|un|o|na)?|enable\s+kar(?:e|ein|en|u|un|o|na)?|"
    r"export\s+kar(?:e|ein|en|u|un|o|na)?|download\s+kar(?:e|ein|en|u|un|o|na)?|"
    r"upload\s+kar(?:e|ein|en|u|un|o|na)?|post\s+kar(?:e|ein|en|u|un|o|na)?|"
    r"share\s+kar(?:e|ein|en|u|un|o|na)?|change\s+kar(?:e|ein|en|u|un|o|na)?|"
    r"dekh(?:e|ein|en|u|un|o|te|na))\b|"
    r"\b(?:sikha(?:o|na|do)?|teach\s+me|guide\s+(?:me|karo)|walk\s+me\s+through)\b|"
    r"\b(?:kahan\s+(?:hai|milta|milega|hota|se)|where\s+is\s+(?:the\s+)?(?:button|option|setting|menu|tab))\b|"
    r"\bhow\s+(?:do\s+i|to)\b"
    r")",
    re.IGNORECASE,
)

_GUI_ACTIVE_APP_RE = re.compile(
    r"\b(?:chrome|safari|arc|firefox|brave|edge|whatsapp|slack|notion|figma|finder|"
    r"system\s+settings|mail|calendar|notes|excel|numbers|pages|zoom|discord|telegram)\b",
    re.IGNORECASE,
)

# Deep Coding / Workspace / Tools / MCP / Pinned Sessions
_DEEP_PINNED_SESSION_RE = re.compile(
    r"(?:"
    r"\b(?:daily\s+tracker|master(?:\s+session)?|study\s+session|work\s+session|"
    r"coding\s+session|pinned\s+session)\s*(?:mein|me|pe|par|ko)?\s*"
    r"(?:dekho|dekh|check|jao|switch|kholo|open|padho|batao|sync|update|add|likho|notes)\b|"
    r"\b(?:switch|change|open|inspect|resume)\s+(?:to\s+)?(?:the\s+)?(?:daily\s+tracker|master|study|pinned)\s+session\b|"
    r"\bsession\s+(?:switch|change)\s+kar(?:o|do)?\b|"
    r"\b(?:daily\s+tracker|master)\s+(?:mein|me)\s+(?:dekho|check|kya)\b"
    r")",
    re.IGNORECASE,
)

_DEEP_MCP_WORKSPACE_RE = re.compile(
    r"(?:"
    r"\b(?:gmail|email|emails|mail|inbox)\b.{0,30}\b(?:check|read|search|find|send|draft|reply|unread|dekho|dekh|padho|bhejo|dhoondo|aaya|aaye)\b|"
    r"\b(?:check|read|search|open|dekho|padho)\b.{0,25}\b(?:my\s+|mere\s+|meri\s+)?(?:gmail|emails?|inbox|google\s+drive|drive|google\s+calendar|calendar)\b|"
    r"\b(?:google\s+drive|drive)\b.{0,30}\b(?:file|doc|folder|resume|sheet|search|find|check|upload|dekho|dhoondo|nikalo)\b|"
    r"\b(?:google\s+calendar|calendar)\b.{0,30}\b(?:meeting|meetings|event|events|schedule|slot|check|add|create|book|batao|dekho|kya\s+hai)\b|"
    r"\b(?:mcp|mcp\s+tool|mcp\s+server)\b"
    r")",
    re.IGNORECASE,
)

_DEEP_DEV_COMMANDS_RE = re.compile(
    r"(?:"
    r"\b(?:pytest|unittest|jest|vitest|ruff|flake8|mypy|eslint|tsc|swiftc|xcodebuild|cargo|gradle|maven)\b|"
    r"\b(?:git\s+(?:status|diff|log|commit|push|pull|checkout|branch|merge|rebase|stash|blame|reset))\b|"
    r"\b(?:npm|pnpm|yarn|bun|pip|uv|poetry|docker(?:\s+compose)?|kubectl|terraform|helm|brew|systemctl|tmux|ssh|make)\s+"
    r"(?:run|test|build|install|uninstall|upgrade|update|dev|start|stop|restart|up|down|lint|check|deploy|apply|plan|destroy|exec|ps|ls|list|get|describe|logs|status|images|inspect|attach|detach|kill|rm|pull|push|into)\b|"
    r"\b(?:run|chalao|execute|chala\s+do)\s+(?:the\s+)?(?:tests?|test\s+suite|build|linter|migrations?|script)\b|"
    r"\b(?:deploy|build|compile)\s+(?:karo|kar\s+do|to\s+(?:prod|production|staging)|the\s+(?:app|binary|hud|project|package))\b"
    r")",
    re.IGNORECASE,
)

_DEEP_DEVOPS_SYSOPS_NOUN_RE = re.compile(
    r"\b(?:docker|containers?|kubectl|kubernetes|k8s|terraform|helm|brew|ssh|systemctl|tmux|process(?:es)?|ports?)\b",
    re.IGNORECASE,
)

_DEEP_DEVOPS_SYSOPS_ACTION_RE = re.compile(
    r"\b(?:list|show|check|get|ps|ls|kill|stop|start|restart|run|exec|logs|inspect|status|"
    r"plan|apply|destroy|install|upgrade|uninstall|remove|delete|prune|open|close|listen|listening|"
    r"running|active|attach|detach|connect|forward|expose|scan|find|debug|fix|"
    r"dekho|dikhao|chalao|band|kholo|roko|hatao|hatado|maro)\b",
    re.IGNORECASE,
)

_DEEP_CODE_EDIT_OR_RESEARCH_RE = re.compile(
    r"(?:"
    r"\b(?:edit|modify|update|refactor|patch|rewrite|delete|remove|create|add|write|implement|fix|debug)\s+"
    r"(?:the\s+|this\s+|a\s+|new\s+)?(?:file|files|code|bug|bugs|issue|pr|pull\s+request|function|class|module|endpoint|test|tests|config|script|component|repo|repository)\b|"
    r"\b(?:file|files|code|bug|bugs|test|tests|patch|pr|feature|module|script|config)\s+"
    r"(?:mein|me|ko|pe|par)?\s*(?:edit|refactor|fix|debug|update|delete|banao|bana\s+do|likho|likh\s+do|theek\s+karo|badlo|review\s+karo)\b|"
    r"\b(?:nayi|naya|new)\s+file\s+(?:banao|create|likho)\b|"
    r"\b(?:artifact|implementation\s+plan|design\s+doc|migration\s+plan)\s+(?:banao|bana\s+do|create|likho|write|update)\b|"
    r"\b(?:create|write|generate|make)\s+(?:an?\s+)?(?:artifact|implementation\s+plan|pr|pull\s+request)\b|"
    r"\b(?:codebase|repo|repository|workspace|project)\b.{0,35}\b(?:search|grep|scan|audit|inspect|explore|refactor|plan|dhoondo|dekho|check|architecture\s+audit)\b|"
    r"\b(?:multi[- ]?file|cross[- ]?file|entire\s+repo|pure\s+repo|pure\s+codebase)\b|"
    r"\b(?:pr|pull\s+request|code)\s+review\s+(?:karo|kar\s+do|do)\b"
    r")",
    re.IGNORECASE,
)

_FILE_PATH_OR_EXT_RE = re.compile(
    r"(?:"
    r"(?:^|[\s'\"(])(?:[\w.-]+/)+[\w.-]+\.(?:py|ts|tsx|js|jsx|swift|go|rs|java|kt|rb|sh|zsh|yaml|yml|json|toml|md|sql|css|html)\b|"
    r"\b[\w-]+\.(?:py|ts|tsx|js|jsx|swift|go|rs|yaml|yml|json|toml|sql|sh)\b"
    r")",
    re.IGNORECASE,
)

_FILE_ACTION_VERB_RE = re.compile(
    r"\b(?:edit|fix|debug|refactor|open|read|check|update|inspect|modify|delete|create|write|run|test|"
    r"compile|review|dekho|padho|badlo|banao|likho|theek|kholo|chalao)\b",
    re.IGNORECASE,
)


def classify_voice_turn_route(
    query: str,
    *,
    active_app: str = "",
    voice_mode: str = "normal",
) -> VoiceTurnRoute:
    """Classify a spoken voice utterance into one of 3 execution lanes.

    Returns:
        - ``"guided_teach"``: Explicit request to teach/walk through a website or macOS app
          visually on screen (pointer/screen walkthrough or UI how-to).
        - ``"deep_coding"``: Workspace/repo file edits, builds/tests/git/deploy commands,
          MCP integrations (Gmail/Drive/Calendar), pinned session switches/lookups,
          artifacts/plans, or multi-file codebase research.
        - ``"fast_voice"``: Conversational Hinglish chat, greetings, Q&A, concept explanations,
          Study/Drill coaching, interview prep, rubber-ducking, quick clarifications.
    """
    text = re.sub(r"\s+", " ", (query or "").strip())
    if not text:
        return "fast_voice"

    # 1. Explicit visual on-screen teaching / pointer walkthrough always wins over generic nouns.
    if _GUIDED_TEACH_STRONG_RE.search(text):
        return "guided_teach"

    # 2. On-screen app/website/page + UI how-to / teach cue (e.g., "WhatsApp pe status kaise
    #    lagayein sikhao", "Gmail pe filter kaise lagayein sikhao", "is page pe X kaise karein").
    if _GUIDED_HOWTO_RE.search(text):
        if _GUIDED_SURFACE_RE.search(text):
            return "guided_teach"
        if active_app and _GUI_ACTIVE_APP_RE.search(active_app):
            if re.search(r"\b(?:yahan|idhar|is\s+tab|this\s+tab|this\s+button|ye\s+button|yeh\s+button)\b", text, re.IGNORECASE):
                return "guided_teach"

    # 3. Heavy coding / workspace / tools / MCP / pinned sessions -> full agy PTY.
    if _DEEP_PINNED_SESSION_RE.search(text):
        return "deep_coding"
    if _DEEP_MCP_WORKSPACE_RE.search(text):
        return "deep_coding"
    if _DEEP_DEV_COMMANDS_RE.search(text):
        return "deep_coding"
    if _DEEP_DEVOPS_SYSOPS_NOUN_RE.search(text) and _DEEP_DEVOPS_SYSOPS_ACTION_RE.search(text):
        return "deep_coding"
    if _DEEP_CODE_EDIT_OR_RESEARCH_RE.search(text):
        return "deep_coding"
    if _FILE_PATH_OR_EXT_RE.search(text) and _FILE_ACTION_VERB_RE.search(text):
        return "deep_coding"

    # 4. Everything else (greetings, conceptual Q&A, Study/Drill coaching, rubber-ducking,
    #    quick clarifications) -> fast streaming front-brain!
    _ = voice_mode  # Reserved for future mode-specific lane refinements; study/drill stay fast_voice.
    return "fast_voice"


# ---------------------------------------------------------------------------
# Stream-JSON Parsing & Structured JSON Extraction Helpers
# ---------------------------------------------------------------------------


def parse_stream_json_line(line: str) -> Optional[dict[str, Any]]:
    """Parse one NDJSON line emitted by `agy --output-format stream-json`."""
    raw = (line or "").strip()
    if not raw or not raw.startswith("{"):
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_stream_json_text_delta(event_obj: dict[str, Any]) -> str:
    """Extract spoken agent text delta from a `stream-json` event dict, ignoring thoughts/tools."""
    if not isinstance(event_obj, dict):
        return ""
    ev_type = event_obj.get("event")
    if ev_type != "step_update":
        return ""

    step_update = event_obj.get("step_update")
    if isinstance(step_update, dict):
        step_type = str(step_update.get("step_type") or "").strip().lower()
        # Only emit assistant response text; never leak user_input, thinking, or tool_call steps.
        if step_type and step_type != "agent_response":
            return ""
        delta = step_update.get("text_delta")
        return delta if isinstance(delta, str) else ""

    # Fallback if an event places text_delta directly at top level of step_update event
    delta = event_obj.get("text_delta")
    return delta if isinstance(delta, str) else ""


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json_from_text(raw: str) -> Optional[Any]:
    """Strip markdown code fences / surrounding prose and parse the first valid JSON object/array."""
    text = (raw or "").strip()
    if not text:
        return None

    # 1. Direct JSON parse first (fastest common path)
    try:
        return json.loads(text)
    except ValueError:
        pass

    # 2. Try markdown fenced blocks (```json ... ``` or ``` ... ```)
    for match in _JSON_FENCE_RE.finditer(text):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except ValueError:
            continue

    # 3. Scan for the first balanced JSON object `{...}` or array `[...]` embedded in prose
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, _end = decoder.raw_decode(text, idx)
            return obj
        except ValueError:
            continue

    return None


def _resolve_agy_binary(binary: str = "agy") -> Optional[str]:
    """Resolve `agy` executable path (PATH first, then `~/.local/bin/<binary>`)."""
    if not binary:
        return None
    if os.path.isabs(binary):
        return binary if (os.path.isfile(binary) and os.access(binary, os.X_OK)) else None
    found = shutil.which(binary)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / binary
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def _terminate_subprocess(proc: Any, grace_s: float = 0.25) -> None:
    """Terminate a subprocess (and its POSIX process group if started in a new session) cleanly."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            pid = getattr(proc, "pid", None)
            killed_pg = False
            if os.name == "posix" and isinstance(pid, int) and pid > 0:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                    killed_pg = True
                except (ProcessLookupError, PermissionError, OSError):
                    killed_pg = False
            if not killed_pg:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=grace_s)
            except Exception:
                if os.name == "posix" and isinstance(pid, int) and pid > 0:
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
    except Exception:
        pass
    finally:
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(proc, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# FastAgyVoiceBrain (Persistent Streaming NDJSON Front-Brain)
# ---------------------------------------------------------------------------


@dataclass
class FastVoiceResult:
    """Outcome of a single `FastAgyVoiceBrain.stream_turn()` execution."""

    text: str
    ok: bool = True
    fallback_to_pty: bool = False
    cancelled: bool = False
    clauses_emitted: int = 0
    first_delta_ms: Optional[float] = None
    total_ms: float = 0.0
    conversation_id: Optional[str] = None
    model: str = DEFAULT_FAST_MODEL
    transport: str = "persistent_stream_json"
    error: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


class FastAgyVoiceBrain:
    """Persistent warm `agy --input-format stream-json --output-format stream-json` front-brain.

    - Eliminates per-turn CLI boot overhead by keeping one warm `agy` worker alive across turns.
    - Streams `step_update` `text_delta` tokens through `ClauseSplitter`, firing `on_clause()` the
      millisecond each spoken clause completes (well before the final `result` event arrives).
    - Supports sub-50ms cooperative cancellation via `cancel_event`, leaving zero zombie processes.
    - Signals graceful PTY fallback (`ok=False, fallback_to_pty=True`) if `agy` is unavailable,
      errors out, or times out.
    - Provides `generate_structured_json()` for isolated zero-key JSON planning calls.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_FAST_MODEL,
        binary: str = "agy",
        working_dir: Optional[Union[str, Path]] = None,
        conversation_id: Optional[str] = None,
        use_server: bool = False,
        init_timeout: float = DEFAULT_INIT_TIMEOUT_S,
        turn_timeout: float = DEFAULT_TURN_TIMEOUT_S,
        disable_slash_commands: bool = True,
        system_hint: str = FAST_VOICE_SYSTEM_HINT,
        popen_factory: Optional[Callable[..., Any]] = None,
        binary_resolver: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self.model = (model or DEFAULT_FAST_MODEL).strip()
        self.binary = (binary or "agy").strip()
        self.use_server = bool(use_server)
        self.init_timeout = max(1.0, float(init_timeout))
        self.turn_timeout = max(1.0, float(turn_timeout))
        self.disable_slash_commands = bool(disable_slash_commands)
        self.system_hint = system_hint
        self._popen_factory = popen_factory or subprocess.Popen
        self._binary_resolver = binary_resolver or _resolve_agy_binary

        self._owned_working_dir: Optional[str] = None
        if working_dir is not None:
            self._working_dir = str(working_dir)
        else:
            self._working_dir = tempfile.mkdtemp(prefix="perla-fast-voice-")
            self._owned_working_dir = self._working_dir

        self._turn_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._proc: Any = None
        self._stdout_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None

        cleaned_conv_id: Optional[str] = None
        if conversation_id is not None:
            if not isinstance(conversation_id, str):
                raise ValueError("conversation_id must be a non-empty string or None")
            stripped = conversation_id.strip()
            cleaned_conv_id = stripped if stripped else None

        self._bound_conversation_id: Optional[str] = cleaned_conv_id
        self._conversation_id: Optional[str] = cleaned_conv_id
        self._session_turn_count: int = 0
        self._last_voice_mode: Optional[str] = None
        self._closed: bool = False

    @property
    def bound_conversation_id(self) -> Optional[str]:
        """Pinned conversation ID explicitly configured for this brain, if any."""
        return self._bound_conversation_id

    @property
    def conversation_id(self) -> Optional[str]:
        return self._conversation_id

    @property
    def is_warm(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def _build_persistent_cmd(self, agy_bin: str) -> list[str]:
        cmd = [
            agy_bin,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--model",
            self.model,
        ]
        if self.disable_slash_commands:
            cmd.append("--disable-slash-commands")
        if self.use_server:
            cmd.append("--server")
        target_conv_id = self._conversation_id or self._bound_conversation_id
        if target_conv_id:
            cmd.extend(["--conversation", target_conv_id])
        return cmd

    def _build_oneshot_cmd(
        self,
        agy_bin: str,
        prompt: str,
        *,
        json_schema: Optional[Union[str, dict[str, Any]]] = None,
    ) -> list[str]:
        cmd = [
            agy_bin,
            f"--print={prompt}",
            "--output-format",
            "stream-json",
            "--model",
            self.model,
        ]
        if self.disable_slash_commands:
            cmd.append("--disable-slash-commands")
        if self.use_server:
            cmd.append("--server")
        if json_schema is not None:
            schema_str = (
                json.dumps(json_schema, ensure_ascii=False)
                if isinstance(json_schema, dict)
                else str(json_schema)
            )
            cmd.extend(["--json-schema", schema_str])
        return cmd

    def _spawn_popen(self, cmd: list[str]) -> Any:
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "bufsize": 1,
            "cwd": self._working_dir,
        }
        if os.name == "posix" and self._popen_factory is subprocess.Popen:
            kwargs["start_new_session"] = True
        return self._popen_factory(cmd, **kwargs)

    @staticmethod
    def _start_stream_readers(
        proc: Any,
        stdout_q: queue.Queue[Optional[str]],
        stderr_tail: collections.deque[str],
    ) -> tuple[threading.Thread, threading.Thread]:
        def _read_stdout() -> None:
            stdout = getattr(proc, "stdout", None)
            if stdout is None:
                stdout_q.put(None)
                return
            try:
                while True:
                    line = stdout.readline()
                    if not line:
                        break
                    stdout_q.put(line)
            except Exception:
                pass
            finally:
                stdout_q.put(None)

        def _read_stderr() -> None:
            stderr = getattr(proc, "stderr", None)
            if stderr is None:
                return
            try:
                while True:
                    line = stderr.readline()
                    if not line:
                        break
                    cleaned = line.strip()
                    if cleaned:
                        stderr_tail.append(cleaned)
            except Exception:
                pass

        t_out = threading.Thread(target=_read_stdout, name="perla-fast-agy-stdout", daemon=True)
        t_err = threading.Thread(target=_read_stderr, name="perla-fast-agy-stderr", daemon=True)
        t_out.start()
        t_err.start()
        return t_out, t_err

    def _reset_process(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
            self._session_turn_count = 0
            self._last_voice_mode = None
        if proc is not None:
            _terminate_subprocess(proc)

    def _ensure_process(
        self,
        *,
        cancel_event: Optional[threading.Event] = None,
        timeout: Optional[float] = None,
    ) -> tuple[bool, str]:
        if self._closed:
            return (False, "FastAgyVoiceBrain is closed")

        with self._proc_lock:
            if self._proc is not None and self._proc.poll() is None:
                return (True, "")

        agy_bin = self._binary_resolver(self.binary)
        if not agy_bin:
            return (False, f"agy binary not found: {self.binary}")

        cmd = self._build_persistent_cmd(agy_bin)
        try:
            proc = self._spawn_popen(cmd)
        except OSError as exc:
            return (False, f"failed to spawn agy: {exc}")

        stdout_q: queue.Queue[Optional[str]] = queue.Queue()
        stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        t_out, t_err = self._start_stream_readers(proc, stdout_q, stderr_tail)

        with self._proc_lock:
            self._proc = proc
            self._stdout_queue = stdout_q
            self._stderr_tail = stderr_tail
            self._stdout_thread = t_out
            self._stderr_thread = t_err
            self._session_turn_count = 0
            self._last_voice_mode = None

        # Wait for the `init` NDJSON handshake so we know the worker is ready for stdin turns.
        eff_timeout = self.init_timeout if timeout is None else max(0.5, float(timeout))
        deadline = time.monotonic() + eff_timeout
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self._reset_process()
                return (False, "cancelled")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._reset_process()
                return (False, f"agy stream-json init timeout after {eff_timeout:.1f}s")

            try:
                line = stdout_q.get(timeout=min(0.025, remaining))
            except queue.Empty:
                if proc.poll() is not None:
                    # Drain briefly in case final stderr arrived
                    time.sleep(0.01)
                    err_msg = " | ".join(stderr_tail) or f"agy exited during init (rc={proc.returncode})"
                    self._reset_process()
                    return (False, err_msg)
                continue

            if line is None:
                err_msg = " | ".join(stderr_tail) or f"agy EOF during init (rc={proc.poll()})"
                self._reset_process()
                return (False, err_msg)

            event_obj = parse_stream_json_line(line)
            if event_obj is None:
                continue
            ev = event_obj.get("event")
            if ev == "init":
                conv_id = event_obj.get("conversation_id")
                if isinstance(conv_id, str) and conv_id.strip():
                    self._conversation_id = conv_id.strip()
                return (True, "")
            if ev == "error":
                err_msg = str(event_obj.get("error") or "agy init error")
                self._reset_process()
                return (False, err_msg)
            if ev == "result":
                res = event_obj.get("result") or {}
                if str(res.get("status") or "").upper() == "ERROR":
                    err_msg = str(res.get("error") or "agy init result error")
                    self._reset_process()
                    return (False, err_msg)

    def warm_up(
        self,
        *,
        timeout: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Pre-warm the persistent `agy` worker so Turn 1 has zero CLI startup delay."""
        with self._turn_lock:
            ok, err = self._ensure_process(cancel_event=cancel_event, timeout=timeout)
            if not ok:
                logger.debug("FastAgyVoiceBrain.warm_up failed: %s", err)
            return ok

    def _voice_hint_for_mode(self, voice_mode: str) -> str:
        mode = (voice_mode or "normal").strip().lower()
        if mode == "brief":
            return FAST_VOICE_BRIEF_HINT
        if mode in ("study", "drill"):
            return FAST_VOICE_STUDY_HINT
        return self.system_hint

    def _compose_turn_prompt(
        self,
        user_text: str,
        *,
        voice_mode: str,
        context_hint: str,
        include_system_hint: Optional[bool],
    ) -> str:
        mode = (voice_mode or "normal").strip().lower()
        need_hint = (
            include_system_hint
            if include_system_hint is not None
            else (self._session_turn_count == 0 or self._last_voice_mode != mode)
        )
        parts: list[str] = []
        if need_hint:
            hint = self._voice_hint_for_mode(mode)
            if hint:
                parts.append(hint)
        if context_hint and context_hint.strip():
            parts.append(f"[Context: {context_hint.strip()}]")
        parts.append(user_text.strip())
        return "\n\n".join(parts)

    def stream_turn(
        self,
        user_text: str,
        *,
        on_clause: Optional[Callable[[str], None]] = None,
        on_delta: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        voice_mode: str = "normal",
        context_hint: str = "",
        timeout: Optional[float] = None,
        include_system_hint: Optional[bool] = None,
    ) -> FastVoiceResult:
        """Stream one conversational voice turn through the persistent `agy` worker.

        Invokes `on_clause(clause_text)` as each spoken clause completes via `ClauseSplitter`
        while `text_delta` tokens arrive — BEFORE the `result` event arrives.
        """
        t0 = time.monotonic()
        clean_query = (user_text or "").strip()
        if not clean_query:
            return FastVoiceResult(
                text="",
                ok=False,
                fallback_to_pty=False,
                error="empty query",
                model=self.model,
            )

        if cancel_event is not None and cancel_event.is_set():
            return FastVoiceResult(
                text="",
                ok=False,
                fallback_to_pty=False,
                cancelled=True,
                model=self.model,
                total_ms=(time.monotonic() - t0) * 1000.0,
            )

        with self._turn_lock:
            if self._closed:
                return FastVoiceResult(
                    text="",
                    ok=False,
                    fallback_to_pty=True,
                    error="FastAgyVoiceBrain is closed",
                    model=self.model,
                    total_ms=(time.monotonic() - t0) * 1000.0,
                )

            ok, init_err = self._ensure_process(cancel_event=cancel_event)
            if not ok:
                is_cancelled = init_err == "cancelled" or (
                    cancel_event is not None and cancel_event.is_set()
                )
                return FastVoiceResult(
                    text="",
                    ok=False,
                    fallback_to_pty=not is_cancelled,
                    cancelled=is_cancelled,
                    error="" if is_cancelled else init_err,
                    model=self.model,
                    total_ms=(time.monotonic() - t0) * 1000.0,
                )

            with self._proc_lock:
                proc = self._proc
                stdout_q = self._stdout_queue
                stderr_tail = self._stderr_tail

            prompt = self._compose_turn_prompt(
                clean_query,
                voice_mode=voice_mode,
                context_hint=context_hint,
                include_system_hint=include_system_hint,
            )
            payload = {"event": "user", "message": {"content": prompt}}
            try:
                assert proc is not None and proc.stdin is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except Exception as exc:
                self._reset_process()
                return FastVoiceResult(
                    text="",
                    ok=False,
                    fallback_to_pty=True,
                    error=f"failed to write stream-json user message: {exc}",
                    model=self.model,
                    total_ms=(time.monotonic() - t0) * 1000.0,
                )

            splitter = ClauseSplitter()
            accumulated: list[str] = []
            clauses_emitted = 0
            first_delta_ms: Optional[float] = None
            eff_timeout = self.turn_timeout if timeout is None else max(0.2, float(timeout))
            deadline = time.monotonic() + eff_timeout

            def _emit_clauses(clauses: list[str]) -> None:
                nonlocal clauses_emitted
                for clause in clauses:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if not clause:
                        continue
                    clauses_emitted += 1
                    if on_clause is not None:
                        try:
                            on_clause(clause)
                        except Exception as cb_exc:
                            logger.debug("on_clause callback error: %s", cb_exc)

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self._reset_process()
                    return FastVoiceResult(
                        text="".join(accumulated).strip(),
                        ok=False,
                        fallback_to_pty=False,
                        cancelled=True,
                        clauses_emitted=clauses_emitted,
                        first_delta_ms=first_delta_ms,
                        total_ms=(time.monotonic() - t0) * 1000.0,
                        conversation_id=self._conversation_id,
                        model=self.model,
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._reset_process()
                    return FastVoiceResult(
                        text="".join(accumulated).strip(),
                        ok=False,
                        fallback_to_pty=True,
                        cancelled=False,
                        clauses_emitted=clauses_emitted,
                        first_delta_ms=first_delta_ms,
                        total_ms=(time.monotonic() - t0) * 1000.0,
                        conversation_id=self._conversation_id,
                        model=self.model,
                        error=f"fast voice turn timeout after {eff_timeout:.1f}s",
                    )

                try:
                    line = stdout_q.get(timeout=min(0.025, remaining))
                except queue.Empty:
                    if proc.poll() is not None:
                        # Give reader thread a tiny moment to enqueue any final buffered lines
                        try:
                            line = stdout_q.get(timeout=0.05)
                        except queue.Empty:
                            line = None
                    else:
                        continue

                if line is None:
                    rc = proc.poll()
                    err_msg = " | ".join(stderr_tail) or f"agy stream ended unexpectedly (rc={rc})"
                    self._reset_process()
                    return FastVoiceResult(
                        text="".join(accumulated).strip(),
                        ok=False,
                        fallback_to_pty=True,
                        cancelled=False,
                        clauses_emitted=clauses_emitted,
                        first_delta_ms=first_delta_ms,
                        total_ms=(time.monotonic() - t0) * 1000.0,
                        conversation_id=self._conversation_id,
                        model=self.model,
                        error=err_msg,
                    )

                event_obj = parse_stream_json_line(line)
                if event_obj is None:
                    continue

                ev_type = event_obj.get("event")
                if ev_type == "step_update":
                    delta = extract_stream_json_text_delta(event_obj)
                    if delta:
                        if first_delta_ms is None:
                            first_delta_ms = (time.monotonic() - t0) * 1000.0
                        accumulated.append(delta)
                        if on_delta is not None:
                            try:
                                on_delta(delta)
                            except Exception as cb_exc:
                                logger.debug("on_delta callback error: %s", cb_exc)
                        _emit_clauses(splitter.feed(delta))
                    continue

                if ev_type == "error":
                    err_msg = str(event_obj.get("error") or "agy stream error")
                    self._reset_process()
                    return FastVoiceResult(
                        text="".join(accumulated).strip(),
                        ok=False,
                        fallback_to_pty=True,
                        cancelled=False,
                        clauses_emitted=clauses_emitted,
                        first_delta_ms=first_delta_ms,
                        total_ms=(time.monotonic() - t0) * 1000.0,
                        conversation_id=self._conversation_id,
                        model=self.model,
                        error=err_msg,
                    )

                if ev_type == "result":
                    res = event_obj.get("result")
                    if not isinstance(res, dict):
                        res = {}
                    conv_id = res.get("conversation_id")
                    if isinstance(conv_id, str) and conv_id.strip():
                        self._conversation_id = conv_id.strip()

                    status = str(res.get("status") or "SUCCESS").upper()
                    usage = res.get("usage") if isinstance(res.get("usage"), dict) else {}
                    if status == "ERROR":
                        err_msg = str(res.get("error") or "agy returned ERROR result")
                        self._reset_process()
                        return FastVoiceResult(
                            text="".join(accumulated).strip(),
                            ok=False,
                            fallback_to_pty=True,
                            cancelled=False,
                            clauses_emitted=clauses_emitted,
                            first_delta_ms=first_delta_ms,
                            total_ms=(time.monotonic() - t0) * 1000.0,
                            conversation_id=self._conversation_id,
                            model=self.model,
                            error=err_msg,
                            usage=usage,
                        )

                    # If response arrived only in the final `result` object (no prior deltas),
                    # feed it through ClauseSplitter now.
                    result_resp = res.get("response")
                    if not accumulated and isinstance(result_resp, str) and result_resp.strip():
                        if first_delta_ms is None:
                            first_delta_ms = (time.monotonic() - t0) * 1000.0
                        accumulated.append(result_resp)
                        _emit_clauses(splitter.feed(result_resp))

                    _emit_clauses(splitter.flush())
                    final_text = ("".join(accumulated) or str(result_resp or "")).strip()
                    self._session_turn_count += 1
                    self._last_voice_mode = (voice_mode or "normal").strip().lower()
                    return FastVoiceResult(
                        text=final_text,
                        ok=True,
                        fallback_to_pty=False,
                        cancelled=False,
                        clauses_emitted=clauses_emitted,
                        first_delta_ms=first_delta_ms,
                        total_ms=(time.monotonic() - t0) * 1000.0,
                        conversation_id=self._conversation_id,
                        model=self.model,
                        usage=usage,
                    )

    def generate_structured_json(
        self,
        prompt: str,
        *,
        timeout: float = DEFAULT_JSON_TIMEOUT_S,
        cancel_event: Optional[threading.Event] = None,
        json_schema: Optional[Union[str, dict[str, Any]]] = None,
    ) -> Optional[Any]:
        """Run an isolated one-shot `agy` call and parse structured JSON output cleanly.

        Does NOT pollute the persistent conversational voice session history.
        Strips markdown code fences and surrounding prose automatically, returning `None`
        on cancellation, timeout, CLI failure, or malformed JSON.
        """
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None

        agy_bin = self._binary_resolver(self.binary)
        if not agy_bin:
            return None

        cmd = self._build_oneshot_cmd(agy_bin, clean_prompt, json_schema=json_schema)
        try:
            proc = self._spawn_popen(cmd)
        except OSError as exc:
            logger.debug("generate_structured_json spawn failed: %s", exc)
            return None

        stdout_q: queue.Queue[Optional[str]] = queue.Queue()
        stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._start_stream_readers(proc, stdout_q, stderr_tail)

        eff_timeout = max(0.5, float(timeout))
        deadline = time.monotonic() + eff_timeout
        accumulated: list[str] = []
        raw_fallback_lines: list[str] = []
        result_response: str = ""

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    line = stdout_q.get(timeout=min(0.025, remaining))
                except queue.Empty:
                    if proc.poll() is not None:
                        try:
                            line = stdout_q.get(timeout=0.05)
                        except queue.Empty:
                            break
                    else:
                        continue

                if line is None:
                    break

                event_obj = parse_stream_json_line(line)
                if event_obj is None:
                    raw_fallback_lines.append(line)
                    continue

                ev_type = event_obj.get("event")
                if ev_type == "step_update":
                    delta = extract_stream_json_text_delta(event_obj)
                    if delta:
                        accumulated.append(delta)
                elif ev_type == "result":
                    res = event_obj.get("result")
                    if isinstance(res, dict):
                        if str(res.get("status") or "").upper() == "ERROR":
                            return None
                        resp = res.get("response")
                        if isinstance(resp, str) and resp.strip():
                            result_response = resp
                    break
                elif ev_type == "error":
                    return None

            rc = proc.poll()
            if rc not in (None, 0) and not result_response and not accumulated:
                return None

            combined = (result_response or "".join(accumulated) or "".join(raw_fallback_lines)).strip()
            return extract_json_from_text(combined)
        finally:
            _terminate_subprocess(proc)

    def close(self) -> None:
        """Cleanly terminate any active `agy` subprocess and remove temporary working dir."""
        self._closed = True
        self._reset_process()
        owned = self._owned_working_dir
        self._owned_working_dir = None
        if owned and os.path.isdir(owned):
            try:
                shutil.rmtree(owned, ignore_errors=True)
            except Exception:
                pass

    def __enter__(self) -> FastAgyVoiceBrain:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DEFAULT_FAST_MODEL",
    "FAST_VOICE_BRIEF_HINT",
    "FAST_VOICE_STUDY_HINT",
    "FAST_VOICE_SYSTEM_HINT",
    "FastAgyVoiceBrain",
    "FastVoiceResult",
    "VoiceTurnRoute",
    "classify_voice_turn_route",
    "extract_json_from_text",
    "extract_stream_json_text_delta",
    "parse_stream_json_line",
]
