"""Safe, bounded local tool registry for Perla's Standalone Streaming Brain."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Optional

from perla.actions.browser_agent import BrowserActionGuard, is_browser_tool
from perla.actions.commands import fetch_weather, search_local_files
from perla.config import BrainConfig
from perla.mcp.client import DEFAULT_MCP_CONFIG_PATH, MCPManager
from perla.memory.store import PersonalMemoryManager
from perla.utils.context import (
    extract_youtube_video_id,
    fetch_webpage_text,
    fetch_youtube_transcript,
    is_sensitive_url,
    read_clipboard,
)
from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.notes_timers import MAX_TIMER_SECONDS, NotesAndTimersManager

logger = logging.getLogger(__name__)

_MAX_TOOL_OUTPUT_CHARS = 2400


def _clip(text: str, limit: int = _MAX_TOOL_OUTPUT_CHARS) -> str:
    clean = (text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def _resolve_mentor_concept_id(
    store: Any,
    raw_concept_id: str,
    *,
    fallback_query: str = "",
) -> str:
    """Resolve an LLM-provided concept_id via MentorStore.resolve_concept_id."""
    resolved, reason = store.resolve_concept_id(raw_concept_id, fallback_text=fallback_query)
    if resolved is None:
        raise ValueError(reason)
    return resolved


class BrainToolRegistry:
    """Exposes Perla's existing local modules as safe OpenAI function-calling tools."""

    def __init__(
        self,
        *,
        memory: Optional[PersonalMemoryManager] = None,
        notes_timers: Optional[NotesAndTimersManager] = None,
        default_city: str = "New Delhi",
        mcp_manager: Optional[MCPManager] = None,
        brain_config: Optional[BrainConfig] = None,
        vision_client: Optional[Any] = None,
        rag_index: Optional[Any] = None,
        shell_watcher: Optional[Any] = None,
        mentor: Optional[Any] = None,
        browser_guard: Optional[BrowserActionGuard] = None,
        worker_pool: Optional[Any] = None,
        delegate_fn: Optional[Callable[[str, str, str], dict[str, Any]]] = None,
        allowed_tools: Optional[frozenset[str] | set[str] | tuple[str, ...]] = None,
        gmail_client: Optional[Any] = None,
        pointer_overlay: Optional[Any] = None,
    ) -> None:
        self.memory = memory or PersonalMemoryManager()
        self.notes_timers = notes_timers or NotesAndTimersManager()
        self.default_city = default_city
        self.brain_config: Optional[BrainConfig] = brain_config
        self.vision_client: Optional[Any] = vision_client
        self.rag_index: Optional[Any] = rag_index
        self.shell_watcher: Optional[Any] = shell_watcher
        self.mentor: Optional[Any] = mentor
        self.worker_pool: Optional[Any] = worker_pool
        self.delegate_fn: Optional[Callable[[str, str, str], dict[str, Any]]] = delegate_fn
        self.gmail_client: Optional[Any] = gmail_client
        self.pointer_overlay: Optional[Any] = pointer_overlay
        self.allowed_tools: Optional[frozenset[str]] = (
            frozenset(allowed_tools) if allowed_tools is not None else None
        )
        if mcp_manager is not None:
            self.mcp_manager: Optional[MCPManager] = mcp_manager
            if browser_guard is not None:
                self.mcp_manager.browser_guard = browser_guard
            self.browser_guard: BrowserActionGuard = self.mcp_manager.browser_guard
        elif self.allowed_tools is None and DEFAULT_MCP_CONFIG_PATH.is_file():
            self.browser_guard = browser_guard or BrowserActionGuard()
            self.mcp_manager = MCPManager(DEFAULT_MCP_CONFIG_PATH, browser_guard=self.browser_guard)
        else:
            self.browser_guard = browser_guard or BrowserActionGuard()
            self.mcp_manager = None

    def _gmail_enabled(self) -> bool:
        return bool(
            self.gmail_client is not None
            and getattr(self.gmail_client, "is_configured", False)
        )

    def close(self) -> None:
        if self.mcp_manager is not None:
            self.mcp_manager.close()
        if self.pointer_overlay is not None and hasattr(self.pointer_overlay, "stop"):
            self.pointer_overlay.stop()

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function tool definitions (local + discovered MCP tools)."""
        builtin = [
            {
                "type": "function",
                "function": {
                    "name": "remember_fact",
                    "description": "Save a long-term personal fact about the user into local memory (~/.perla/memory/). Never save secrets, passwords, OTPs, or API keys.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "fact": {"type": "string", "description": "Short personal fact to remember."}
                        },
                        "required": ["fact"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "recall_memory",
                    "description": "Search the user's saved personal memory facts by topic or list recent facts.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Topic or keywords to search (empty to list recent facts)."},
                            "limit": {"type": "integer", "description": "Maximum facts to return (1-10).", "default": 5},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "add_todo",
                    "description": "Add a persistent task/todo item to the user's local todo list.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "Todo task description."}
                        },
                        "required": ["text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_todos",
                    "description": "List the user's current pending todos.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_timer",
                    "description": "Set a local hands-free countdown timer or reminder.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "seconds": {"type": "number", "description": "Duration in seconds (1 to 86400)."},
                            "label": {"type": "string", "description": "Optional reminder label.", "default": ""},
                        },
                        "required": ["seconds"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get live current weather for a city using free Open-Meteo.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name (defaults to user's configured city)."}
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_files",
                    "description": "Search local files in the user's home/desktop/documents/downloads folders by filename.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Filename keyword to search for."},
                            "max_results": {"type": "integer", "description": "Max matching files (1-10).", "default": 5},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_webpage_or_youtube",
                    "description": "Read clean readable text from a public webpage URL or transcript from a YouTube URL (automatically blocks banking/auth/localhost URLs).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Public HTTP/HTTPS URL or YouTube link."}
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_clipboard",
                    "description": "Read the user's current system clipboard text.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_local_document",
                    "description": (
                        "Read and summarize a local CSV, TSV, Excel (.xlsx), PowerPoint (.pptx), "
                        "PDF, or text/code file with automatic numeric stats. Refuses secret/key files."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Optional file path; omit to inspect the frontmost/clipboard document.",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_google_calendar_events",
                    "description": (
                        "Fetch upcoming events from the user's synced Google Calendar iCal feed "
                        "(configured via GOOGLE_CALENDAR_ICS_URL in ~/.perla/secrets.env)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "hours_ahead": {
                                "type": "number",
                                "description": "How many hours ahead to look (default 24).",
                                "default": 24,
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_active_screen",
                    "description": (
                        "Capture and visually inspect the active screen window using multimodal vision. "
                        "Automatically blocked on password managers, banking, OTP, and private windows."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "What to inspect or explain on the screen.",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "point_on_screen",
                    "description": (
                        "Display Perla's click-through visual teaching spotlight (glowing AI pointer, "
                        "pulsing sonar ring, and floating callout pill) at exact top-left screen "
                        "coordinates (x, y) or across a multi-step guided walkthrough (steps). "
                        "Pure visual guidance — never clicks, types, or mutates OS state."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "x": {
                                "type": "number",
                                "description": "Top-left screen X coordinate in points (for single-point mode).",
                            },
                            "y": {
                                "type": "number",
                                "description": "Top-left screen Y coordinate in points (for single-point mode).",
                            },
                            "label": {
                                "type": "string",
                                "description": "Short instructional callout text shown next to the pointer (<=180 chars).",
                                "default": "",
                            },
                            "badge": {
                                "type": "string",
                                "description": "Optional pill header badge (e.g. 'PERLA · TEACH MODE', <=64 chars).",
                                "default": "",
                            },
                            "duration": {
                                "type": "number",
                                "description": "How long to display the pointer in seconds (0.2-30.0, default 4.5).",
                                "default": 4.5,
                            },
                            "style": {
                                "type": "string",
                                "enum": ["teach", "spotlight", "pilot"],
                                "description": "Visual spotlight theme ('teach'/'spotlight' cyan or 'pilot' coral).",
                                "default": "teach",
                            },
                            "glide": {
                                "type": "number",
                                "description": "Glide animation duration in seconds (0.05-3.0, default 0.65).",
                                "default": 0.65,
                            },
                            "steps": {
                                "type": "array",
                                "description": "Optional multi-step guided tour (max 12 steps), each with x, y, label, badge, duration, style.",
                                "maxItems": 12,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "x": {"type": "number"},
                                        "y": {"type": "number"},
                                        "label": {"type": "string"},
                                        "badge": {"type": "string"},
                                        "duration": {"type": "number"},
                                        "style": {
                                            "type": "string",
                                            "enum": ["teach", "spotlight", "pilot"],
                                        },
                                        "glide": {"type": "number"},
                                    },
                                    "required": ["x", "y"],
                                },
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_second_brain",
                    "description": (
                        "Search the user's locally indexed Second Brain folders (notes, Markdown, PDF, "
                        "slides, Excel, CSV, code) using hybrid FTS5 + bilingual Hinglish/English semantic "
                        "search. Returns concise snippets with exact file & section citations."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query in English or Hinglish.",
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "Maximum matching snippets to return (1-10).",
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_last_terminal_event",
                    "description": (
                        "Read-only inspection of recent failed or completed terminal commands "
                        "recorded by Perla's opt-in shell hook (returns redacted command, exit code, "
                        "duration, git repo/branch, and stderr tail)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "only_failed": {
                                "type": "boolean",
                                "description": "If true, return only non-zero exit commands (default true).",
                                "default": True,
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Maximum recent terminal events to return (1-10, default 3).",
                                "default": 3,
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mentor_get_weak_points",
                    "description": (
                        "Return the user's top ranked Senior SWE weak concepts and unresolved misconceptions "
                        "ordered by composite WeaknessRank (FSRS forgetting + Elo + overconfidence + error frequency)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "limit": {
                                "type": "integer",
                                "description": "Maximum concepts to return (1-15, default 5).",
                                "default": 5,
                            },
                            "pillar": {
                                "type": "string",
                                "description": "Optional Senior SWE pillar filter (e.g. 'Database Internals').",
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mentor_log_weak_point",
                    "description": (
                        "Persist a specific recurring engineering misconception or weak point for future "
                        "revision (never store secrets, passwords, OTPs, or API keys)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "concept_id": {
                                "type": "string",
                                "description": "Skill DAG node ID e.g. 'async.cancellation' or 'db.mvcc_isolation'.",
                            },
                            "pattern": {
                                "type": "string",
                                "description": "Crisp description of the exact misconception or mistake (<=180 chars).",
                            },
                            "severity": {
                                "type": "integer",
                                "enum": [1, 2, 3],
                                "default": 2,
                            },
                            "create_card": {
                                "type": "boolean",
                                "description": "Also create a targeted FSRS-6 revision card due tomorrow.",
                                "default": True,
                            },
                        },
                        "required": ["concept_id", "pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mentor_get_due_cards",
                    "description": (
                        "Return due FSRS-6 active-recall cards with hints, expected points, memory trick, "
                        "and interval previews."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "limit": {
                                "type": "integer",
                                "description": "Maximum due cards to return (1-15, default 5).",
                                "default": 5,
                            },
                            "pillar": {
                                "type": "string",
                                "description": "Optional Senior SWE pillar filter.",
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mentor_record_review",
                    "description": (
                        "Record an evaluated active-recall attempt, updating FSRS-6 schedule, Elo mastery, "
                        "upstream DAG prerequisites, and missed production edge cases."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "card_id": {"type": "integer"},
                            "rating": {"type": "integer", "enum": [1, 2, 3, 4]},
                            "hints_used": {"type": "integer", "minimum": 0, "maximum": 3, "default": 0},
                            "self_confidence": {"type": "integer", "enum": [1, 2, 3, 4]},
                            "missing_points": {
                                "type": "array",
                                "items": {"type": "string"},
                                "maxItems": 4,
                            },
                            "error_pattern": {"type": "string", "maxLength": 200, "default": ""},
                            "channel": {
                                "type": "string",
                                "enum": ["voice_drill", "voice_study", "telegram_quiz"],
                                "default": "voice_study",
                            },
                        },
                        "required": ["card_id", "rating"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mentor_create_card",
                    "description": (
                        "Create a new 5-YoE Senior SWE active-recall FSRS-6 card with expected points, "
                        "mental model, sticky Yaad Rakhne Ka Trick, and Socratic hints."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "concept_id": {"type": "string"},
                            "prompt": {"type": "string"},
                            "expected_points": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "mental_model": {"type": "string"},
                            "memory_trick": {"type": "string", "default": ""},
                            "hint_1": {"type": "string", "default": ""},
                            "hint_2": {"type": "string", "default": ""},
                            "card_type": {
                                "type": "string",
                                "enum": ["feynman", "scenario", "debug", "edge_case", "code_roast"],
                                "default": "scenario",
                            },
                            "bloom_level": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
                        },
                        "required": ["concept_id", "prompt", "expected_points", "mental_model"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mentor_roast_code",
                    "description": (
                        "Audit a code snippet at 5-YoE Senior SWE depth in intern-simple Roman Hinglish: "
                        "detects real production smells (missing timeouts, bare except, SQLi/shell=True, "
                        "blocking sleep in async, mutable defaults, unbounded caches, retry storms), "
                        "refuses secrets/credentials/.env dumps, and logs the top weak point to the Weakness Graph."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {
                                "type": "string",
                                "description": "Source code snippet to audit (max 4,000 chars, no secrets).",
                            },
                            "language": {
                                "type": "string",
                                "description": "Optional programming language hint (e.g. python, ts, go, sql).",
                                "default": "",
                            },
                        },
                        "required": ["code"],
                    },
                },
            },
        ]
        if self.worker_pool is not None:
            builtin.extend(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "delegate_task",
                            "description": (
                                "Delegate a heavy coding, codebase audit, or deep research task to a background "
                                "WorkerPool agent so the conversational voice/chat turn stays immediately responsive."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "prompt": {
                                        "type": "string",
                                        "description": "Full instructions for the background worker.",
                                    },
                                    "kind": {
                                        "type": "string",
                                        "enum": ["general", "coding", "research", "session_relay"],
                                        "description": "Task category (default 'general').",
                                        "default": "general",
                                    },
                                    "title": {
                                        "type": "string",
                                        "description": "Optional short human-readable task title.",
                                        "default": "",
                                    },
                                },
                                "required": ["prompt"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "list_worker_tasks",
                            "description": (
                                "Return a redacted JSON snapshot of current and recent background orchestrator worker tasks."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "active_only": {
                                        "type": "boolean",
                                        "description": "If true, include only queued/running tasks (default false).",
                                        "default": False,
                                    }
                                },
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "cancel_worker_task",
                            "description": "Cancel a queued or running background orchestrator worker task by its numeric ID.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "task_id": {
                                        "type": "integer",
                                        "description": "Numeric task ID to cancel.",
                                    }
                                },
                                "required": ["task_id"],
                            },
                        },
                    },
                ]
            )
        if self._gmail_enabled():
            builtin.extend(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_gmail_inbox",
                            "description": (
                                "Read-only fetch of recent or unread Gmail messages from INBOX "
                                "(never marks emails as read)."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "limit": {
                                        "type": "integer",
                                        "description": "Maximum messages to return (1-20, default 5).",
                                        "default": 5,
                                    },
                                    "unread_only": {
                                        "type": "boolean",
                                        "description": "If true, fetch only unread emails (default true).",
                                        "default": True,
                                    },
                                    "query": {
                                        "type": "string",
                                        "description": "Optional IMAP text search filter.",
                                        "default": "",
                                    },
                                },
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "draft_gmail_email",
                            "description": (
                                "Create a pending single-use Gmail draft WITHOUT sending it. "
                                "Always show the draft preview and draft_id to the user and ask "
                                "for explicit confirmation before calling confirm_gmail_send."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "to": {
                                        "type": "string",
                                        "description": "Recipient email address.",
                                    },
                                    "subject": {
                                        "type": "string",
                                        "description": "Email subject line.",
                                    },
                                    "body": {
                                        "type": "string",
                                        "description": "Plain-text email body (never include secrets/passwords/OTPs).",
                                    },
                                },
                                "required": ["to", "subject", "body"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "confirm_gmail_send",
                            "description": (
                                "Send a previously created single-use Gmail draft by draft_id "
                                "ONLY after the user has explicitly confirmed the draft preview."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "draft_id": {
                                        "type": "string",
                                        "description": "Single-use draft_id returned by draft_gmail_email.",
                                    }
                                },
                                "required": ["draft_id"],
                            },
                        },
                    },
                ]
            )
        if self.mcp_manager is not None and self.allowed_tools is None:
            try:
                builtin.extend(self.mcp_manager.get_openai_tool_schemas())
            except Exception as exc:
                logger.warning("Failed loading MCP tool schemas: %s", exc)
        if self.allowed_tools is not None:
            builtin = [
                schema
                for schema in builtin
                if str((schema.get("function") or {}).get("name") or "") in self.allowed_tools
            ]
        return builtin

    @staticmethod
    def _parse_args(arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            raw = arguments.strip()
            if not raw:
                return {}
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    def execute(self, name: str, arguments: Any = None) -> str:
        """Execute a registered safe local tool and return a bounded string result."""
        tool_name = (name or "").strip()
        args = self._parse_args(arguments)
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            log_event("brain_tool_blocked", level="WARNING", tool=tool_name)
            return f"Tool '{tool_name}' is disabled in remote safety mode."
        ok = True
        try:
            result = self._dispatch(tool_name, args)
        except Exception as exc:
            ok = False
            result = f"Tool '{tool_name}' failed: {redact_secrets(str(exc))}"
            logger.warning("Brain tool %s failed: %s", tool_name, exc)

        log_event(
            "brain_tool_call",
            level="INFO" if ok else "WARNING",
            tool=tool_name,
            ok=ok,
            arg_keys=sorted(args.keys()),
        )
        limit = (
            self.browser_guard.snapshot_max_chars
            if is_browser_tool(tool_name)
            else _MAX_TOOL_OUTPUT_CHARS
        )
        return _clip(redact_secrets(result), limit=limit)

    def _dispatch(self, name: str, args: dict[str, Any]) -> str:
        if name == "remember_fact":
            fact = str(args.get("fact") or "").strip()
            if not fact:
                return "No fact provided."
            res = self.memory.remember(fact)
            return res.message or "Fact saved."

        if name == "recall_memory":
            query = str(args.get("query") or "").strip()
            limit = max(1, min(10, int(args.get("limit") or 5)))
            if query:
                entries = self.memory.search_facts(query, limit=limit)
                if not entries:
                    return f"No saved memory found for '{query}'."
                return "\n".join(f"- [{e.created_at[:10]}] {e.fact}" for e in entries)
            entries = self.memory.list_facts(limit=limit)
            if not entries:
                return "No personal memories saved yet."
            return "\n".join(f"- [{e.created_at[:10]}] {e.fact}" for e in entries)

        if name == "add_todo":
            text = str(args.get("text") or "").strip()
            if not text:
                return "No todo text provided."
            res = self.notes_timers.add_todo(text)
            return res.message

        if name == "list_todos":
            res = self.notes_timers.list_todos()
            return res.message

        if name == "set_timer":
            raw_sec = args.get("seconds")
            try:
                sec = float(raw_sec)
            except (TypeError, ValueError):
                return "Invalid timer duration in seconds."
            if sec <= 0 or sec > MAX_TIMER_SECONDS:
                return f"Timer duration must be between 1 and {MAX_TIMER_SECONDS} seconds."
            label = str(args.get("label") or "").strip()
            res = self.notes_timers.set_timer(sec, label=label)
            return res.message

        if name == "get_weather":
            city = str(args.get("city") or self.default_city).strip() or self.default_city
            ok, summary = fetch_weather(city)
            return summary if ok else f"Weather lookup failed: {summary}"

        if name == "find_files":
            query = str(args.get("query") or "").strip()
            if not query:
                return "No search query provided."
            max_results = max(1, min(10, int(args.get("max_results") or 5)))
            matches = search_local_files(query, limit=max_results)
            if not matches:
                return f"No local files found matching '{query}'."
            return "Found files:\n" + "\n".join(f"- {p}" for p in matches)

        if name == "read_webpage_or_youtube":
            url = str(args.get("url") or "").strip()
            if not url:
                return "No URL provided."
            if is_sensitive_url(url):
                return "Blocked for privacy: banking, password-manager, auth, checkout, and localhost URLs are not read."
            vid = extract_youtube_video_id(url)
            if vid:
                transcript = fetch_youtube_transcript(vid, max_chars=_MAX_TOOL_OUTPUT_CHARS)
                if transcript:
                    return f"YouTube transcript ({vid}):\n{transcript}"
                return f"Could not fetch captions for YouTube video {vid}."
            text = fetch_webpage_text(url, max_chars=_MAX_TOOL_OUTPUT_CHARS)
            if text:
                return f"Webpage text ({url}):\n{text}"
            return f"Could not extract readable text from {url}."

        if name == "read_clipboard":
            clip = read_clipboard()
            if not clip:
                return "Clipboard is empty."
            return _clip(clip, limit=2000)

        if name == "read_local_document":
            from perla.vision.documents import find_active_document_path, read_local_document

            raw_path = str(args.get("path") or "").strip()
            target = raw_path or find_active_document_path()
            if not target:
                return "No active local document found. Provide a file path or copy a file path to clipboard."
            doc = read_local_document(target, max_chars=_MAX_TOOL_OUTPUT_CHARS)
            if doc.error:
                return doc.error
            return f"Document {doc.file_name} ({doc.kind}):\n{doc.text}"

        if name == "list_google_calendar_events":
            from perla.actions.calendar_sync import (
                fetch_upcoming_google_calendar_events,
                format_calendar_events_speech,
            )

            try:
                hours = max(1.0, min(168.0, float(args.get("hours_ahead") or 24.0)))
            except (TypeError, ValueError):
                hours = 24.0
            ok, events, err = fetch_upcoming_google_calendar_events(hours_ahead=hours)
            if not ok:
                return err
            return format_calendar_events_speech(events)

        if name == "inspect_active_screen":
            from perla.vision.capture import capture_vision_image
            from perla.vision.privacy import check_active_screen_privacy
            from perla.vision.vision_client import VisionClient

            decision, _meta = check_active_screen_privacy()
            if not decision.allowed:
                return f"Blocked for privacy: {decision.reason}"
            img_bytes, mime_type, meta = capture_vision_image()
            if not img_bytes:
                return f"Screen capture failed: {meta.get('error', 'unknown error')}"
            question = str(args.get("question") or "Describe what is on my screen and highlight key details.").strip()
            vclient = self.vision_client or VisionClient(config=self.brain_config)
            vres = vclient.analyze_image(img_bytes, question, mime_type=mime_type)
            return vres.text or vres.error or "No visual response returned."

        if name == "point_on_screen":
            from perla.ui.pointer import (
                PerlaPointerOverlay,
                normalize_pointer_style,
                normalize_tour_steps,
            )

            if self.pointer_overlay is None:
                self.pointer_overlay = PerlaPointerOverlay()
            overlay = self.pointer_overlay

            style = normalize_pointer_style(args.get("style"))
            raw_steps = args.get("steps")
            raw_x = args.get("x")
            raw_y = args.get("y")

            if raw_steps is not None:
                if not isinstance(raw_steps, list):
                    return "Invalid steps: provide a non-empty list of {x, y, label} step objects."
                if len(raw_steps) > 0:
                    valid_steps = normalize_tour_steps(raw_steps, default_style=style)
                    if not valid_steps:
                        return (
                            "Visual pointer tour could not be displayed "
                            "(no valid step coordinates)."
                        )
                    ok = bool(overlay.tour(raw_steps, style=style))
                    if not ok:
                        return (
                            "Visual pointer tour could not be displayed "
                            "(macOS pointer overlay unavailable or invalid step coordinates)."
                        )
                    return f"Displayed visual teaching pointer tour ({len(valid_steps)} step(s), style={style})."
                if raw_x is None or raw_y is None:
                    return (
                        "Invalid steps: provide a non-empty list of {x, y, label} step objects "
                        "or numeric (x, y) coordinates."
                    )

            if raw_x is None or raw_y is None:
                return "Provide numeric (x, y) screen coordinates or a non-empty steps list."
            label = str(args.get("label") or "").strip()
            badge = str(args.get("badge") or "").strip()
            raw_duration = args.get("duration")
            duration = 4.5 if raw_duration is None else raw_duration
            raw_glide = args.get("glide")
            glide = 0.65 if raw_glide is None else raw_glide
            ok = bool(
                overlay.point(
                    raw_x,
                    raw_y,
                    label=label,
                    badge=badge,
                    duration=duration,
                    style=style,
                    glide=glide,
                )
            )
            if not ok:
                return (
                    "Visual pointer could not be displayed "
                    "(macOS pointer overlay unavailable or invalid coordinates)."
                )
            suffix = f" — {label[:80]}" if label else ""
            return f"Showing visual pointer at ({raw_x}, {raw_y}) [style={style}]{suffix}."

        if name == "search_second_brain":
            from perla.rag import SecondBrainIndex, format_citations

            query = str(args.get("query") or "").strip()
            if not query:
                return "No search query provided."
            try:
                top_k = max(1, min(10, int(args.get("top_k") or 5)))
            except (TypeError, ValueError):
                top_k = 5
            rag = self.rag_index if self.rag_index is not None else SecondBrainIndex()
            stats = rag.get_stats()
            if stats.get("file_count", 0) == 0:
                return (
                    "Second Brain index is empty. Add and index a local folder first via "
                    "`perla-doctor --index-folder <path>` or `rag.folders` in config.yaml."
                )
            hits = rag.search(query, top_k=top_k)
            if not hits:
                return f"No Second Brain matches found for '{query}'."
            lines = [f"Second Brain matches ({format_citations(hits, max_items=top_k)}):"]
            for h in hits:
                loc = f"{h.filename} ({h.heading})" if h.heading else h.filename
                lines.append(f"- [{loc}] {h.snippet} [path: {h.file_path}]")
            return "\n".join(lines)

        if name == "get_last_terminal_event":
            from perla.actions.shell_hook import ShellEventWatcher

            raw_only_failed = args.get("only_failed")
            only_failed = True if raw_only_failed is None else bool(raw_only_failed)
            try:
                limit = max(1, min(10, int(args.get("limit") or 3)))
            except (TypeError, ValueError):
                limit = 3
            watcher = (
                self.shell_watcher
                if self.shell_watcher is not None
                else ShellEventWatcher()
            )
            events = watcher.get_recent_events(limit=limit, only_failed=only_failed)
            if not events:
                return (
                    "No failed terminal events recorded yet."
                    if only_failed
                    else "No terminal events recorded yet. Install the opt-in hook via `perla-doctor --install-shell-hook`."
                )
            lines = [
                f"Recent {'failed ' if only_failed else ''}terminal events ({len(events)}):"
            ]
            for idx, ev in enumerate(events, start=1):
                loc = (
                    f"{ev.repo}:{ev.branch}"
                    if (ev.repo and ev.branch)
                    else (ev.repo or ev.cwd or "unknown")
                )
                entry = (
                    f"{idx}. [exit={ev.exit_code}, {ev.duration_s:.2f}s, {loc}] "
                    f"{redact_secrets(ev.cmd)}"
                )
                if ev.stderr_tail:
                    tail = redact_secrets(ev.stderr_tail)
                    if len(tail) > 500:
                        tail = "..." + tail[-497:]
                    entry += f"\n   stderr_tail: {tail}"
                lines.append(entry)
            return "\n".join(lines)

        if name in (
            "mentor_get_weak_points",
            "mentor_log_weak_point",
            "mentor_get_due_cards",
            "mentor_record_review",
            "mentor_create_card",
            "mentor_roast_code",
        ):
            from perla.mentor.engine import MentorManager

            mgr = self.mentor if self.mentor is not None else MentorManager()
            store = mgr.store if hasattr(mgr, "store") else mgr

            if name == "mentor_roast_code":
                from perla.mentor.code_roast import roast_code

                raw_code = str(args.get("code") or "")
                language = str(args.get("language") or "").strip()
                res = roast_code(
                    raw_code,
                    language=language,
                    mentor_manager=mgr,
                    brain_fn=None,
                    log_weak_points=True,
                )
                return str(res.get("roast") or "Code roast unavailable.")

            if name == "mentor_get_weak_points":
                try:
                    limit = max(1, min(15, int(args.get("limit") or 5)))
                except (TypeError, ValueError):
                    limit = 5
                pillar = str(args.get("pillar") or "").strip() or None
                items = store.get_weak_points(limit=limit, pillar=pillar)
                if not items:
                    return "No weak points found."
                lines = ["Top Senior SWE weak points (ranked by WeaknessRank):"]
                for idx, item in enumerate(items, start=1):
                    wps = item.get("weak_points") or []
                    wp_text = "; ".join(str(w["pattern"]) for w in wps[:2]) if wps else "needs recall"
                    lines.append(
                        f"{idx}. {item['concept_id']} [{item['pillar']}] Elo={item['elo_mastery']} "
                        f"R={int(round(item['retrievability'] * 100))}% rank={item['weakness_rank']} — {wp_text}"
                    )
                return "\n".join(lines)

            if name == "mentor_log_weak_point":
                concept_id = str(args.get("concept_id") or "").strip()
                pattern = str(args.get("pattern") or "").strip()
                if not concept_id or not pattern:
                    return "Both concept_id and pattern are required."
                try:
                    raw_sev = args.get("severity")
                    if isinstance(raw_sev, bool):
                        severity = 2
                    else:
                        severity = max(1, min(3, int(raw_sev or 2)))
                except (TypeError, ValueError):
                    severity = 2
                raw_create = args.get("create_card")
                create_card = True if raw_create is None else bool(raw_create)
                try:
                    resolved_cid = _resolve_mentor_concept_id(
                        store,
                        concept_id,
                        fallback_query=pattern,
                    )
                    logged = store.log_weak_point(
                        concept_id=resolved_cid,
                        pattern=pattern,
                        severity=severity,
                        create_card=create_card,
                    )
                except ValueError as exc:
                    return str(exc)
                return (
                    f"Logged weak point #{logged['id']} on {logged['concept_id']} "
                    f"(severity={logged['severity']}, occurrences={logged['occurrences']}, "
                    f"card_id={logged['created_card_id']}): {logged['pattern']}"
                )

            if name == "mentor_get_due_cards":
                try:
                    limit = max(1, min(15, int(args.get("limit") or 5)))
                except (TypeError, ValueError):
                    limit = 5
                pillar = str(args.get("pillar") or "").strip() or None
                cards = store.get_due_cards(limit=limit, pillar=pillar)
                if not cards:
                    return "No FSRS-6 revision cards due right now."
                lines = [f"Due FSRS-6 cards ({len(cards)}):"]
                for c in cards:
                    lines.append(
                        f"- card#{c['id']} [{c['concept_id']} · L{c['bloom_level']} · Elo {c.get('elo_mastery', 1000)}] "
                        f"Q: {c['prompt']} | Trick: {c.get('memory_trick', '')}"
                    )
                return "\n".join(lines)

            if name == "mentor_record_review":
                raw_card_id = args.get("card_id")
                raw_rating = args.get("rating")
                if isinstance(raw_card_id, bool) or isinstance(raw_rating, bool):
                    return "Valid integer card_id and rating (1..4) are required (booleans not allowed)."
                try:
                    card_id = int(raw_card_id)
                    rating = int(raw_rating)
                except (TypeError, ValueError):
                    return "Valid integer card_id and rating (1..4) are required."
                try:
                    raw_hints = args.get("hints_used")
                    hints_used = (
                        0
                        if isinstance(raw_hints, bool)
                        else max(0, min(3, int(raw_hints or 0)))
                    )
                except (TypeError, ValueError):
                    hints_used = 0
                raw_conf = args.get("self_confidence")
                self_conf = None
                if raw_conf is not None:
                    if isinstance(raw_conf, bool):
                        return "self_confidence must be an integer 1..4 (booleans not allowed)."
                    try:
                        self_conf = int(raw_conf)
                    except (TypeError, ValueError):
                        self_conf = None
                missing = args.get("missing_points")
                if isinstance(missing, str):
                    missing_list = [missing]
                elif isinstance(missing, list):
                    missing_list = [str(x) for x in missing if str(x).strip()]
                else:
                    missing_list = []
                error_pattern = str(args.get("error_pattern") or "").strip()
                channel = str(args.get("channel") or "voice_study").strip()

                # P0-1: When a Voice Drill is active and this card matches the active drill card,
                # delegate directly to mgr.evaluate_drill_turn() so DrillSession.index advances cleanly!
                active_card = (
                    mgr.current_drill_card()
                    if (hasattr(mgr, "is_drill_active") and mgr.is_drill_active and hasattr(mgr, "current_drill_card"))
                    else None
                )
                if active_card is not None and int(active_card["id"]) == card_id:
                    try:
                        turn_res = mgr.evaluate_drill_turn(
                            rating,
                            self_confidence=self_conf,
                            missing_points=missing_list,
                            error_pattern=error_pattern,
                            channel="voice_drill",
                        )
                    except ValueError as exc:
                        return str(exc)
                    res = turn_res.get("review") or {}
                    root_gap = (
                        f", root_gap={res['root_gap_concept_id']}"
                        if res.get("root_gap_concept_id")
                        else ""
                    )
                    status_tag = "drill_completed=true" if turn_res.get("completed") else "drill_advanced=true"
                    return (
                        f"Recorded drill review for card#{res.get('card_id', card_id)} ({res.get('concept_id', '')}): "
                        f"rating={res.get('rating', rating)}, next_review={res.get('next_review_label', '')}, "
                        f"elo={res.get('elo_before')}->{res.get('elo_after')} ({float(res.get('elo_delta', 0.0)):+.1f})"
                        f"{root_gap}, {status_tag}. Next step: {turn_res.get('message', '')}"
                    )

                try:
                    res = store.record_review(
                        card_id=card_id,
                        rating=rating,
                        hints_used=hints_used,
                        self_confidence=self_conf,
                        missing_points=missing_list,
                        error_pattern=error_pattern,
                        channel=channel,
                    )
                except ValueError as exc:
                    return str(exc)
                root_gap = (
                    f", root_gap={res['root_gap_concept_id']}"
                    if res.get("root_gap_concept_id")
                    else ""
                )
                return (
                    f"Recorded review for card#{res['card_id']} ({res['concept_id']}): "
                    f"rating={res['rating']}, next_review={res['next_review_label']}, "
                    f"elo={res['elo_before']}->{res['elo_after']} ({res['elo_delta']:+.1f}){root_gap}."
                )

            if name == "mentor_create_card":
                concept_id = str(args.get("concept_id") or "").strip()
                prompt = str(args.get("prompt") or "").strip()
                mental_model = str(args.get("mental_model") or "").strip()
                expected = args.get("expected_points") or []
                if isinstance(expected, str):
                    expected_list = [expected]
                elif isinstance(expected, list):
                    expected_list = [str(x) for x in expected if str(x).strip()]
                else:
                    expected_list = []
                if not concept_id or not prompt or not mental_model:
                    return "concept_id, prompt, and mental_model are required."
                try:
                    raw_bloom = args.get("bloom_level")
                    bloom_level = (
                        3
                        if isinstance(raw_bloom, bool)
                        else max(1, min(5, int(raw_bloom or 3)))
                    )
                except (TypeError, ValueError):
                    bloom_level = 3
                try:
                    resolved_cid = _resolve_mentor_concept_id(
                        store,
                        concept_id,
                        fallback_query=f"{prompt} {mental_model}",
                    )
                    card = store.create_card(
                        concept_id=resolved_cid,
                        prompt=prompt,
                        expected_points=expected_list,
                        mental_model=mental_model,
                        memory_trick=str(args.get("memory_trick") or "").strip(),
                        hint_1=str(args.get("hint_1") or "").strip(),
                        hint_2=str(args.get("hint_2") or "").strip(),
                        card_type=str(args.get("card_type") or "scenario").strip(),
                        bloom_level=bloom_level,
                        source="study",
                    )
                except ValueError as exc:
                    return str(exc)
                return (
                    f"Created FSRS-6 card#{card['id']} on {card['concept_id']} "
                    f"(type={card['card_type']}, L{card['bloom_level']})."
                )

        if name in ("delegate_task", "list_worker_tasks", "cancel_worker_task"):
            if self.worker_pool is None:
                return json.dumps(
                    {"ok": False, "error": "Background worker pool is not configured."},
                    ensure_ascii=False,
                )

            if name == "delegate_task":
                prompt = str(args.get("prompt") or "").strip()
                kind = str(args.get("kind") or "general").strip().lower() or "general"
                title = str(args.get("title") or "").strip()
                if not prompt:
                    return json.dumps(
                        {"ok": False, "error": "prompt is required."},
                        ensure_ascii=False,
                    )
                if self.allowed_tools is not None:
                    from perla.bridge.telegram import check_remote_safety

                    safe, block_reason = check_remote_safety(prompt)
                    if not safe:
                        return json.dumps(
                            {"ok": False, "status": "blocked", "error": block_reason},
                            ensure_ascii=False,
                        )
                if self.delegate_fn is None:
                    return json.dumps(
                        {"ok": False, "error": "Delegation handler is not configured."},
                        ensure_ascii=False,
                    )
                res = self.delegate_fn(prompt, kind, title)
                return json.dumps(res, ensure_ascii=False)

            if name == "list_worker_tasks":
                active_only = bool(args.get("active_only", False))
                snap = dict(self.worker_pool.status_snapshot(limit=8))
                raw_tasks = snap.get("tasks") or []
                tasks_out: list[dict[str, Any]] = []
                for item in raw_tasks:
                    if not isinstance(item, dict):
                        continue
                    if active_only and not bool(item.get("is_active")):
                        continue
                    t = dict(item)
                    t.pop("prompt", None)
                    for field_name in ("summary", "progress", "error"):
                        val = t.get(field_name)
                        if isinstance(val, str) and len(val) > 200:
                            t[field_name] = _clip(val, limit=200)
                    tasks_out.append(t)
                snap["tasks"] = tasks_out
                encoded = json.dumps(snap, ensure_ascii=False)
                while len(encoded) > _MAX_TOOL_OUTPUT_CHARS and snap["tasks"]:
                    snap["tasks"].pop()
                    snap["truncated"] = True
                    encoded = json.dumps(snap, ensure_ascii=False)
                return encoded

            if name == "cancel_worker_task":
                raw_tid = args.get("task_id")
                if isinstance(raw_tid, bool):
                    return json.dumps(
                        {"ok": False, "error": "Valid integer task_id is required."},
                        ensure_ascii=False,
                    )
                try:
                    tid = int(raw_tid)
                except (TypeError, ValueError):
                    return json.dumps(
                        {"ok": False, "error": "Valid integer task_id is required."},
                        ensure_ascii=False,
                    )
                cancelled = bool(self.worker_pool.cancel(tid))
                task = (
                    self.worker_pool.get_task(tid)
                    if hasattr(self.worker_pool, "get_task")
                    else None
                )
                status = task.status if task is not None else "not_found"
                msg = (
                    f"Task #{tid} cancelled."
                    if cancelled
                    else f"Task #{tid} could not be cancelled (status={status})."
                )
                return json.dumps(
                    {"ok": cancelled, "task_id": tid, "status": status, "message": msg},
                    ensure_ascii=False,
                )

        if name in ("read_gmail_inbox", "draft_gmail_email", "confirm_gmail_send"):
            if not self._gmail_enabled():
                return (
                    "Gmail is not configured. Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD "
                    "in ~/.perla/secrets.env."
                )

            if name == "read_gmail_inbox":
                try:
                    raw_limit = args.get("limit")
                    limit = 5 if isinstance(raw_limit, bool) else max(1, min(20, int(raw_limit or 5)))
                except (TypeError, ValueError):
                    limit = 5
                raw_unread = args.get("unread_only")
                unread_only = True if raw_unread is None else bool(raw_unread)
                query = str(args.get("query") or "").strip()
                messages = self.gmail_client.fetch_recent(
                    limit=limit,
                    unread_only=unread_only,
                    query=query,
                )
                if not messages:
                    return (
                        "No unread Gmail messages found."
                        if unread_only
                        else "No matching Gmail messages found."
                    )
                lines = [
                    f"Gmail inbox ({len(messages)} {'unread ' if unread_only else ''}message(s)):"
                ]
                for idx, msg in enumerate(messages, start=1):
                    date_part = f" [{msg.date}]" if msg.date else ""
                    snip_part = f" — {msg.snippet}" if msg.snippet else ""
                    lines.append(
                        f"{idx}. From: {msg.sender}{date_part} | Subject: {msg.subject}{snip_part}"
                    )
                return "\n".join(lines)

            if name == "draft_gmail_email":
                to_addr = str(args.get("to") or "").strip()
                subject = str(args.get("subject") or "").strip()
                body = str(args.get("body") or "")
                draft = self.gmail_client.create_draft(to=to_addr, subject=subject, body=body)
                preview_body = _clip(draft.body, limit=400)
                return (
                    f"Draft created (NOT sent yet).\n"
                    f"draft_id: {draft.draft_id}\n"
                    f"To: {draft.to}\n"
                    f"Subject: {draft.subject}\n"
                    f"Preview: {preview_body}\n"
                    f"Please ask the user to confirm before calling confirm_gmail_send(draft_id='{draft.draft_id}')."
                )

            if name == "confirm_gmail_send":
                draft_id = str(args.get("draft_id") or "").strip()
                if not draft_id:
                    return "draft_id is required to confirm sending a Gmail draft."
                ok, msg = self.gmail_client.confirm_and_send(draft_id)
                return msg if ok else f"Send blocked/failed: {msg}"

        if name.startswith("mcp__") and self.mcp_manager is not None:
            if is_browser_tool(name):
                self.mcp_manager.browser_guard = self.browser_guard
            return self.mcp_manager.call_openai_tool(name, args)

        if is_browser_tool(name):
            if self.mcp_manager is not None:
                self.mcp_manager.browser_guard = self.browser_guard
                for srv in self.mcp_manager.enabled_servers():
                    if srv.name.lower() in ("playwright", "browser"):
                        return self.mcp_manager.call_tool(srv.name, name, args)
            allowed, _dec, block_msg = self.browser_guard.authorize(name, args)
            if not allowed:
                return block_msg
            return "Playwright MCP server is not configured. Run `perla-doctor --setup-mcp playwright` first."

        return f"Unknown tool: {name}"
