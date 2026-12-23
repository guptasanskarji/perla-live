"""Safe, bounded local tool registry for Perla's Standalone Streaming Brain."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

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
        browser_guard: Optional[BrowserActionGuard] = None,
        allowed_tools: Optional[frozenset[str] | set[str] | tuple[str, ...]] = None,
    ) -> None:
        self.memory = memory or PersonalMemoryManager()
        self.notes_timers = notes_timers or NotesAndTimersManager()
        self.default_city = default_city
        self.brain_config: Optional[BrainConfig] = brain_config
        self.vision_client: Optional[Any] = vision_client
        self.rag_index: Optional[Any] = rag_index
        self.shell_watcher: Optional[Any] = shell_watcher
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

    def close(self) -> None:
        if self.mcp_manager is not None:
            self.mcp_manager.close()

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
        ]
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
