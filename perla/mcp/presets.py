"""Cross-platform starter MCP server presets and opt-in `~/.perla/mcp_servers.json` setup."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

from perla.mcp.client import DEFAULT_MCP_CONFIG_PATH

MCP_PRESETS: dict[str, dict[str, Any]] = {
    "apple-calendar": {
        "platforms": ["darwin"],
        "description": "macOS Apple Calendar (read/search upcoming events via AppleScript/MCP)",
        "config": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-apple-calendar"],
            "env": {},
            "disabled": True,
        },
    },
    "apple-reminders": {
        "platforms": ["darwin"],
        "description": "macOS Apple Reminders lists and tasks",
        "config": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-apple-reminders"],
            "env": {},
            "disabled": True,
        },
    },
    "apple-notes": {
        "platforms": ["darwin"],
        "description": "macOS Apple Notes search and read",
        "config": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-apple-notes"],
            "env": {},
            "disabled": True,
        },
    },
    "apple-mail": {
        "platforms": ["darwin"],
        "description": "macOS Apple Mail inbox search and reading",
        "config": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-apple-mail"],
            "env": {},
            "disabled": True,
        },
    },
    "google-calendar": {
        "platforms": ["darwin", "win32", "linux"],
        "description": "Google Calendar two-way events (credentials via env / ~/.perla/secrets.env)",
        "config": {
            "command": "npx",
            "args": ["-y", "@cocal/google-calendar-mcp"],
            "env": {"GOOGLE_OAUTH_CREDENTIALS": "${GOOGLE_OAUTH_CREDENTIALS}"},
            "disabled": True,
        },
    },
    "gmail": {
        "platforms": ["darwin", "win32", "linux"],
        "description": "Gmail search & read (write-locked send; uses ${GOOGLE_OAUTH_CREDENTIALS})",
        "config": {
            "command": "npx",
            "args": ["-y", "@gongrzhe/server-gmail-autoauth-mcp"],
            "env": {"GOOGLE_OAUTH_CREDENTIALS": "${GOOGLE_OAUTH_CREDENTIALS}"},
            "disabled": True,
        },
    },
    "google-drive": {
        "platforms": ["darwin", "win32", "linux"],
        "description": "Google Drive file search & read (uses ${GOOGLE_OAUTH_CREDENTIALS})",
        "config": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-gdrive"],
            "env": {"GOOGLE_OAUTH_CREDENTIALS": "${GOOGLE_OAUTH_CREDENTIALS}"},
            "disabled": True,
        },
    },
    "obsidian": {
        "platforms": ["darwin", "win32", "linux"],
        "description": "Local Obsidian Markdown vault search & reading",
        "config": {
            "command": "npx",
            "args": ["-y", "mcp-obsidian", "${OBSIDIAN_VAULT_PATH}"],
            "env": {},
            "disabled": True,
        },
    },
    "github": {
        "platforms": ["darwin", "win32", "linux"],
        "description": "GitHub repositories, issues, and PRs (uses ${GITHUB_PERSONAL_ACCESS_TOKEN})",
        "config": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_PERSONAL_ACCESS_TOKEN}"},
            "disabled": True,
        },
    },
    "duckduckgo": {
        "platforms": ["darwin", "win32", "linux"],
        "description": "Privacy-friendly DuckDuckGo web search (no API key required)",
        "config": {
            "command": "npx",
            "args": ["-y", "duckduckgo-mcp-server"],
            "env": {},
            "disabled": True,
        },
    },
    "playwright": {
        "platforms": ["darwin", "win32", "linux"],
        "description": "Sandboxed Playwright browser automation (--isolated profile, 3-layer HITL confirm-before-submit)",
        "config": {
            "command": "npx",
            "args": ["-y", "@playwright/mcp@latest", "--isolated"],
            "env": {},
            "disabled": True,
        },
    },
}

MCP_PRESET_GROUPS: dict[str, tuple[str, ...]] = {
    "google": ("google-calendar", "gmail", "google-drive"),
    "mac": ("apple-calendar", "apple-reminders", "apple-notes", "apple-mail"),
}


def list_mcp_presets(*, platform: Optional[str] = None) -> list[str]:
    """Return available individual MCP preset names (optionally filtered by platform)."""
    if platform is None:
        return list(MCP_PRESETS.keys())
    return [
        name
        for name, meta in MCP_PRESETS.items()
        if platform in meta.get("platforms", [])
    ]


def expand_mcp_presets(presets: Iterable[str]) -> tuple[list[str], list[str]]:
    """Expand preset names and convenience group aliases (`google`, `mac`).

    Returns `(expanded_valid_presets, unknown_names)`.
    """
    expanded: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for raw in presets:
        token = str(raw or "").strip().lower()
        if not token:
            continue
        if token in MCP_PRESET_GROUPS:
            for item in MCP_PRESET_GROUPS[token]:
                if item not in seen:
                    seen.add(item)
                    expanded.append(item)
        elif token in MCP_PRESETS:
            if token not in seen:
                seen.add(token)
                expanded.append(token)
        else:
            unknown.append(token)
    return expanded, unknown


def setup_mcp_config(
    presets: Optional[Iterable[str]] = None,
    config_path: Optional[str | Path] = None,
    *,
    enable: bool = False,
    platform: Optional[str] = None,
) -> tuple[bool, Path, str]:
    """Opt-in helper to add starter MCP server templates to `~/.perla/mcp_servers.json`.

    Supports individual presets AND group aliases (`google`, `mac`).
    Never overwrites existing user-configured server entries.
    """
    target = Path(config_path).expanduser() if config_path is not None else DEFAULT_MCP_CONFIG_PATH
    plat = platform or sys.platform

    raw_requested = [str(p).strip().lower() for p in (presets or []) if str(p).strip()]
    if not raw_requested:
        requested = list_mcp_presets(platform=plat)
        unknown: list[str] = []
    else:
        requested, unknown = expand_mcp_presets(raw_requested)

    if unknown:
        valid = ", ".join([*MCP_PRESET_GROUPS.keys(), *MCP_PRESETS.keys()])
        return (
            False,
            target,
            f"Unknown MCP preset(s): {', '.join(unknown)}. Valid presets/groups: {valid}",
        )

    existing_data: dict[str, Any] = {}
    if target.is_file():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_data = loaded
        except (OSError, json.JSONDecodeError) as exc:
            return (False, target, f"Existing MCP config at {target} is not valid JSON: {exc}")

    servers = existing_data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    existing_data["mcpServers"] = servers

    added: list[str] = []
    preserved: list[str] = []
    for preset_name in requested:
        if preset_name in servers:
            preserved.append(preset_name)
            continue
        entry = json.loads(json.dumps(MCP_PRESETS[preset_name]["config"]))
        if enable:
            entry["disabled"] = False
        servers[preset_name] = entry
        added.append(preset_name)

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(existing_data, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        return (False, target, f"Failed to write MCP config {target}: {exc}")

    parts: list[str] = [f"MCP config updated at {target}."]
    if added:
        parts.append(f"Added: {', '.join(added)}.")
    if preserved:
        parts.append(f"Preserved existing: {', '.join(preserved)}.")
    if not enable and added:
        parts.append("Set '\"disabled\": false' on any server you want Perla to activate.")
    return (True, target, " ".join(parts))
