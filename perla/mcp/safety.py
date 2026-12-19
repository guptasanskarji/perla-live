"""SafetyGate write-lock classifier for built-in MCP tool execution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

# Read-only tool name prefixes allowed hands-free without confirmation
READ_PREFIXES: tuple[str, ...] = (
    "list_",
    "get_",
    "search_",
    "read_",
    "find_",
    "fetch_",
    "query_",
    "show_",
    "view_",
    "lookup_",
    "describe_",
    "check_",
    "count_",
    "browse_",
    "inspect_",
    "resolve_",
    "list-",
    "get-",
    "search-",
    "read-",
    "find-",
    "fetch-",
    "query-",
    "show-",
    "view-",
    "lookup-",
    "describe-",
    "check-",
    "count-",
)

# Mutating / side-effecting tool name prefixes that require explicit confirmation
WRITE_PREFIXES: tuple[str, ...] = (
    "send_",
    "delete_",
    "remove_",
    "create_",
    "update_",
    "write_",
    "post_",
    "put_",
    "patch_",
    "edit_",
    "modify_",
    "drop_",
    "exec_",
    "execute_",
    "run_",
    "publish_",
    "archive_",
    "cancel_",
    "move_",
    "rename_",
    "set_",
    "add_",
    "insert_",
    "append_",
    "overwrite_",
    "clear_",
    "reset_",
    "close_",
    "merge_",
    "approve_",
    "send-",
    "delete-",
    "remove-",
    "create-",
    "update-",
    "write-",
    "post-",
    "put-",
    "patch-",
    "edit-",
    "modify-",
    "drop-",
    "exec-",
    "execute-",
    "run-",
)

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_READ_EXACT: frozenset[str] = frozenset(
    {
        "list",
        "get",
        "search",
        "read",
        "find",
        "fetch",
        "query",
        "show",
        "view",
        "lookup",
        "describe",
        "check",
        "count",
        "ping",
        "health",
        "status",
    }
)
_WRITE_EXACT: frozenset[str] = frozenset(
    {
        "send",
        "delete",
        "remove",
        "create",
        "update",
        "write",
        "post",
        "put",
        "patch",
        "edit",
        "modify",
        "drop",
        "exec",
        "execute",
        "run",
        "publish",
        "archive",
        "cancel",
        "move",
        "rename",
    }
)


@dataclass(frozen=True)
class MCPSafetyDecision:
    """Result of evaluating an MCP tool invocation against Perla's SafetyGate."""

    allowed: bool
    requires_confirmation: bool
    risk_level: str  # "read" | "write" | "unknown"
    reason: str
    server_name: str
    tool_name: str


def _normalize_tool_name(name: str) -> str:
    raw = (name or "").strip()
    snake = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", raw)
    return snake.lower()


def _is_allowlisted(
    server_name: str,
    tool_name: str,
    allowlist: Optional[Iterable[str]],
) -> bool:
    if not allowlist:
        return False
    srv = (server_name or "").strip().lower()
    tool = (tool_name or "").strip().lower()
    norm_tool = _normalize_tool_name(tool_name)
    candidates = {
        tool,
        norm_tool,
        f"{srv}/{tool}",
        f"{srv}/{norm_tool}",
        f"{srv}:{tool}",
        f"{srv}:*",
        f"mcp__{srv}__{tool}",
        f"mcp__{srv}__{norm_tool}",
        "*",
    }
    for entry in allowlist:
        clean = str(entry or "").strip().lower()
        if clean and clean in candidates:
            return True
    return False


def classify_mcp_tool(
    server_name: str,
    tool_name: str,
    arguments: Optional[dict[str, Any]] = None,
    *,
    allowlist: Optional[Iterable[str]] = None,
) -> MCPSafetyDecision:
    """Classify an MCP tool call as hands-free read or write-locked mutating.

    Read tools (`list_*`, `get_*`, `search_*`, `read_*`, `find_*`, `fetch_*`, etc.)
    are allowed hands-free. Mutating tools (`send_*`, `delete_*`, `remove_*`,
    `create_*`, `update_*`, `write_*`, `post_*`, etc.) and unclassified tools
    require explicit confirmation unless present in `allowlist`.
    """
    srv = (server_name or "").strip()
    raw_tool = (tool_name or "").strip()
    norm = _normalize_tool_name(raw_tool)

    if not norm:
        return MCPSafetyDecision(
            allowed=False,
            requires_confirmation=True,
            risk_level="unknown",
            reason="Empty MCP tool name cannot be executed.",
            server_name=srv,
            tool_name=raw_tool,
        )

    # Playwright / browser automation tools always pass through the 3-layer BrowserActionGuard classifier
    from perla.actions.browser_agent import (
        BrowserRisk,
        classify_browser_action,
        is_browser_tool,
    )

    if is_browser_tool(raw_tool, srv):
        b_dec = classify_browser_action(raw_tool, arguments)
        if b_dec.risk == BrowserRisk.HARD_BLOCKED:
            return MCPSafetyDecision(
                allowed=False,
                requires_confirmation=False,
                risk_level="blocked",
                reason=b_dec.reason,
                server_name=srv,
                tool_name=raw_tool,
            )
        if b_dec.risk == BrowserRisk.HUMAN_HANDOFF:
            return MCPSafetyDecision(
                allowed=False,
                requires_confirmation=False,
                risk_level="handoff",
                reason=b_dec.handoff_message or b_dec.reason,
                server_name=srv,
                tool_name=raw_tool,
            )
        if b_dec.risk == BrowserRisk.CONFIRM_REQUIRED:
            return MCPSafetyDecision(
                allowed=False,
                requires_confirmation=True,
                risk_level="write",
                reason=b_dec.reason,
                server_name=srv,
                tool_name=raw_tool,
            )
        return MCPSafetyDecision(
            allowed=True,
            requires_confirmation=False,
            risk_level="read",
            reason=b_dec.reason,
            server_name=srv,
            tool_name=raw_tool,
        )

    # Check mutating prefixes first so names like "create_and_read" stay locked
    if norm in _WRITE_EXACT or norm.startswith(WRITE_PREFIXES):
        if _is_allowlisted(srv, raw_tool, allowlist):
            return MCPSafetyDecision(
                allowed=True,
                requires_confirmation=False,
                risk_level="write",
                reason=f"Mutating MCP tool '{srv}/{raw_tool}' explicitly allowlisted.",
                server_name=srv,
                tool_name=raw_tool,
            )
        return MCPSafetyDecision(
            allowed=False,
            requires_confirmation=True,
            risk_level="write",
            reason=(
                f"Write-lock active: '{srv}/{raw_tool}' is a mutating MCP tool and "
                "requires explicit user confirmation."
            ),
            server_name=srv,
            tool_name=raw_tool,
        )

    if norm in _READ_EXACT or norm.startswith(READ_PREFIXES):
        return MCPSafetyDecision(
            allowed=True,
            requires_confirmation=False,
            risk_level="read",
            reason=f"Read-only MCP tool '{srv}/{raw_tool}' allowed hands-free.",
            server_name=srv,
            tool_name=raw_tool,
        )

    if _is_allowlisted(srv, raw_tool, allowlist):
        return MCPSafetyDecision(
            allowed=True,
            requires_confirmation=False,
            risk_level="unknown",
            reason=f"MCP tool '{srv}/{raw_tool}' explicitly allowlisted.",
            server_name=srv,
            tool_name=raw_tool,
        )

    # Fail-closed for unclassified tool names
    return MCPSafetyDecision(
        allowed=False,
        requires_confirmation=True,
        risk_level="unknown",
        reason=(
            f"Write-lock active: '{srv}/{raw_tool}' is not recognized as read-only "
            "and requires explicit user confirmation."
        ),
        server_name=srv,
        tool_name=raw_tool,
    )


class SafetyGate:
    """Stateful MCP write-lock gate with optional per-server/global allowlist."""

    def __init__(self, allowlist: Optional[Iterable[str]] = None) -> None:
        self.allowlist: set[str] = {str(x).strip() for x in (allowlist or []) if str(x).strip()}

    def check(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        extra_allowlist: Optional[Iterable[str]] = None,
    ) -> MCPSafetyDecision:
        combined: list[str] = list(self.allowlist)
        if extra_allowlist:
            combined.extend(str(x) for x in extra_allowlist if x)
        return classify_mcp_tool(
            server_name,
            tool_name,
            arguments,
            allowlist=combined,
        )
