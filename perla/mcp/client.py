"""Pure-stdlib JSON-RPC 2.0 MCP stdio client and lazy MCPManager for Perla."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from perla.mcp.safety import MCPSafetyDecision, SafetyGate, classify_mcp_tool
from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.subprocess_utils import win_no_window_kwargs

if TYPE_CHECKING:
    from perla.actions.browser_agent import BrowserActionGuard

logger = logging.getLogger(__name__)

DEFAULT_MCP_CONFIG_PATH = Path.home() / ".perla" / "mcp_servers.json"
MCP_PROTOCOL_VERSION = "2024-11-05"

_ENV_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE_IDENT_RE = re.compile(r"[^A-Za-z0-9_-]+")


class MCPError(RuntimeError):
    """Raised when an MCP server fails to start, respond, or execute a request."""


@dataclass(frozen=True)
class MCPServerConfig:
    """Configuration for a single MCP stdio server entry in mcp_servers.json."""

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    disabled: bool = False
    allow_write_tools: tuple[str, ...] = ()
    timeout_seconds: float = 15.0


@dataclass(frozen=True)
class MCPToolSpec:
    """Discovered tool definition returned by an MCP server's `tools/list`."""

    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any]
    openai_name: str


def _sanitize_ident(raw: str) -> str:
    cleaned = _SAFE_IDENT_RE.sub("_", (raw or "").strip()).strip("_")
    return cleaned or "tool"


def make_openai_tool_name(server_name: str, tool_name: str) -> str:
    """Build a valid OpenAI function name `mcp__<server>__<tool>`."""
    return f"mcp__{_sanitize_ident(server_name)}__{_sanitize_ident(tool_name)}"


def _build_var_lookup(
    *,
    secrets_path: Optional[Path] = None,
    extra_env: Optional[dict[str, str]] = None,
):
    secrets_cache: Optional[dict[str, str]] = None

    def _lookup(var_name: str) -> str:
        nonlocal secrets_cache
        if extra_env and extra_env.get(var_name):
            return str(extra_env[var_name])
        val = os.environ.get(var_name)
        if val:
            return val
        if secrets_cache is None:
            from perla.brain.providers import DEFAULT_SECRETS_PATH, load_secrets_env

            secrets_cache = load_secrets_env(secrets_path or DEFAULT_SECRETS_PATH)
        return secrets_cache.get(var_name, "")

    return _lookup


def _expand_env_map(
    raw_env: dict[str, str],
    *,
    secrets_path: Optional[Path] = None,
) -> dict[str, str]:
    """Build subprocess environment merging os.environ and `${VAR}` substitutions from secrets.env."""
    env = dict(os.environ)
    lookup = _build_var_lookup(secrets_path=secrets_path)

    for k, v in (raw_env or {}).items():
        key = str(k).strip()
        if not key:
            continue
        val_str = str(v)
        expanded = _ENV_VAR_REF_RE.sub(lambda m: lookup(m.group(1)), val_str)
        env[key] = expanded
    return env


def _expand_args(
    args: tuple[str, ...] | list[str],
    *,
    secrets_path: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
) -> list[str]:
    """Expand `${VAR}` references in MCP server args using env + secrets.env."""
    lookup = _build_var_lookup(secrets_path=secrets_path, extra_env=env)
    return [_ENV_VAR_REF_RE.sub(lambda m: lookup(m.group(1)), str(a)) for a in args]


def load_mcp_server_configs(
    config_path: Optional[str | Path] = None,
) -> dict[str, MCPServerConfig]:
    """Load standard `~/.perla/mcp_servers.json` (`{"mcpServers": {...}}`)."""
    path = Path(config_path).expanduser() if config_path is not None else DEFAULT_MCP_CONFIG_PATH
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse MCP config %s: %s", path, exc)
        return {}

    raw_servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(raw_servers, dict):
        return {}

    configs: dict[str, MCPServerConfig] = {}
    for name, entry in raw_servers.items():
        if not isinstance(entry, dict):
            continue
        cmd = str(entry.get("command") or "").strip()
        if not cmd:
            continue
        raw_args = entry.get("args") or []
        args = tuple(str(a) for a in raw_args) if isinstance(raw_args, list) else ()
        raw_env = entry.get("env") or {}
        env = (
            {str(k): str(v) for k, v in raw_env.items()}
            if isinstance(raw_env, dict)
            else {}
        )
        disabled = bool(entry.get("disabled", False))
        raw_allow = entry.get("allow_write_tools") or []
        allow_write = (
            tuple(str(x).strip() for x in raw_allow if str(x).strip())
            if isinstance(raw_allow, list)
            else ()
        )
        try:
            timeout_s = max(1.0, float(entry.get("timeout_seconds", 15.0)))
        except (TypeError, ValueError):
            timeout_s = 15.0

        srv_name = str(name).strip()
        if not srv_name:
            continue
        configs[srv_name] = MCPServerConfig(
            name=srv_name,
            command=cmd,
            args=args,
            env=env,
            disabled=disabled,
            allow_write_tools=allow_write,
            timeout_seconds=timeout_s,
        )
    return configs


class MCPStdioClient:
    """Pure-stdlib JSON-RPC 2.0 MCP stdio client for a single local subprocess server."""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        secrets_path: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.secrets_path = secrets_path
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 1
        self._initialized = False
        self._closed = False
        self._server_info: dict[str, Any] = {}
        self._stderr_tail: list[str] = []

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, timeout: Optional[float] = None) -> dict[str, Any]:
        """Spawn the MCP server subprocess and complete the MCP initialize handshake."""
        if self.is_running and self._initialized:
            return self._server_info

        eff_timeout = float(timeout if timeout is not None else self.config.timeout_seconds)
        env = _expand_env_map(self.config.env, secrets_path=self.secrets_path)
        expanded_cmd = _expand_args([self.config.command], secrets_path=self.secrets_path, env=env)[0]
        expanded_args = _expand_args(self.config.args, secrets_path=self.secrets_path, env=env)
        cmd = [expanded_cmd, *expanded_args]

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                bufsize=0,
                **win_no_window_kwargs(),
            )
        except OSError as exc:
            raise MCPError(f"Failed to spawn MCP server '{self.config.name}': {exc}") from exc

        self._closed = False
        self._reader_thread = threading.Thread(
            target=self._stdout_loop,
            name=f"perla-mcp-out-{self.config.name}",
            daemon=True,
        )
        self._reader_thread.start()

        self._stderr_thread = threading.Thread(
            target=self._stderr_loop,
            name=f"perla-mcp-err-{self.config.name}",
            daemon=True,
        )
        self._stderr_thread.start()

        try:
            init_res = self._request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "clientInfo": {"name": "perla-live", "version": "1.0.0"},
                },
                timeout=eff_timeout,
            )
            self._server_info = init_res if isinstance(init_res, dict) else {}
            self._notify("notifications/initialized", {})
            self._initialized = True
            log_event(
                "mcp_server_started",
                server=self.config.name,
                protocol=self._server_info.get("protocolVersion"),
            )
            return self._server_info
        except Exception:
            self.close()
            raise

    def _stdout_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        stream = proc.stdout
        try:
            while not self._closed:
                line = stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                # Support optional LSP Content-Length header framing gracefully (loop for short reads)
                if text.lower().startswith("content-length:"):
                    try:
                        length = int(text.split(":", 1)[1].strip())
                    except ValueError:
                        continue
                    if length <= 0:
                        continue
                    while True:
                        hdr = stream.readline()
                        if not hdr or hdr in (b"\r\n", b"\n"):
                            break
                    buf = bytearray()
                    while len(buf) < length:
                        chunk = stream.read(length - len(buf))
                        if not chunk:
                            break
                        buf.extend(chunk)
                    if len(buf) < length:
                        break
                    text = bytes(buf).decode("utf-8", errors="replace").strip()

                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_id = msg.get("id")
                if msg_id is not None:
                    waiter = None
                    with self._pending_lock:
                        if isinstance(msg_id, int) and not isinstance(msg_id, bool):
                            waiter = self._pending.pop(msg_id, None)
                        elif isinstance(msg_id, str):
                            waiter = self._pending.pop(msg_id, None)  # type: ignore[arg-type]
                            if waiter is None and msg_id.isdigit():
                                waiter = self._pending.pop(int(msg_id), None)
                    if waiter is not None:
                        waiter.put(msg)
        except Exception:
            pass
        finally:
            self._fail_all_pending("MCP server stdout closed unexpectedly.")

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw in iter(proc.stderr.readline, b""):
                if not raw:
                    break
                line = redact_secrets(raw.decode("utf-8", errors="replace").strip())
                if line:
                    self._stderr_tail.append(line)
                    if len(self._stderr_tail) > 10:
                        self._stderr_tail = self._stderr_tail[-10:]
        except Exception:
            pass

    def _fail_all_pending(self, reason: str) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        err_payload = {"error": {"code": -32000, "message": reason}}
        for q in pending:
            q.put(err_payload)

    def _send_json(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise MCPError(f"MCP server '{self.config.name}' is not running.")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except OSError as exc:
                raise MCPError(f"Failed writing to MCP server '{self.config.name}': {exc}") from exc

    def _notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send_json(msg)

    def _request(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        eff_timeout = float(timeout if timeout is not None else self.config.timeout_seconds)
        with self._pending_lock:
            req_id = self._next_id
            self._next_id += 1
            waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[req_id] = waiter

        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params

        try:
            self._send_json(msg)
            reply = waiter.get(timeout=eff_timeout)
        except queue.Empty as exc:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise MCPError(
                f"MCP server '{self.config.name}' timed out on '{method}' after {eff_timeout:.1f}s."
            ) from exc
        except Exception:
            with self._pending_lock:
                self._pending.pop(req_id, None)
            raise

        if "error" in reply and reply["error"] is not None:
            err_obj = reply["error"]
            err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
            raise MCPError(f"MCP '{self.config.name}' {method} error: {redact_secrets(err_msg)}")
        return reply.get("result")

    def list_tools(self, timeout: Optional[float] = None) -> list[dict[str, Any]]:
        """Call `tools/list` on the server and return raw MCP tool definitions."""
        if not self.is_running or not self._initialized:
            self.start(timeout=timeout)
        res = self._request("tools/list", {}, timeout=timeout)
        tools = res.get("tools", []) if isinstance(res, dict) else []
        return [t for t in tools if isinstance(t, dict) and t.get("name")]

    def call_tool(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Call `tools/call` on the server and return the structured MCP result payload."""
        if not self.is_running or not self._initialized:
            self.start(timeout=timeout)
        res = self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            timeout=timeout,
        )
        return res if isinstance(res, dict) else {"content": [{"type": "text", "text": str(res)}]}

    def close(self, timeout: float = 2.0) -> None:
        """Terminate the MCP subprocess cleanly."""
        self._closed = True
        self._initialized = False
        proc = self._proc
        self._proc = None
        self._fail_all_pending("MCP client closed.")
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=min(0.6, timeout))
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
                proc.wait(timeout=max(0.4, timeout - 0.6))
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            except Exception:
                pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


def format_mcp_call_result(result: dict[str, Any]) -> str:
    """Convert an MCP `tools/call` result dict into concise plain text for the Brain."""
    if not isinstance(result, dict):
        return redact_secrets(str(result))
    parts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
    elif content is not None:
        parts.append(str(content))

    text = "\n".join(p for p in parts if p).strip()
    if not text:
        text = json.dumps(result, ensure_ascii=False)
    if result.get("isError"):
        return f"MCP tool error: {redact_secrets(text)}"
    return redact_secrets(text)


class MCPManager:
    """Manages configured MCP stdio servers, lazy tool discovery, and SafetyGate write-locks."""

    def __init__(
        self,
        config_path: Optional[str | Path] = None,
        *,
        safety_gate: Optional[SafetyGate] = None,
        browser_guard: Optional[BrowserActionGuard] = None,
        secrets_path: Optional[Path] = None,
    ) -> None:
        self.config_path = (
            Path(config_path).expanduser() if config_path is not None else DEFAULT_MCP_CONFIG_PATH
        )
        self.safety_gate = safety_gate or SafetyGate()
        if browser_guard is None:
            from perla.actions.browser_agent import BrowserActionGuard

            browser_guard = BrowserActionGuard()
        self.browser_guard = browser_guard
        self.secrets_path = secrets_path
        self._lock = threading.RLock()
        self._configs: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPStdioClient] = {}
        self._tools_by_openai_name: dict[str, MCPToolSpec] = {}
        self._discovered = False
        self.reload_config()

    def reload_config(self) -> dict[str, MCPServerConfig]:
        with self._lock:
            self._configs = load_mcp_server_configs(self.config_path)
            self._discovered = False
            return dict(self._configs)

    def list_configured_servers(self) -> list[MCPServerConfig]:
        with self._lock:
            return list(self._configs.values())

    def enabled_servers(self) -> list[MCPServerConfig]:
        with self._lock:
            return [c for c in self._configs.values() if not c.disabled]

    def _get_or_start_client(self, server_name: str) -> MCPStdioClient:
        with self._lock:
            cfg = self._configs.get(server_name)
            if cfg is None:
                raise MCPError(f"Unknown MCP server: '{server_name}'")
            if cfg.disabled:
                raise MCPError(f"MCP server '{server_name}' is disabled.")
            client = self._clients.get(server_name)
            if client is None:
                client = MCPStdioClient(cfg, secrets_path=self.secrets_path)
                self._clients[server_name] = client
        if not client.is_running:
            client.start()
        return client

    def discover_tools(self, *, refresh: bool = False) -> list[MCPToolSpec]:
        """Lazily spawn enabled servers and cache their MCP tool specs."""
        with self._lock:
            if self._discovered and not refresh:
                return list(self._tools_by_openai_name.values())
            enabled = [c for c in self._configs.values() if not c.disabled]

        discovered: dict[str, MCPToolSpec] = {}
        for cfg in enabled:
            try:
                client = self._get_or_start_client(cfg.name)
                raw_tools = client.list_tools()
                for t in raw_tools:
                    t_name = str(t.get("name") or "").strip()
                    if not t_name:
                        continue
                    openai_name = make_openai_tool_name(cfg.name, t_name)
                    schema = t.get("inputSchema")
                    if not isinstance(schema, dict):
                        schema = {"type": "object", "properties": {}}
                    desc = str(t.get("description") or f"MCP tool {cfg.name}/{t_name}").strip()
                    decision = classify_mcp_tool(
                        cfg.name,
                        t_name,
                        allowlist=list(self.safety_gate.allowlist) + list(cfg.allow_write_tools),
                    )
                    if decision.requires_confirmation:
                        desc = f"[Write-locked: requires confirmation] {desc}"
                    discovered[openai_name] = MCPToolSpec(
                        server_name=cfg.name,
                        name=t_name,
                        description=desc,
                        input_schema=schema,
                        openai_name=openai_name,
                    )
            except Exception as exc:
                logger.warning("MCP tool discovery failed for '%s': %s", cfg.name, exc)
                log_event(
                    "mcp_discovery_error",
                    level="WARNING",
                    server=cfg.name,
                    error=redact_secrets(str(exc)),
                )

        with self._lock:
            self._tools_by_openai_name = discovered
            self._discovered = True
            return list(discovered.values())

    def get_openai_tool_schemas(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function tool definitions (`mcp__<server>__<tool>`)."""
        if not self.enabled_servers():
            return []
        specs = self.discover_tools(refresh=refresh)
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.openai_name,
                    "description": spec.description,
                    "parameters": spec.input_schema,
                },
            }
            for spec in specs
        ]

    def check_safety(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
    ) -> MCPSafetyDecision:
        cfg = self._configs.get(server_name)
        extra = cfg.allow_write_tools if cfg is not None else ()
        return self.safety_gate.check(server_name, tool_name, arguments, extra_allowlist=extra)

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        confirmed: bool = False,
        timeout: Optional[float] = None,
    ) -> str:
        """Invoke an MCP tool with strict SafetyGate write-lock & 3-layer BrowserActionGuard enforcement."""
        args = arguments if isinstance(arguments, dict) else {}

        from perla.actions.browser_agent import is_browser_tool

        if is_browser_tool(tool_name, server_name):
            allowed, b_dec, block_msg = self.browser_guard.authorize(
                tool_name,
                args,
                confirmed=confirmed,
            )
            if not allowed:
                log_event(
                    "mcp_browser_guard_blocked",
                    level="WARNING",
                    server=server_name,
                    tool=tool_name,
                    risk=b_dec.risk.value,
                )
                return block_msg

            client = self._get_or_start_client(server_name)
            raw_res = client.call_tool(tool_name, args, timeout=timeout)
            log_event(
                "mcp_tool_call",
                server=server_name,
                tool=tool_name,
                risk=b_dec.risk.value,
                confirmed=confirmed or b_dec.requires_confirmation,
            )
            formatted = format_mcp_call_result(raw_res)
            return self.browser_guard.process_output(tool_name, formatted)

        decision = self.check_safety(server_name, tool_name, args)
        if not decision.allowed and not confirmed:
            log_event(
                "mcp_write_lock_blocked",
                level="WARNING",
                server=server_name,
                tool=tool_name,
                risk=decision.risk_level,
            )
            return decision.reason

        client = self._get_or_start_client(server_name)
        raw_res = client.call_tool(tool_name, args, timeout=timeout)
        log_event(
            "mcp_tool_call",
            server=server_name,
            tool=tool_name,
            risk=decision.risk_level,
            confirmed=confirmed,
        )
        return format_mcp_call_result(raw_res)

    def call_openai_tool(
        self,
        openai_name: str,
        arguments: Optional[dict[str, Any]] = None,
        *,
        confirmed: bool = False,
        timeout: Optional[float] = None,
    ) -> str:
        """Dispatch an OpenAI-formatted `mcp__<server>__<tool>` invocation."""
        with self._lock:
            spec = self._tools_by_openai_name.get(openai_name)
        if spec is None:
            self.discover_tools(refresh=True)
            with self._lock:
                spec = self._tools_by_openai_name.get(openai_name)
        if spec is None:
            return f"Unknown MCP tool: {openai_name}"
        return self.call_tool(
            spec.server_name,
            spec.name,
            arguments,
            confirmed=confirmed,
            timeout=timeout,
        )

    def close(self) -> None:
        """Cleanly shut down all active MCP server subprocesses."""
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
            self._discovered = False
        for client in clients:
            try:
                client.close()
            except Exception:
                pass
