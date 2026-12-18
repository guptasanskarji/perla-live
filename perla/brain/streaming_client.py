"""Pure-stdlib OpenAI-compatible SSE streaming client with tool-calling & instant barge-in cancel."""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from perla.brain.providers import ResolvedProvider
from perla.utils.logging_manager import redact_secrets


class BrainClientError(RuntimeError):
    """Base error raised by the OpenAI-compatible streaming client."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(redact_secrets(message))
        self.provider = provider
        self.status_code = status_code


class RateLimitError(BrainClientError):
    """Raised on HTTP 429 rate-limit responses (triggers auto-failover)."""


class AuthError(BrainClientError):
    """Raised on HTTP 401/403 authentication/authorization failures."""


class ProviderUnavailableError(BrainClientError):
    """Raised on HTTP 5xx, timeouts, DNS errors, or connection failures."""


@dataclass
class StreamResult:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    cancelled: bool = False
    ttft_ms: Optional[float] = None
    total_ms: float = 0.0


def parse_sse_stream(
    lines: Iterable[bytes | str],
    *,
    on_token: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    start_ts: Optional[float] = None,
) -> StreamResult:
    """
    Parse OpenAI-compatible SSE `chat.completions` lines incrementally.

    Supports both `delta.content` streaming tokens and incremental `delta.tool_calls` assembly,
    and aborts immediately when `cancel_event` is set.
    """
    t0 = start_ts if start_ts is not None else time.monotonic()
    content_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    finish_reason = ""
    ttft_ms: Optional[float] = None
    cancelled = False

    for raw_line in lines:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            line = raw_line.strip()

        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue

        payload_str = line[5:].strip()
        if not payload_str:
            continue
        if payload_str == "[DONE]":
            break

        try:
            payload = json.loads(payload_str)
        except json.JSONDecodeError:
            continue

        if not isinstance(payload, dict):
            continue

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            continue

        choice = choices[0] if isinstance(choices[0], dict) else {}
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])

        delta = choice.get("delta")
        if not isinstance(delta, dict):
            # Some providers emit non-streamed `message` inside SSE fallback
            msg = choice.get("message")
            if isinstance(msg, dict):
                delta = msg
            else:
                continue

        token = delta.get("content")
        if isinstance(token, str) and token:
            if ttft_ms is None:
                ttft_ms = (time.monotonic() - t0) * 1000.0
            content_parts.append(token)
            if on_token is not None:
                on_token(token)

        tc_deltas = delta.get("tool_calls")
        if isinstance(tc_deltas, list):
            for idx_pos, tc in enumerate(tc_deltas):
                if not isinstance(tc, dict):
                    continue
                tc_idx = int(tc.get("index", idx_pos))
                entry = tool_acc.setdefault(
                    tc_idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    entry["id"] = str(tc["id"])
                if tc.get("type"):
                    entry["type"] = str(tc["type"])
                fn = tc.get("function")
                if isinstance(fn, dict):
                    if fn.get("name"):
                        entry["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += str(fn["arguments"])

    tool_calls = [tool_acc[k] for k in sorted(tool_acc.keys()) if tool_acc[k]["function"]["name"]]
    for i, tc in enumerate(tool_calls):
        if not tc["id"]:
            tc["id"] = f"call_{i + 1}"

    return StreamResult(
        content="".join(content_parts),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        cancelled=cancelled,
        ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else None,
        total_ms=round((time.monotonic() - t0) * 1000.0, 1),
    )


class OpenAICompatStreamingClient:
    """Pure-stdlib streaming HTTP/HTTPS client for OpenAI-compatible chat completion APIs."""

    def __init__(self, user_agent: str = "perla-live/1.0") -> None:
        self.user_agent = user_agent

    def _open_connection(
        self,
        parsed: urllib.parse.ParseResult,
        timeout: float,
    ) -> http.client.HTTPConnection:
        host = parsed.hostname or ""
        if not host:
            raise ProviderUnavailableError("Invalid provider URL (missing host)")
        if parsed.scheme == "https":
            port = parsed.port or 443
            ctx = ssl.create_default_context()
            return http.client.HTTPSConnection(host, port, timeout=timeout, context=ctx)
        port = parsed.port or 80
        return http.client.HTTPConnection(host, port, timeout=timeout)

    def stream_chat(
        self,
        provider: ResolvedProvider,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.6,
        max_tokens: int = 512,
        timeout: float = 30.0,
        on_token: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> StreamResult:
        """Send a streaming chat completion request and yield tokens via `on_token`."""
        t0 = time.monotonic()
        if cancel_event is not None and cancel_event.is_set():
            return StreamResult(cancelled=True, total_ms=0.0)

        endpoint = f"{provider.base_url.rstrip('/')}/chat/completions"
        parsed = urllib.parse.urlparse(endpoint)
        path = parsed.path or "/v1/chat/completions"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        body: dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools and provider.supports_tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": self.user_agent,
        }
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"

        payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn = self._open_connection(parsed, timeout=timeout)

        # Lightweight watcher to abort active socket immediately on barge-in cancel
        watcher_stop = threading.Event()
        watcher_thread: Optional[threading.Thread] = None
        if cancel_event is not None:

            def _watch_cancel() -> None:
                while not watcher_stop.is_set():
                    if cancel_event.is_set():
                        sock = getattr(conn, "sock", None)
                        if sock is not None:
                            try:
                                sock.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        try:
                            conn.close()
                        except Exception:
                            pass
                        return
                    watcher_stop.wait(timeout=0.025)

            watcher_thread = threading.Thread(
                target=_watch_cancel,
                name="perla-sse-cancel",
                daemon=True,
            )
            watcher_thread.start()

        try:
            conn.request("POST", path, body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            status = resp.status

            if status == 429:
                detail = resp.read(512).decode("utf-8", errors="replace")
                raise RateLimitError(
                    f"{provider.name} rate limited (HTTP 429): {detail}",
                    provider=provider.name,
                    status_code=429,
                )
            if status in (401, 403):
                detail = resp.read(512).decode("utf-8", errors="replace")
                raise AuthError(
                    f"{provider.name} auth failed (HTTP {status}): {detail}",
                    provider=provider.name,
                    status_code=status,
                )
            if status >= 500:
                detail = resp.read(512).decode("utf-8", errors="replace")
                raise ProviderUnavailableError(
                    f"{provider.name} server error (HTTP {status}): {detail}",
                    provider=provider.name,
                    status_code=status,
                )
            if status >= 400:
                detail = resp.read(512).decode("utf-8", errors="replace")
                raise BrainClientError(
                    f"{provider.name} request failed (HTTP {status}): {detail}",
                    provider=provider.name,
                    status_code=status,
                )

            def _line_iter() -> Iterable[bytes]:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    line = resp.readline()
                    if not line:
                        return
                    yield line

            return parse_sse_stream(
                _line_iter(),
                on_token=on_token,
                cancel_event=cancel_event,
                start_ts=t0,
            )
        except BrainClientError:
            raise
        except (OSError, http.client.HTTPException, socket.timeout, TimeoutError) as exc:
            if cancel_event is not None and cancel_event.is_set():
                return StreamResult(
                    cancelled=True,
                    total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )
            raise ProviderUnavailableError(
                f"{provider.name} connection error: {exc}",
                provider=provider.name,
            ) from exc
        finally:
            watcher_stop.set()
            try:
                conn.close()
            except Exception:
                pass
            if watcher_thread is not None and watcher_thread.is_alive():
                watcher_thread.join(timeout=0.1)
