"""Multimodal Vision client reusing Standalone Brain's provider registry and stdlib SSE client."""

from __future__ import annotations

import base64
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from perla.brain.clause_splitter import ClauseSplitter
from perla.brain.providers import (
    PROVIDERS,
    ResolvedProvider,
    is_ollama_reachable,
    resolve_api_key,
)
from perla.brain.streaming_client import (
    AuthError,
    BrainClientError,
    OpenAICompatStreamingClient,
    ProviderUnavailableError,
    RateLimitError,
)
from perla.config import BrainConfig
from perla.utils.logging_manager import log_event, redact_secrets

logger = logging.getLogger(__name__)

VISION_FALLBACK_ORDER: tuple[str, ...] = ("gemini", "nvidia", "groq", "ollama")

VISION_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "nvidia": "qwen/qwen2.5-vl-72b-instruct",
    "groq": "meta-llama/llama-4-scout-17b-16e-instruct",
    "ollama": "qwen2.5vl:7b",
    "openai-compat": "gpt-4o-mini",
}

VISION_SYSTEM_PROMPT = (
    "You are Perla, a warm, concise voice assistant inspecting the user's screen. "
    "Answer in 1 to 3 short spoken sentences matching the user's English or Roman-Hinglish tone. "
    "Focus directly on the error, UI element, or content they asked about. Never output markdown tables or raw code fences."
)

NO_VISION_PROVIDER_MESSAGE = (
    "Koi multimodal vision provider ready nahi hai. "
    "~/.perla/secrets.env mein GEMINI_API_KEY, NVIDIA_API_KEY ya GROQ_API_KEY set karo, ya Ollama qwen2.5vl chalao."
)


@dataclass
class VisionResult:
    text: str = ""
    provider: str = ""
    model: str = ""
    clauses: list[str] = field(default_factory=list)
    ttft_ms: Optional[float] = None
    total_ms: float = 0.0
    cancelled: bool = False
    error: str = ""


def _resolve_single_vision_provider(
    name: str,
    *,
    config: Optional[BrainConfig] = None,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
) -> Optional[ResolvedProvider]:
    key_name = (name or "").strip().lower()
    spec = PROVIDERS.get(key_name)
    if spec is None:
        return None

    env_map = environ if environ is not None else os.environ
    base_url = spec.base_url
    env_var = spec.api_key_env
    model = VISION_DEFAULT_MODELS.get(key_name, spec.default_model)

    if config is not None and key_name == "openai-compat":
        if config.base_url:
            base_url = config.base_url.rstrip("/")
        if config.api_key_env:
            env_var = config.api_key_env

    if key_name == "ollama":
        if host_override := (env_map.get("OLLAMA_BASE_URL") or "").strip():
            base_url = host_override.rstrip("/")
        if model_override := (env_map.get("PERLA_OLLAMA_VISION_MODEL") or "").strip():
            model = model_override

    sec_path = secrets_path if secrets_path is not None else (
        getattr(config, "secrets_file", None) if config is not None else None
    )
    api_key = resolve_api_key(env_var, secrets_path=sec_path, environ=environ)

    return ResolvedProvider(
        name=spec.name,
        display_name=spec.display_name,
        base_url=base_url.rstrip("/"),
        model=model,
        api_key=api_key,
        requires_api_key=spec.requires_api_key,
        supports_tools=False,
    )


def resolve_vision_provider_chain(
    config: Optional[BrainConfig] = None,
    *,
    requested: Optional[str] = None,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
    ollama_probe: Optional[Callable[[str], bool]] = None,
) -> list[ResolvedProvider]:
    """Resolve ordered vision-capable providers (auto cascade: gemini -> nvidia -> groq -> ollama)."""
    target = (requested or (config.provider if config is not None else "auto") or "auto").strip().lower()
    probe = ollama_probe or is_ollama_reachable

    if target == "auto":
        order = list(VISION_FALLBACK_ORDER)
        if config is not None and config.fallback_order:
            for p in config.fallback_order:
                pl = (p or "").strip().lower()
                if pl in VISION_DEFAULT_MODELS and pl not in order:
                    order.append(pl)
        available: list[ResolvedProvider] = []
        seen: set[str] = set()
        for name in order:
            if name in seen:
                continue
            seen.add(name)
            resolved = _resolve_single_vision_provider(
                name,
                config=config,
                secrets_path=secrets_path,
                environ=environ,
            )
            if resolved is None:
                continue
            if resolved.requires_api_key:
                if resolved.api_key:
                    available.append(resolved)
            else:
                if probe(resolved.base_url):
                    available.append(resolved)
        return available

    resolved = _resolve_single_vision_provider(
        target,
        config=config,
        secrets_path=secrets_path,
        environ=environ,
    )
    if resolved is None:
        return []
    if resolved.requires_api_key and not resolved.api_key:
        return []
    return [resolved]


def build_vision_messages(
    prompt: str,
    image_bytes: bytes,
    *,
    mime_type: str = "image/jpeg",
    system_prompt: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal messages with base64 ``image_url`` data URI."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_uri = f"data:{mime_type};base64,{b64}"
    clean_prompt = (prompt or "").strip() or "Tell me what is on my screen and highlight anything important."
    return [
        {"role": "system", "content": (system_prompt or VISION_SYSTEM_PROMPT).strip()},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": clean_prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]


def _try_local_mlx_vlm(
    image_bytes: bytes,
    prompt: str,
    *,
    model_id: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
) -> Optional[str]:
    """Optional lazy-loaded local `mlx-vlm` fallback when installed on Apple Silicon."""
    try:
        import mlx_vlm  # type: ignore[import-not-found]
    except ImportError:
        return None

    import gc

    from perla.stt.whisper_mlx import clear_mlx_cache, configure_mlx_cache_limit

    configure_mlx_cache_limit()
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tf.write(image_bytes)
        tmp_path = Path(tf.name)
    model = None
    processor = None
    try:
        model, processor = mlx_vlm.load(model_id)
        out = mlx_vlm.generate(model, processor, prompt, image=[str(tmp_path)], max_tokens=256)
        text = str(getattr(out, "text", out) or "").strip()
        return text or None
    except Exception as exc:
        logger.debug("Optional local mlx-vlm inference failed: %s", exc)
        return None
    finally:
        model = None
        processor = None
        gc.collect()
        clear_mlx_cache()
        try:
            tmp_path.unlink()
        except OSError:
            pass


class VisionClient:
    """Streams multimodal screen analysis using OpenAI-compatible vision endpoints + auto-failover."""

    def __init__(
        self,
        config: Optional[BrainConfig] = None,
        *,
        client: Optional[OpenAICompatStreamingClient] = None,
        environ: Optional[dict[str, str]] = None,
        ollama_probe: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.config = config or BrainConfig()
        self.client = client or OpenAICompatStreamingClient()
        self._environ = environ
        self._ollama_probe = ollama_probe

    def get_provider_chain(self, provider_override: Optional[str] = None) -> list[ResolvedProvider]:
        return resolve_vision_provider_chain(
            self.config,
            requested=provider_override,
            secrets_path=self.config.secrets_file,
            environ=self._environ,
            ollama_probe=self._ollama_probe,
        )

    def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        *,
        mime_type: str = "image/jpeg",
        on_token: Optional[Callable[[str], None]] = None,
        on_clause: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        provider_override: Optional[str] = None,
        system_prompt: Optional[str] = None,
        allow_local_mlx_vlm: bool = False,
    ) -> VisionResult:
        """Send an image + prompt to the vision provider cascade with clause streaming & failover."""
        t0 = time.monotonic()
        if not image_bytes:
            return VisionResult(error="empty_image", total_ms=0.0)

        chain = self.get_provider_chain(provider_override=provider_override)
        messages = build_vision_messages(
            prompt,
            image_bytes,
            mime_type=mime_type,
            system_prompt=system_prompt,
        )

        errors: list[str] = []
        for idx, provider in enumerate(chain):
            if cancel_event is not None and cancel_event.is_set():
                return VisionResult(
                    provider=provider.name,
                    model=provider.model,
                    cancelled=True,
                    total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )

            splitter = ClauseSplitter()
            emitted_clauses: list[str] = []

            def _handle_token(tok: str, _s: ClauseSplitter = splitter) -> None:
                if cancel_event is not None and cancel_event.is_set():
                    return
                if on_token is not None:
                    on_token(tok)
                for clause in _s.feed(tok):
                    emitted_clauses.append(clause)
                    if on_clause is not None:
                        on_clause(clause)

            try:
                res = self.client.stream_chat(
                    provider,
                    messages,
                    tools=None,
                    temperature=min(0.4, self.config.temperature),
                    max_tokens=self.config.max_tokens,
                    timeout=self.config.timeout_seconds,
                    on_token=_handle_token,
                    cancel_event=cancel_event,
                )
                if res.cancelled:
                    return VisionResult(
                        text=res.content,
                        provider=provider.name,
                        model=provider.model,
                        clauses=emitted_clauses,
                        ttft_ms=res.ttft_ms,
                        total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                        cancelled=True,
                    )
                for clause in splitter.flush():
                    emitted_clauses.append(clause)
                    if on_clause is not None:
                        on_clause(clause)

                text = (res.content or "").strip()
                log_event(
                    "vision_turn",
                    provider=provider.name,
                    model=provider.model,
                    ttft_ms=res.ttft_ms,
                    total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                    image_kb=round(len(image_bytes) / 1024.0, 1),
                )
                return VisionResult(
                    text=text,
                    provider=provider.name,
                    model=provider.model,
                    clauses=emitted_clauses,
                    ttft_ms=res.ttft_ms,
                    total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )
            except (RateLimitError, ProviderUnavailableError, AuthError, BrainClientError) as exc:
                err_msg = redact_secrets(str(exc))
                errors.append(f"{provider.name}: {err_msg}")
                has_next = (idx + 1) < len(chain)
                log_event(
                    "vision_failover" if has_next else "vision_error",
                    level="WARNING" if has_next else "ERROR",
                    provider=provider.name,
                    model=provider.model,
                    status_code=exc.status_code,
                    error=err_msg,
                )
                if emitted_clauses:
                    return VisionResult(
                        text=" ".join(emitted_clauses),
                        provider=provider.name,
                        model=provider.model,
                        clauses=emitted_clauses,
                        total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                        error=err_msg,
                    )
                continue

        if allow_local_mlx_vlm:
            local_out = _try_local_mlx_vlm(image_bytes, prompt)
            if local_out:
                if on_token is not None:
                    on_token(local_out)
                if on_clause is not None:
                    on_clause(local_out)
                return VisionResult(
                    text=local_out,
                    provider="mlx-vlm",
                    model="local",
                    clauses=[local_out],
                    total_ms=round((time.monotonic() - t0) * 1000.0, 1),
                )

        fallback = (
            NO_VISION_PROVIDER_MESSAGE
            if not chain
            else "Abhi vision model se screen analyze nahi ho paya. Thodi der baad dobara try karo."
        )
        if on_token is not None:
            on_token(fallback)
        if on_clause is not None:
            on_clause(fallback)
        return VisionResult(
            text=fallback,
            clauses=[fallback],
            total_ms=round((time.monotonic() - t0) * 1000.0, 1),
            error="; ".join(errors) if errors else "no_vision_provider",
        )
