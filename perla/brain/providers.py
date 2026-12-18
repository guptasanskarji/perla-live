"""Provider registry, ~/.perla/secrets.env loader, and auto-failover chain for Perla's Standalone Brain."""

from __future__ import annotations

import os
import socket
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from perla.config import BrainConfig

DEFAULT_SECRETS_PATH = Path.home() / ".perla" / "secrets.env"
DEFAULT_FALLBACK_ORDER: tuple[str, ...] = ("groq", "gemini", "nvidia", "ollama")
STANDALONE_BACKENDS: frozenset[str] = frozenset(
    {"auto", "groq", "gemini", "nvidia", "ollama", "openai-compat", "apple-fm"}
)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    display_name: str
    base_url: str
    default_model: str
    api_key_env: str
    requires_api_key: bool = True
    supports_tools: bool = True


@dataclass(frozen=True)
class ResolvedProvider:
    name: str
    display_name: str
    base_url: str
    model: str
    api_key: str
    requires_api_key: bool = True
    supports_tools: bool = True


PROVIDERS: dict[str, ProviderSpec] = {
    "groq": ProviderSpec(
        name="groq",
        display_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
        requires_api_key=True,
        supports_tools=True,
    ),
    "gemini": ProviderSpec(
        name="gemini",
        display_name="Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemini-2.5-flash",
        api_key_env="GEMINI_API_KEY",
        requires_api_key=True,
        supports_tools=True,
    ),
    "nvidia": ProviderSpec(
        name="nvidia",
        display_name="NVIDIA NIM",
        base_url="https://integrate.api.nvidia.com/v1",
        default_model="meta/llama-3.3-70b-instruct",
        api_key_env="NVIDIA_API_KEY",
        requires_api_key=True,
        supports_tools=True,
    ),
    "ollama": ProviderSpec(
        name="ollama",
        display_name="Ollama Local",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen2.5:7b",
        api_key_env="OLLAMA_API_KEY",
        requires_api_key=False,
        supports_tools=True,
    ),
    "openai-compat": ProviderSpec(
        name="openai-compat",
        display_name="OpenAI-Compatible",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        requires_api_key=True,
        supports_tools=True,
    ),
    "apple-fm": ProviderSpec(
        name="apple-fm",
        display_name="Apple FoundationModels",
        base_url="apple-fm://local",
        default_model="apple-foundation-model",
        api_key_env="",
        requires_api_key=False,
        supports_tools=False,
    ),
}


def is_standalone_backend(backend: str) -> bool:
    """Return True if backend should run via Perla's built-in Standalone Streaming Brain."""
    return (backend or "").strip().lower() in STANDALONE_BACKENDS


def load_secrets_env(path: Optional[str | Path] = None) -> dict[str, str]:
    """Parse KEY=VALUE secrets from `~/.perla/secrets.env` without ever logging values."""
    target = Path(path).expanduser() if path is not None else DEFAULT_SECRETS_PATH
    if not target.is_file():
        return {}
    secrets: dict[str, str] = {}
    try:
        raw_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}

    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if val:
            secrets[key] = val
    return secrets


def resolve_api_key(
    env_name: str,
    *,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
) -> str:
    """Look up an API key from environment variables first, then `~/.perla/secrets.env`."""
    if not env_name:
        return ""
    env_map = environ if environ is not None else os.environ
    val = (env_map.get(env_name) or "").strip()
    if val:
        return val
    # Convenience alias for Google Gemini key
    if env_name == "GEMINI_API_KEY":
        alt = (env_map.get("GOOGLE_API_KEY") or "").strip()
        if alt:
            return alt

    file_secrets = load_secrets_env(secrets_path)
    val = (file_secrets.get(env_name) or "").strip()
    if val:
        return val
    if env_name == "GEMINI_API_KEY":
        return (file_secrets.get("GOOGLE_API_KEY") or "").strip()
    return ""


def is_ollama_reachable(
    base_url: str = "http://127.0.0.1:11434/v1",
    timeout: float = 0.35,
) -> bool:
    """Fast non-blocking TCP check to see if local Ollama daemon is listening."""
    try:
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def is_apple_fm_available() -> bool:
    """Return True if macOS 26+ Apple FoundationModels is available on this device."""
    from perla.brain.apple_fm import AppleFoundationModelsClient

    ok, _reason = AppleFoundationModelsClient().check_availability()
    return ok


def _resolve_single(
    name: str,
    *,
    config: Optional[BrainConfig] = None,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
    allow_model_override: bool = False,
) -> Optional[ResolvedProvider]:
    key_name = (name or "").strip().lower()
    spec = PROVIDERS.get(key_name)
    if spec is None:
        return None

    env_var = spec.api_key_env
    base_url = spec.base_url
    model = spec.default_model

    if config is not None:
        if key_name == "openai-compat":
            if config.base_url:
                base_url = config.base_url.rstrip("/")
            if config.api_key_env:
                env_var = config.api_key_env
        if allow_model_override and config.model:
            model = config.model

    # Optional per-provider model/base_url env overrides (e.g. PERLA_OLLAMA_MODEL, OLLAMA_HOST)
    env_map = environ if environ is not None else os.environ
    if key_name == "ollama":
        if host_override := (env_map.get("OLLAMA_BASE_URL") or "").strip():
            base_url = host_override.rstrip("/")
        if model_override := (env_map.get("PERLA_OLLAMA_MODEL") or "").strip():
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
        supports_tools=spec.supports_tools,
    )


def detect_available_providers(
    *,
    config: Optional[BrainConfig] = None,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
    ollama_probe: Optional[Callable[[str], bool]] = None,
    apple_fm_probe: Optional[Callable[[], bool]] = None,
) -> list[ResolvedProvider]:
    """Detect all configured/reachable standalone providers in fallback order."""
    order = (
        list(config.fallback_order)
        if (config is not None and config.fallback_order)
        else list(DEFAULT_FALLBACK_ORDER)
    )
    probe = ollama_probe or is_ollama_reachable
    fm_probe = apple_fm_probe or is_apple_fm_available
    available: list[ResolvedProvider] = []
    seen: set[str] = set()

    for name in order:
        low = (name or "").strip().lower()
        if not low or low in seen:
            continue
        seen.add(low)
        resolved = _resolve_single(
            low,
            config=config,
            secrets_path=secrets_path,
            environ=environ,
            allow_model_override=False,
        )
        if resolved is None:
            continue
        if resolved.name == "apple-fm":
            if fm_probe():
                available.append(resolved)
        elif resolved.requires_api_key:
            if resolved.api_key:
                available.append(resolved)
        else:
            if probe(resolved.base_url):
                available.append(resolved)
    return available


def resolve_provider_chain(
    config: Optional[BrainConfig] = None,
    *,
    requested: Optional[str] = None,
    secrets_path: Optional[str | Path] = None,
    environ: Optional[dict[str, str]] = None,
    ollama_probe: Optional[Callable[[str], bool]] = None,
    apple_fm_probe: Optional[Callable[[], bool]] = None,
) -> list[ResolvedProvider]:
    """Resolve the ordered list of providers to try for a turn."""
    target = (requested or (config.provider if config is not None else "auto") or "auto").strip().lower()
    if target == "auto":
        return detect_available_providers(
            config=config,
            secrets_path=secrets_path,
            environ=environ,
            ollama_probe=ollama_probe,
            apple_fm_probe=apple_fm_probe,
        )

    resolved = _resolve_single(
        target,
        config=config,
        secrets_path=secrets_path,
        environ=environ,
        allow_model_override=True,
    )
    if resolved is None:
        return []
    if resolved.requires_api_key and not resolved.api_key:
        return []
    return [resolved]
