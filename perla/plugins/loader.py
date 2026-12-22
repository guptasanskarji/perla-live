"""Custom Plugin SDK loader and safe execution engine (`~/.perla/plugins/*.py`).

Plugin contract:
  Each `.py` file placed in `~/.perla/plugins/` defines:
    - `PLUGIN_NAME: str`
    - `PLUGIN_DESCRIPTION: str`
    - optional `REMOTE_SAFE: bool = False`
    - `def handle(text: str, context: dict[str, Any]) -> Optional[str | dict[str, Any] | PluginResult]`

Security guarantees:
  - Files starting with `_` or non-`.py` files are skipped.
  - Symlinks whose resolved target escapes `plugins_dir` are strictly rejected.
  - All exceptions during plugin load AND execution are caught and logged so a buggy
    plugin can NEVER crash Perla.
  - When `source == "telegram"`, `check_remote_safety(text)` is enforced FIRST and
    ONLY plugins declaring `REMOTE_SAFE = True` are invoked.
  - All plugin text output is passed through `redact_secrets()`.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from perla.utils.logging_manager import redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_PLUGINS_DIR = Path.home() / ".perla" / "plugins"


@dataclass(frozen=True)
class LoadedPlugin:
    """Metadata and callable handle for one validated user plugin."""

    name: str
    description: str
    filename: str
    path: Path
    remote_safe: bool
    handle_fn: Callable[[str, dict[str, Any]], Any]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "filename": self.filename,
            "remote_safe": self.remote_safe,
        }


@dataclass(frozen=True)
class PluginResult:
    """Normalized result returned by `PluginManager.handle()`."""

    matched: bool
    plugin_name: str = ""
    title: str = "Perla · Plugin"
    message: str = ""
    speak: bool = True


def _is_within_directory(candidate: Path, root: Path) -> bool:
    """Return True strictly when resolved `candidate` stays inside resolved `root`."""
    try:
        resolved_root = root.resolve()
        resolved_cand = candidate.resolve()
    except OSError:
        return False
    try:
        return os.path.commonpath([str(resolved_root), str(resolved_cand)]) == str(resolved_root)
    except ValueError:
        return False


def _run_remote_safety_check(text: str) -> tuple[bool, str]:
    from perla.bridge.telegram import check_remote_safety

    return check_remote_safety(text)


class PluginManager:
    """Discovers, validates, and safely executes opt-in `~/.perla/plugins/*.py` plugins."""

    def __init__(
        self,
        plugins_dir: Optional[str | Path] = None,
        *,
        auto_load: bool = True,
    ) -> None:
        self._explicit_dir = Path(plugins_dir).expanduser() if plugins_dir is not None else None
        self._lock = threading.RLock()
        self._plugins: list[LoadedPlugin] = []
        self._load_errors: list[dict[str, str]] = []
        self._loaded_module_names: list[str] = []
        self._load_counter: int = 0
        if auto_load:
            self.reload()

    @property
    def plugins_dir(self) -> Path:
        return self._explicit_dir if self._explicit_dir is not None else DEFAULT_PLUGINS_DIR

    @property
    def plugins(self) -> list[LoadedPlugin]:
        with self._lock:
            return list(self._plugins)

    @property
    def load_errors(self) -> list[dict[str, str]]:
        with self._lock:
            return [dict(e) for e in self._load_errors]

    def list_plugins(self) -> list[dict[str, Any]]:
        """Return JSON-safe metadata for all loaded plugins (used by Dashboard `/api/plugins`)."""
        with self._lock:
            return [p.to_metadata() for p in self._plugins]

    def unload(self) -> None:
        """Unload all tracked plugin modules from memory and `sys.modules`."""
        with self._lock:
            for mod_name in self._loaded_module_names:
                sys.modules.pop(mod_name, None)
            self._loaded_module_names = []
            self._plugins = []
            self._load_errors = []

    def reload(self) -> list[LoadedPlugin]:
        """Discover and safely load all valid `.py` plugins from `plugins_dir`."""
        pdir = self.plugins_dir
        loaded: list[LoadedPlugin] = []
        errors: list[dict[str, str]] = []
        new_mod_names: list[str] = []

        if not pdir.is_dir():
            with self._lock:
                for old_mod in self._loaded_module_names:
                    sys.modules.pop(old_mod, None)
                self._loaded_module_names = []
                self._plugins = []
                self._load_errors = []
            return []

        try:
            entries = sorted(pdir.iterdir(), key=lambda p: p.name.lower())
        except OSError as exc:
            logger.warning("Could not list plugins directory %s: %s", pdir, exc)
            with self._lock:
                for old_mod in self._loaded_module_names:
                    sys.modules.pop(old_mod, None)
                self._loaded_module_names = []
                self._plugins = []
                self._load_errors = [{"file": str(pdir), "error": redact_secrets(str(exc))}]
            return []

        for entry in entries:
            name = entry.name
            if name.startswith("_") or entry.suffix.lower() != ".py":
                continue

            # Strictly block symlink escapes outside plugins_dir
            if not _is_within_directory(entry, pdir):
                msg = f"Rejected plugin '{name}': resolved path escapes {pdir}"
                logger.warning(msg)
                errors.append({"file": name, "error": "symlink_escape_rejected"})
                continue

            try:
                resolved_entry = entry.resolve()
            except OSError as exc:
                errors.append({"file": name, "error": redact_secrets(str(exc))})
                continue

            if not resolved_entry.is_file():
                continue

            mod_name = ""
            try:
                with self._lock:
                    self._load_counter += 1
                    mod_name = f"perla_user_plugin_{self._load_counter}_{entry.stem}"
                spec = importlib.util.spec_from_file_location(mod_name, str(resolved_entry))
                if spec is None or spec.loader is None:
                    errors.append({"file": name, "error": "invalid_module_spec"})
                    continue
                module = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = module
                spec.loader.exec_module(module)
            except Exception as exc:
                if mod_name:
                    sys.modules.pop(mod_name, None)
                logger.warning("Failed to load plugin '%s': %s", name, redact_secrets(str(exc)))
                errors.append({"file": name, "error": redact_secrets(str(exc))})
                continue

            handle_fn = getattr(module, "handle", None)
            if not callable(handle_fn):
                sys.modules.pop(mod_name, None)
                logger.warning("Skipped plugin '%s': missing callable handle(text, context)", name)
                errors.append({"file": name, "error": "missing_handle_callable"})
                continue

            raw_plugin_name = getattr(module, "PLUGIN_NAME", "")
            plugin_name = str(raw_plugin_name).strip() if isinstance(raw_plugin_name, str) else ""
            if not plugin_name:
                plugin_name = entry.stem

            raw_desc = getattr(module, "PLUGIN_DESCRIPTION", "")
            description = str(raw_desc).strip() if isinstance(raw_desc, str) else ""
            remote_safe = bool(getattr(module, "REMOTE_SAFE", False))

            new_mod_names.append(mod_name)
            loaded.append(
                LoadedPlugin(
                    name=redact_secrets(plugin_name),
                    description=redact_secrets(description),
                    filename=name,
                    path=resolved_entry,
                    remote_safe=remote_safe,
                    handle_fn=handle_fn,
                )
            )

        with self._lock:
            for old_mod in self._loaded_module_names:
                sys.modules.pop(old_mod, None)
            self._loaded_module_names = new_mod_names
            self._plugins = loaded
            self._load_errors = errors
        return list(loaded)

    def handle(
        self,
        text: str,
        *,
        source: str = "voice",
        context: Optional[dict[str, Any]] = None,
    ) -> PluginResult:
        """Invoke loaded plugins in deterministic order, isolating all errors and remote safety."""
        clean = (text or "").strip()
        if not clean:
            return PluginResult(matched=False)

        src = (source or "voice").strip().lower()
        is_remote = src not in ("voice", "local")
        if is_remote:
            safe, _reason = _run_remote_safety_check(clean)
            if not safe:
                return PluginResult(matched=False)

        with self._lock:
            plugins = list(self._plugins)

        if not plugins:
            return PluginResult(matched=False)

        ctx: dict[str, Any] = dict(context or {})
        ctx["source"] = src

        for plugin in plugins:
            if is_remote and not plugin.remote_safe:
                continue
            try:
                raw_res = plugin.handle_fn(clean, dict(ctx))
            except Exception as exc:
                logger.warning(
                    "Plugin '%s' raised an exception and was safely isolated: %s",
                    plugin.name,
                    redact_secrets(str(exc)),
                )
                continue

            if raw_res is None:
                continue

            if isinstance(raw_res, PluginResult):
                if not raw_res.matched:
                    continue
                redacted_name = redact_secrets((raw_res.plugin_name or "").strip()) or plugin.name
                return PluginResult(
                    matched=True,
                    plugin_name=redacted_name,
                    title=redact_secrets(raw_res.title or f"Perla · {plugin.name}"),
                    message=redact_secrets((raw_res.message or "").strip()),
                    speak=bool(raw_res.speak),
                )

            if isinstance(raw_res, str):
                msg = raw_res.strip()
                if not msg:
                    continue
                return PluginResult(
                    matched=True,
                    plugin_name=plugin.name,
                    title=f"Perla · {plugin.name}",
                    message=redact_secrets(msg),
                    speak=True,
                )

            if isinstance(raw_res, dict):
                if not bool(raw_res.get("matched", True)):
                    continue
                msg = str(raw_res.get("message") or raw_res.get("text") or "").strip()
                if not msg:
                    continue
                return PluginResult(
                    matched=True,
                    plugin_name=plugin.name,
                    title=redact_secrets(str(raw_res.get("title") or f"Perla · {plugin.name}")),
                    message=redact_secrets(msg),
                    speak=bool(raw_res.get("speak", True)),
                )

        return PluginResult(matched=False)
