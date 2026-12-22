"""Opt-in Custom Plugin SDK for Perla (`~/.perla/plugins/*.py`)."""

from perla.plugins.loader import (
    DEFAULT_PLUGINS_DIR,
    LoadedPlugin,
    PluginManager,
    PluginResult,
)

__all__ = [
    "DEFAULT_PLUGINS_DIR",
    "LoadedPlugin",
    "PluginManager",
    "PluginResult",
]
