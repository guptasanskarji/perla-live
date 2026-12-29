"""Floating HUD + menu bar + global hotkey bridge for Perla (macOS Swift HUD / Windows Tkinter HUD)."""

from __future__ import annotations

import inspect
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from perla.utils.subprocess_utils import win_no_window_kwargs

logger = logging.getLogger(__name__)


def resolve_ui_asset(filename: str, base_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate a UI binary or Swift source in `base_dir/ui/` or wheel-bundled `perla/_bundled/ui/`."""
    if base_dir is not None:
        local = Path(base_dir) / "ui" / filename
        if local.is_file():
            return local
    bundled = Path(__file__).resolve().parent.parent / "_bundled" / "ui" / filename
    if bundled.is_file():
        return bundled
    return None


class PerlaHUD:
    """
    Manages the ultra-light native macOS Dynamic Island pill + menu bar app (`ui/perla-hud`).

    Supports two-way JSON IPC:
    - stdin:  Python -> HUD state updates, live captions, real-time mic waveform level,
              latency summary, active voice, and dry-run status.
    - stdout: HUD -> Python actions (`toggle_mute`, `toggle_speaker_mute`, `push_to_talk`,
              `ptt_hold_start`, `ptt_hold_end`, `ptt_hold_release_to_auto`, `dictate_toggle`,
              `stop_now`, `capture_screen`, `set_voice`, `set_mode`, `toggle_dry_run`,
              `run_diagnostics`, `quit`).
    """

    def __init__(
        self,
        base_dir: Path,
        enabled: bool = True,
        position: str = "top-right",
        on_action: Optional[Callable[..., None]] = None,
        on_dictate_toggle: Optional[Callable[[], None]] = None,
    ) -> None:
        self.base_dir = base_dir
        self.enabled = enabled and sys.platform in ("darwin", "win32")
        self.position = position
        self.on_action = on_action
        self.on_dictate_toggle = on_dictate_toggle
        self.binary_path = base_dir / "ui" / "perla-hud"
        self._proc: Optional[subprocess.Popen[str]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()
        self._last_level_ts: float = 0.0

    def resolve_source_path(self) -> Optional[Path]:
        """Locate `PerlaHUD.swift` in the repo checkout or wheel-bundled `perla/_bundled/ui/`."""
        return resolve_ui_asset("PerlaHUD.swift", base_dir=self.base_dir)

    def _resolve_launch_command(self) -> Optional[list[str]]:
        """Return the platform-specific HUD command, or None if unavailable."""
        if sys.platform == "darwin":
            if self.binary_path.is_file():
                return [str(self.binary_path), "--position", self.position]
            bundled_bin = Path(__file__).resolve().parent.parent / "_bundled" / "ui" / "perla-hud"
            if bundled_bin.is_file():
                return [str(bundled_bin), "--position", self.position]
            src = self.resolve_source_path()
            if src is not None:
                logger.warning(
                    "Perla HUD binary not found at %s (Swift source available at %s)",
                    self.binary_path,
                    src,
                )
            else:
                logger.warning("Perla HUD binary not found at %s", self.binary_path)
            return None
        if sys.platform == "win32":
            return [sys.executable, "-m", "perla.ui.windows_hud", "--position", self.position]
        return None

    def start(self) -> bool:
        """Launch the floating HUD overlay + menu bar process."""
        if not self.enabled:
            return False
        cmd = self._resolve_launch_command()
        if not cmd:
            return False

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                **win_no_window_kwargs(),
            )
            self._reader_thread = threading.Thread(
                target=self._read_actions,
                name="perla-hud-ipc",
                daemon=True,
            )
            self._reader_thread.start()
            logger.info("Perla HUD started (pid=%d, position=%s)", self._proc.pid, self.position)
            return True
        except Exception as e:
            logger.warning("Failed to start Perla HUD: %s", e)
            self._proc = None
            return False

    def _invoke_action(self, action: str, value: Optional[str]) -> None:
        if value is not None:
            logger.info("HUD action received: %s (value=%s)", action, value)
        else:
            logger.info("HUD action received: %s", action)
        if action == "dictate_toggle" and self.on_dictate_toggle is not None:
            try:
                self.on_dictate_toggle()
            except Exception as e:
                logger.warning("HUD dictate_toggle callback error: %s", e, exc_info=True)
            return
        if self.on_action is None:
            return
        try:
            sig = inspect.signature(self.on_action)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if has_varargs or len(params) >= 2:
                self.on_action(action, value)
            else:
                self.on_action(action)
        except Exception as e:
            logger.warning("HUD action handler error (%s): %s", action, e, exc_info=True)

    def _read_actions(self) -> None:
        """Read JSON action/event payloads emitted by hover buttons, menu bar, or global hotkeys."""
        proc = self._proc
        if not proc or not proc.stdout:
            return
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                action = payload.get("action") or payload.get("event")
                value = payload.get("value")
                if isinstance(action, str) and action:
                    self._invoke_action(action, value if isinstance(value, str) else None)
        except Exception as e:
            logger.debug("HUD action reader stopped: %s", e)

    def _send(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if not proc or proc.poll() is not None or not proc.stdin:
            return
        with self._write_lock:
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
            except Exception as e:
                logger.debug("HUD write failed: %s", e)

    def send_level(self, level: float, min_interval: float = 0.06) -> None:
        """Stream real-time mic amplitude (0.0..1.0) to the HUD waveform bars (throttled ~16 Hz)."""
        now = time.monotonic()
        if now - self._last_level_ts < min_interval:
            return
        self._last_level_ts = now
        clamped = max(0.0, min(1.0, float(level)))
        self._send({"level": round(clamped, 3)})

    def update(
        self,
        state: Optional[str] = None,
        title: Optional[str] = None,
        subtitle: Optional[str] = None,
        backend: Optional[str] = None,
        *,
        latency: Optional[str] = None,
        voice: Optional[str] = None,
        dry_run: Optional[bool] = None,
        mode: Optional[str] = None,
        speaker_muted: Optional[bool] = None,
    ) -> None:
        """Send a live state / caption / menu-bar metadata update to the floating HUD."""
        payload: dict[str, Any] = {}
        if state is not None:
            payload["state"] = state
        if title is not None:
            payload["title"] = title
        if subtitle is not None:
            payload["subtitle"] = subtitle[:240]
        if backend is not None:
            payload["backend"] = backend
        if latency is not None:
            payload["latency"] = latency
        if voice is not None:
            payload["voice"] = voice
        if dry_run is not None:
            payload["dry_run"] = dry_run
        if mode is not None:
            payload["mode"] = mode
        if speaker_muted is not None:
            payload["speaker_muted"] = speaker_muted
        if payload:
            self._send(payload)

    def stop(self) -> None:
        """Cleanly terminate the floating HUD overlay and close IPC pipes."""
        proc = self._proc
        self._proc = None
        if not proc:
            return
        try:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=0.8)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.8)
                except Exception:
                    pass
        finally:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
