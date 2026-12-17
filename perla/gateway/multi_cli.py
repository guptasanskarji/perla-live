"""Minimal macOS AppleScript execution helper used by quick local controls."""

from __future__ import annotations

import subprocess


class MultiCLIGateway:
    """Utility namespace providing safe macOS osascript execution."""

    @staticmethod
    def _osascript(script: str, timeout: float = 5.0) -> tuple[bool, str]:
        """Run a short AppleScript snippet and return ``(ok, output_or_error)``."""
        try:
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode == 0:
                return True, proc.stdout.strip()
            return False, (proc.stderr or proc.stdout).strip()
        except Exception as exc:
            return False, str(exc)
