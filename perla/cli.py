"""CLI entrypoint module for `perla` / `perla-live` (forwards to `perla.live_pty.main`)."""

from __future__ import annotations

from perla.live_pty import main, resolve_launch_backend

__all__ = ["main", "resolve_launch_backend"]

if __name__ == "__main__":
    main()
