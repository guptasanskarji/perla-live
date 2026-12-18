"""Zero-dependency local Visual Control Center (`http://127.0.0.1:7788`) for Perla."""

from perla.web.dashboard import (
    ALLOWED_SECRET_KEYS,
    DEFAULT_DASHBOARD_PORT,
    DashboardPaths,
    DashboardServer,
    main,
)

__all__ = [
    "ALLOWED_SECRET_KEYS",
    "DEFAULT_DASHBOARD_PORT",
    "DashboardPaths",
    "DashboardServer",
    "main",
]
