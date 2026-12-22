"""GitHub CI Watchdog & PR Assistant for Perla.

Monitors opt-in GitHub repositories configured via `config.yaml` (`github_watchdog.repos`)
or `PERLA_GITHUB_REPOS` in environment / `~/.perla/secrets.env` (comma-separated).

Security guarantees:
  - ZERO personal repositories are ever hardcoded in tracked repo files.
  - Every repo slug is strictly validated against `^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$`
    and rejects leading `-` flags or `..` path traversal segments.
  - Uses `gh api` (no shell, list argv) when `gh` CLI is available, or pure-stdlib
    `urllib.request` to `https://api.github.com/repos/<owner>/<repo>/...` using optional
    `GITHUB_PERSONAL_ACCESS_TOKEN` / `GITHUB_TOKEN` from env or `~/.perla/secrets.env`.
  - Enforces a strict shared monotonic deadline (`<= 8s`) across all network calls.
  - Passes all outputs and error strings through `redact_secrets()`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from perla.brain.providers import DEFAULT_SECRETS_PATH, load_secrets_env
from perla.utils.logging_manager import redact_secrets
from perla.utils.subprocess_utils import win_no_window_kwargs

logger = logging.getLogger(__name__)

REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
MAX_DEADLINE_SECONDS = 8.0
DEFAULT_LOOKBACK_HOURS = 24.0

_STATUS_CMD_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"(?:github|ci)\s+status(?:\s+(?:batao|bata\s+do|dikhao|check(?:\s+karo)?))?"
    r"|github\s+alerts?(?:\s+(?:batao|bata\s+do|dikhao|check(?:\s+karo)?))?"
    r")$",
    re.IGNORECASE,
)

_FAILED_WORKFLOWS_CMD_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"failed\s+(?:workflows?|ci|actions?|runs?)(?:\s+(?:batao|bata\s+do|dikhao|check(?:\s+karo)?))?"
    r"|(?:ci|github)\s+failures?(?:\s+(?:batao|bata\s+do|dikhao))?"
    r")$",
    re.IGNORECASE,
)

_OPEN_PRS_CMD_RE = re.compile(
    r"^(?:please\s+|perla\s+)?"
    r"(?:"
    r"open\s+(?:prs?|pull\s+requests?)(?:\s+(?:batao|bata\s+do|dikhao|list(?:\s+karo)?))?"
    r"|github\s+(?:prs?|pull\s+requests?)(?:\s+(?:batao|bata\s+do|dikhao))?"
    r")$",
    re.IGNORECASE,
)


def validate_repo_slug(slug: str) -> Optional[str]:
    """Strictly validate a GitHub `owner/repo` slug against injection and traversal."""
    if not isinstance(slug, str) or not slug or not REPO_SLUG_RE.fullmatch(slug):
        return None
    owner, repo = slug.split("/", 1)
    if not owner or not repo:
        return None
    if owner.startswith("-") or repo.startswith("-"):
        return None
    if owner in (".", "..") or repo in (".", ".."):
        return None
    if ".." in owner or ".." in repo:
        return None
    return f"{owner}/{repo}"


@dataclass(frozen=True)
class FailedWorkflowRun:
    repo: str
    name: str
    branch: str = ""
    run_number: Optional[int] = None
    updated_at: str = ""
    html_url: str = ""


@dataclass(frozen=True)
class OpenPullRequest:
    repo: str
    number: int
    title: str
    author: str = ""
    draft: bool = False
    html_url: str = ""


@dataclass(frozen=True)
class GitHubCommandResult:
    """Outcome of handling a GitHub CI / PR voice or Telegram command."""

    matched: bool
    action: str = ""
    title: str = "Perla · GitHub"
    message: str = ""
    speak: bool = True


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    val = str(raw or "").strip()
    if not val:
        return None
    if val.endswith("Z"):
        val = val[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(val)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_failed_runs(
    repo: str,
    payload: Any,
    *,
    now: datetime,
    lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
) -> list[FailedWorkflowRun]:
    if isinstance(payload, dict):
        raw_runs = payload.get("workflow_runs")
    elif isinstance(payload, list):
        raw_runs = payload
    else:
        raw_runs = None
    if not isinstance(raw_runs, list):
        return []

    cutoff = now - timedelta(hours=max(1.0, float(lookback_hours)))
    failures: list[FailedWorkflowRun] = []
    for item in raw_runs:
        if not isinstance(item, dict):
            continue
        conclusion = str(item.get("conclusion") or "").strip().lower()
        if conclusion != "failure":
            continue
        ts = (
            _parse_iso_utc(item.get("updated_at"))
            or _parse_iso_utc(item.get("created_at"))
            or _parse_iso_utc(item.get("run_started_at"))
        )
        if ts is not None and ts < cutoff:
            continue
        name = redact_secrets(str(item.get("name") or item.get("display_title") or "Workflow").strip())
        branch = redact_secrets(str(item.get("head_branch") or "").strip())
        run_num_raw = item.get("run_number")
        try:
            run_num = int(run_num_raw) if run_num_raw is not None else None
        except (TypeError, ValueError):
            run_num = None
        url = redact_secrets(str(item.get("html_url") or "").strip())
        failures.append(
            FailedWorkflowRun(
                repo=repo,
                name=name or "Workflow",
                branch=branch,
                run_number=run_num,
                updated_at=str(item.get("updated_at") or item.get("created_at") or ""),
                html_url=url,
            )
        )
    return failures


def _extract_open_prs(repo: str, payload: Any) -> list[OpenPullRequest]:
    if not isinstance(payload, list):
        return []
    prs: list[OpenPullRequest] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        state = str(item.get("state") or "open").strip().lower()
        if state != "open":
            continue
        try:
            num = int(item.get("number") or 0)
        except (TypeError, ValueError):
            num = 0
        title = redact_secrets(str(item.get("title") or "Untitled PR").strip())
        user_obj = item.get("user")
        author = redact_secrets(
            str(user_obj.get("login") if isinstance(user_obj, dict) else "").strip()
        )
        prs.append(
            OpenPullRequest(
                repo=repo,
                number=num,
                title=title or "Untitled PR",
                author=author,
                draft=bool(item.get("draft", False)),
                html_url=redact_secrets(str(item.get("html_url") or "").strip()),
            )
        )
    return prs


class GitHubWatchdog:
    """Bounded, read-only GitHub CI Watchdog & Open PR assistant."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        repos: Optional[list[str]] = None,
        secrets_path: Optional[str | Path] = None,
        environ: Optional[dict[str, str]] = None,
        timeout_seconds: float = MAX_DEADLINE_SECONDS,
        lookback_hours: float = DEFAULT_LOOKBACK_HOURS,
        fetcher_fn: Optional[Callable[[str, str, float], Any]] = None,
        clock_fn: Optional[Callable[[], datetime]] = None,
        gh_binary: Optional[str] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._configured_repos: list[str] = list(repos or [])
        self.secrets_path = (
            Path(secrets_path).expanduser()
            if secrets_path is not None
            else DEFAULT_SECRETS_PATH
        )
        self._environ = environ
        self.timeout_seconds = max(0.5, min(MAX_DEADLINE_SECONDS, float(timeout_seconds)))
        self.lookback_hours = max(1.0, float(lookback_hours))
        self._fetcher_fn = fetcher_fn
        self._clock_fn = clock_fn or (lambda: datetime.now(timezone.utc))
        self._gh_binary = gh_binary

    def _now_utc(self) -> datetime:
        dt = self._clock_fn()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def _env_map(self) -> dict[str, str]:
        return self._environ if self._environ is not None else dict(os.environ)

    def _resolve_token(self) -> str:
        env_map = self._env_map()
        for key in ("GITHUB_PERSONAL_ACCESS_TOKEN", "GITHUB_TOKEN"):
            val = (env_map.get(key) or "").strip()
            if val:
                return val
        sec = load_secrets_env(self.secrets_path)
        for key in ("GITHUB_PERSONAL_ACCESS_TOKEN", "GITHUB_TOKEN"):
            val = (sec.get(key) or "").strip()
            if val:
                return val
        return ""

    def resolve_repos(self) -> list[str]:
        """Resolve and strictly validate configured repos from config + PERLA_GITHUB_REPOS."""
        candidates: list[str] = list(self._configured_repos)

        env_map = self._env_map()
        raw_env = (env_map.get("PERLA_GITHUB_REPOS") or "").strip()
        if not raw_env:
            sec = load_secrets_env(self.secrets_path)
            raw_env = (sec.get("PERLA_GITHUB_REPOS") or "").strip()
        if raw_env:
            for part in raw_env.split(","):
                if part.strip():
                    candidates.append(part.strip())

        valid: list[str] = []
        seen: set[str] = set()
        for raw in candidates:
            slug = validate_repo_slug(str(raw or "").strip())
            if slug is None:
                logger.warning("GitHubWatchdog rejected invalid repo slug: %r", redact_secrets(str(raw)))
                continue
            low = slug.lower()
            if low not in seen:
                seen.add(low)
                valid.append(slug)
        return valid

    def _fetch_via_gh(self, api_path: str, timeout: float) -> tuple[bool, Any]:
        gh_bin = self._gh_binary if self._gh_binary is not None else shutil.which("gh")
        if not gh_bin:
            return (False, None)
        try:
            proc = subprocess.run(
                [gh_bin, "api", "-H", "Accept: application/vnd.github+json", api_path],
                capture_output=True,
                text=True,
                timeout=max(0.5, float(timeout)),
                **win_no_window_kwargs(),
            )
            if proc.returncode != 0:
                logger.debug("gh api failed (%s): %s", proc.returncode, redact_secrets((proc.stderr or "")[:200]))
                return (False, None)
            return (True, json.loads(proc.stdout or "null"))
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            logger.debug("gh api exception: %s", redact_secrets(str(exc)))
            return (False, None)

    def _fetch_via_urllib(self, api_path: str, timeout: float) -> tuple[bool, Any]:
        url = f"https://api.github.com/{api_path.lstrip('/')}"
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "perla-live-github-watchdog",
        }
        token = self._resolve_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=max(0.5, float(timeout))) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return (True, json.loads(raw))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            logger.debug("GitHub API urllib error for %s: %s", api_path, redact_secrets(str(exc)))
            return (False, None)

    def _fetch_endpoint(self, repo: str, endpoint: str, deadline: float) -> Any:
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            return None

        slug = validate_repo_slug(repo)
        if slug is None:
            return None

        if self._fetcher_fn is not None:
            try:
                return self._fetcher_fn(slug, endpoint, remaining)
            except Exception as exc:
                logger.debug("GitHubWatchdog fetcher_fn error: %s", redact_secrets(str(exc)))
                return None

        if endpoint == "actions/runs":
            api_path = f"repos/{slug}/actions/runs?per_page=10"
        elif endpoint == "pulls":
            api_path = f"repos/{slug}/pulls?state=open&per_page=10"
        else:
            return None

        ok, data = self._fetch_via_gh(api_path, remaining)
        if ok:
            return data

        rem_after = deadline - time.monotonic()
        if rem_after <= 0.25:
            return None
        ok_http, data_http = self._fetch_via_urllib(api_path, rem_after)
        return data_http if ok_http else None

    def _fetch_snapshot_with_stats(
        self,
        *,
        include_runs: bool = True,
        include_prs: bool = True,
    ) -> tuple[list[str], list[FailedWorkflowRun], list[OpenPullRequest], int, int]:
        """Fetch failed CI runs (last 24h) and open PRs with succeeded/failed endpoint counters."""
        if not self.enabled:
            return ([], [], [], 0, 0)
        repos = self.resolve_repos()
        if not repos:
            return ([], [], [], 0, 0)

        now = self._now_utc()
        deadline = time.monotonic() + self.timeout_seconds
        failed_runs: list[FailedWorkflowRun] = []
        open_prs: list[OpenPullRequest] = []
        succeeded_calls = 0
        failed_calls = 0

        for repo in repos:
            if include_runs:
                if time.monotonic() >= deadline:
                    failed_calls += 1
                else:
                    runs_payload = self._fetch_endpoint(repo, "actions/runs", deadline)
                    if runs_payload is not None:
                        succeeded_calls += 1
                        failed_runs.extend(
                            _extract_failed_runs(
                                repo,
                                runs_payload,
                                now=now,
                                lookback_hours=self.lookback_hours,
                            )
                        )
                    else:
                        failed_calls += 1
            if include_prs:
                if time.monotonic() >= deadline:
                    failed_calls += 1
                else:
                    prs_payload = self._fetch_endpoint(repo, "pulls", deadline)
                    if prs_payload is not None:
                        succeeded_calls += 1
                        open_prs.extend(_extract_open_prs(repo, prs_payload))
                    else:
                        failed_calls += 1

        return (repos, failed_runs, open_prs, succeeded_calls, failed_calls)

    def fetch_snapshot(
        self,
        *,
        include_runs: bool = True,
        include_prs: bool = True,
    ) -> tuple[list[str], list[FailedWorkflowRun], list[OpenPullRequest]]:
        """Fetch failed CI runs (last 24h) and open PRs across all valid repos within one shared deadline."""
        repos, failed_runs, open_prs, _succeeded, _failed = self._fetch_snapshot_with_stats(
            include_runs=include_runs,
            include_prs=include_prs,
        )
        return (repos, failed_runs, open_prs)

    def build_briefing_summary(self) -> str:
        """Return empty string if unconfigured/unreachable/clean, or a crisp 1-sentence Hinglish Morning Briefing alert."""
        if not self.enabled:
            return ""
        repos = self.resolve_repos()
        if not repos:
            return ""

        _, failed_runs, open_prs, succeeded_calls, _failed_calls = self._fetch_snapshot_with_stats(
            include_runs=True,
            include_prs=True,
        )
        if succeeded_calls == 0 or (not failed_runs and not open_prs):
            return ""

        parts: list[str] = []
        if failed_runs:
            top = failed_runs[0]
            if len(failed_runs) == 1:
                parts.append(f"{top.repo} mein 1 failed CI workflow ({top.name})")
            else:
                parts.append(f"{len(failed_runs)} failed CI workflows (latest: {top.repo} {top.name})")
        if open_prs:
            if len(open_prs) == 1:
                pr = open_prs[0]
                parts.append(f"{pr.repo} mein 1 open PR (#{pr.number} {pr.title[:48]})")
            else:
                parts.append(f"{len(open_prs)} open PRs")

        summary = f"GitHub alert: {' aur '.join(parts)} hain."
        return redact_secrets(summary)

    def _format_unconfigured(self) -> str:
        return (
            "Abhi koi GitHub repo configured nahi hai. "
            "config.yaml mein github_watchdog.repos ya ~/.perla/secrets.env mein "
            "PERLA_GITHUB_REPOS=owner/repo set karo."
        )

    def _format_unreachable(self, repos: list[str]) -> str:
        return (
            f"GitHub API abhi unreachable hai ({len(repos)} repo check nahi ho paye — "
            "internet, gh auth, ya GITHUB_TOKEN check karo)."
        )

    def _format_failed_runs(
        self,
        repos: list[str],
        failed_runs: list[FailedWorkflowRun],
        *,
        failed_calls: int = 0,
    ) -> str:
        note = f" ({failed_calls} API call fail hui)" if failed_calls > 0 else ""
        if not failed_runs:
            return f"Pichle 24 ghante mein koi failed workflow nahi mila ({len(repos)} repo checked){note}."
        lines = [f"Failed CI workflows (last 24h, {len(failed_runs)}){note}:"]
        for run in failed_runs[:6]:
            br = f" [{run.branch}]" if run.branch else ""
            num = f" #{run.run_number}" if run.run_number is not None else ""
            lines.append(f"- {run.repo}: {run.name}{num}{br}")
        return redact_secrets("\n".join(lines))

    def _format_open_prs(
        self,
        repos: list[str],
        open_prs: list[OpenPullRequest],
        *,
        failed_calls: int = 0,
    ) -> str:
        note = f" ({failed_calls} API call fail hui)" if failed_calls > 0 else ""
        if not open_prs:
            return f"Abhi koi open PR nahi hai ({len(repos)} repo checked){note}."
        lines = [f"Open PRs ({len(open_prs)}){note}:"]
        for pr in open_prs[:6]:
            draft_tag = " [draft]" if pr.draft else ""
            author_tag = f" by {pr.author}" if pr.author else ""
            lines.append(f"- {pr.repo} #{pr.number}: {pr.title}{draft_tag}{author_tag}")
        return redact_secrets("\n".join(lines))

    def _format_combined_status(
        self,
        repos: list[str],
        failed_runs: list[FailedWorkflowRun],
        open_prs: list[OpenPullRequest],
        *,
        failed_calls: int = 0,
    ) -> str:
        if not failed_runs and not open_prs:
            if failed_calls > 0:
                return (
                    f"GitHub partial status ({len(repos)} repo): koi failed CI ya open PR nahi mila, "
                    f"lekin {failed_calls} API call(s) fail hui."
                )
            return f"GitHub sab green hai! {len(repos)} repo mein koi failed CI ya open PR nahi hai."
        parts: list[str] = []
        if failed_runs:
            top = failed_runs[0]
            parts.append(f"{len(failed_runs)} failed CI workflow(s) (latest: {top.repo} - {top.name})")
        else:
            parts.append("0 failed CI workflows")
        if open_prs:
            top_pr = open_prs[0]
            parts.append(f"{len(open_prs)} open PR(s) (top: {top_pr.repo} #{top_pr.number} {top_pr.title[:50]})")
        else:
            parts.append("0 open PRs")
        if failed_calls > 0:
            parts.append(f"{failed_calls} API call(s) failed")
        return redact_secrets(f"GitHub status ({len(repos)} repo): " + "; ".join(parts) + ".")

    def handle(self, text: str, *, source: str = "voice") -> GitHubCommandResult:
        """Match and execute GitHub CI / PR commands for voice or Telegram."""
        del source  # Read-only status query safe for both voice and Telegram
        clean = (text or "").strip().strip(" ?!.,")
        if not clean:
            return GitHubCommandResult(matched=False)

        if _FAILED_WORKFLOWS_CMD_RE.match(clean):
            if not self.enabled:
                return GitHubCommandResult(
                    matched=True,
                    action="failed_workflows",
                    message="GitHub Watchdog abhi config mein disabled hai.",
                )
            repos, failed_runs, _, succeeded_calls, failed_calls = self._fetch_snapshot_with_stats(
                include_runs=True,
                include_prs=False,
            )
            if not repos:
                return GitHubCommandResult(
                    matched=True,
                    action="failed_workflows",
                    message=self._format_unconfigured(),
                )
            if succeeded_calls == 0:
                return GitHubCommandResult(
                    matched=True,
                    action="failed_workflows",
                    title="Perla · GitHub CI",
                    message=self._format_unreachable(repos),
                )
            return GitHubCommandResult(
                matched=True,
                action="failed_workflows",
                title="Perla · GitHub CI",
                message=self._format_failed_runs(repos, failed_runs, failed_calls=failed_calls),
            )

        if _OPEN_PRS_CMD_RE.match(clean):
            if not self.enabled:
                return GitHubCommandResult(
                    matched=True,
                    action="open_prs",
                    message="GitHub Watchdog abhi config mein disabled hai.",
                )
            repos, _, open_prs, succeeded_calls, failed_calls = self._fetch_snapshot_with_stats(
                include_runs=False,
                include_prs=True,
            )
            if not repos:
                return GitHubCommandResult(
                    matched=True,
                    action="open_prs",
                    message=self._format_unconfigured(),
                )
            if succeeded_calls == 0:
                return GitHubCommandResult(
                    matched=True,
                    action="open_prs",
                    title="Perla · GitHub PRs",
                    message=self._format_unreachable(repos),
                )
            return GitHubCommandResult(
                matched=True,
                action="open_prs",
                title="Perla · GitHub PRs",
                message=self._format_open_prs(repos, open_prs, failed_calls=failed_calls),
            )

        if _STATUS_CMD_RE.match(clean):
            if not self.enabled:
                return GitHubCommandResult(
                    matched=True,
                    action="status",
                    message="GitHub Watchdog abhi config mein disabled hai.",
                )
            repos, failed_runs, open_prs, succeeded_calls, failed_calls = self._fetch_snapshot_with_stats(
                include_runs=True,
                include_prs=True,
            )
            if not repos:
                return GitHubCommandResult(
                    matched=True,
                    action="status",
                    message=self._format_unconfigured(),
                )
            if succeeded_calls == 0:
                return GitHubCommandResult(
                    matched=True,
                    action="status",
                    title="Perla · GitHub Status",
                    message=self._format_unreachable(repos),
                )
            return GitHubCommandResult(
                matched=True,
                action="status",
                title="Perla · GitHub Status",
                message=self._format_combined_status(repos, failed_runs, open_prs, failed_calls=failed_calls),
            )

        return GitHubCommandResult(matched=False)
