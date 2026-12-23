"""Universal Terminal & Build Hook Copilot ("Warp-in-Any-Terminal") for Perla.

Pure Python stdlib + ultra-lightweight opt-in shell hooks (zsh, bash, PowerShell):
- Strictly opt-in: NEVER touches user shell RC files unless explicitly invoked via
  `perla-doctor --install-shell-hook` or `perla-setup --install-shell-hook`.
- Defense-in-depth secret privacy: skips sensitive commands (`export`, `op`, `vault`,
  `ssh-add`, `gpg`, `security`, `passwd`, `aws configure`, `gh auth login`,
  `docker login`, `npm login`, `kubectl create secret`, `set -x`) and redacts inline
  secret env vars, CLI auth flags, and `Authorization:` headers both at the shell
  source AND again on every read in `ShellEventWatcher`.
- Zero-CPU idle watching via `stat()` (`inode` / `mtime_ns` / `size`) + bounded
  atomic rotation preserving `0600` permissions.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

from perla.utils.logging_manager import log_event, redact_secrets
from perla.utils.subprocess_utils import win_no_window_kwargs

logger = logging.getLogger(__name__)

DEFAULT_SHELL_EVENTS_PATH = Path.home() / ".perla" / "shell_events.jsonl"
DEFAULT_HOOK_DIR = Path.home() / ".perla" / "hooks"
HOOK_MARKER_START = "# >>> perla-shell-hook >>>"
HOOK_MARKER_END = "# <<< perla-shell-hook <<<"

DEFAULT_MAX_EVENTS = 200
MAX_CMD_CHARS = 1024
MAX_STDERR_TAIL_LINES = 30
MAX_STDERR_TAIL_BYTES = 2048

SUPPORTED_SHELLS: tuple[str, ...] = ("zsh", "bash", "powershell")

# Single-word sensitive commands completely ignored (never recorded or surfaced).
_SENSITIVE_SINGLE_CMDS: frozenset[str] = frozenset(
    {
        "ssh-add",
        "gpg",
        "gpg2",
        "security",
        "op",
        "vault",
        "export",
        "passwd",
    }
)

# Multi-token sensitive command prefixes (matched case-insensitively on leading tokens).
_SENSITIVE_MULTI_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("aws", "configure"),
    ("gh", "auth", "login"),
    ("docker", "login"),
    ("npm", "login"),
    ("kubectl", "create", "secret"),
)

# Wrapper commands that may precede the real command token.
_WRAPPER_CMDS: frozenset[str] = frozenset(
    {"sudo", "command", "builtin", "noglob", "nohup", "time", "env"}
)

_ENV_ASSIGN_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_SET_X_FLAG_RE = re.compile(r"^-[A-Za-z]*x[A-Za-z]*$")

_SECRET_ENV_ASSIGN_RE = re.compile(
    r"""(?P<prefix>^|[\s;|&])(?P<key>[A-Za-z_][A-Za-z0-9_]*)=(?P<val>"[^"]*"|'[^']*'|[^\s;|&]+)"""
)

_SECRET_ENV_KEY_SUFFIXES: tuple[str, ...] = (
    "_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_PASS",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_AUTH",
)
_SECRET_ENV_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "PASSWD",
        "APIKEY",
        "PRIVATE_KEY",
        "COOKIE",
    }
)

_AUTH_HEADER_DOUBLE_QUOTED_RE = re.compile(
    r'"(\s*(?:Authorization|X-API-Key|X-Auth-Token|Cookie)\s*:\s*)[^"]*"',
    re.IGNORECASE,
)
_AUTH_HEADER_SINGLE_QUOTED_RE = re.compile(
    r"'(\s*(?:Authorization|X-API-Key|X-Auth-Token|Cookie)\s*:\s*)[^']*'",
    re.IGNORECASE,
)
_AUTH_HEADER_UNQUOTED_RE = re.compile(
    r"((?:Authorization|X-API-Key|X-Auth-Token|Cookie)\s*:\s*)(?:(?:Bearer|Basic|Token|Digest)\s+)?[^\s\"';]+",
    re.IGNORECASE,
)

_LONG_SECRET_FLAG_RE = re.compile(
    r"""(?P<prefix>^|\s)(?P<flag>--(?:api[-_]?key|token|access[-_]?token|auth[-_]?token|bearer|password|passwd|secret|client[-_]?secret|auth))(?P<sep>=|\s+)(?P<val>"[^"]*"|'[^']*'|\S+)""",
    re.IGNORECASE,
)
_USER_CRED_FLAG_RE = re.compile(
    r"""(?P<prefix>^|\s)(?P<flag>--user|-u)(?P<sep>=|\s+)(?P<val>"[^":\s]+:[^"]*"|'[^':\s]+:[^']*'|[^\s"':]+:[^\s"']+)""",
    re.IGNORECASE,
)
_ATTACHED_USER_CRED_FLAG_RE = re.compile(
    r"""(?P<prefix>^|\s)-u(?P<val>"[^":\s]+:[^"]*"|'[^':\s]+:[^']*'|[^\s"':]+:[^\s"']+)"""
)
_SHORT_PASS_FLAG_RE = re.compile(
    r"""(?P<prefix>^|\s)(?P<flag>-p)(?P<sep>=|\s+)(?P<val>"[^"]*"|'[^']*'|\S+)"""
)
_ATTACHED_PASS_TOOLS: frozenset[str] = frozenset(
    {"mysql", "mariadb", "redis-cli", "7z", "unzip"}
)
_ATTACHED_SHORT_PASS_RE = re.compile(
    r"""(?P<prefix>^|\s)-p(?P<val>"[^"]*"|'[^']*'|[^\s=]\S*)"""
)
_SEGMENT_CAPTURE_RE = re.compile(r"(\s*(?:&&|\|\||;|\|)\s*)")

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _chmod_private_file(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _chmod_private_dir(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def _is_secret_env_key(key: str) -> bool:
    up = (key or "").strip().upper()
    if not up:
        return False
    if up in _SECRET_ENV_EXACT_KEYS:
        return True
    if up.startswith("AUTH"):
        return True
    return any(up.endswith(suf) for suf in _SECRET_ENV_KEY_SUFFIXES)


def _segment_is_sensitive(segment: str) -> bool:
    """Return True if a shell command segment invokes a sensitive command prefix."""
    text = (segment or "").strip()
    if not text:
        return False
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:
        tokens = text.split()
    if not tokens:
        return False

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_TOKEN_RE.match(tok):
            idx += 1
            continue
        base = os.path.basename(tok).lower()
        if base in _WRAPPER_CMDS:
            idx += 1
            # Skip short wrapper flags like `sudo -u root` or `env -i`
            while idx < len(tokens) and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if base == "sudo" and flag in ("-u", "-g", "-p", "-h", "-C"):
                    idx += 1
            continue
        break

    if idx >= len(tokens):
        return False

    remaining = [t.lower() for t in tokens[idx:]]
    cmd = os.path.basename(remaining[0])
    if cmd in _SENSITIVE_SINGLE_CMDS:
        return True

    # `set -x` / `set -ex` / `set -o xtrace`
    if cmd == "set":
        for i, arg in enumerate(remaining[1:], start=1):
            if _SET_X_FLAG_RE.match(arg):
                return True
            if arg == "-o" and i + 1 < len(remaining) and remaining[i + 1] == "xtrace":
                return True

    norm_head = (cmd, *remaining[1:])
    for prefix in _SENSITIVE_MULTI_PREFIXES:
        if len(norm_head) >= len(prefix) and norm_head[: len(prefix)] == prefix:
            return True

    return False


def _extract_segment_command(segment: str) -> str:
    """Return lowercase basename of the effective executable for a shell segment."""
    text = (segment or "").strip()
    if not text:
        return ""
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:
        tokens = text.split()
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if _ENV_ASSIGN_TOKEN_RE.match(tok):
            idx += 1
            continue
        base = os.path.basename(tok).lower()
        if base in _WRAPPER_CMDS:
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 1
                if base == "sudo" and flag in ("-u", "-g", "-p", "-h", "-C"):
                    idx += 1
            continue
        return base
    return ""


def _redact_attached_tool_passwords(cmd: str) -> str:
    """Redact attached `-p<pass>` flags on DB/archive tools (`mysql`, `mariadb`, `redis-cli`, `7z`, `unzip`)."""
    parts = _SEGMENT_CAPTURE_RE.split(cmd)
    for i in range(0, len(parts), 2):
        seg = parts[i]
        if _extract_segment_command(seg) in _ATTACHED_PASS_TOOLS:
            parts[i] = _ATTACHED_SHORT_PASS_RE.sub(r"\g<prefix>-p[REDACTED]", seg)
    return "".join(parts)


def sanitize_shell_command(cmd: str) -> Optional[str]:
    """Sanitize a shell command for local telemetry; return `None` if sensitive/ignored.

    1. Completely ignores commands matching sensitive prefixes (`ssh-add`, `gpg`,
       `security `, `op `, `vault `, `export `, `set -x`, `passwd`, `aws configure`,
       `gh auth login`, `docker login`, `npm login`, `kubectl create secret`) across
       all multiline and chained segments (`&&`, `||`, `;`, `|`, `\\n`).
    2. Strips secret inline env-var values (`*_KEY=...`, `*_TOKEN=...`, `*_SECRET=...`,
       `*_PASSWORD=...`, `AUTH*`), `--token`, `--password`, `--api-key`, `--secret`,
       `-u`/`--user` (`user:pass`), `-p <val>`, attached `-p<val>` for DB/archive tools,
       `Authorization:`/`X-API-Key:`/`X-Auth-Token:`/`Cookie:` header values, and runs
       `redact_secrets()`.
    """
    if not isinstance(cmd, str):
        return None
    raw_clean = _CONTROL_CHARS_RE.sub("", cmd)
    if not raw_clean.strip():
        return None

    # Check every newline-separated line AND every chained segment BEFORE collapsing whitespace
    for raw_line in re.split(r"[\r\n]+", raw_clean):
        for seg in _SEGMENT_SPLIT_RE.split(raw_line):
            if _segment_is_sensitive(seg):
                return None

    cleaned = re.sub(r"[\r\n\t]+", " ", raw_clean).strip()
    if not cleaned:
        return None

    # Strip inline secret env-var assignments
    def _redact_env(match: re.Match[str]) -> str:
        key = match.group("key")
        if _is_secret_env_key(key):
            return f"{match.group('prefix')}{key}=[REDACTED]"
        return match.group(0)

    out = _SECRET_ENV_ASSIGN_RE.sub(_redact_env, cleaned)

    # Strip Authorization / X-API-Key / X-Auth-Token / Cookie header values (quoted first, then unquoted)
    out = _AUTH_HEADER_DOUBLE_QUOTED_RE.sub(r'"\1[REDACTED]"', out)
    out = _AUTH_HEADER_SINGLE_QUOTED_RE.sub(r"'\1[REDACTED]'", out)
    out = _AUTH_HEADER_UNQUOTED_RE.sub(r"\1[REDACTED]", out)

    # Strip secret CLI flags (`--token`, `--password`, `--api-key`, `--secret`, `-u`/`--user` user:pass, `-p <val>`)
    out = _LONG_SECRET_FLAG_RE.sub(r"\g<prefix>\g<flag>\g<sep>[REDACTED]", out)
    out = _USER_CRED_FLAG_RE.sub(r"\g<prefix>\g<flag>\g<sep>[REDACTED]", out)
    out = _ATTACHED_USER_CRED_FLAG_RE.sub(r"\g<prefix>-u[REDACTED]", out)
    out = _SHORT_PASS_FLAG_RE.sub(r"\g<prefix>\g<flag>\g<sep>[REDACTED]", out)
    out = _redact_attached_tool_passwords(out)

    # Global secret redaction pass (API keys, bearer tokens, JWTs, URL creds, etc.)
    out = redact_secrets(out).strip()
    if not out:
        return None
    if len(out) > MAX_CMD_CHARS:
        out = out[: MAX_CMD_CHARS - 3].rstrip() + "..."
    return out


def _detect_git_repo_branch(cwd: Path | str) -> tuple[str, str]:
    """Zero-subprocess `.git/HEAD` walk-up returning `(repo_name, branch)`."""
    try:
        cur = Path(cwd).expanduser().resolve()
    except OSError:
        return ("", "")
    if cur.is_file():
        cur = cur.parent

    for candidate in (cur, *cur.parents):
        git_entry = candidate / ".git"
        head_file: Optional[Path] = None
        if git_entry.is_dir():
            head_file = git_entry / "HEAD"
        elif git_entry.is_file():
            # Support git worktrees (`gitdir: /path/to/.git/worktrees/...`)
            try:
                raw_gd = git_entry.read_text(encoding="utf-8", errors="replace").strip()
                if raw_gd.lower().startswith("gitdir:"):
                    gd_path = Path(raw_gd.split(":", 1)[1].strip())
                    if not gd_path.is_absolute():
                        gd_path = (candidate / gd_path).resolve()
                    head_file = gd_path / "HEAD"
            except OSError:
                head_file = None

        if head_file is not None and head_file.is_file():
            try:
                head_text = head_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                return (candidate.name, "")
            if head_text.startswith("ref: "):
                ref = head_text[5:].strip()
                if ref.startswith("refs/heads/"):
                    branch = ref[len("refs/heads/") :]
                else:
                    branch = ref.rsplit("/", 1)[-1]
                return (candidate.name, branch)
            return (candidate.name, head_text[:8])
    return ("", "")


def _clip_stderr_tail(text: str) -> str:
    """Redact and bound stderr tail to last 30 lines and at most 2048 bytes."""
    if not text:
        return ""
    redacted = redact_secrets(str(text))
    lines = redacted.splitlines()[-MAX_STDERR_TAIL_LINES:]
    joined = "\n".join(lines).strip()
    raw_bytes = joined.encode("utf-8", errors="replace")
    if len(raw_bytes) > MAX_STDERR_TAIL_BYTES:
        raw_bytes = raw_bytes[-MAX_STDERR_TAIL_BYTES:]
        joined = raw_bytes.decode("utf-8", errors="ignore").lstrip()
    return joined


@dataclass
class ShellEvent:
    """Single sanitized terminal command execution event."""

    ts: float
    cmd: str
    exit_code: int
    duration_s: float
    cwd: str = ""
    repo: str = ""
    branch: str = ""
    stderr_tail: str = ""
    shell: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional["ShellEvent"]:
        if not isinstance(raw, dict):
            return None
        raw_cmd = raw.get("cmd")
        if not isinstance(raw_cmd, str):
            return None
        safe_cmd = sanitize_shell_command(raw_cmd)
        if not safe_cmd:
            return None
        try:
            ts = float(raw.get("ts", time.time()))
        except (TypeError, ValueError):
            ts = time.time()
        try:
            exit_code = int(raw.get("exit_code", 0))
        except (TypeError, ValueError):
            return None
        try:
            duration_s = max(0.0, float(raw.get("duration_s", 0.0)))
        except (TypeError, ValueError):
            duration_s = 0.0

        cwd = redact_secrets(str(raw.get("cwd") or "").strip())[:512]
        repo = redact_secrets(str(raw.get("repo") or "").strip())[:128]
        branch = redact_secrets(str(raw.get("branch") or "").strip())[:128]
        stderr_tail = _clip_stderr_tail(str(raw.get("stderr_tail") or ""))
        shell = str(raw.get("shell") or "").strip()[:32]
        return cls(
            ts=ts,
            cmd=safe_cmd,
            exit_code=exit_code,
            duration_s=round(duration_s, 3),
            cwd=cwd,
            repo=repo,
            branch=branch,
            stderr_tail=stderr_tail,
            shell=shell,
        )


# ---------------------------------------------------------------------------
# Opt-in Shell Hook Script Generators (<2ms overhead, pure shell, 0 forks)
# ---------------------------------------------------------------------------


def _sh_single_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _ps_single_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


_ZSH_HOOK_TEMPLATE = r"""# Perla Universal Terminal Hook (zsh) — opt-in, pure zsh, <2ms overhead
[[ -n "${_PERLA_SHELL_HOOK_LOADED:-}" ]] && return 0
_PERLA_SHELL_HOOK_LOADED=1

zmodload zsh/datetime 2>/dev/null || true
autoload -Uz add-zsh-hook 2>/dev/null || true

_PERLA_EVENTS_FILE=__PERLA_EVENTS_FILE__
_PERLA_LAST_CMD=""
_PERLA_CMD_START=""

_perla_json_escape() {
  local s="$1"
  local nl=$'\n'
  local cr=$'\r'
  local tab=$'\t'
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$nl/\\n}"
  s="${s//$cr/\\r}"
  s="${s//$tab/\\t}"
  REPLY="$s"
}

_perla_is_sensitive_cmd() {
  emulate -L zsh
  local s="$1"
  local nl=$'\n'
  local cr=$'\r'
  s="${s//$cr/$nl}"
  s="${s//&&/$nl}"
  s="${s//||/$nl}"
  s="${s//;/$nl}"
  s="${s//|/$nl}"
  local seg=""
  local -a segs
  segs=(${(f)s})
  for seg in "${segs[@]}"; do
    local low="${seg:l}"
    while [[ "$low" == [[:space:]]* ]]; do
      low="${low#?}"
    done
    while :; do
      local first_tok="${low%% *}"
      if [[ "$first_tok" == [a-z_]*=* && "${first_tok%%=*}" != *[^a-z0-9_]* ]]; then
        [[ "$low" == *" "* ]] || { low=""; break; }
        low="${low#* }"
        while [[ "$low" == [[:space:]]* ]]; do
          low="${low#?}"
        done
      else
        break
      fi
    done
    while :; do
      case "$low" in
        sudo\ *|command\ *|builtin\ *|noglob\ *|nohup\ *|time\ *|env\ *)
          low="${low#* }"
          while [[ "$low" == [[:space:]]* ]]; do
            low="${low#?}"
          done
          ;;
        *)
          break
          ;;
      esac
    done
    case "$low" in
      ssh-add|ssh-add\ *|gpg|gpg\ *|gpg2|gpg2\ *|security|security\ *|op|op\ *|vault|vault\ *|export|export\ *|set\ -x*|set\ -*x*|set\ -o\ xtrace*|passwd|passwd\ *|aws\ configure*|gh\ auth\ login*|docker\ login*|npm\ login*|kubectl\ create\ secret*)
        return 0
        ;;
    esac
  done
  return 1
}

_perla_sanitize_cmd() {
  emulate -L zsh
  local s="$1"
  local tok=""
  local out=""
  local redact_next=0
  local redact_auth=0
  local redact_user=0
  local -a parts
  parts=(${(z)s})
  for tok in "${parts[@]}"; do
    local tok_low="${tok:l}"
    if (( redact_auth )); then
      case "$tok_low" in
        bearer|basic|token|digest)
          redact_auth=0
          redact_next=1
          continue
          ;;
        *)
          out="$out [REDACTED]"
          redact_auth=0
          continue
          ;;
      esac
    fi
    if (( redact_user )); then
      redact_user=0
      if [[ "$tok" == *:* ]]; then
        out="$out [REDACTED]"
      else
        out="$out $tok"
      fi
      continue
    fi
    if (( redact_next )); then
      out="$out [REDACTED]"
      redact_next=0
      continue
    fi
    case "$tok_low" in
      --token|--password|--passwd|--api-key|--apikey|--secret|--client-secret|--auth)
        out="$out $tok"
        redact_next=1
        ;;
      --token=*|--password=*|--passwd=*|--api-key=*|--apikey=*|--secret=*|--client-secret=*|--auth=*)
        out="$out ${tok%%=*}=[REDACTED]"
        ;;
      -u|--user)
        out="$out $tok"
        redact_user=1
        ;;
      --user=*:*|-u*:*)
        out="$out ${tok%%:*}=[REDACTED]"
        ;;
      *_key=*|*_token=*|*_secret=*|*_password=*|*_passwd=*|*_pass=*|*_auth=*|auth*=*|key=*|token=*|secret=*|password=*)
        out="$out ${tok%%=*}=[REDACTED]"
        ;;
      authorization:*|\"authorization:*|\'authorization:*|x-api-key:*|\"x-api-key:*|\'x-api-key:*|x-auth-token:*|\"x-auth-token:*|\'x-auth-token:*|cookie:*|\"cookie:*|\'cookie:*)
        out="$out ${tok%%:*}:[REDACTED]"
        [[ "$tok" == *: ]] && redact_auth=1
        ;;
      *)
        if [[ "$tok" == "-p" ]]; then
          out="$out $tok"
          redact_next=1
        elif [[ "$tok" == -p=* ]]; then
          out="$out -p=[REDACTED]"
        else
          out="$out $tok"
        fi
        ;;
    esac
  done
  REPLY="${out# }"
}

_perla_detect_git() {
  local dir="$PWD"
  _PERLA_GIT_REPO=""
  _PERLA_GIT_BRANCH=""
  while [[ -n "$dir" ]]; do
    if [[ -f "$dir/.git/HEAD" ]]; then
      _PERLA_GIT_REPO="${dir:t}"
      local head_line=""
      IFS= read -r head_line < "$dir/.git/HEAD" 2>/dev/null || true
      if [[ "$head_line" == ref:\ refs/heads/* ]]; then
        _PERLA_GIT_BRANCH="${head_line#ref: refs/heads/}"
      elif [[ "$head_line" == ref:\ * ]]; then
        _PERLA_GIT_BRANCH="${head_line##*/}"
      else
        _PERLA_GIT_BRANCH="${head_line[1,8]}"
      fi
      return 0
    fi
    [[ "$dir" == "/" ]] && break
    dir="${dir:h}"
  done
}

_perla_preexec() {
  _PERLA_LAST_CMD="$1"
  if [[ -n "${EPOCHREALTIME:-}" ]]; then
    _PERLA_CMD_START="$EPOCHREALTIME"
  else
    _PERLA_CMD_START="$SECONDS"
  fi
}

_perla_precmd() {
  local _perla_ec=$?
  local LC_NUMERIC=C
  local _perla_cmd="$_PERLA_LAST_CMD"
  local _perla_start="$_PERLA_CMD_START"
  _PERLA_LAST_CMD=""
  _PERLA_CMD_START=""

  [[ -z "$_perla_cmd" ]] && return $_perla_ec
  _perla_is_sensitive_cmd "$_perla_cmd" && return $_perla_ec

  local _perla_now=""
  local _perla_dur="0.0"
  if [[ -n "${EPOCHREALTIME:-}" && -n "$_perla_start" ]]; then
    _perla_now="$EPOCHREALTIME"
    float _perla_diff=$(( _perla_now - _perla_start ))
    (( _perla_diff < 0 )) && _perla_diff=0
    printf -v _perla_dur '%.3f' "$_perla_diff"
  else
    _perla_now="${EPOCHSECONDS:-$SECONDS}"
    if [[ -n "$_perla_start" ]]; then
      local _perla_int=$(( SECONDS - _perla_start ))
      (( _perla_int < 0 )) && _perla_int=0
      _perla_dur="${_perla_int}.0"
    fi
  fi

  _perla_sanitize_cmd "$_perla_cmd"
  local _perla_clean="$REPLY"
  _perla_detect_git

  _perla_json_escape "$_perla_clean"
  local _j_cmd="$REPLY"
  _perla_json_escape "$PWD"
  local _j_cwd="$REPLY"
  _perla_json_escape "$_PERLA_GIT_REPO"
  local _j_repo="$REPLY"
  _perla_json_escape "$_PERLA_GIT_BRANCH"
  local _j_branch="$REPLY"

  local _perla_dir="${_PERLA_EVENTS_FILE:h}"
  [[ -d "$_perla_dir" ]] || mkdir -p -m 700 "$_perla_dir" 2>/dev/null || return $_perla_ec
  if [[ ! -e "$_PERLA_EVENTS_FILE" ]]; then
    (umask 077; : > "$_PERLA_EVENTS_FILE") 2>/dev/null || return $_perla_ec
    chmod 600 "$_PERLA_EVENTS_FILE" 2>/dev/null || true
  fi

  printf '{"ts":%s,"cmd":"%s","exit_code":%d,"duration_s":%s,"cwd":"%s","repo":"%s","branch":"%s","stderr_tail":"","shell":"zsh"}\n' \
    "${_perla_now:-0}" "$_j_cmd" "$_perla_ec" "$_perla_dur" "$_j_cwd" "$_j_repo" "$_j_branch" \
    >> "$_PERLA_EVENTS_FILE" 2>/dev/null || true
  return $_perla_ec
}

add-zsh-hook preexec _perla_preexec 2>/dev/null || true
add-zsh-hook precmd _perla_precmd 2>/dev/null || true
"""


def generate_zsh_hook(events_path: Optional[Path | str] = None) -> str:
    """Generate a lightweight opt-in zsh `preexec`/`precmd` hook script (<2ms overhead)."""
    target = str(Path(events_path).expanduser() if events_path is not None else DEFAULT_SHELL_EVENTS_PATH)
    q_target = _sh_single_quote(target)
    return _ZSH_HOOK_TEMPLATE.replace("__PERLA_EVENTS_FILE__", q_target)


_BASH_HOOK_TEMPLATE = r"""# Perla Universal Terminal Hook (bash) — opt-in, bash 3.2+ compatible, <2ms overhead
if [[ -n "${_PERLA_SHELL_HOOK_LOADED:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi
_PERLA_SHELL_HOOK_LOADED=1

_PERLA_EVENTS_FILE=__PERLA_EVENTS_FILE__
_PERLA_LAST_CMD=""
_PERLA_CMD_START=""
_PERLA_IN_PROMPT=0

_perla_json_escape() {
  local s="$1"
  local nl=$'\n'
  local cr=$'\r'
  local tab=$'\t'
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$nl/\\n}"
  s="${s//$cr/\\r}"
  s="${s//$tab/\\t}"
  _PERLA_JSON_OUT="$s"
}

_perla_is_sensitive_cmd() {
  local s="$1"
  local nl=$'\n'
  local cr=$'\r'
  s="${s//$cr/$nl}"
  s="${s//&&/$nl}"
  s="${s//||/$nl}"
  s="${s//;/$nl}"
  s="${s//|/$nl}"
  local seg=""
  while :; do
    if [[ "$s" == *"$nl"* ]]; then
      seg="${s%%"$nl"*}"
      s="${s#*"$nl"}"
    else
      seg="$s"
      s=""
    fi
    while [[ "$seg" == " "* || "$seg" == $'\t'* ]]; do
      seg="${seg#?}"
    done
    while :; do
      local first_tok="${seg%% *}"
      if [[ "$first_tok" == [A-Za-z_]*=* && "${first_tok%%=*}" != *[^A-Za-z0-9_]* ]]; then
        case "$seg" in
          *" "*) seg="${seg#* }" ;;
          *) seg=""; break ;;
        esac
        while [[ "$seg" == " "* || "$seg" == $'\t'* ]]; do
          seg="${seg#?}"
        done
      else
        break
      fi
    done
    while :; do
      case "$seg" in
        sudo\ *|command\ *|builtin\ *|noglob\ *|nohup\ *|time\ *|env\ *)
          seg="${seg#* }"
          while [[ "$seg" == " "* || "$seg" == $'\t'* ]]; do
            seg="${seg#?}"
          done
          ;;
        *)
          break
          ;;
      esac
    done
    case "$seg" in
      ssh-add|ssh-add\ *|gpg|gpg\ *|gpg2|gpg2\ *|security|security\ *|op|op\ *|vault|vault\ *|export|export\ *|set\ -x*|set\ -*x*|set\ -o\ xtrace*|passwd|passwd\ *|aws\ configure*|gh\ auth\ login*|docker\ login*|npm\ login*|kubectl\ create\ secret*)
        return 0
        ;;
    esac
    [[ -z "$s" ]] && break
  done
  return 1
}

_perla_sanitize_cmd() {
  local s="$1"
  local tok=""
  local out=""
  local redact_next=0
  local redact_auth=0
  local redact_user=0
  local _perla_had_noglob=0
  case "$-" in
    *f*) _perla_had_noglob=1 ;;
  esac
  set -f
  for tok in $s; do
    if [[ "$redact_auth" -eq 1 ]]; then
      case "$tok" in
        Bearer|bearer|Basic|basic|Token|token|Digest|digest)
          redact_auth=0
          redact_next=1
          continue
          ;;
        *\")
          out="$out [REDACTED]\""
          redact_auth=0
          continue
          ;;
        *\')
          out="$out [REDACTED]'"
          redact_auth=0
          continue
          ;;
        *)
          out="$out [REDACTED]"
          redact_auth=0
          continue
          ;;
      esac
    fi
    if [[ "$redact_user" -eq 1 ]]; then
      redact_user=0
      case "$tok" in
        *:*)
          case "$tok" in
            *\") out="$out [REDACTED]\"" ;;
            *\') out="$out [REDACTED]'" ;;
            *) out="$out [REDACTED]" ;;
          esac
          ;;
        *)
          out="$out $tok"
          ;;
      esac
      continue
    fi
    if [[ "$redact_next" -eq 1 ]]; then
      case "$tok" in
        *\") out="$out [REDACTED]\"" ;;
        *\') out="$out [REDACTED]'" ;;
        *) out="$out [REDACTED]" ;;
      esac
      redact_next=0
      continue
    fi
    case "$tok" in
      --token|--password|--passwd|--api-key|--apikey|--secret|--client-secret|-p)
        out="$out $tok"
        redact_next=1
        ;;
      --token=*|--password=*|--passwd=*|--api-key=*|--apikey=*|--secret=*|--client-secret=*|-p=*)
        out="$out ${tok%%=*}=[REDACTED]"
        ;;
      -u|--user)
        out="$out $tok"
        redact_user=1
        ;;
      --user=*:*|-u*:*)
        out="$out ${tok%%:*}=[REDACTED]"
        ;;
      *_KEY=*|*_TOKEN=*|*_SECRET=*|*_PASSWORD=*|*_PASSWD=*|*_PASS=*|*_AUTH=*|AUTH*=*|*_key=*|*_token=*|*_secret=*|*_password=*)
        out="$out ${tok%%=*}=[REDACTED]"
        ;;
      Authorization:*|authorization:*|X-API-Key:*|x-api-key:*|X-Auth-Token:*|x-auth-token:*|Cookie:*|cookie:*)
        out="$out ${tok%%:*}:[REDACTED]"
        if [[ "$tok" == *: ]]; then
          redact_auth=1
        fi
        ;;
      \"Authorization:*|\"authorization:*|\"X-API-Key:*|\"x-api-key:*|\"X-Auth-Token:*|\"x-auth-token:*|\"Cookie:*|\"cookie:*)
        if [[ "$tok" == *\" && "$tok" != \" ]]; then
          out="$out ${tok%%:*}:[REDACTED]\""
        elif [[ "$tok" == *: ]]; then
          out="$out ${tok%%:*}:"
          redact_auth=1
        else
          out="$out ${tok%%:*}:[REDACTED]"
          redact_next=1
        fi
        ;;
      \'Authorization:*|\'authorization:*|\'X-API-Key:*|\'x-api-key:*|\'X-Auth-Token:*|\'x-auth-token:*|\'Cookie:*|\'cookie:*)
        if [[ "$tok" == *\' && "$tok" != \' ]]; then
          out="$out ${tok%%:*}:[REDACTED]'"
        elif [[ "$tok" == *: ]]; then
          out="$out ${tok%%:*}:"
          redact_auth=1
        else
          out="$out ${tok%%:*}:[REDACTED]"
          redact_next=1
        fi
        ;;
      *)
        out="$out $tok"
        ;;
    esac
  done
  [[ "$_perla_had_noglob" -eq 0 ]] && set +f
  _PERLA_CLEAN_OUT="${out# }"
}

_perla_detect_git() {
  local dir="$PWD"
  _PERLA_GIT_REPO=""
  _PERLA_GIT_BRANCH=""
  while [[ -n "$dir" ]]; do
    if [[ -f "$dir/.git/HEAD" ]]; then
      _PERLA_GIT_REPO="${dir##*/}"
      local head_line=""
      IFS= read -r head_line < "$dir/.git/HEAD" 2>/dev/null || true
      case "$head_line" in
        "ref: refs/heads/"*)
          _PERLA_GIT_BRANCH="${head_line#ref: refs/heads/}"
          ;;
        "ref: "*)
          _PERLA_GIT_BRANCH="${head_line##*/}"
          ;;
        *)
          _PERLA_GIT_BRANCH="${head_line:0:8}"
          ;;
      esac
      return 0
    fi
    [[ "$dir" == "/" ]] && break
    dir="${dir%/*}"
    [[ -z "$dir" ]] && dir="/"
  done
}

_perla_debug_trap() {
  [[ "$_PERLA_IN_PROMPT" -eq 1 ]] && return 0
  local cur_cmd="$BASH_COMMAND"
  case "$cur_cmd" in
    _perla_*|""|"$PROMPT_COMMAND")
      return 0
      ;;
  esac
  if [[ -z "$_PERLA_LAST_CMD" ]]; then
    _PERLA_LAST_CMD="$cur_cmd"
    if [[ -n "${EPOCHREALTIME:-}" ]]; then
      _PERLA_CMD_START="$EPOCHREALTIME"
    else
      _PERLA_CMD_START="$SECONDS"
    fi
  fi
}

_perla_prompt_cmd() {
  local _perla_ec=$?
  _PERLA_IN_PROMPT=1
  local _perla_cmd="$_PERLA_LAST_CMD"
  local _perla_start="$_PERLA_CMD_START"
  _PERLA_LAST_CMD=""
  _PERLA_CMD_START=""

  if [[ -n "$_perla_cmd" ]] && ! _perla_is_sensitive_cmd "$_perla_cmd"; then
    local _perla_now=""
    local _perla_dur="0"
    if [[ -n "${EPOCHREALTIME:-}" && -n "$_perla_start" ]]; then
      _perla_now="$EPOCHREALTIME"
      local _s_sec="${_perla_start%%.*}"
      local _n_sec="${_perla_now%%.*}"
      local _diff=$(( _n_sec - _s_sec ))
      (( _diff < 0 )) && _diff=0
      _perla_dur="${_diff}.0"
    else
      _perla_now="${EPOCHSECONDS:-$SECONDS}"
      if [[ -n "$_perla_start" ]]; then
        local _diff=$(( SECONDS - _perla_start ))
        (( _diff < 0 )) && _diff=0
        _perla_dur="${_diff}.0"
      fi
    fi

    _perla_sanitize_cmd "$_perla_cmd"
    _perla_detect_git

    _perla_json_escape "$_PERLA_CLEAN_OUT"
    local _j_cmd="$_PERLA_JSON_OUT"
    _perla_json_escape "$PWD"
    local _j_cwd="$_PERLA_JSON_OUT"
    _perla_json_escape "$_PERLA_GIT_REPO"
    local _j_repo="$_PERLA_JSON_OUT"
    _perla_json_escape "$_PERLA_GIT_BRANCH"
    local _j_branch="$_PERLA_JSON_OUT"

    local _perla_dir="${_PERLA_EVENTS_FILE%/*}"
    if [[ -d "$_perla_dir" ]] || mkdir -p -m 700 "$_perla_dir" 2>/dev/null; then
      if [[ ! -e "$_PERLA_EVENTS_FILE" ]]; then
        (umask 077; : > "$_PERLA_EVENTS_FILE") 2>/dev/null || true
        chmod 600 "$_PERLA_EVENTS_FILE" 2>/dev/null || true
      fi
      LC_NUMERIC=C printf '{"ts":%s,"cmd":"%s","exit_code":%d,"duration_s":%s,"cwd":"%s","repo":"%s","branch":"%s","stderr_tail":"","shell":"bash"}\n' \
        "${_perla_now:-0}" "$_j_cmd" "$_perla_ec" "$_perla_dur" "$_j_cwd" "$_j_repo" "$_j_branch" \
        >> "$_PERLA_EVENTS_FILE" 2>/dev/null || true
    fi
  fi

  return $_perla_ec
}

_perla_prompt_post() {
  local _perla_ec=$?
  _PERLA_IN_PROMPT=0
  return $_perla_ec
}

trap '_perla_debug_trap' DEBUG
case ";${PROMPT_COMMAND:-};" in
  *";_perla_prompt_cmd;"*) ;;
  *)
    if [[ -n "${PROMPT_COMMAND:-}" ]]; then
      PROMPT_COMMAND="_perla_prompt_cmd; ${PROMPT_COMMAND}; _perla_prompt_post"
    else
      PROMPT_COMMAND="_perla_prompt_cmd; _perla_prompt_post"
    fi
    ;;
esac
"""


def generate_bash_hook(events_path: Optional[Path | str] = None) -> str:
    """Generate a lightweight opt-in bash `DEBUG` trap + `PROMPT_COMMAND` hook (bash 3.2+ compatible)."""
    target = str(Path(events_path).expanduser() if events_path is not None else DEFAULT_SHELL_EVENTS_PATH)
    q_target = _sh_single_quote(target)
    return _BASH_HOOK_TEMPLATE.replace("__PERLA_EVENTS_FILE__", q_target)


_POWERSHELL_HOOK_TEMPLATE = r"""# Perla Universal Terminal Hook (PowerShell) — opt-in, pure PowerShell
if ($global:_PerlaShellHookLoaded) { return }
$global:_PerlaShellHookLoaded = $true

$global:_PerlaEventsFile = __PERLA_EVENTS_FILE__
$global:_PerlaLastHistoryId = -1
$global:_PerlaStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
if (Test-Path Function:\Prompt) {
    $global:_PerlaOrigPrompt = (Get-Item Function:\Prompt).ScriptBlock
} else {
    $global:_PerlaOrigPrompt = { "PS $($executionContext.SessionState.Path.CurrentLocation)$('>' * ($nestedPromptLevel + 1)) " }
}

function global:_PerlaIsSensitiveCmd([string]$Cmd) {
    if ([string]::IsNullOrWhiteSpace($Cmd)) { return $true }
    $segments = $Cmd -split '(?:\r?\n|&&|\|\||;|\|)'
    foreach ($seg in $segments) {
        $trimmed = $seg.Trim()
        if ([string]::IsNullOrEmpty($trimmed)) { continue }
        $trimmed = $trimmed -replace '^(?i)(?:(?:sudo|command|builtin|noglob|nohup|time|env)\s+)+', ''
        if ($trimmed -match '^(?i)(ssh-add|gpg2?|security|op|vault|export|passwd)(\s|$)|^(?i)(set\s+-[a-z]*x|set\s+-o\s+xtrace|aws\s+configure|gh\s+auth\s+login|docker\s+login|npm\s+login|kubectl\s+create\s+secret)(\s|$)') {
            return $true
        }
    }
    return $false
}

function global:_PerlaSanitizeCmd([string]$Cmd) {
    $out = $Cmd
    $out = $out -replace '(?i)(\$env:[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASS\w*|AUTH)\s*=\s*)(?:"[^"]*"|''[^'']*''|[^\s;]+)', '$1[REDACTED]'
    $out = $out -replace '(?i)(^|\s)([A-Z0-9_]+(?:_KEY|_TOKEN|_SECRET|_PASSWORD|_PASSWD|_PASS|_AUTH)|AUTH[A-Z0-9_]*)=("[^"]*"|''[^'']*''|\S+)', '$1$2=[REDACTED]'
    $out = $out -replace '(?i)(^|\s)(--(?:api[-_]?key|token|password|passwd|secret|client[-_]?secret))(=|\s+)("[^"]*"|''[^'']*''|\S+)', '$1$2$3[REDACTED]'
    $out = $out -replace '(?i)(^|\s)(--user|-u)(=|\s+)("[^":\s]+:[^"]*"|''[^'':\s]+:[^'']*''|[^\s"'':]+:[^\s"'']+)', '$1$2$3[REDACTED]'
    $out = $out -replace '(^|\s)(-p)(=|\s+)("[^"]*"|''[^'']*''|\S+)', '$1$2$3[REDACTED]'
    $out = $out -replace '(?i)((?:Authorization|X-API-Key|X-Auth-Token|Cookie):\s*)(?:(?:Bearer|Basic|Token|Digest)\s+)?[^\s"'';]+', '$1[REDACTED]'
    return $out
}

function global:_PerlaDetectGit([string]$StartDir) {
    $dir = $StartDir
    while (-not [string]::IsNullOrEmpty($dir)) {
        $head = Join-Path $dir '.git\HEAD'
        if (Test-Path -LiteralPath $head) {
            $repo = Split-Path -Leaf $dir
            $branch = ''
            try {
                $line = (Get-Content -LiteralPath $head -TotalCount 1 -ErrorAction Stop).Trim()
                if ($line.StartsWith('ref: refs/heads/')) {
                    $branch = $line.Substring(16)
                } elseif ($line.StartsWith('ref: ')) {
                    $branch = $line.Split('/')[-1]
                } elseif ($line.Length -ge 8) {
                    $branch = $line.Substring(0, 8)
                }
            } catch {}
            return @{ repo = $repo; branch = $branch }
        }
        $parent = Split-Path -Parent $dir
        if ($parent -eq $dir) { break }
        $dir = $parent
    }
    return @{ repo = ''; branch = '' }
}

function global:Prompt {
    $cmdOk = $?
    $lastExit = $LASTEXITCODE
    try {
        $hist = Get-History -Count 1 -ErrorAction SilentlyContinue
        if ($null -ne $hist -and $hist.Id -ne $global:_PerlaLastHistoryId) {
            $global:_PerlaLastHistoryId = $hist.Id
            $rawCmd = [string]$hist.CommandLine
            if (-not (_PerlaIsSensitiveCmd $rawCmd)) {
                $cleanCmd = _PerlaSanitizeCmd $rawCmd
                $ec = if ($cmdOk) { 0 } elseif ($null -ne $lastExit -and $lastExit -ne 0) { [int]$lastExit } else { 1 }
                $dur = 0.0
                if ($null -ne $hist.StartExecutionTime -and $null -ne $hist.EndExecutionTime) {
                    $dur = [math]::Max(0.0, [math]::Round(($hist.EndExecutionTime - $hist.StartExecutionTime).TotalSeconds, 3))
                } else {
                    $dur = [math]::Round($global:_PerlaStopwatch.Elapsed.TotalSeconds, 3)
                }
                $cwd = (Get-Location).Path
                $gitInfo = _PerlaDetectGit $cwd
                $ts = [math]::Round([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0, 3)
                $payload = [ordered]@{
                    ts = $ts
                    cmd = $cleanCmd
                    exit_code = $ec
                    duration_s = $dur
                    cwd = $cwd
                    repo = $gitInfo.repo
                    branch = $gitInfo.branch
                    stderr_tail = ''
                    shell = 'powershell'
                } | ConvertTo-Json -Compress
                $parentDir = Split-Path -Parent $global:_PerlaEventsFile
                if (-not (Test-Path -LiteralPath $parentDir)) {
                    New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
                }
                [System.IO.File]::AppendAllText($global:_PerlaEventsFile, $payload + "`n", [System.Text.UTF8Encoding]::new($false))
            }
        }
    } catch {}
    $global:_PerlaStopwatch.Restart()
    $global:LASTEXITCODE = $lastExit
    & $global:_PerlaOrigPrompt
}
"""


def generate_powershell_hook(events_path: Optional[Path | str] = None) -> str:
    """Generate a lightweight opt-in PowerShell `Prompt` wrapper hook."""
    target = str(Path(events_path).expanduser() if events_path is not None else DEFAULT_SHELL_EVENTS_PATH)
    q_target = _ps_single_quote(target)
    return _POWERSHELL_HOOK_TEMPLATE.replace("__PERLA_EVENTS_FILE__", q_target)


def _detect_default_shell() -> str:
    if sys.platform == "win32":
        return "powershell"
    env_shell = os.path.basename(os.environ.get("SHELL", "")).lower()
    if "zsh" in env_shell:
        return "zsh"
    if "bash" in env_shell:
        return "bash"
    return "zsh" if sys.platform == "darwin" else "bash"


def _normalize_shell(shell: Optional[str]) -> str:
    raw = (shell or "").strip().lower()
    if not raw:
        return _detect_default_shell()
    if raw in ("pwsh", "ps", "ps1", "powershell"):
        return "powershell"
    if raw in ("zsh", "bash"):
        return raw
    raise ValueError(f"Unsupported shell: {shell!r}. Expected one of {SUPPORTED_SHELLS}.")


def _default_rc_path(shell_norm: str) -> Path:
    if shell_norm == "zsh":
        return Path.home() / ".zshrc"
    if shell_norm == "bash":
        return Path.home() / ".bashrc"
    profile_env = os.environ.get("PROFILE")
    if profile_env:
        return Path(profile_env).expanduser()
    return Path.home() / "Documents" / "PowerShell" / "Microsoft.PowerShell_profile.ps1"


def _hook_script_filename(shell_norm: str) -> str:
    if shell_norm == "zsh":
        return "perla_hook.zsh"
    if shell_norm == "bash":
        return "perla_hook.bash"
    return "perla_hook.ps1"


def _build_rc_source_block(shell_norm: str, hook_path: Path) -> str:
    if shell_norm == "powershell":
        q_hook = _ps_single_quote(str(hook_path))
        line = f"if (Test-Path -LiteralPath {q_hook}) {{ . {q_hook} }}"
    else:
        q_hook = _sh_single_quote(str(hook_path))
        line = f"[ -r {q_hook} ] && source {q_hook}"
    return f"{HOOK_MARKER_START}\n{line}\n{HOOK_MARKER_END}"


def _atomic_write_text(
    target: Path,
    content: str,
    *,
    private: bool = False,
    preserve_mode: bool = False,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if private:
        _chmod_private_dir(target.parent)
    existing_mode: Optional[int] = None
    if preserve_mode and os.name == "posix" and target.exists():
        try:
            existing_mode = target.stat().st_mode & 0o777
        except OSError:
            existing_mode = None

    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        if private and os.name == "posix":
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
        else:
            tmp.write_text(content, encoding="utf-8")
            if existing_mode is not None and os.name == "posix":
                try:
                    os.chmod(tmp, existing_mode)
                except OSError:
                    pass
        os.replace(tmp, target)
        if private:
            _chmod_private_file(target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


_MARKER_BLOCK_RE = re.compile(
    rf"(?:\r?\n)?{re.escape(HOOK_MARKER_START)}[\s\S]*?{re.escape(HOOK_MARKER_END)}(?:\r?\n)?",
    re.MULTILINE,
)


def install_shell_hook(
    shell: Optional[str] = None,
    *,
    rc_path: Optional[Path] = None,
    hook_dir: Optional[Path] = None,
    events_path: Optional[Path] = None,
    uninstall: bool = False,
) -> dict[str, Any]:
    """Install or uninstall Perla's opt-in shell hook idempotently with `0600` perms."""
    shell_norm = _normalize_shell(shell)
    target_hook_dir = Path(hook_dir).expanduser() if hook_dir is not None else DEFAULT_HOOK_DIR
    target_events = (
        Path(events_path).expanduser() if events_path is not None else DEFAULT_SHELL_EVENTS_PATH
    )
    target_rc = Path(rc_path).expanduser() if rc_path is not None else _default_rc_path(shell_norm)
    if target_rc.is_symlink():
        target_rc = target_rc.resolve(strict=False)
    hook_path = target_hook_dir / _hook_script_filename(shell_norm)

    if uninstall:
        removed_block = False
        if target_rc.is_file():
            orig = target_rc.read_text(encoding="utf-8", errors="replace")
            if HOOK_MARKER_START in orig and HOOK_MARKER_END in orig:
                lines = orig.splitlines()
                out_lines: list[str] = []
                in_block = False
                for line in lines:
                    if line.strip() == HOOK_MARKER_START:
                        in_block = True
                        removed_block = True
                        continue
                    if in_block and line.strip() == HOOK_MARKER_END:
                        in_block = False
                        continue
                    if not in_block:
                        out_lines.append(line)
                # Strip trailing blank lines introduced solely by block insertion while preserving original content
                while out_lines and not out_lines[-1].strip() and (not orig.endswith("\n\n")):
                    out_lines.pop()
                new_text = ("\n".join(out_lines) + "\n") if out_lines else ""
                _atomic_write_text(target_rc, new_text, private=False, preserve_mode=True)

        removed_hook = False
        if hook_path.exists():
            try:
                hook_path.unlink()
                removed_hook = True
            except OSError:
                removed_hook = False

        log_event(
            "shell_hook_uninstalled",
            shell=shell_norm,
            removed_block=removed_block,
            removed_hook=removed_hook,
        )
        return {
            "ok": True,
            "action": "uninstalled",
            "shell": shell_norm,
            "hook_path": str(hook_path),
            "rc_path": str(target_rc),
            "events_path": str(target_events),
            "removed_block": removed_block,
            "removed_hook": removed_hook,
            "message": f"Perla {shell_norm} shell hook removed from {target_rc}.",
        }

    # Generate and write hook script (`0700` dir, `0600` script)
    if shell_norm == "zsh":
        script = generate_zsh_hook(target_events)
    elif shell_norm == "bash":
        script = generate_bash_hook(target_events)
    else:
        script = generate_powershell_hook(target_events)

    target_hook_dir.mkdir(parents=True, exist_ok=True)
    _chmod_private_dir(target_hook_dir)
    target_events.parent.mkdir(parents=True, exist_ok=True)
    _chmod_private_dir(target_events.parent)
    _atomic_write_text(hook_path, script, private=True)

    # Insert or replace idempotent marker block in RC file
    block = _build_rc_source_block(shell_norm, hook_path)
    orig = target_rc.read_text(encoding="utf-8", errors="replace") if target_rc.is_file() else ""
    if HOOK_MARKER_START in orig and HOOK_MARKER_END in orig:
        lines = orig.splitlines()
        out_lines = []
        in_block = False
        replaced = False
        for line in lines:
            if line.strip() == HOOK_MARKER_START:
                in_block = True
                if not replaced:
                    out_lines.extend(block.splitlines())
                    replaced = True
                continue
            if in_block and line.strip() == HOOK_MARKER_END:
                in_block = False
                continue
            if not in_block:
                out_lines.append(line)
        new_rc = "\n".join(out_lines) + "\n"
    else:
        if orig and not orig.endswith("\n"):
            orig = orig + "\n"
        sep = "\n" if orig.strip() else ""
        new_rc = f"{orig}{sep}{block}\n"

    _atomic_write_text(target_rc, new_rc, private=False, preserve_mode=True)
    log_event("shell_hook_installed", shell=shell_norm)
    return {
        "ok": True,
        "action": "installed",
        "shell": shell_norm,
        "hook_path": str(hook_path),
        "rc_path": str(target_rc),
        "events_path": str(target_events),
        "message": (
            f"Installed Perla {shell_norm} shell hook at {hook_path} and updated {target_rc}. "
            f"Restart your shell or run `source {target_rc}` to activate."
        ),
    }


# ---------------------------------------------------------------------------
# Zero-CPU ShellEventWatcher + Bounded Atomic Rotation
# ---------------------------------------------------------------------------


class ShellEventWatcher:
    """Zero-CPU `mtime`/size/inode JSONL watcher with defensive re-sanitization & rotation."""

    def __init__(
        self,
        events_path: Optional[Path | str] = None,
        *,
        max_events: int = DEFAULT_MAX_EVENTS,
        start_at_end: bool = False,
    ) -> None:
        self.events_path = (
            Path(events_path).expanduser()
            if events_path is not None
            else DEFAULT_SHELL_EVENTS_PATH
        )
        self.max_events = max(10, int(max_events))
        self._lock = threading.RLock()
        self._last_inode: int = -1
        self._last_mtime_ns: int = -1
        self._last_size: int = -1
        self._offset: int = 0
        self._approx_lines: int = 0

        if start_at_end:
            self._seek_to_end()

    @property
    def _rotation_byte_threshold(self) -> int:
        return max(self.max_events * 256, 32768)

    def _seek_to_end(self) -> None:
        with self._lock:
            try:
                st = self.events_path.stat()
                self._last_inode = st.st_ino
                self._last_mtime_ns = st.st_mtime_ns
                self._last_size = st.st_size
                self._offset = st.st_size
                self._approx_lines = 0
            except OSError:
                self._last_inode = -1
                self._last_mtime_ns = -1
                self._last_size = -1
                self._offset = 0
                self._approx_lines = 0

    def _parse_json_line(self, line: str) -> Optional[ShellEvent]:
        clean = (line or "").strip()
        if not clean:
            return None
        try:
            raw = json.loads(clean)
        except json.JSONDecodeError:
            return None
        if not isinstance(raw, dict):
            return None
        return ShellEvent.from_dict(raw)

    def _rotate_if_oversized_locked(self) -> None:
        """Rotate `events_path` atomically to the last `max_events` valid sanitized lines (`0600`).

        Concurrency-safe on POSIX: uses `fcntl.flock` on a sibling lockfile AND keeps an open FD
        on the pre-swap inode to drain any concurrent shell `>>` appends written during `os.replace`.
        """
        if not self.events_path.is_file():
            return

        lock_fh = None
        if fcntl is not None and os.name == "posix":
            lock_path = self.events_path.with_name(f".{self.events_path.name}.lock")
            try:
                fd_lock = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                lock_fh = os.fdopen(fd_lock, "r+b")
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            except OSError:
                if lock_fh is not None:
                    try:
                        lock_fh.close()
                    except OSError:
                        pass
                    lock_fh = None

        old_fd: Optional[int] = None
        try:
            try:
                old_fd = os.open(str(self.events_path), os.O_RDONLY)
            except OSError:
                return

            chunks: list[bytes] = []
            while True:
                buf = os.read(old_fd, 65536)
                if not buf:
                    break
                chunks.append(buf)
            raw_text = b"".join(chunks).decode("utf-8", errors="replace")
            raw_lines = raw_text.splitlines()
            if len(raw_lines) <= self.max_events:
                self._approx_lines = len(raw_lines)
                return

            sanitized_lines: list[str] = []
            for raw_line in raw_lines:
                ev = self._parse_json_line(raw_line)
                if ev is not None:
                    sanitized_lines.append(json.dumps(ev.to_dict(), ensure_ascii=False))
            kept = sanitized_lines[-self.max_events :]
            content = ("\n".join(kept) + "\n") if kept else ""
            _atomic_write_text(self.events_path, content, private=True)

            # Drain any lines appended concurrently by shell hooks to the old inode during swap
            extra_chunks: list[bytes] = []
            while True:
                extra_buf = os.read(old_fd, 65536)
                if not extra_buf:
                    break
                extra_chunks.append(extra_buf)
            extra_lines_appended = 0
            if extra_chunks:
                extra_text = b"".join(extra_chunks).decode("utf-8", errors="replace")
                drained: list[str] = []
                for raw_extra in extra_text.splitlines():
                    ev = self._parse_json_line(raw_extra)
                    if ev is not None:
                        drained.append(json.dumps(ev.to_dict(), ensure_ascii=False))
                if drained:
                    with self.events_path.open("a", encoding="utf-8") as fh:
                        fh.write("\n".join(drained) + "\n")
                    _chmod_private_file(self.events_path)
                    extra_lines_appended = len(drained)

            st = self.events_path.stat()
            self._last_inode = st.st_ino
            self._last_mtime_ns = st.st_mtime_ns
            self._last_size = st.st_size
            self._offset = st.st_size
            self._approx_lines = len(kept) + extra_lines_appended
        except OSError as exc:
            logger.debug("Shell events rotation skipped: %s", exc)
        finally:
            if old_fd is not None:
                try:
                    os.close(old_fd)
                except OSError:
                    pass
            if lock_fh is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    lock_fh.close()
                except OSError:
                    pass

    def poll_new_events(self) -> list[ShellEvent]:
        """Incrementally read newly appended shell events with zero-CPU `stat()` fast path."""
        with self._lock:
            try:
                st = self.events_path.stat()
            except OSError:
                return []

            if (
                st.st_ino == self._last_inode
                and st.st_mtime_ns == self._last_mtime_ns
                and st.st_size == self._last_size
            ):
                return []

            if st.st_ino != self._last_inode or st.st_size < self._offset:
                self._offset = 0
                self._approx_lines = 0

            try:
                with self.events_path.open("rb") as fh:
                    fh.seek(self._offset)
                    chunk = fh.read()
            except OSError:
                return []

            events: list[ShellEvent] = []
            consumed_bytes = 0
            if chunk:
                self._approx_lines += chunk.count(b"\n")
                raw_parts = chunk.splitlines(keepends=True)
                for part in raw_parts:
                    ends_nl = part.endswith(b"\n")
                    text_line = part.decode("utf-8", errors="replace")
                    if ends_nl:
                        consumed_bytes += len(part)
                        ev = self._parse_json_line(text_line)
                        if ev is not None:
                            events.append(ev)
                    else:
                        # Consume a trailing line without newline only if it is already complete JSON
                        ev = self._parse_json_line(text_line)
                        if ev is not None:
                            consumed_bytes += len(part)
                            events.append(ev)

            self._offset += consumed_bytes
            self._last_inode = st.st_ino
            self._last_mtime_ns = st.st_mtime_ns
            self._last_size = st.st_size

            # Gate rotation behind byte-size threshold or tracked line count so small polls never re-read byte 0
            if st.st_size > self._rotation_byte_threshold or self._approx_lines > self.max_events:
                self._rotate_if_oversized_locked()
            return events

    def _read_all_valid_events(self) -> list[ShellEvent]:
        if not self.events_path.is_file():
            return []
        try:
            lines = self.events_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        out: list[ShellEvent] = []
        for line in lines:
            ev = self._parse_json_line(line)
            if ev is not None:
                out.append(ev)
        return out

    def get_recent_events(
        self,
        limit: int = 5,
        *,
        only_failed: bool = False,
    ) -> list[ShellEvent]:
        """Return up to `limit` most recent sanitized events (newest first)."""
        cap = max(1, min(50, int(limit)))
        with self._lock:
            all_events = self._read_all_valid_events()
        if only_failed:
            all_events = [ev for ev in all_events if ev.exit_code != 0]
        return list(reversed(all_events[-cap:]))

    def get_last_event(self, *, only_failed: bool = False) -> Optional[ShellEvent]:
        """Return the most recent sanitized event (or most recent failure when `only_failed=True`)."""
        recent = self.get_recent_events(limit=1, only_failed=only_failed)
        return recent[0] if recent else None

    def record_event(self, event: ShellEvent) -> bool:
        """Sanitize and append a `ShellEvent` to `events_path` (`0600`), rotating when oversized."""
        safe_ev = ShellEvent.from_dict(event.to_dict())
        if safe_ev is None:
            return False
        line = json.dumps(safe_ev.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            _chmod_private_dir(self.events_path.parent)
            if os.name == "posix" and not self.events_path.exists():
                fd = os.open(
                    str(self.events_path),
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                    0o600,
                )
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(line)
            else:
                with self.events_path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                _chmod_private_file(self.events_path)

            # Gate rotation behind byte-size threshold or tracked line count
            self._approx_lines += 1
            try:
                st_sz = self.events_path.stat().st_size
                if st_sz > self._rotation_byte_threshold or self._approx_lines > self.max_events:
                    self._rotate_if_oversized_locked()
            except OSError:
                pass
        return True


# ---------------------------------------------------------------------------
# Opt-in Command Runner Wrapper (streams live output + bounded stderr tail)
# ---------------------------------------------------------------------------


def run_and_record_command(
    argv: list[str],
    *,
    events_path: Optional[Path | str] = None,
    cwd: Optional[Path | str] = None,
) -> int:
    """Run a command streaming stdout/stderr live while recording bounded redacted stderr tail."""
    if not argv:
        raise ValueError("argv must be a non-empty list of command arguments.")

    work_dir = Path(cwd).expanduser() if cwd is not None else Path.cwd()
    cmd_str = shlex.join([str(a) for a in argv])
    start_mono = time.monotonic()

    proc = subprocess.Popen(
        [str(a) for a in argv],
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **win_no_window_kwargs(),
    )

    stderr_ring: collections.deque[str] = collections.deque(maxlen=MAX_STDERR_TAIL_LINES)

    def _pump_stdout() -> None:
        if proc.stdout is None:
            return
        try:
            for chunk in iter(lambda: proc.stdout.read(4096), b""):
                try:
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                except Exception:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def _pump_stderr() -> None:
        if proc.stderr is None:
            return
        buf = b""
        try:
            for chunk in iter(lambda: proc.stderr.read(4096), b""):
                try:
                    sys.stderr.buffer.write(chunk)
                    sys.stderr.buffer.flush()
                except Exception:
                    sys.stderr.write(chunk.decode("utf-8", errors="replace"))
                    sys.stderr.flush()
                buf += chunk
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    stderr_ring.append(line_b.decode("utf-8", errors="replace"))
            if buf:
                stderr_ring.append(buf.decode("utf-8", errors="replace"))
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_pump_stdout, daemon=True)
    t_err = threading.Thread(target=_pump_stderr, daemon=True)
    t_out.start()
    t_err.start()
    exit_code = proc.wait()
    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)

    duration_s = round(max(0.0, time.monotonic() - start_mono), 3)
    repo, branch = _detect_git_repo_branch(work_dir)
    stderr_tail = _clip_stderr_tail("\n".join(stderr_ring))

    watcher = ShellEventWatcher(events_path=events_path)
    watcher.record_event(
        ShellEvent(
            ts=round(time.time(), 3),
            cmd=cmd_str,
            exit_code=int(exit_code),
            duration_s=duration_s,
            cwd=str(work_dir),
            repo=repo,
            branch=branch,
            stderr_tail=stderr_tail,
            shell="wrapper",
        )
    )
    return int(exit_code)
