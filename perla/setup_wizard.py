"""60-second interactive `perla-setup` onboarding wizard.

Guides new users step-by-step:
  1. Environment readiness check + AI backend choice (`agy`, `claude`, or `auto` free cloud/Ollama)
     saved safely to `config.yaml` (`gateway.active_backend`) with ALL core/local features enabled
     by default while preserving all comments & sibling settings.
  2. Optional personal customization (opt-in `[y/N]` — Enter to skip): free LLM & Telegram API keys
     saved atomically into `~/.perla/secrets.env` (`0600`, preserving existing keys; automatically
     enables `bridge.telegram.enabled: true` when Telegram credentials are present), wake phrase &
     default voice mode, optional Senior SWE Mentor toggle, and optional Universal Terminal hook.
  3. Warm ready-to-help handoff ("Setup complete! Ab main ready hu aapki help ke liye.") with crisp
     zero-flag `perla-live` start command and clearly labeled optional extras.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import re
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from perla.brain.providers import DEFAULT_SECRETS_PATH, load_secrets_env
from perla.config import load_config, resolve_default_config_path
from perla.utils.global_cli import install_global_commands, uninstall_global_commands

WIZARD_SECRET_PROMPTS: tuple[tuple[str, str], ...] = (
    ("GROQ_API_KEY", "Groq API Key (free fast Llama 3.3)"),
    ("GEMINI_API_KEY", "Google Gemini API Key (free Flash tier)"),
    ("NVIDIA_API_KEY", "NVIDIA NIM API Key (optional free fallback)"),
    ("TELEGRAM_BOT_TOKEN", "Telegram Bot Token (optional Perla Anywhere phone bridge)"),
    ("TELEGRAM_ALLOWED_CHAT_ID", "Telegram Allowed Chat ID (optional single-user lock)"),
)

VALID_VOICE_MODES: tuple[str, ...] = ("normal", "brief", "study", "focus")
VALID_BACKENDS: tuple[str, ...] = (
    "agy",
    "claude",
    "auto",
    "groq",
    "gemini",
    "nvidia",
    "ollama",
    "apple-fm",
)
_BACKEND_MENU_CHOICES: dict[str, str] = {
    "1": "agy",
    "2": "claude",
    "3": "auto",
}
ALL_LOCAL_FEATURE_SECTIONS: tuple[str, ...] = (
    "ui",
    "cues",
    "memory",
    "logging",
    "proactive",
    "meetings",
    "dashboard",
    "rag",
    "github_watchdog",
    "dictation",
    "shell_hook",
    "mentor",
)
READY_HANDOFF_MESSAGE = "Setup complete! Ab main ready hu aapki help ke liye."
_SECRET_LINEBREAK_RE = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029\x00]+")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def save_secrets_env_atomic(
    secrets_path: Path,
    updates: dict[str, str],
) -> list[str]:
    """Atomically upsert keys in `secrets.env` (`0600`) while preserving all other existing keys & comments."""
    cleaned_updates: dict[str, str] = {}
    for k, v in updates.items():
        key = (k or "").strip()
        if not key or not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid secret key: {k!r}")
        val = _SECRET_LINEBREAK_RE.sub("", v or "").strip()
        unquoted = (
            val[1:-1]
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"')
            else val
        )
        if unquoted:
            cleaned_updates[key] = val

    if not cleaned_updates:
        return []

    existing_lines: list[str] = []
    if secrets_path.is_file():
        existing_lines = secrets_path.read_text(encoding="utf-8", errors="replace").splitlines()

    new_lines: list[str] = []
    replaced_keys: set[str] = set()
    for line in existing_lines:
        stripped = line.strip()
        check = stripped[7:].strip() if stripped.startswith("export ") else stripped
        matched_key: Optional[str] = None
        for k in cleaned_updates:
            if check.startswith(f"{k}="):
                matched_key = k
                break
        if matched_key is not None:
            if matched_key not in replaced_keys:
                new_lines.append(f"{matched_key}={cleaned_updates[matched_key]}")
                replaced_keys.add(matched_key)
            continue
        new_lines.append(line)

    for k, v in cleaned_updates.items():
        if k not in replaced_keys:
            new_lines.append(f"{k}={v}")

    secrets_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = secrets_path.with_name(f".{secrets_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    content = "\n".join(new_lines) + "\n"
    try:
        if os.name == "posix":
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
        else:
            tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, secrets_path)
        _chmod_private(secrets_path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return list(cleaned_updates.keys())


def _find_flow_mapping_end(lines: list[str], start_idx: int) -> int:
    """Locate the closing `}` line index of a single- or multi-line YAML flow mapping.

    Quote-aware for YAML single quotes (`''` escape) and double quotes (`\\` escape),
    tracking nested `{` / `}` depth and ignoring `#` comments outside quotes.
    """
    depth = 0
    saw_open = False
    in_single = False
    in_double = False

    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        pos = (line.find(":") + 1) if idx == start_idx else 0
        n = len(line)
        while pos < n:
            ch = line[pos]
            if in_single:
                if ch == "'":
                    if pos + 1 < n and line[pos + 1] == "'":
                        pos += 2
                        continue
                    in_single = False
                pos += 1
                continue
            if in_double:
                if ch == "\\":
                    pos += 2
                    continue
                if ch == '"':
                    in_double = False
                pos += 1
                continue

            if ch == "#" and (pos == 0 or line[pos - 1].isspace()):
                break
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "{":
                depth += 1
                saw_open = True
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if saw_open and depth == 0:
                        return idx
            pos += 1

        if not saw_open:
            return start_idx

    return len(lines) - 1


def _upsert_yaml_section_scalar(
    lines: list[str],
    section: str,
    key: str,
    yaml_value_literal: str,
) -> list[str]:
    """Update or insert `  key: value` inside a top-level YAML mapping section, preserving comments."""
    sec_re = re.compile(rf"^{re.escape(section)}\s*:(?P<rest>.*)$")

    sec_idx: Optional[int] = None
    sec_rest = ""
    for i, line in enumerate(lines):
        m = sec_re.match(line)
        if m:
            sec_idx = i
            sec_rest = m.group("rest")
            break

    if sec_idx is None:
        out = list(lines)
        if out and out[-1].strip():
            out.append("")
        out.append(f"{section}:")
        out.append(f"  {key}: {yaml_value_literal}")
        return out

    # Scan until the next top-level key
    sec_end = len(lines)
    for i in range(sec_idx + 1, len(lines)):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line[0].isspace():
            sec_end = i
            break

    rest_stripped = sec_rest.strip()
    is_block_header = (not rest_stripped) or rest_stripped.startswith("#")

    if not is_block_header:
        # Handle inline empty/null (`section: {}`, `section: null`, `section: ~`) or single/multi-line flow mapping
        new_val = yaml.safe_load(yaml_value_literal)
        flow_end = (
            _find_flow_mapping_end(lines, sec_idx)
            if rest_stripped.startswith("{")
            else sec_idx
        )
        parsed_chunk = yaml.safe_load("\n".join(lines[sec_idx : flow_end + 1]))
        if not isinstance(parsed_chunk, dict) or section not in parsed_chunk:
            raise ValueError(f"Could not parse YAML section '{section}'")
        existing_val = parsed_chunk[section]
        if existing_val is None or existing_val == {}:
            replacement = [f"{section}:", f"  {key}: {yaml_value_literal}"]
        elif isinstance(existing_val, dict):
            updated_map = dict(existing_val)
            updated_map[key] = new_val
            replacement = (
                yaml.safe_dump({section: updated_map}, sort_keys=False, allow_unicode=True)
                .rstrip("\n")
                .splitlines()
            )
        else:
            raise ValueError(
                f"Expected YAML mapping for section '{section}', got {type(existing_val).__name__}"
            )
        out = list(lines)
        out[sec_idx : flow_end + 1] = replacement
        return out

    # Determine direct child indentation inside this block section
    child_indent: Optional[int] = None
    for i in range(sec_idx + 1, sec_end):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent_len = len(line) - len(line.lstrip(" "))
        if indent_len > 0 and (child_indent is None or indent_len < child_indent):
            child_indent = indent_len
    if child_indent is None:
        child_indent = 2

    indent_prefix = " " * child_indent
    key_re = re.compile(rf"^{re.escape(indent_prefix)}{re.escape(key)}\s*:.*$")

    for i in range(sec_idx + 1, sec_end):
        if key_re.match(lines[i]):
            # Consume any multi-line scalar continuation lines indented deeper than child_indent
            last_cont = i
            for j in range(i + 1, sec_end):
                cand = lines[j]
                if not cand.strip():
                    continue
                cand_indent = len(cand) - len(cand.lstrip(" \t"))
                if cand_indent > child_indent:
                    last_cont = j
                else:
                    break
            out = list(lines)
            out[i : last_cont + 1] = [f"{indent_prefix}{key}: {yaml_value_literal}"]
            return out

    # Key not found inside existing section -> insert right after section header
    out = list(lines)
    out.insert(sec_idx + 1, f"{indent_prefix}{key}: {yaml_value_literal}")
    return out


def _upsert_yaml_nested_scalar(
    lines: list[str],
    section: str,
    subsection: str,
    key: str,
    yaml_value_literal: str,
) -> list[str]:
    """Update or insert `    key: value` inside a 2-level YAML mapping (`section.subsection.key`), preserving comments."""
    sec_re = re.compile(rf"^{re.escape(section)}\s*:(?P<rest>.*)$")

    sec_idx: Optional[int] = None
    sec_rest = ""
    for i, line in enumerate(lines):
        m = sec_re.match(line)
        if m:
            sec_idx = i
            sec_rest = m.group("rest")
            break

    if sec_idx is None:
        out = list(lines)
        if out and out[-1].strip():
            out.append("")
        out.append(f"{section}:")
        out.append(f"  {subsection}:")
        out.append(f"    {key}: {yaml_value_literal}")
        return out

    sec_end = len(lines)
    for i in range(sec_idx + 1, len(lines)):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line[0].isspace():
            sec_end = i
            break

    rest_stripped = sec_rest.strip()
    is_block_header = (not rest_stripped) or rest_stripped.startswith("#")
    new_val = yaml.safe_load(yaml_value_literal)

    if not is_block_header:
        flow_end = (
            _find_flow_mapping_end(lines, sec_idx)
            if rest_stripped.startswith("{")
            else sec_idx
        )
        parsed_chunk = yaml.safe_load("\n".join(lines[sec_idx : flow_end + 1]))
        if not isinstance(parsed_chunk, dict) or section not in parsed_chunk:
            raise ValueError(f"Could not parse YAML section '{section}'")
        existing_val = parsed_chunk[section]
        if existing_val is None:
            updated_sec: dict[str, Any] = {}
        elif isinstance(existing_val, dict):
            updated_sec = dict(existing_val)
        else:
            raise ValueError(
                f"Expected YAML mapping for section '{section}', got {type(existing_val).__name__}"
            )
        existing_sub = updated_sec.get(subsection)
        if existing_sub is None:
            updated_sub: dict[str, Any] = {}
        elif isinstance(existing_sub, dict):
            updated_sub = dict(existing_sub)
        else:
            raise ValueError(
                f"Expected YAML mapping for '{section}.{subsection}', got {type(existing_sub).__name__}"
            )
        updated_sub[key] = new_val
        updated_sec[subsection] = updated_sub
        replacement = (
            yaml.safe_dump({section: updated_sec}, sort_keys=False, allow_unicode=True)
            .rstrip("\n")
            .splitlines()
        )
        out = list(lines)
        out[sec_idx : flow_end + 1] = replacement
        return out

    child_indent: Optional[int] = None
    for i in range(sec_idx + 1, sec_end):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent_len = len(line) - len(line.lstrip(" "))
        if indent_len > 0 and (child_indent is None or indent_len < child_indent):
            child_indent = indent_len
    if child_indent is None:
        child_indent = 2

    child_prefix = " " * child_indent
    sub_re = re.compile(rf"^{re.escape(child_prefix)}{re.escape(subsection)}\s*:(?P<rest>.*)$")
    sub_idx: Optional[int] = None
    sub_rest = ""
    for i in range(sec_idx + 1, sec_end):
        m = sub_re.match(lines[i])
        if m:
            sub_idx = i
            sub_rest = m.group("rest")
            break

    if sub_idx is None:
        out = list(lines)
        grand_prefix = " " * (child_indent + 2)
        out[sec_idx + 1 : sec_idx + 1] = [
            f"{child_prefix}{subsection}:",
            f"{grand_prefix}{key}: {yaml_value_literal}",
        ]
        return out

    sub_end = sec_end
    for i in range(sub_idx + 1, sec_end):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent_len = len(line) - len(line.lstrip(" "))
        if indent_len <= child_indent:
            sub_end = i
            break

    sub_rest_stripped = sub_rest.strip()
    sub_is_block = (not sub_rest_stripped) or sub_rest_stripped.startswith("#")
    if not sub_is_block:
        flow_end = (
            _find_flow_mapping_end(lines, sub_idx)
            if sub_rest_stripped.startswith("{")
            else sub_idx
        )
        dedented_chunk = "\n".join(
            ln[child_indent:] if ln.startswith(child_prefix) else ln
            for ln in lines[sub_idx : flow_end + 1]
        )
        parsed_sub = yaml.safe_load(dedented_chunk)
        if not isinstance(parsed_sub, dict) or subsection not in parsed_sub:
            raise ValueError(f"Could not parse YAML subsection '{section}.{subsection}'")
        existing_sub = parsed_sub[subsection]
        if existing_sub is None:
            updated_sub = {}
        elif isinstance(existing_sub, dict):
            updated_sub = dict(existing_sub)
        else:
            raise ValueError(
                f"Expected YAML mapping for '{section}.{subsection}', got {type(existing_sub).__name__}"
            )
        updated_sub[key] = new_val
        dumped = (
            yaml.safe_dump({subsection: updated_sub}, sort_keys=False, allow_unicode=True)
            .rstrip("\n")
            .splitlines()
        )
        replacement = [f"{child_prefix}{ln}" for ln in dumped]
        out = list(lines)
        out[sub_idx : flow_end + 1] = replacement
        return out

    grand_indent: Optional[int] = None
    for i in range(sub_idx + 1, sub_end):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent_len = len(line) - len(line.lstrip(" "))
        if indent_len > child_indent and (grand_indent is None or indent_len < grand_indent):
            grand_indent = indent_len
    if grand_indent is None:
        grand_indent = child_indent + 2

    grand_prefix = " " * grand_indent
    key_re = re.compile(rf"^{re.escape(grand_prefix)}{re.escape(key)}\s*:.*$")
    for i in range(sub_idx + 1, sub_end):
        if key_re.match(lines[i]):
            last_cont = i
            for j in range(i + 1, sub_end):
                cand = lines[j]
                if not cand.strip():
                    continue
                cand_indent = len(cand) - len(cand.lstrip(" \t"))
                if cand_indent > grand_indent:
                    last_cont = j
                else:
                    break
            out = list(lines)
            out[i : last_cont + 1] = [f"{grand_prefix}{key}: {yaml_value_literal}"]
            return out

    out = list(lines)
    out.insert(sub_idx + 1, f"{grand_prefix}{key}: {yaml_value_literal}")
    return out


def update_config_yaml_safe(
    config_path: Path,
    *,
    wake_phrase: Optional[str] = None,
    default_mode: Optional[str] = None,
    active_backend: Optional[str] = None,
    mentor_enabled: Optional[bool] = None,
    dashboard_enabled: Optional[bool] = None,
    telegram_enabled: Optional[bool] = None,
    enable_all_local_features: bool = False,
) -> bool:
    """Safely update `config.yaml` settings (backend, local feature toggles, dashboard,
    Telegram bridge, wake phrase, default mode) while preserving comments & sibling keys."""
    clean_phrase = (wake_phrase or "").strip() if wake_phrase is not None else None
    clean_mode = (default_mode or "").strip().lower() if default_mode is not None else None
    clean_backend = (active_backend or "").strip().lower() if active_backend is not None else None
    if clean_mode is not None and clean_mode not in VALID_VOICE_MODES:
        raise ValueError(f"Unsupported voice mode: {clean_mode!r}. Expected one of {VALID_VOICE_MODES}.")
    if clean_backend is not None and clean_backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend: {clean_backend!r}. Expected one of {VALID_BACKENDS}.")
    if mentor_enabled is not None and not isinstance(mentor_enabled, bool):
        raise ValueError(f"mentor_enabled must be bool or None, got {type(mentor_enabled).__name__}.")
    if dashboard_enabled is not None and not isinstance(dashboard_enabled, bool):
        raise ValueError(
            f"dashboard_enabled must be bool or None, got {type(dashboard_enabled).__name__}."
        )
    if telegram_enabled is not None and not isinstance(telegram_enabled, bool):
        raise ValueError(
            f"telegram_enabled must be bool or None, got {type(telegram_enabled).__name__}."
        )
    if not isinstance(enable_all_local_features, bool):
        raise ValueError(
            f"enable_all_local_features must be bool, got {type(enable_all_local_features).__name__}."
        )

    feature_toggles: dict[str, bool] = {}
    if enable_all_local_features:
        for sec in ALL_LOCAL_FEATURE_SECTIONS:
            feature_toggles[sec] = True
    if dashboard_enabled is not None:
        feature_toggles["dashboard"] = dashboard_enabled
    if mentor_enabled is not None:
        feature_toggles["mentor"] = mentor_enabled

    if (
        not clean_phrase
        and not clean_mode
        and not clean_backend
        and not feature_toggles
        and telegram_enabled is None
    ):
        return False

    existing_text = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    parsed_before = yaml.safe_load(existing_text) if existing_text.strip() else {}
    if parsed_before is None:
        parsed_before = {}
    if not isinstance(parsed_before, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(parsed_before).__name__}")

    lines = existing_text.splitlines()
    allowed_changes: dict[str, set[str]] = {}
    allowed_nested_changes: dict[tuple[str, str], set[str]] = {}

    if clean_phrase:
        lines = _upsert_yaml_section_scalar(lines, "wake", "phrase", json.dumps(clean_phrase))
        allowed_changes.setdefault("wake", set()).add("phrase")
    if clean_mode:
        lines = _upsert_yaml_section_scalar(lines, "conversation", "default_mode", json.dumps(clean_mode))
        allowed_changes.setdefault("conversation", set()).add("default_mode")
    if clean_backend:
        lines = _upsert_yaml_section_scalar(lines, "gateway", "active_backend", json.dumps(clean_backend))
        allowed_changes.setdefault("gateway", set()).add("active_backend")
    for sec, enabled_val in feature_toggles.items():
        lines = _upsert_yaml_section_scalar(lines, sec, "enabled", json.dumps(enabled_val))
        allowed_changes.setdefault(sec, set()).add("enabled")
    if telegram_enabled is not None:
        lines = _upsert_yaml_nested_scalar(
            lines, "bridge", "telegram", "enabled", json.dumps(telegram_enabled)
        )
        allowed_nested_changes.setdefault(("bridge", "telegram"), set()).add("enabled")

    new_text = "\n".join(lines) + "\n"
    parsed_after = yaml.safe_load(new_text)
    if not isinstance(parsed_after, dict):
        raise ValueError("Refused to save config.yaml: updated YAML is not a valid mapping.")

    if clean_phrase:
        if not isinstance(parsed_after.get("wake"), dict) or parsed_after["wake"].get("phrase") != clean_phrase:
            raise ValueError("Refused to save config.yaml: wake.phrase failed post-update validation.")
    if clean_mode:
        if (
            not isinstance(parsed_after.get("conversation"), dict)
            or parsed_after["conversation"].get("default_mode") != clean_mode
        ):
            raise ValueError("Refused to save config.yaml: conversation.default_mode failed post-update validation.")
    if clean_backend:
        if (
            not isinstance(parsed_after.get("gateway"), dict)
            or parsed_after["gateway"].get("active_backend") != clean_backend
        ):
            raise ValueError("Refused to save config.yaml: gateway.active_backend failed post-update validation.")
    for sec, enabled_val in feature_toggles.items():
        if (
            not isinstance(parsed_after.get(sec), dict)
            or parsed_after[sec].get("enabled") is not enabled_val
        ):
            raise ValueError(f"Refused to save config.yaml: {sec}.enabled failed post-update validation.")
    if telegram_enabled is not None:
        after_bridge = parsed_after.get("bridge")
        after_tg = after_bridge.get("telegram") if isinstance(after_bridge, dict) else None
        if not isinstance(after_tg, dict) or after_tg.get("enabled") is not telegram_enabled:
            raise ValueError(
                "Refused to save config.yaml: bridge.telegram.enabled failed post-update validation."
            )

    nested_top_sections = {sec for sec, _sub in allowed_nested_changes}

    # Verify unrelated top-level sections AND sibling keys inside modified sections were not corrupted
    for k, v in parsed_before.items():
        if k in allowed_changes or k in nested_top_sections:
            allowed_keys = set(allowed_changes.get(k, set()))
            before_sec = v if isinstance(v, dict) else {}
            after_sec = parsed_after.get(k)
            if not isinstance(after_sec, dict):
                raise ValueError(f"Refused to save config.yaml: {k} section is not a mapping.")
            nested_subs = {sub: keys for (sec, sub), keys in allowed_nested_changes.items() if sec == k}
            for sk, sv in before_sec.items():
                if sk in nested_subs:
                    sub_allowed = nested_subs[sk]
                    before_sub = sv if isinstance(sv, dict) else {}
                    after_sub = after_sec.get(sk)
                    if not isinstance(after_sub, dict):
                        raise ValueError(
                            f"Refused to save config.yaml: {k}.{sk} subsection is not a mapping."
                        )
                    for gsk, gsv in before_sub.items():
                        if gsk not in sub_allowed and after_sub.get(gsk) != gsv:
                            raise ValueError(
                                f"Refused to save config.yaml: sibling key '{k}.{sk}.{gsk}' was altered."
                            )
                    for gsk in after_sub:
                        if gsk not in sub_allowed and gsk not in before_sub:
                            raise ValueError(
                                f"Refused to save config.yaml: unexpected key '{k}.{sk}.{gsk}' introduced."
                            )
                elif sk not in allowed_keys and after_sec.get(sk) != sv:
                    raise ValueError(f"Refused to save config.yaml: sibling key '{k}.{sk}' was altered.")
            for sk in after_sec:
                if sk not in allowed_keys and sk not in nested_subs and sk not in before_sec:
                    raise ValueError(f"Refused to save config.yaml: unexpected key '{k}.{sk}' introduced.")
        else:
            if parsed_after.get(k) != v:
                raise ValueError(f"Refused to save config.yaml: unrelated section '{k}' was altered.")

    for k in parsed_after:
        if k not in parsed_before and k not in allowed_changes and k not in nested_top_sections:
            raise ValueError(f"Refused to save config.yaml: unexpected top-level section '{k}' introduced.")

    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_name(f".{config_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, config_path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return True


def _probe_environment(
    config_path: Path,
    doctor_fn: Optional[Callable[[Path, bool], dict[str, Any]]] = None,
) -> dict[str, Any]:
    os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
    agy_path = shutil.which("agy") or (
        str(Path.home() / ".local/bin/agy") if (Path.home() / ".local/bin/agy").is_file() else None
    )
    claude_path = shutil.which("claude") or (
        str(Path.home() / ".local/bin/claude") if (Path.home() / ".local/bin/claude").is_file() else None
    )

    mic_ok: Optional[bool] = None
    mic_detail = "Not probed"
    doctor_checks: list[dict[str, Any]] = []
    if doctor_fn is not None:
        try:
            report = doctor_fn(config_path, False)
            if isinstance(report, dict) and isinstance(report.get("checks"), list):
                doctor_checks = list(report["checks"])
                for chk in doctor_checks:
                    if "mic" in str(chk.get("name", "")).lower():
                        mic_ok = bool(chk.get("ok"))
                        mic_detail = str(chk.get("detail") or ("OK" if mic_ok else "Unavailable"))
                        break
        except Exception as exc:
            mic_detail = f"Doctor check skipped ({exc})"
    else:
        try:
            import sounddevice as sd

            devs = sd.query_devices()
            in_devs = [d for d in devs if d.get("max_input_channels", 0) > 0]
            mic_ok = len(in_devs) > 0
            mic_detail = f"{len(in_devs)} input device(s) detected" if mic_ok else "No input microphone found"
        except Exception as exc:
            mic_ok = False
            mic_detail = f"Microphone probe unavailable ({exc})"

    return {
        "os": os_name,
        "python": platform.python_version(),
        "mic_ok": mic_ok,
        "mic_detail": mic_detail,
        "agy_found": bool(agy_path),
        "claude_found": bool(claude_path),
        "checks_count": len(doctor_checks),
    }


def _parse_backend_choice(raw: str, default: str) -> tuple[str, bool]:
    """Parse user backend input (`1`/`2`/`3` or backend name). Returns `(backend, valid)`."""
    cleaned = (raw or "").strip().lower()
    if not cleaned:
        return (default, True)
    if cleaned in _BACKEND_MENU_CHOICES:
        return (_BACKEND_MENU_CHOICES[cleaned], True)
    if cleaned in VALID_BACKENDS:
        return (cleaned, True)
    return (default, False)


def _is_yes(raw: str, *, default: bool = False) -> bool:
    cleaned = (raw or "").strip().lower()
    if not cleaned:
        return default
    if cleaned in ("y", "yes", "haan", "ha", "1", "true"):
        return True
    if cleaned in ("n", "no", "nahi", "na", "0", "false"):
        return False
    return default


def _has_telegram_credentials(secrets_map: dict[str, str]) -> bool:
    return bool(
        (secrets_map.get("TELEGRAM_BOT_TOKEN") or "").strip()
        and (secrets_map.get("TELEGRAM_ALLOWED_CHAT_ID") or "").strip()
    )


def run_setup_wizard(
    *,
    config_path: Optional[str | Path] = None,
    secrets_path: Optional[str | Path] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    print_fn: Callable[..., Any] = print,
    doctor_fn: Optional[Callable[[Path, bool], dict[str, Any]]] = None,
    install_shell_hook_fn: Optional[Callable[[], dict[str, Any]]] = None,
    auto_install_global: bool = False,
    install_global_fn: Optional[Callable[[], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run the interactive 60-second Perla setup wizard."""
    use_getpass = input_fn is None and sys.stdin.isatty()
    prompt_fn: Callable[[str], str] = input_fn if input_fn is not None else input
    secret_prompt_fn: Callable[[str], str] = getpass.getpass if use_getpass else prompt_fn

    cfg_path = (
        Path(config_path).expanduser()
        if config_path is not None
        else resolve_default_config_path()
    )
    sec_path = (
        Path(secrets_path).expanduser()
        if secrets_path is not None
        else DEFAULT_SECRETS_PATH
    )

    cfg = load_config(str(cfg_path)) if cfg_path.is_file() else load_config(None)

    print_fn("=" * 60)
    print_fn("Perla 60-Second Interactive Setup Wizard")
    print_fn("=" * 60)

    # Step 1: Environment readiness check + AI backend choice (agy vs claude vs auto)
    env_info = _probe_environment(cfg_path, doctor_fn=doctor_fn)
    raw_current_backend = (getattr(cfg.gateway, "active_backend", "agy") or "agy").strip().lower()
    current_backend = raw_current_backend if raw_current_backend in VALID_BACKENDS else "agy"

    print_fn("\n[1/3] Environment Check & AI Backend Choice")
    print_fn(f"  OS:           {env_info['os']} (Python {env_info['python']})")
    print_fn(f"  Microphone:   {env_info['mic_detail']}")
    print_fn(
        f"  CLI Backends: agy={'OK' if env_info['agy_found'] else 'not found'}, "
        f"claude={'OK' if env_info['claude_found'] else 'not found'}"
    )
    print_fn("  1 = agy (Antigravity CLI) | 2 = claude (Claude Code) | 3 = auto (free cloud / Ollama)")

    try:
        backend_raw = prompt_fn(
            f"  Kaunsa AI backend use karna hai? (1=agy, 2=claude, 3=auto free cloud/ollama) [{current_backend}]: "
        )
    except EOFError:
        backend_raw = ""
    chosen_backend, backend_valid = _parse_backend_choice(backend_raw, current_backend)
    if not backend_valid:
        print_fn(f"  Unknown backend '{(backend_raw or '').strip()}', keeping '{current_backend}'.")

    # Right after choosing agy / claude / auto: enable ALL core/local features by default,
    # and auto-enable Telegram bridge if both credentials are already present in secrets.env.
    existing_secrets_initial = load_secrets_env(sec_path)
    telegram_creds_present = _has_telegram_credentials(existing_secrets_initial)
    config_updated = False
    if update_config_yaml_safe(
        cfg_path,
        active_backend=chosen_backend,
        dashboard_enabled=True,
        mentor_enabled=True,
        telegram_enabled=True if telegram_creds_present else None,
        enable_all_local_features=True,
    ):
        config_updated = True
        print_fn(
            f"  Saved active backend -> gateway.active_backend='{chosen_backend}' "
            f"with ALL Perla features ON by default in {cfg_path}"
        )
        if telegram_creds_present:
            print_fn("  Detected existing Telegram credentials -> bridge.telegram.enabled=true")

    # Step 2: Optional personal customization (opt-in — press Enter to skip!)
    current_phrase = cfg.wake.phrase or "hey perla"
    current_mode = getattr(cfg.conversation, "default_mode", "normal") or "normal"
    current_mentor = True  # Enabled by default right after Step 1
    chosen_phrase = current_phrase
    chosen_mode = current_mode
    chosen_mentor = current_mentor
    saved_secrets: list[str] = []
    shell_hook_installed = False

    print_fn("\n[2/3] Optional Features (Press Enter to skip)")
    try:
        opt_raw = prompt_fn(
            "  Kya baaki optional features abhi setup karne hain "
            "(API keys / Telegram / Voice preferences / Terminal hook / Senior SWE Mentor)? [y/N]: "
        )
    except EOFError:
        opt_raw = ""
    opt_in = _is_yes(opt_raw, default=False)

    if opt_in:
        # 2a. Optional API keys & Telegram credentials -> ~/.perla/secrets.env (0600)
        print_fn(f"\n  API Keys & Optional Telegram Bridge ({sec_path})")
        print_fn("  Press Enter to skip any key (existing keys are always preserved).")
        existing_secrets = load_secrets_env(sec_path)
        secret_updates: dict[str, str] = {}
        for key, label in WIZARD_SECRET_PROMPTS:
            status_hint = "already set, Enter to keep" if existing_secrets.get(key) else "optional, Enter to skip"
            try:
                raw = secret_prompt_fn(f"  {label} [{key}] ({status_hint}): ")
            except EOFError:
                raw = ""
            val = (raw or "").strip()
            if val:
                secret_updates[key] = val

        saved_secrets = save_secrets_env_atomic(sec_path, secret_updates)
        if saved_secrets:
            print_fn(f"  Saved {len(saved_secrets)} key(s) securely (0600) to {sec_path}: {', '.join(saved_secrets)}")
        else:
            print_fn("  No new secrets entered; existing secrets preserved.")

        effective_secrets = load_secrets_env(sec_path)
        telegram_creds_present = _has_telegram_credentials(effective_secrets)

        # 2b. Wake phrase & default voice mode -> config.yaml (comment-preserving)
        print_fn(f"\n  Voice Preferences ({cfg_path})")
        try:
            phrase_raw = prompt_fn(f"  Wake phrase [{current_phrase}]: ")
        except EOFError:
            phrase_raw = ""
        chosen_phrase = (phrase_raw or "").strip() or current_phrase

        try:
            mode_raw = prompt_fn(f"  Default voice mode ({'/'.join(VALID_VOICE_MODES)}) [{current_mode}]: ")
        except EOFError:
            mode_raw = ""
        chosen_mode_cand = (mode_raw or "").strip().lower() or current_mode
        if chosen_mode_cand not in VALID_VOICE_MODES:
            print_fn(f"  Unknown mode '{chosen_mode_cand}', keeping '{current_mode}'.")
            chosen_mode = current_mode
        else:
            chosen_mode = chosen_mode_cand

        # 2c. Optional Senior SWE Mentor toggle
        mentor_hint = "Y/n" if current_mentor else "y/N"
        try:
            mentor_raw = prompt_fn(
                f"  Senior SWE Mentor enable rakhna hai (optional coding/interview coach)? [{mentor_hint}]: "
            )
        except EOFError:
            mentor_raw = ""
        chosen_mentor = _is_yes(mentor_raw, default=current_mentor)

        # 2d. Optional Terminal shell hook install offer
        try:
            hook_raw = prompt_fn(
                "  Optional Universal Terminal build/error hook install karna hai (zsh/bash/powershell)? [y/N]: "
            )
        except EOFError:
            hook_raw = ""
        if _is_yes(hook_raw, default=False):
            if install_shell_hook_fn is not None:
                hook_res = install_shell_hook_fn()
            else:
                from perla.actions.shell_hook import install_shell_hook

                hook_res = install_shell_hook(events_path=cfg.shell_hook.events_path)
            shell_hook_installed = bool(isinstance(hook_res, dict) and hook_res.get("ok"))
            msg = hook_res.get("message", "") if isinstance(hook_res, dict) else ""
            if msg:
                print_fn(f"  {msg}")

        tg_enable_update = True if telegram_creds_present else None
        if (
            cfg_path.is_file()
            or chosen_phrase != current_phrase
            or chosen_mode != current_mode
            or chosen_mentor != current_mentor
            or tg_enable_update is not None
        ):
            opt_updated = update_config_yaml_safe(
                cfg_path,
                wake_phrase=chosen_phrase,
                default_mode=chosen_mode,
                mentor_enabled=chosen_mentor if chosen_mentor != current_mentor else None,
                telegram_enabled=tg_enable_update,
            )
            config_updated = config_updated or opt_updated
            tg_note = ", bridge.telegram.enabled=true" if tg_enable_update else ""
            print_fn(
                f"  Updated {cfg_path}: wake.phrase='{chosen_phrase}', "
                f"conversation.default_mode='{chosen_mode}', mentor.enabled={str(chosen_mentor).lower()}{tg_note}"
            )
    else:
        print_fn("  Optional features skipped — aap jab chaaho dobara 'perla-setup' chala sakte ho.")

    final_cfg = load_config(str(cfg_path)) if cfg_path.is_file() else cfg
    telegram_enabled_final = bool(getattr(final_cfg.bridge.telegram, "enabled", False))

    # Optional automatic global CLI registration (enabled by `perla-setup` CLI unless `--no-global`)
    global_cli_installed = False
    if auto_install_global:
        try:
            g_res = (
                install_global_fn()
                if install_global_fn is not None
                else install_global_commands()
            )
            global_cli_installed = bool(isinstance(g_res, dict) and g_res.get("ok"))
            g_msg = g_res.get("message", "") if isinstance(g_res, dict) else ""
            if g_msg:
                print_fn(f"\n  Global CLI: {g_msg}")
        except Exception as exc:
            print_fn(f"\n  Global CLI setup skipped ({exc})")

    # Step 3: Warm ready-to-help handoff
    all_features_enabled = bool(chosen_mentor)
    start_cmd = (
        f"perla-live                  (ALL features ON by default · active backend: {chosen_backend})"
        if all_features_enabled
        else f"perla-live                  (active backend: {chosen_backend})"
    )
    print_fn("\n[3/3] Ready!")
    print_fn(f"  {READY_HANDOFF_MESSAGE}")
    if chosen_mentor:
        print_fn(
            f"  All Perla features are ON by default with your '{chosen_backend}' backend "
            "(HUD, Memory, Proactive, Meetings, Second-Brain RAG, Dictation, Mentor & Local Dashboard)."
        )
    else:
        print_fn(
            f"  Perla core features are ON with your '{chosen_backend}' backend "
            "(HUD, Memory, Proactive, Meetings, Second-Brain RAG, Dictation & Local Dashboard; "
            "Senior SWE Mentor disabled)."
        )
    if telegram_enabled_final:
        print_fn("  Telegram Phone Bridge is also enabled (credentials detected in secrets.env).")
    print_fn("\nStart Perla (zero flags needed):")
    print_fn(f"  {start_cmd}")
    print_fn("\nOptional extras (optional — only if you want):")
    print_fn("  1. Provision offline neural voice models:  perla-doctor --setup-models")
    print_fn("  2. Enroll owner voiceprint lock:           perla-doctor --enroll-voice")
    print_fn(
        "  3. Local Visual Control Center flags:      perla-dashboard  (or perla-live --dashboard / --no-dashboard)"
    )

    return {
        "ok": True,
        "config_path": str(cfg_path),
        "secrets_path": str(sec_path),
        "environment": env_info,
        "active_backend": chosen_backend,
        "all_features_enabled": all_features_enabled,
        "telegram_enabled": telegram_enabled_final,
        "saved_secrets": saved_secrets,
        "wake_phrase": chosen_phrase,
        "default_mode": chosen_mode,
        "mentor_enabled": chosen_mentor,
        "optional_configured": opt_in,
        "shell_hook_installed": shell_hook_installed,
        "global_cli_installed": global_cli_installed,
        "config_updated": config_updated,
    }


def main() -> None:
    """CLI entrypoint for `perla-setup`."""
    parser = argparse.ArgumentParser(
        description="perla-setup — 60-second interactive onboarding wizard for Perla",
        prog="perla-setup",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (auto-resolved if omitted)",
    )
    parser.add_argument(
        "--secrets",
        default=str(DEFAULT_SECRETS_PATH),
        help="Path to ~/.perla/secrets.env",
    )
    parser.add_argument(
        "--install-global",
        action="store_true",
        help="Install global Perla CLI commands (perla-live, perla-setup, perla-doctor, etc.) on PATH",
    )
    parser.add_argument(
        "--uninstall-global",
        action="store_true",
        help="Remove global Perla CLI symlinks/shims and PATH marker block",
    )
    parser.add_argument(
        "--no-global",
        action="store_true",
        help="Skip automatic global CLI registration during interactive setup",
    )
    parser.add_argument(
        "--install-shell-hook",
        action="store_true",
        help="Install opt-in Universal Terminal shell hook (zsh/bash/powershell)",
    )
    parser.add_argument(
        "--uninstall-shell-hook",
        action="store_true",
        help="Remove opt-in Universal Terminal shell hook from your shell RC file",
    )
    parser.add_argument(
        "--shell",
        choices=("zsh", "bash", "powershell"),
        default=None,
        help="Target shell for --install-shell-hook / --uninstall-shell-hook (auto-detected if omitted)",
    )
    args = parser.parse_args()
    if args.install_global:
        res = install_global_commands()
        print(res.get("message", ""))
        sys.exit(0 if res.get("ok") else 1)
    if args.uninstall_global:
        res = uninstall_global_commands()
        print(res.get("message", ""))
        sys.exit(0 if res.get("ok") else 1)
    cfg_p = Path(args.config).expanduser() if args.config else resolve_default_config_path()
    if args.install_shell_hook or args.uninstall_shell_hook:
        from perla.actions.shell_hook import install_shell_hook

        events_path = None
        if cfg_p.is_file():
            try:
                cfg_for_hook = load_config(str(cfg_p))
                events_path = cfg_for_hook.shell_hook.events_path
            except Exception:
                events_path = None

        res = install_shell_hook(
            shell=args.shell,
            events_path=events_path,
            uninstall=bool(args.uninstall_shell_hook),
        )
        print(res.get("message", ""))
        sys.exit(0 if res.get("ok") else 1)
    result = run_setup_wizard(
        config_path=cfg_p,
        secrets_path=args.secrets,
        auto_install_global=not args.no_global,
    )
    sys.exit(0 if result.get("ok") else 1)


if __name__ == "__main__":
    main()
