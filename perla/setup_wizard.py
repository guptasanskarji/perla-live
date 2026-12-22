"""60-second interactive `perla-setup` onboarding wizard.

Checks local environment readiness, optionally saves free LLM & Telegram API keys
atomically into `~/.perla/secrets.env` (`0600`, preserving existing keys), updates
wake phrase & default voice mode in `config.yaml` while preserving existing comments
and unrelated settings, and prints concise next steps.
"""

from __future__ import annotations

import argparse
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
from perla.config import load_config

WIZARD_SECRET_PROMPTS: tuple[tuple[str, str], ...] = (
    ("GROQ_API_KEY", "Groq API Key (free fast Llama 3.3)"),
    ("GEMINI_API_KEY", "Google Gemini API Key (free Flash tier)"),
    ("NVIDIA_API_KEY", "NVIDIA NIM API Key (optional free fallback)"),
    ("TELEGRAM_BOT_TOKEN", "Telegram Bot Token (optional Perla Anywhere phone bridge)"),
    ("TELEGRAM_ALLOWED_CHAT_ID", "Telegram Allowed Chat ID (optional single-user lock)"),
)

VALID_VOICE_MODES: tuple[str, ...] = ("normal", "brief", "study", "focus")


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
        val = (v or "").replace("\r", "").replace("\n", "").strip()
        if key and val:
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
        tmp.write_text(content, encoding="utf-8")
        _chmod_private(tmp)
        os.replace(tmp, secrets_path)
        _chmod_private(secrets_path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return list(cleaned_updates.keys())


def _upsert_yaml_section_scalar(
    lines: list[str],
    section: str,
    key: str,
    yaml_value_literal: str,
) -> list[str]:
    """Update or insert `  key: value` inside a top-level YAML mapping section, preserving comments."""
    sec_re = re.compile(rf"^{re.escape(section)}\s*:\s*(#.*)?$")
    key_re = re.compile(rf"^(\s+){re.escape(key)}\s*:\s*.*$")

    sec_idx: Optional[int] = None
    for i, line in enumerate(lines):
        if sec_re.match(line):
            sec_idx = i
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

    for i in range(sec_idx + 1, sec_end):
        m = key_re.match(lines[i])
        if m:
            indent = m.group(1)
            out = list(lines)
            out[i] = f"{indent}{key}: {yaml_value_literal}"
            return out

    # Key not found inside existing section -> insert right after section header
    out = list(lines)
    out.insert(sec_idx + 1, f"  {key}: {yaml_value_literal}")
    return out


def update_config_yaml_safe(
    config_path: Path,
    *,
    wake_phrase: Optional[str] = None,
    default_mode: Optional[str] = None,
) -> bool:
    """Safely update `wake.phrase` and `conversation.default_mode` preserving comments & all other keys."""
    clean_phrase = (wake_phrase or "").strip() if wake_phrase is not None else None
    clean_mode = (default_mode or "").strip().lower() if default_mode is not None else None
    if clean_mode is not None and clean_mode not in VALID_VOICE_MODES:
        raise ValueError(f"Unsupported voice mode: {clean_mode!r}. Expected one of {VALID_VOICE_MODES}.")

    if not clean_phrase and not clean_mode:
        return False

    existing_text = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    parsed_before = yaml.safe_load(existing_text) if existing_text.strip() else {}
    if parsed_before is None:
        parsed_before = {}
    if not isinstance(parsed_before, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(parsed_before).__name__}")

    lines = existing_text.splitlines()
    if clean_phrase:
        lines = _upsert_yaml_section_scalar(lines, "wake", "phrase", json.dumps(clean_phrase))
    if clean_mode:
        lines = _upsert_yaml_section_scalar(lines, "conversation", "default_mode", json.dumps(clean_mode))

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

    # Verify unrelated top-level sections were not corrupted
    for k, v in parsed_before.items():
        if k not in ("wake", "conversation"):
            if parsed_after.get(k) != v:
                raise ValueError(f"Refused to save config.yaml: unrelated section '{k}' was altered.")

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


def run_setup_wizard(
    *,
    config_path: Optional[str | Path] = None,
    secrets_path: Optional[str | Path] = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., Any] = print,
    doctor_fn: Optional[Callable[[Path, bool], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run the interactive 60-second Perla setup wizard."""
    cfg_path = (
        Path(config_path).expanduser()
        if config_path is not None
        else (Path(__file__).resolve().parent.parent / "config.yaml")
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

    # Step 1: Environment readiness check
    env_info = _probe_environment(cfg_path, doctor_fn=doctor_fn)
    print_fn("\n[1/3] Environment Check")
    print_fn(f"  OS:           {env_info['os']} (Python {env_info['python']})")
    print_fn(f"  Microphone:   {env_info['mic_detail']}")
    print_fn(
        f"  CLI Backends: agy={'OK' if env_info['agy_found'] else 'not found'}, "
        f"claude={'OK' if env_info['claude_found'] else 'not found'}"
    )

    # Step 2: Optional API keys & Telegram credentials -> ~/.perla/secrets.env (0600)
    print_fn(f"\n[2/3] API Keys & Optional Telegram Bridge ({sec_path})")
    print_fn("  Press Enter to skip any key (existing keys are always preserved).")
    existing_secrets = load_secrets_env(sec_path)
    secret_updates: dict[str, str] = {}
    for key, label in WIZARD_SECRET_PROMPTS:
        status_hint = "already set, Enter to keep" if existing_secrets.get(key) else "optional, Enter to skip"
        try:
            raw = input_fn(f"  {label} [{key}] ({status_hint}): ")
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

    # Step 3: Wake phrase & default voice mode -> config.yaml (comment-preserving)
    print_fn(f"\n[3/3] Voice Preferences ({cfg_path})")
    current_phrase = cfg.wake.phrase or "hey perla"
    current_mode = getattr(cfg.conversation, "default_mode", "normal") or "normal"

    try:
        phrase_raw = input_fn(f"  Wake phrase [{current_phrase}]: ")
    except EOFError:
        phrase_raw = ""
    chosen_phrase = (phrase_raw or "").strip() or current_phrase

    try:
        mode_raw = input_fn(f"  Default voice mode ({'/'.join(VALID_VOICE_MODES)}) [{current_mode}]: ")
    except EOFError:
        mode_raw = ""
    chosen_mode_cand = (mode_raw or "").strip().lower() or current_mode
    if chosen_mode_cand not in VALID_VOICE_MODES:
        print_fn(f"  Unknown mode '{chosen_mode_cand}', keeping '{current_mode}'.")
        chosen_mode = current_mode
    else:
        chosen_mode = chosen_mode_cand

    config_updated = False
    if cfg_path.is_file() or chosen_phrase != current_phrase or chosen_mode != current_mode:
        config_updated = update_config_yaml_safe(
            cfg_path,
            wake_phrase=chosen_phrase,
            default_mode=chosen_mode,
        )
        print_fn(f"  Updated {cfg_path}: wake.phrase='{chosen_phrase}', conversation.default_mode='{chosen_mode}'")

    # Step 4: Crisp next steps
    print_fn("\nSetup complete! Recommended next steps:")
    print_fn("  1. Provision offline neural voice models:  perla-doctor --setup-models")
    print_fn("  2. Enroll owner voiceprint lock (optional): perla-doctor --enroll-voice")
    print_fn("  3. Launch Perla with Visual Control Center: perla-live --dashboard")

    return {
        "ok": True,
        "config_path": str(cfg_path),
        "secrets_path": str(sec_path),
        "environment": env_info,
        "saved_secrets": saved_secrets,
        "wake_phrase": chosen_phrase,
        "default_mode": chosen_mode,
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
        default=str(Path(__file__).resolve().parent.parent / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--secrets",
        default=str(DEFAULT_SECRETS_PATH),
        help="Path to ~/.perla/secrets.env",
    )
    args = parser.parse_args()
    result = run_setup_wizard(config_path=args.config, secrets_path=args.secrets)
    sys.exit(0 if result.get("ok") else 1)


if __name__ == "__main__":
    main()
