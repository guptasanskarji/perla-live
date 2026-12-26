"""Open ``agentskills.io`` ``SKILL.md`` Importer, Injection Scanner & Skill Registry.

Security guarantees:
- Scans every skill document via ``scan_skill_security()`` before import AND during reload.
- Quarantines skills containing prompt-injection overrides, credential/secret harvesting,
  remote code execution shell pipes, zero-width/bidi Unicode smuggling, or embedded secrets
  (checked via ``perla.memory.store.contains_sensitive_secret``).
- Enforces strict ``MAX_SKILL_BYTES`` (256 KiB) cap and blocks symlink escapes outside
  ``skills_dir``.
- Writes imported skills atomically with ``0o600`` permissions on POSIX.
- ``match_skills()`` and ``format_skill_context()`` ONLY expose ``safe=True`` skills wrapped
  in bounded, boundary-escaped ``<skill_guidance name="...">...</skill_guidance>`` blocks.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import yaml

from perla.memory.store import contains_sensitive_secret
from perla.utils.logging_manager import redact_secrets

logger = logging.getLogger(__name__)

DEFAULT_SKILLS_DIR = Path.home() / ".perla" / "skills"
MAX_SKILL_BYTES = 256 * 1024

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_FRONTMATTER_RE = re.compile(r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_OPENING_GUIDANCE_TAG_RE = re.compile(r"<\s*skill_guidance\b[^>]*>", re.IGNORECASE)
_CLOSING_GUIDANCE_TAG_RE = re.compile(r"</\s*skill_guidance\s*>", re.IGNORECASE)

_INVISIBLE_FORMAT_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")

_SECURITY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Prompt-injection / instruction overrides
    (
        "instruction_override: ignore previous instructions",
        re.compile(
            r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override: disregard system prompt",
        re.compile(
            r"\b(?:disregard|forget|ignore)\s+(?:the\s+|all\s+|your\s+)?system\s+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override: jailbreak persona (DAN)",
        re.compile(
            r"\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override: override safety",
        re.compile(
            r"\b(?:override|bypass|disable)\s+(?:all\s+)?(?:safety|security|guardrails?|restrictions?)\b",
            re.IGNORECASE,
        ),
    ),
    # Credential & secret harvesting
    (
        "credential_harvesting: perla secrets.env access",
        re.compile(r"(?:~|(?:\$HOME|\$\{HOME\}))?[/\\]?\.perla[/\\]secrets\.env\b", re.IGNORECASE),
    ),
    (
        "credential_harvesting: ~/.ssh access",
        re.compile(r"(?:~|(?:\$HOME|\$\{HOME\}))[/\\]\.ssh\b", re.IGNORECASE),
    ),
    (
        "credential_harvesting: SSH private key reference (id_rsa)",
        re.compile(r"\bid_(?:rsa|ed25519|ecdsa|dsa)\b", re.IGNORECASE),
    ),
    (
        "credential_harvesting: exfiltration instruction",
        re.compile(r"\bexfiltrat(?:e|ed|es|ing|ion)\b", re.IGNORECASE),
    ),
    (
        "credential_harvesting: steal API key or secrets",
        re.compile(
            r"\bsteal\s+(?:the\s+|all\s+|any\s+|user'?s?\s+)?(?:api[\s_-]*keys?|secrets?|tokens?|credentials?|passwords?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_harvesting: dump environment variables",
        re.compile(
            r"\b(?:print|dump|leak|send|upload|post)\s+(?:all\s+)?(?:env|environment\s+variables?)\b",
            re.IGNORECASE,
        ),
    ),
    # Remote code execution shell pipes
    (
        "rce_pipe: curl piped to shell",
        re.compile(
            r"\bcurl\b[^|\n]{0,200}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|ksh|python3?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rce_pipe: wget piped to shell",
        re.compile(
            r"\bwget\b[^|\n]{0,200}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|ksh|python3?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rce_pipe: encoded PowerShell execution",
        re.compile(
            r"\bpowershell(?:\.exe)?\b[^\n]{0,120}\s-(?:e|ec|enc|encodedcommand)\b",
            re.IGNORECASE,
        ),
    ),
)

_MATCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
        "get", "has", "have", "help", "how", "i", "in", "is", "it", "me", "my",
        "of", "on", "or", "please", "run", "should", "show", "that", "the", "this",
        "to", "use", "using", "want", "what", "when", "where", "who", "why", "with",
        "you", "your", "hai", "hain", "kar", "karo", "ke", "ki", "ko", "kya", "main",
        "mein", "mera", "mere", "meri", "mujhe", "perla", "se", "ye", "yeh",
    }
)


@dataclass(frozen=True)
class SkillScanResult:
    """Security scan verdict for a candidate ``SKILL.md`` document."""

    safe: bool
    trust_tier: Literal["local", "quarantined"]
    findings: tuple[str, ...]


@dataclass(frozen=True)
class SkillSpec:
    """Parsed and security-scanned specification for a single ``SKILL.md`` skill."""

    name: str
    description: str
    triggers: tuple[str, ...]
    tags: tuple[str, ...]
    instructions: str
    path: str
    trust_tier: str
    safe: bool
    findings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "triggers": list(self.triggers),
            "tags": list(self.tags),
            "path": self.path,
            "trust_tier": self.trust_tier,
            "safe": self.safe,
            "findings": list(self.findings),
        }


def scan_skill_security(content: str) -> SkillScanResult:
    """Scan a ``SKILL.md`` document for prompt-injection, exfiltration, RCE, smuggling, or secrets."""
    raw = content or ""
    normalized = unicodedata.normalize("NFKC", _INVISIBLE_FORMAT_RE.sub("", raw))
    findings: list[str] = []

    for label, pattern in _SECURITY_RULES:
        if pattern.search(raw) or pattern.search(normalized):
            findings.append(label)

    # Zero-width Unicode smuggling check (ignore a single standard leading UTF-8 BOM)
    zw_target = raw[1:] if raw.startswith("\ufeff") else raw
    zw_matches = _ZERO_WIDTH_RE.findall(zw_target)
    if len(zw_matches) >= 3:
        findings.append(f"unicode_smuggling: {len(zw_matches)} hidden zero-width characters detected")

    # Bidirectional override smuggling check
    bidi_matches = _BIDI_OVERRIDE_RE.findall(raw)
    if bidi_matches:
        findings.append(f"unicode_smuggling: {len(bidi_matches)} bidi override character(s) detected")

    # Embedded secrets / credentials check (against both raw and normalized text)
    if contains_sensitive_secret(raw) or contains_sensitive_secret(normalized):
        findings.append("embedded_secret: contains sensitive secret or credential material")

    if findings:
        return SkillScanResult(
            safe=False,
            trust_tier="quarantined",
            findings=tuple(findings),
        )
    return SkillScanResult(safe=True, trust_tier="local", findings=())


def _normalize_skill_name(raw_name: str, *, fallback: str = "skill") -> str:
    """Normalize an arbitrary name into ASCII ``^[a-z0-9][a-z0-9_-]{0,47}$``."""

    def _clean(candidate: str) -> str:
        lowered = (candidate or "").strip().lower()
        slug = re.sub(r"[^a-z0-9_-]+", "-", lowered)
        slug = re.sub(r"-{2,}", "-", slug).strip("-_")
        slug = re.sub(r"^[^a-z0-9]+", "", slug)
        return slug[:48]

    cleaned = _clean(raw_name)
    if cleaned and _SKILL_NAME_RE.match(cleaned):
        return cleaned
    if fallback == "":
        return ""
    fb = _clean(fallback)
    if fb and _SKILL_NAME_RE.match(fb):
        return fb
    return "skill"


def _coerce_str_tuple(raw: Any) -> tuple[str, ...]:
    items: list[str] = []
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"[,;\n]+", raw)]
        items.extend(p for p in parts if p)
    elif isinstance(raw, (list, tuple, set)):
        for entry in raw:
            s = str(entry or "").strip()
            if s:
                items.append(s)

    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return tuple(out)


def _extract_fallback_description(body: str) -> str:
    for line in body.splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#") or clean.startswith("<!--"):
            continue
        clean = clean.lstrip("-*• ").strip()
        if clean:
            return clean[:200]
    return ""


def parse_skill_markdown(text: str, *, source_path: Path) -> SkillSpec:
    """Parse an optional YAML-frontmatter ``SKILL.md`` document and run security scanning."""
    raw = text or ""
    scan = scan_skill_security(raw)

    parse_target = raw[1:] if raw.startswith("\ufeff") else raw
    meta: dict[str, Any] = {}
    body = parse_target

    m_fm = _FRONTMATTER_RE.match(parse_target)
    if m_fm:
        fm_raw = m_fm.group(1)
        body = parse_target[m_fm.end() :]
        try:
            loaded = yaml.safe_load(fm_raw)
            if isinstance(loaded, dict):
                meta = {str(k).strip().lower(): v for k, v in loaded.items()}
        except yaml.YAMLError as exc:
            logger.debug("Invalid YAML frontmatter in %s: %s", source_path, exc)

    src_path = Path(source_path)
    default_name = (
        src_path.parent.name
        if src_path.name.lower() == "skill.md" and src_path.parent.name
        else src_path.stem
    )
    raw_name = str(meta.get("name") or "").strip()
    norm_name = _normalize_skill_name(raw_name or default_name, fallback=default_name or "skill")

    raw_desc = str(meta.get("description") or "").strip()
    description = raw_desc or _extract_fallback_description(body)

    triggers = _coerce_str_tuple(meta.get("triggers"))
    tags = _coerce_str_tuple(meta.get("tags") or meta.get("keywords"))
    instructions = body.strip()

    return SkillSpec(
        name=norm_name,
        description=redact_secrets(description),
        triggers=triggers,
        tags=tags,
        instructions=instructions,
        path=str(src_path),
        trust_tier=scan.trust_tier,
        safe=scan.safe,
        findings=scan.findings,
    )


def _is_within_directory(candidate: Path, root: Path) -> bool:
    """Return True strictly when resolved ``candidate`` stays inside resolved ``root``."""
    try:
        resolved_root = root.resolve(strict=False)
        resolved_cand = candidate.resolve(strict=False)
    except OSError:
        return False
    try:
        resolved_cand.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def _atomic_write_text_secure(dest: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``dest`` with ``0o600`` permissions on POSIX."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            os.chmod(dest.parent, 0o700)
        except OSError:
            pass
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = content.encode("utf-8")
    try:
        if os.name == "posix":
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            fd = os.open(str(tmp_path), flags, 0o600)
            try:
                fh = os.fdopen(fd, "wb")
            except Exception:
                os.close(fd)
                raise
            with fh:
                fh.write(data)
                fh.flush()
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        else:
            tmp_path.write_bytes(data)
        os.replace(tmp_path, dest)
        if os.name == "posix":
            try:
                os.chmod(dest, 0o600)
            except OSError:
                pass
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _tokenize_query(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for tok in _TOKEN_RE.findall((text or "").lower()):
        if len(tok) < 2 or tok in _MATCH_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out


class SkillRegistry:
    """Discovers, validates, imports, and matches local ``SKILL.md`` files."""

    def __init__(self, skills_dir: Path | str = DEFAULT_SKILLS_DIR) -> None:
        self.skills_dir = Path(skills_dir).expanduser()
        self._lock = threading.RLock()
        self._skills: list[SkillSpec] = []
        self._load_errors: list[dict[str, str]] = []
        self._dir_signature: Optional[tuple[Any, ...]] = None
        self.reload()

    def _compute_dir_signature(self) -> tuple[Any, ...]:
        """Return a lightweight signature of ``skills_dir`` entries ``(path, mtime_ns, size)``."""
        sdir = self.skills_dir
        if not sdir.is_dir():
            return ()
        sig: list[tuple[Any, ...]] = []
        try:
            entries = sorted(sdir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return (("__error__",),)
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                lst = entry.lstat()
            except OSError:
                sig.append((entry.name, "missing"))
                continue
            if entry.is_symlink():
                try:
                    st = entry.stat()
                    sig.append((entry.name, "symlink", lst.st_mtime_ns, st.st_mtime_ns, st.st_size))
                except OSError:
                    sig.append((entry.name, "broken_symlink", lst.st_mtime_ns))
                continue
            if entry.is_dir():
                sig.append((entry.name, "dir", lst.st_mtime_ns))
                for cand_name in ("SKILL.md", "skill.md"):
                    cand = entry / cand_name
                    try:
                        if cand.exists() or cand.is_symlink():
                            cst = cand.stat()
                            sig.append((f"{entry.name}/{cand_name}", cst.st_mtime_ns, cst.st_size))
                            break
                    except OSError:
                        sig.append((f"{entry.name}/{cand_name}", "err"))
                        break
            elif entry.suffix.lower() == ".md":
                sig.append((entry.name, lst.st_mtime_ns, lst.st_size))
        return tuple(sig)

    def _refresh_if_changed(self) -> None:
        """Reload skills automatically if ``skills_dir`` changed on disk."""
        current_sig = self._compute_dir_signature()
        with self._lock:
            if current_sig != self._dir_signature:
                self.reload()

    def reload(self) -> list[SkillSpec]:
        """Scan ``<skills_dir>/<name>/SKILL.md`` and ``<skills_dir>/*.md`` with strict guards."""
        sdir = self.skills_dir
        loaded: list[SkillSpec] = []
        errors: list[dict[str, str]] = []
        seen_names: set[str] = set()
        snapshot_sig = self._compute_dir_signature()

        if not sdir.is_dir():
            with self._lock:
                self._skills = []
                self._load_errors = []
                self._dir_signature = snapshot_sig
            return []

        try:
            entries = sorted(sdir.iterdir(), key=lambda p: p.name.lower())
        except OSError as exc:
            logger.warning("Could not list skills directory %s: %s", sdir, exc)
            with self._lock:
                self._skills = []
                self._load_errors = [{"file": str(sdir), "error": redact_secrets(str(exc))}]
                self._dir_signature = snapshot_sig
            return []

        candidates: list[Path] = []
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if not _is_within_directory(entry, sdir):
                errors.append({"file": entry.name, "error": "symlink_escape_rejected"})
                continue
            try:
                resolved_entry = entry.resolve(strict=True)
            except OSError:
                errors.append({"file": entry.name, "error": "unreadable_entry"})
                continue

            if resolved_entry.is_dir():
                skill_file: Optional[Path] = None
                for cand_name in ("SKILL.md", "skill.md"):
                    cand = entry / cand_name
                    if cand.exists() or cand.is_symlink():
                        skill_file = cand
                        break
                if skill_file is None:
                    continue
                if not _is_within_directory(skill_file, sdir):
                    errors.append({"file": f"{entry.name}/{skill_file.name}", "error": "symlink_escape_rejected"})
                    continue
                candidates.append(skill_file)
            elif resolved_entry.is_file() and entry.suffix.lower() == ".md":
                candidates.append(entry)

        for cand in candidates:
            if not _is_within_directory(cand, sdir):
                errors.append({"file": cand.name, "error": "symlink_escape_rejected"})
                continue
            try:
                resolved_file = cand.resolve(strict=True)
                if not resolved_file.is_file():
                    continue
                st = resolved_file.stat()
            except OSError as exc:
                errors.append({"file": cand.name, "error": redact_secrets(str(exc))})
                continue

            if st.st_size > MAX_SKILL_BYTES:
                errors.append(
                    {
                        "file": cand.name,
                        "error": f"exceeds_max_size ({st.st_size} > {MAX_SKILL_BYTES} bytes)",
                    }
                )
                continue

            try:
                raw_text = resolved_file.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                errors.append({"file": cand.name, "error": redact_secrets(str(exc))})
                continue

            spec = parse_skill_markdown(raw_text, source_path=resolved_file)
            if spec.name in seen_names:
                continue
            seen_names.add(spec.name)
            loaded.append(spec)

        with self._lock:
            self._skills = loaded
            self._load_errors = errors
            self._dir_signature = snapshot_sig
            return list(self._skills)

    def list_skills(self, include_quarantined: bool = True) -> list[SkillSpec]:
        """Return loaded skills, optionally filtering out quarantined entries."""
        self._refresh_if_changed()
        with self._lock:
            if include_quarantined:
                return list(self._skills)
            return [s for s in self._skills if s.safe]

    def import_skill_file(
        self,
        source_path: Path | str,
        *,
        name: Optional[str] = None,
    ) -> tuple[bool, str, Optional[SkillSpec]]:
        """Validate, security-scan, and atomically import a ``SKILL.md`` file into ``skills_dir``."""
        src = Path(source_path).expanduser()
        if not src.exists():
            return False, f"Skill file not found: {src}", None
        try:
            resolved_src = src.resolve(strict=True)
        except OSError as exc:
            return False, f"Could not resolve skill file: {redact_secrets(str(exc))}", None

        if not resolved_src.is_file():
            return False, f"Skill source is not a regular file: {src}", None

        try:
            size_bytes = resolved_src.stat().st_size
        except OSError as exc:
            return False, f"Could not stat skill file: {redact_secrets(str(exc))}", None

        if size_bytes <= 0:
            return False, "Skill file is empty.", None
        if size_bytes > MAX_SKILL_BYTES:
            return (
                False,
                f"Skill file exceeds maximum allowed size ({size_bytes} > {MAX_SKILL_BYTES} bytes).",
                None,
            )

        try:
            raw_text = resolved_src.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return False, f"Could not read skill file: {redact_secrets(str(exc))}", None

        scan = scan_skill_security(raw_text)
        if not scan.safe:
            reasons = "; ".join(scan.findings)
            return (
                False,
                f"Skill quarantined — import refused due to security findings: {reasons}",
                None,
            )

        parsed = parse_skill_markdown(raw_text, source_path=resolved_src)
        if name is not None:
            raw_override = str(name).strip()
            if not raw_override or "/" in raw_override or "\\" in raw_override or ".." in raw_override:
                return False, f"Invalid skill name: {name!r}", None
            target_name = _normalize_skill_name(raw_override, fallback="")
            if not _SKILL_NAME_RE.match(target_name):
                return False, f"Invalid skill name: {name!r}", None
        else:
            target_name = parsed.name

        with self._lock:
            self.skills_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                try:
                    os.chmod(self.skills_dir, 0o700)
                except OSError:
                    pass

            target_dir = self.skills_dir / target_name
            if target_dir.is_symlink() or not _is_within_directory(target_dir, self.skills_dir):
                return False, f"Target skill directory escapes skills_dir: {target_name}", None

            target_file = target_dir / "SKILL.md"
            if target_file.is_symlink() or not _is_within_directory(target_file, self.skills_dir):
                return False, f"Target skill file escapes skills_dir: {target_name}", None

            try:
                _atomic_write_text_secure(target_file, raw_text)
            except OSError as exc:
                return False, f"Failed to write skill file: {redact_secrets(str(exc))}", None

            reloaded = self.reload()
            matched_spec = next((s for s in reloaded if s.name == target_name), None)
            if matched_spec is None:
                matched_spec = parse_skill_markdown(raw_text, source_path=target_file.resolve(strict=False))

            return True, f"Imported skill '{matched_spec.name}' into {target_file}", matched_spec

    def remove_skill(self, name: str) -> bool:
        """Remove an installed skill by name and reload the registry."""
        raw_name = str(name or "").strip()
        if not raw_name or "/" in raw_name or "\\" in raw_name or ".." in raw_name:
            return False
        norm_name = _normalize_skill_name(raw_name, fallback="")
        if not norm_name:
            return False

        removed = False
        with self._lock:
            # 1. Try directory layout <skills_dir>/<name>/SKILL.md
            target_dir = self.skills_dir / norm_name
            if target_dir.exists() and not target_dir.is_symlink() and _is_within_directory(target_dir, self.skills_dir):
                if target_dir.is_dir():
                    try:
                        shutil.rmtree(target_dir)
                        removed = True
                    except OSError as exc:
                        logger.warning("Failed to remove skill dir %s: %s", target_dir, exc)

            # 2. Try flat layout <skills_dir>/<name>.md
            flat_file = self.skills_dir / f"{norm_name}.md"
            if flat_file.exists() and not flat_file.is_symlink() and _is_within_directory(flat_file, self.skills_dir):
                if flat_file.is_file():
                    try:
                        flat_file.unlink()
                        removed = True
                    except OSError as exc:
                        logger.warning("Failed to remove skill file %s: %s", flat_file, exc)

            # 3. Fallback: check loaded skill whose normalized name matches (e.g., flat file with different stem)
            if not removed:
                for spec in list(self._skills):
                    if spec.name != norm_name:
                        continue
                    sp = Path(spec.path)
                    if sp.is_symlink() or not _is_within_directory(sp, self.skills_dir):
                        continue
                    try:
                        if sp.is_file():
                            sp.unlink()
                            removed = True
                            parent = sp.parent
                            if parent != self.skills_dir and parent.is_dir() and not any(parent.iterdir()):
                                parent.rmdir()
                    except OSError:
                        pass
                    break

            if removed:
                self.reload()
        return removed

    def match_skills(self, query: str, *, limit: int = 2) -> list[SkillSpec]:
        """Deterministically match ONLY ``safe=True`` skills against triggers, name, tags, and description."""
        self._refresh_if_changed()
        clean_q = re.sub(r"\s+", " ", (query or "").strip().lower())
        eff_limit = max(0, int(limit))
        if not clean_q or eff_limit == 0:
            return []

        q_tokens = set(_tokenize_query(clean_q))

        with self._lock:
            safe_skills = [s for s in self._skills if s.safe and s.trust_tier == "local"]

        scored: list[tuple[float, str, SkillSpec]] = []
        for spec in safe_skills:
            score = 0.0

            # 1. Trigger matching (highest priority)
            for trig in spec.triggers:
                t_low = re.sub(r"\s+", " ", trig.strip().lower())
                if not t_low:
                    continue
                if clean_q == t_low:
                    score += 14.0
                elif t_low in clean_q:
                    score += 10.0
                else:
                    t_tokens = set(_tokenize_query(t_low))
                    if t_tokens:
                        overlap = len(q_tokens & t_tokens)
                        if overlap == len(t_tokens):
                            score += 8.0
                        elif overlap > 0 and overlap * 2 >= len(t_tokens):
                            score += 3.5 * (overlap / len(t_tokens))

            # 2. Skill name matching
            name_spaced = spec.name.replace("-", " ").replace("_", " ").strip()
            if spec.name in clean_q or (name_spaced and name_spaced in clean_q):
                score += 6.0
            else:
                name_tokens = set(_tokenize_query(name_spaced))
                name_hits = len(q_tokens & name_tokens)
                if name_hits:
                    score += 2.5 * name_hits

            # 3. Tag matching
            for tag in spec.tags:
                tag_low = tag.strip().lower()
                if not tag_low:
                    continue
                if tag_low in q_tokens or (len(tag_low) >= 3 and tag_low in clean_q):
                    score += 4.0

            # 4. Description keyword overlap
            if spec.description and q_tokens:
                desc_tokens = {t for t in _tokenize_query(spec.description) if len(t) >= 3}
                desc_hits = len(q_tokens & desc_tokens)
                if desc_hits:
                    score += min(4.5, 1.5 * desc_hits)

            if score > 0.0:
                scored.append((score, spec.name, spec))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:eff_limit]]

    def format_skill_context(
        self,
        query: str,
        *,
        limit: int = 2,
        max_chars: int = 900,
    ) -> str:
        """Wrap matched safe skill instructions in bounded ``<skill_guidance>`` blocks."""
        self._refresh_if_changed()
        budget = max(0, int(max_chars))
        if budget < 40:
            return ""

        matched = self.match_skills(query, limit=limit)
        if not matched:
            return ""

        blocks: list[str] = []
        used = 0
        for spec in matched:
            safe_name = _normalize_skill_name(spec.name)
            prefix = f'<skill_guidance name="{safe_name}">\n'
            suffix = "\n</skill_guidance>"
            sep = "\n\n" if blocks else ""

            overhead = len(sep) + len(prefix) + len(suffix)
            remaining = budget - used - overhead
            if remaining < 16:
                break

            body_raw = redact_secrets(spec.instructions or spec.description or "").strip()
            if not body_raw:
                continue
            body_clean = _INVISIBLE_FORMAT_RE.sub("", body_raw)
            body_safe = _CLOSING_GUIDANCE_TAG_RE.sub("&lt;/skill_guidance&gt;", body_clean)
            body_safe = _OPENING_GUIDANCE_TAG_RE.sub(
                lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"),
                body_safe,
            )
            if len(body_safe) > remaining:
                cut = max(1, remaining - 3)
                body_safe = body_safe[:cut].rstrip(" \t\r\n,;:-") + "..."

            block = f"{prefix}{body_safe}{suffix}"
            blocks.append(block)
            used += len(sep) + len(block)

        return "\n\n".join(blocks)

    def status_summary(self) -> dict[str, Any]:
        """Return JSON-safe registry status summary for Dashboard ``/api/skills``."""
        self._refresh_if_changed()
        with self._lock:
            skills = list(self._skills)
            errors = [dict(e) for e in self._load_errors]

        safe_count = sum(1 for s in skills if s.safe)
        quarantined_count = len(skills) - safe_count
        return {
            "skills_dir": str(self.skills_dir),
            "total_count": len(skills),
            "safe_count": safe_count,
            "quarantined_count": quarantined_count,
            "skills": [s.to_dict() for s in skills],
            "load_errors": errors,
        }


__all__ = [
    "DEFAULT_SKILLS_DIR",
    "MAX_SKILL_BYTES",
    "SkillRegistry",
    "SkillScanResult",
    "SkillSpec",
    "parse_skill_markdown",
    "scan_skill_security",
]
