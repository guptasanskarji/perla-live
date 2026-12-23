"""Obsidian-compatible Markdown vault sync for Perla Senior SWE Mentor.

Exports human-editable Markdown files to ``<vault_dir>/mentor/``:
- ``<vault_dir>/mentor/weakness_radar.md``: YAML frontmatter, Top Weak Points,
  Overconfident Blind Spots, 8-Pillar Elo & Retention table, and 15-Min/Day Study Plan.
- ``<vault_dir>/mentor/pillars/<pillar_slug>.md``: per-pillar active concepts,
  unresolved weak points, sticky Yaad Rakhne Ka Trick, and Senior Mental Models.

Security & Durability Guarantees:
- Pure Python stdlib only (macOS + Windows parity).
- Atomic writes via ``os.open(..., 0o600)`` + ``os.replace`` and ``0700`` directories on POSIX.
- Strict ``redact_secrets()`` scrubbing and path-confinement validation (zero path traversal).
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from perla.memory.voice_capture import DEFAULT_VAULT_DIR
from perla.mentor.curriculum import PILLARS
from perla.mentor.store import contains_mentor_secret, redact_mentor_text

logger = logging.getLogger(__name__)

_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9_-]+")
_VALID_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def _utc_now(now: Optional[datetime] = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _chmod_dir_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def _chmod_file_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _reject_symlink(path: Path, label: str) -> None:
    """Fail-closed symlink guard rejecting any symlink before directory creation, chmod, or write."""
    if path.is_symlink():
        raise ValueError(f"Symlink blocked for security ({label}): {path}")


def _atomic_write_private(path: Path, content: str) -> None:
    """Atomically write private UTF-8 text with 0700 parent dir and 0600 file permissions."""
    _reject_symlink(path.parent, "parent_dir")
    _reject_symlink(path, "target_file")
    path.parent.mkdir(parents=True, exist_ok=True)
    _chmod_dir_private(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    try:
        if os.name == "posix":
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(tmp), flags, 0o600)
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
        else:
            tmp.write_text(content, encoding="utf-8")
        _reject_symlink(path, "target_file")
        os.replace(tmp, path)
        _chmod_file_private(path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _scrub_markdown_text(text: str) -> str:
    """Scrub multi-line PEM blocks first, then scrub secrets line-by-line for Obsidian vault files."""
    if not text:
        return ""
    pre_redacted = redact_mentor_text(str(text))
    safe_lines: list[str] = []
    for line in pre_redacted.splitlines():
        redacted = redact_mentor_text(line)
        if contains_mentor_secret(redacted):
            safe_lines.append("[REDACTED]")
        else:
            safe_lines.append(redacted)
    return "\n".join(safe_lines)


def pillar_slug(pillar_name: str) -> str:
    """Convert a pillar name into a strict path-safe ``[a-z0-9_-]`` slug (zero traversal/reserved names)."""
    raw = str(pillar_name or "").strip()
    if not raw:
        raise ValueError("Pillar name cannot be empty.")
    if ".." in raw or "/" in raw or "\\" in raw or "\x00" in raw:
        raise ValueError(f"Unsafe pillar name rejected: {pillar_name!r}")
    slug = _SLUG_UNSAFE_RE.sub("_", raw.lower()).strip("_-")
    slug = re.sub(r"_+", "_", slug)[:64].strip("_-")
    if not slug or not _VALID_SLUG_RE.match(slug):
        raise ValueError(f"Could not derive safe slug from pillar name: {pillar_name!r}")
    if slug in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Reserved Windows device name rejected: {pillar_name!r}")
    return slug


def _ensure_confined_path(root: Path, target: Path) -> Path:
    """Fail-closed path confinement check preventing directory traversal outside ``root``."""
    resolved_root = root.resolve(strict=False)
    resolved_target = target.resolve(strict=False)
    try:
        rel = resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked: {target} escapes {root}") from exc
    if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"Invalid target path inside {root}: {target}")
    return resolved_target


class MentorVaultSync:
    """Exports Senior SWE Mentor radar and 8-pillar notes as private Obsidian Markdown."""

    def __init__(
        self,
        mentor_manager: Any,
        *,
        vault_dir: Optional[str | Path] = None,
    ) -> None:
        self.mentor = mentor_manager
        self.vault_dir = (
            Path(vault_dir).expanduser() if vault_dir is not None else DEFAULT_VAULT_DIR
        )
        self._lock = threading.RLock()

    @property
    def mentor_dir(self) -> Path:
        return self.vault_dir / "mentor"

    @property
    def pillars_dir(self) -> Path:
        return self.mentor_dir / "pillars"

    def _ensure_dirs(self) -> None:
        _reject_symlink(self.vault_dir, "vault_dir")
        _reject_symlink(self.mentor_dir, "mentor_dir")
        _reject_symlink(self.pillars_dir, "pillars_dir")
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        _chmod_dir_private(self.vault_dir)
        self.mentor_dir.mkdir(parents=True, exist_ok=True)
        _chmod_dir_private(self.mentor_dir)
        self.pillars_dir.mkdir(parents=True, exist_ok=True)
        _chmod_dir_private(self.pillars_dir)

    def sync_weakness_radar(self, *, now: Optional[datetime] = None) -> Path:
        """Render and atomically write ``<vault_dir>/mentor/weakness_radar.md``."""
        now_utc = _utc_now(now)
        updated_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        stats = self.mentor.store.get_stats(now=now_utc)
        pillars = self.mentor.store.get_pillar_radar(now=now_utc)
        all_ranked = self.mentor.store.get_weak_points(limit=50, now=now_utc)
        top_weak = all_ranked[:8]
        blind_spots = [
            item for item in all_ranked if float(item.get("confidence_bias", 0.0)) > 0.15
        ]
        blind_spots.sort(key=lambda x: float(x.get("confidence_bias", 0.0)), reverse=True)
        study_plan = self.mentor.build_study_plan(minutes=15, now=now_utc)

        lines: list[str] = [
            "---",
            f"updated_at: {updated_iso}",
            "tags: [perla-mentor, weakness-radar]",
            f"avg_elo: {stats.get('avg_elo', 1000.0)}",
            f"due_cards: {stats.get('due_cards', 0)}",
            f"reviews_7d: {stats.get('reviews_7d', 0)}",
            "---",
            "",
            "# Senior SWE Weakness Radar (5 YoE)",
            "",
            f"- **Average Elo:** {round(float(stats.get('avg_elo', 1000.0)), 1)}",
            f"- **Due Cards:** {int(stats.get('due_cards', 0))} / {int(stats.get('cards', 0))}",
            f"- **Unresolved Weak Points:** {int(stats.get('unresolved_weak_points', 0))}",
            f"- **7-Day Reviews:** {int(stats.get('reviews_7d', 0))}",
            "",
            "## Top Weak Points",
            "",
        ]

        if top_weak:
            for idx, item in enumerate(top_weak, start=1):
                ret_pct = int(round(float(item.get("retrievability", 0.5)) * 100))
                elo = round(float(item.get("elo_mastery", 1000.0)))
                rank = float(item.get("weakness_rank", 0.0))
                lines.append(
                    f"{idx}. **{item['title']}** (`{item['concept_id']}` · {item['pillar']}) — "
                    f"Elo {elo} | Retention {ret_pct}% | WeaknessRank {rank:.2f}"
                )
                for wp in item.get("weak_points") or []:
                    lines.append(
                        f"   - Weak pattern (sev {wp['severity']}, x{wp['occurrences']}): {wp['pattern']}"
                    )
        else:
            lines.append("- No weak points recorded yet — keep reviewing!")

        lines.extend(["", "## Overconfident Blind Spots", ""])
        if blind_spots:
            for item in blind_spots[:6]:
                bias = float(item.get("confidence_bias", 0.0))
                elo = round(float(item.get("elo_mastery", 1000.0)))
                lines.append(
                    f"- **{item['title']}** (`{item['concept_id']}`) — "
                    f"Confidence Bias `+{bias:.2f}` (Elo {elo})"
                )
        else:
            lines.append(
                "- No overconfident blind spots detected yet (high confidence + low recall triggers this section)."
            )

        lines.extend(
            [
                "",
                "## 8-Pillar Elo & Retention",
                "",
                "| Pillar | Concepts | Avg Elo | Avg Retention | Due Cards | Weak Points |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for p in pillars:
            ret_pct = int(round(float(p.get("avg_retrievability", 0.5)) * 100))
            lines.append(
                f"| {p['pillar']} | {p['concept_count']} | {round(float(p['avg_elo']), 1)} | "
                f"{ret_pct}% | {p['due_cards']} | {p['unresolved_weak_points']} |"
            )

        lines.extend(
            [
                "",
                "## 15-Min/Day Study Plan",
                "",
                study_plan,
                "",
            ]
        )

        content = _scrub_markdown_text("\n".join(lines)) + "\n"
        with self._lock:
            self._ensure_dirs()
            raw_target = self.mentor_dir / "weakness_radar.md"
            _reject_symlink(raw_target, "weakness_radar.md")
            target = _ensure_confined_path(self.vault_dir, raw_target)
            _reject_symlink(target, "weakness_radar.md")
            _atomic_write_private(target, content)
            return target

    def sync_pillar(self, pillar_name: str, *, now: Optional[datetime] = None) -> Path:
        """Render and atomically write ``<vault_dir>/mentor/pillars/<pillar_slug>.md``."""
        slug = pillar_slug(pillar_name)
        now_utc = _utc_now(now)
        updated_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        ranked = self.mentor.store.get_weak_points(limit=50, pillar=pillar_name, now=now_utc)
        cards = self.mentor.store.list_cards(pillar=pillar_name, now=now_utc)
        cards_by_concept: dict[str, list[dict[str, Any]]] = {}
        for c in cards:
            cards_by_concept.setdefault(str(c["concept_id"]), []).append(c)

        lines: list[str] = [
            "---",
            f"updated_at: {updated_iso}",
            f"pillar: \"{pillar_name.replace(chr(34), '')}\"",
            f"pillar_slug: {slug}",
            f"tags: [perla-mentor, pillar, {slug}]",
            "---",
            "",
            f"# {pillar_name}",
            "",
            "## Active Concepts & Weak Points",
            "",
        ]

        if not ranked:
            lines.append("- No active concepts found in this pillar.")
        else:
            for item in ranked:
                cid = str(item["concept_id"])
                elo = round(float(item.get("elo_mastery", 1000.0)))
                ret_pct = int(round(float(item.get("retrievability", 0.5)) * 100))
                lines.append(f"### {item['title']} (`{cid}`)")
                lines.append(f"- **Elo:** {elo} | **Retention:** {ret_pct}% | **Reviews:** {item.get('review_count', 0)}")
                if item.get("summary"):
                    lines.append(f"- **Summary:** {item['summary']}")
                wps = item.get("weak_points") or []
                if wps:
                    lines.append("- **Unresolved Weak Points:**")
                    for wp in wps:
                        lines.append(f"  - (sev {wp['severity']}, x{wp['occurrences']}) {wp['pattern']}")

                concept_cards = cards_by_concept.get(cid, [])
                seen_tricks: set[str] = set()
                seen_models: set[str] = set()
                for card in concept_cards:
                    trick = str(card.get("memory_trick") or "").strip()
                    model = str(card.get("mental_model") or "").strip()
                    if trick and trick not in seen_tricks:
                        seen_tricks.add(trick)
                        lines.append(f"- **Yaad Rakhne Ka Trick:** {trick}")
                    if model and model not in seen_models:
                        seen_models.add(model)
                        lines.append(f"- **Senior Mental Model:** {model}")
                lines.append("")

        content = _scrub_markdown_text("\n".join(lines)) + "\n"
        with self._lock:
            self._ensure_dirs()
            raw_target = self.pillars_dir / f"{slug}.md"
            _reject_symlink(raw_target, f"{slug}.md")
            target = _ensure_confined_path(self.vault_dir, raw_target)
            _reject_symlink(target, f"{slug}.md")
            _atomic_write_private(target, content)
            return target

    def sync_all(self, *, now: Optional[datetime] = None) -> dict[str, Any]:
        """Sync ``weakness_radar.md`` and all 8 pillar Markdown files atomically."""
        now_utc = _utc_now(now)
        radar_path = self.sync_weakness_radar(now=now_utc)
        pillar_paths: dict[str, Path] = {}
        for p in PILLARS:
            try:
                pillar_paths[p] = self.sync_pillar(p, now=now_utc)
            except Exception as exc:
                logger.debug("MentorVaultSync pillar %r skipped: %s", p, exc)
        return {
            "radar_path": radar_path,
            "pillar_paths": pillar_paths,
            "pillar_count": len(pillar_paths),
        }
