"""Zero-OAuth Checkpointed Local Connectors (Apple Notes + Obsidian Vaults) for Second Brain RAG.

Architecture:
- Strictly local, zero-OAuth, zero-external-dependency connectors.
- ``AppleNotesConnector`` opens ``NoteStore.sqlite`` strictly read-only (with ``immutable=1``
  fallback when locked by Notes.app), decodes Apple CoreData epoch timestamps (2001-01-01),
  and extracts readable UTF-8 text from ``ZTITLE1``, ``ZSNIPPET``, and gzip-compressed
  ``ZDATA`` protobuf payloads without external protobuf libraries.
- ``ObsidianConnector`` walks configured Obsidian vaults cross-platform (macOS/Windows/Linux),
  skipping ``.obsidian``, ``.trash``, ``.git``, secret/credential files, and escaping symlinks.
- ``LocalConnectorManager`` checkpoints ``last_sync_ts`` atomically (``0o600`` on POSIX),
  materializes redacted Markdown mirror files under ``~/.perla/connector_docs/<source_kind>/<hash>.md``
  (``0o600`` on POSIX), and feeds them directly into ``SecondBrainIndex.index_folders(...)`` with
  zero schema changes to ``SecondBrainIndex``.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from perla.memory.store import contains_sensitive_secret
from perla.rag.indexer import SecondBrainIndex
from perla.utils.logging_manager import redact_secrets
from perla.vision.documents import is_sensitive_document_path

logger = logging.getLogger(__name__)

DEFAULT_CONNECTOR_STATE_PATH = Path.home() / ".perla" / "connector_state.json"
DEFAULT_CONNECTOR_CACHE_DIR = Path.home() / ".perla" / "connector_docs"
APPLE_NOTES_DEFAULT_DB = (
    Path.home()
    / "Library"
    / "Group Containers"
    / "group.com.apple.notes"
    / "NoteStore.sqlite"
)
APPLE_COREDATA_EPOCH_OFFSET = 978307200.0  # 2001-01-01T00:00:00Z in Unix epoch seconds

_MAX_GZIP_DECOMPRESSED_BYTES = 4 * 1024 * 1024
_OBSIDIAN_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".obsidian",
        ".trash",
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
    }
)
_EXTRA_SECRET_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "secrets.env",
        "secrets.md",
        "secrets.txt",
        "credentials.md",
        "credentials.txt",
        "credentials.json",
    }
)
_MD_H1_RE = re.compile(r"^\s*#\s+(.+?)\s*#*\s*$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PRINTABLE_RUN_RE = re.compile(r"[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f]{4,}")


@dataclass(frozen=True)
class ConnectorDocument:
    """Normalized document fetched from a local zero-OAuth connector."""

    source_kind: str
    source_id: str
    title: str
    content: str
    updated_ts: float
    citation_path: str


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


def _slugify_label(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", (text or "").strip()).strip("-_")
    return (slug[:max_len] or "note").lower()


def _dir_has_markdown_files(directory: Path) -> bool:
    """Return True if ``directory`` exists and contains at least one ``.md`` file."""
    try:
        if not directory.is_dir():
            return False
        for _root, _dirs, files in os.walk(str(directory), followlinks=False):
            for fname in files:
                if fname.lower().endswith(".md"):
                    return True
    except OSError:
        return False
    return False


def effective_rag_folders(
    configured_folders: Sequence[str | Path],
    cache_dir: Optional[Path | str] = None,
    *,
    rag_index: Optional[SecondBrainIndex] = None,
) -> list[str]:
    """Return deduplicated ``configured_folders`` plus ``cache_dir`` when connector docs exist.

    Prevents manual RAG re-indexes, ``SecondBrainWatcher`` cycles, and ``--index-folder``
    from silently pruning synced Apple Notes / Obsidian mirror documents.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in configured_folders or ():
        raw_str = str(raw or "").strip()
        if not raw_str:
            continue
        resolved = str(Path(raw_str).expanduser().resolve(strict=False))
        if resolved not in seen:
            seen.add(resolved)
            out.append(raw_str)

    eff_cache = Path(
        DEFAULT_CONNECTOR_CACHE_DIR if cache_dir is None else cache_dir
    ).expanduser()
    if _dir_has_markdown_files(eff_cache):
        resolved_cache = str(eff_cache.resolve(strict=False))
        include_cache = True
        if rag_index is not None:
            default_home_cache = str(
                (Path.home() / ".perla" / "connector_docs").resolve(strict=False)
            )
            if resolved_cache == default_home_cache:
                from perla.rag.indexer import DEFAULT_RAG_DB_PATH

                try:
                    db_is_default = (
                        Path(rag_index.db_path).expanduser().resolve(strict=False)
                        == DEFAULT_RAG_DB_PATH.expanduser().resolve(strict=False)
                    )
                except OSError:
                    db_is_default = False
                if not db_is_default:
                    try:
                        indexed = {
                            str(Path(f).expanduser().resolve(strict=False))
                            for f in (rag_index.get_stats().get("indexed_folders") or [])
                            if str(f).strip()
                        }
                    except Exception:
                        indexed = set()
                    include_cache = resolved_cache in indexed
        if include_cache and resolved_cache not in seen:
            seen.add(resolved_cache)
            out.append(str(eff_cache))
    return out


# ---------------------------------------------------------------------------
# Pure-stdlib Apple Notes gzip + protobuf text extraction
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Read an unsigned protobuf varint starting at ``pos``; returns ``(value, next_pos)``."""
    result = 0
    shift = 0
    length = len(buf)
    while pos < length and shift <= 63:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated or invalid protobuf varint")


def _iter_proto_fields(buf: bytes) -> list[tuple[int, int, bytes]]:
    """Parse top-level protobuf fields as ``(field_number, wire_type, payload_bytes)``."""
    fields: list[tuple[int, int, bytes]] = []
    pos = 0
    length = len(buf)
    while pos < length:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num <= 0:
            raise ValueError("Invalid protobuf field number")
        if wire_type == 0:  # varint
            _, pos = _read_varint(buf, pos)
        elif wire_type == 1:  # 64-bit fixed
            if pos + 8 > length:
                raise ValueError("Truncated fixed64")
            pos += 8
        elif wire_type == 2:  # length-delimited
            sub_len, pos = _read_varint(buf, pos)
            if sub_len < 0 or pos + sub_len > length:
                raise ValueError("Truncated length-delimited field")
            fields.append((field_num, wire_type, buf[pos : pos + sub_len]))
            pos += sub_len
        elif wire_type == 5:  # 32-bit fixed
            if pos + 4 > length:
                raise ValueError("Truncated fixed32")
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
    return fields


def _looks_like_clean_text(data: bytes) -> Optional[str]:
    """Decode ``data`` as UTF-8 if it looks like genuine readable note text."""
    if not data or b"\x00" in data:
        return None
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not decoded.strip():
        return None
    # Reject strings with ASCII control characters other than \t, \n, \r
    if _CONTROL_CHAR_RE.search(decoded):
        return None
    # Reject standalone Apple font/UUID metadata tokens
    stripped = decoded.strip()
    if _UUID_RE.match(stripped) or stripped.startswith(".AppleSystemUI"):
        return None
    printable_ratio = sum(1 for ch in decoded if ch.isprintable() or ch in "\t\n\r") / max(1, len(decoded))
    if printable_ratio < 0.9:
        return None
    return decoded


def _extract_apple_notes_proto_text(raw_bytes: bytes) -> str:
    """Extract note text from Apple Notes ``NoteStoreProto`` or generic protobuf bytes."""
    if not raw_bytes:
        return ""

    # Fast path 1: decompressed payload is already plain UTF-8 text
    direct = _looks_like_clean_text(raw_bytes)
    if direct is not None:
        return direct.strip()

    # Fast path 2: standard Apple Notes protobuf path: Document (field 2) -> Note (field 3) -> text (field 2)
    try:
        top_fields = _iter_proto_fields(raw_bytes)
        for fnum, _wtype, doc_bytes in top_fields:
            if fnum != 2:
                continue
            try:
                doc_fields = _iter_proto_fields(doc_bytes)
            except ValueError:
                continue
            for dfnum, _dwtype, note_bytes in doc_fields:
                if dfnum != 3:
                    continue
                try:
                    note_fields = _iter_proto_fields(note_bytes)
                except ValueError:
                    continue
                for nfnum, _nwtype, text_bytes in note_fields:
                    if nfnum == 2:
                        cleaned = _looks_like_clean_text(text_bytes)
                        if cleaned:
                            return cleaned.strip()
    except ValueError:
        pass

    # Fallback 3: recursively walk valid length-delimited protobuf fields for readable UTF-8 strings
    extracted: list[str] = []
    seen: set[str] = set()

    def _walk(buf: bytes, depth: int) -> None:
        if depth > 5 or not buf:
            return
        try:
            fields = _iter_proto_fields(buf)
        except ValueError:
            return
        for _fnum, _wtype, payload in fields:
            cleaned = _looks_like_clean_text(payload)
            if cleaned is not None:
                s = cleaned.strip()
                if len(s) >= 2 and s not in seen:
                    seen.add(s)
                    extracted.append(s)
            elif len(payload) >= 2:
                _walk(payload, depth + 1)

    _walk(raw_bytes, 0)
    if extracted:
        return "\n".join(extracted).strip()

    # Fallback 4: decode UTF-8 ignoring errors and gather readable runs
    fallback_text = raw_bytes.decode("utf-8", errors="ignore")
    runs = [m.group(0).strip() for m in _PRINTABLE_RUN_RE.finditer(fallback_text)]
    runs = [r for r in runs if len(r) >= 4 and not _UUID_RE.match(r)]
    return "\n".join(runs).strip()


def _extract_zdata_text(blob: Any) -> str:
    """Safely decompress optional gzip ``ZDATA`` blob and extract readable UTF-8 text."""
    if blob is None:
        return ""
    if isinstance(blob, memoryview):
        raw = blob.tobytes()
    elif isinstance(blob, (bytes, bytearray)):
        raw = bytes(blob)
    elif isinstance(blob, str):
        return blob.strip()
    else:
        return ""

    if not raw:
        return ""

    payload = raw
    if len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B:
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
                payload = gz.read(_MAX_GZIP_DECOMPRESSED_BYTES)
        except (OSError, EOFError, ValueError) as exc:
            logger.debug("AppleNotesConnector failed to gunzip ZDATA: %s", exc)
            return ""
    else:
        payload = raw[:_MAX_GZIP_DECOMPRESSED_BYTES]

    return _extract_apple_notes_proto_text(payload)


def _coredata_to_unix_ts(raw_val: Any) -> float:
    """Convert an Apple CoreData timestamp (seconds since 2001-01-01) to Unix epoch seconds."""
    if raw_val is None:
        return 0.0
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return 0.0
    if val <= 0.0:
        return 0.0
    return val + APPLE_COREDATA_EPOCH_OFFSET


# ---------------------------------------------------------------------------
# Apple Notes Connector
# ---------------------------------------------------------------------------


class AppleNotesConnector:
    """Zero-OAuth strictly read-only connector for macOS Apple Notes ``NoteStore.sqlite``."""

    def __init__(
        self,
        *,
        db_path: Optional[Path | str] = None,
        max_notes: int = 500,
    ) -> None:
        self.db_path = (
            Path(db_path).expanduser() if db_path is not None else APPLE_NOTES_DEFAULT_DB
        )
        self.max_notes = max(1, int(max_notes))

    def is_available(self) -> bool:
        """Return True if the Apple Notes SQLite database file exists and is accessible."""
        try:
            return self.db_path.is_file()
        except OSError:
            return False

    def _open_readonly(self) -> Optional[sqlite3.Connection]:
        if not self.is_available():
            return None
        try:
            resolved = self.db_path.resolve(strict=False)
            uri_ro = f"{resolved.as_uri()}?mode=ro"
        except (OSError, ValueError) as exc:
            logger.debug("AppleNotesConnector invalid db_path %s: %s", self.db_path, exc)
            return None

        # 1. Preferred strict read-only URI connection
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(uri_ro, uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return conn
        except sqlite3.Error:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
                conn = None

        # 2. Fallback to immutable=1 when Notes.app holds an exclusive WAL lock
        try:
            uri_imm = f"{resolved.as_uri()}?mode=ro&immutable=1"
            conn = sqlite3.connect(uri_imm, uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return conn
        except sqlite3.Error as exc:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            logger.debug("AppleNotesConnector could not open %s read-only: %s", self.db_path, exc)
            return None

    def fetch_updated(self, since_ts: float = 0.0) -> list[ConnectorDocument]:
        """Fetch non-trashed Apple Notes modified after ``since_ts`` (Unix epoch seconds)."""
        conn = self._open_readonly()
        if conn is None:
            return []

        docs: list[ConnectorDocument] = []
        since_val = max(0.0, float(since_ts or 0.0))

        try:
            with closing(conn):
                tables = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "ZICCLOUDSYNCINGOBJECT" not in tables:
                    return []

                obj_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(ZICCLOUDSYNCINGOBJECT)").fetchall()
                }
                has_notedata = "ZICNOTEDATA" in tables
                nd_cols: set[str] = set()
                if has_notedata:
                    nd_cols = {
                        str(r["name"])
                        for r in conn.execute("PRAGMA table_info(ZICNOTEDATA)").fetchall()
                    }

                pk_expr = "o.Z_PK" if "Z_PK" in obj_cols else "o.rowid"
                id_expr = "o.ZIDENTIFIER" if "ZIDENTIFIER" in obj_cols else "NULL"
                title_expr = (
                    "o.ZTITLE1"
                    if "ZTITLE1" in obj_cols
                    else ("o.ZTITLE" if "ZTITLE" in obj_cols else "NULL")
                )
                snippet_expr = "o.ZSNIPPET" if "ZSNIPPET" in obj_cols else "NULL"

                mod_col = next(
                    (
                        col
                        for col in (
                            "ZMODIFICATIONDATE1",
                            "ZMODIFICATIONDATE",
                            "ZCREATIONDATE1",
                            "ZCREATIONDATE",
                        )
                        if col in obj_cols
                    ),
                    None,
                )
                mod_expr = f"o.{mod_col}" if mod_col else "NULL"

                join_clause = ""
                zdata_expr = "NULL"
                if has_notedata and "ZDATA" in nd_cols:
                    if "ZNOTEDATA" in obj_cols and "Z_PK" in nd_cols:
                        join_clause = "LEFT JOIN ZICNOTEDATA nd ON nd.Z_PK = o.ZNOTEDATA"
                        zdata_expr = "nd.ZDATA"
                    elif "ZNOTE" in nd_cols and "Z_PK" in obj_cols:
                        join_clause = "LEFT JOIN ZICNOTEDATA nd ON nd.ZNOTE = o.Z_PK"
                        zdata_expr = "nd.ZDATA"

                where_parts: list[str] = []
                obj_cols_upper = {col.upper() for col in obj_cols}
                if "ZMARKEDFORDELETION" in obj_cols_upper:
                    where_parts.append("(o.ZMARKEDFORDELETION = 0 OR o.ZMARKEDFORDELETION IS NULL)")
                if "ZISPASSWORDPROTECTED" in obj_cols_upper:
                    where_parts.append("COALESCE(o.ZISPASSWORDPROTECTED, 0) = 0")

                content_guards = [
                    expr for expr in (title_expr, snippet_expr, zdata_expr) if expr != "NULL"
                ]
                if content_guards:
                    where_parts.append(
                        "(" + " OR ".join(f"{g} IS NOT NULL" for g in content_guards) + ")"
                    )

                where_sql = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
                order_sql = f"ORDER BY {mod_expr} DESC" if mod_col else ""

                query = (
                    f"SELECT {pk_expr} AS pk, {id_expr} AS zid, {title_expr} AS title, "
                    f"{snippet_expr} AS snippet, {mod_expr} AS mod_ts, {zdata_expr} AS zdata "
                    f"FROM ZICCLOUDSYNCINGOBJECT o "
                    f"{join_clause} "
                    f"{where_sql} "
                    f"{order_sql} "
                    f"LIMIT ?"
                )
                rows = conn.execute(query, (self.max_notes * 2,)).fetchall()

                for row in rows:
                    if len(docs) >= self.max_notes:
                        break
                    updated_ts = _coredata_to_unix_ts(row["mod_ts"])
                    if since_val > 0.0 and updated_ts > 0.0 and updated_ts <= since_val:
                        continue
                    if since_val > 0.0 and updated_ts == 0.0:
                        continue

                    raw_title = str(row["title"] or "").strip()
                    raw_snippet = str(row["snippet"] or "").strip()
                    zdata_text = _extract_zdata_text(row["zdata"])

                    body_parts: list[str] = []
                    if zdata_text:
                        body_parts.append(zdata_text)
                    if raw_snippet and raw_snippet not in zdata_text:
                        body_parts.append(raw_snippet)
                    body = "\n\n".join(p for p in body_parts if p).strip()

                    title = raw_title
                    if not title and body:
                        first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
                        title = first_line[:80]
                    if not body and title:
                        body = title
                    if not title and not body:
                        continue

                    combined = f"{title}\n{body}"
                    if contains_sensitive_secret(combined):
                        continue

                    clean_title = redact_secrets(title)
                    clean_body = redact_secrets(body)
                    source_id = str(row["zid"] or row["pk"] or "").strip()
                    if not source_id:
                        source_id = hashlib.sha256(combined.encode("utf-8", errors="replace")).hexdigest()[:16]
                    citation = f"apple-notes://{source_id}/{_slugify_label(clean_title)}"

                    docs.append(
                        ConnectorDocument(
                            source_kind="apple_notes",
                            source_id=source_id,
                            title=clean_title,
                            content=clean_body,
                            updated_ts=updated_ts,
                            citation_path=citation,
                        )
                    )
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.debug("AppleNotesConnector fetch_updated failed cleanly: %s", exc)
            return []

        return docs


# ---------------------------------------------------------------------------
# Obsidian Vault Connector
# ---------------------------------------------------------------------------


def _is_secret_obsidian_file(path: Path) -> bool:
    if is_sensitive_document_path(path):
        return True
    name_low = path.name.lower()
    if name_low in _EXTRA_SECRET_FILENAMES:
        return True
    if name_low.startswith(".env.") or name_low.startswith("secrets."):
        return True
    if "credential" in name_low:
        return True
    return False


class ObsidianConnector:
    """Zero-OAuth cross-platform local Obsidian Markdown vault connector."""

    def __init__(
        self,
        vault_dirs: Sequence[Path | str],
        *,
        max_files: int = 1000,
        max_file_mb: float = 2.0,
    ) -> None:
        self.vault_dirs: list[Path] = [
            Path(v).expanduser() for v in (vault_dirs or []) if str(v or "").strip()
        ]
        self.max_files = max(1, int(max_files))
        self.max_file_mb = max(0.05, float(max_file_mb))
        self.max_file_bytes = int(self.max_file_mb * 1024 * 1024)

    def is_available(self) -> bool:
        """Return True if at least one non-sensitive Obsidian vault directory exists."""
        for vdir in self.vault_dirs:
            try:
                if not is_sensitive_document_path(vdir) and vdir.is_dir():
                    return True
            except OSError:
                continue
        return False

    def fetch_updated(self, since_ts: float = 0.0) -> list[ConnectorDocument]:
        """Walk configured vaults and return Markdown notes modified after ``since_ts``."""
        docs: list[ConnectorDocument] = []
        seen_resolved: set[str] = set()
        since_val = max(0.0, float(since_ts or 0.0))

        for raw_vault in self.vault_dirs:
            if len(docs) >= self.max_files:
                break
            if is_sensitive_document_path(raw_vault):
                continue
            try:
                resolved_vault = raw_vault.resolve(strict=True)
            except OSError:
                continue
            if not resolved_vault.is_dir() or is_sensitive_document_path(resolved_vault):
                continue

            for dirpath_str, dirnames, filenames in os.walk(str(resolved_vault), followlinks=False):
                if len(docs) >= self.max_files:
                    dirnames[:] = []
                    break

                dirpath = Path(dirpath_str)
                kept_dirs: list[str] = []
                for dname in sorted(dirnames):
                    sub = dirpath / dname
                    if dname in _OBSIDIAN_SKIP_DIRS or sub.is_symlink():
                        continue
                    if is_sensitive_document_path(sub):
                        continue
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    if len(docs) >= self.max_files:
                        break
                    fpath = dirpath / fname
                    if fpath.suffix.lower() != ".md":
                        continue
                    if _is_secret_obsidian_file(fpath):
                        continue

                    # Strictly refuse symlinks escaping vault root
                    if not _is_within_directory(fpath, resolved_vault):
                        logger.debug("ObsidianConnector skipped escaping symlink: %s", fpath)
                        continue
                    try:
                        resolved_file = fpath.resolve(strict=True)
                    except OSError:
                        continue
                    if not _is_within_directory(resolved_file, resolved_vault):
                        continue
                    if _is_secret_obsidian_file(resolved_file) or not resolved_file.is_file():
                        continue

                    key = str(resolved_file)
                    if key in seen_resolved:
                        continue
                    seen_resolved.add(key)

                    try:
                        st = resolved_file.stat()
                    except OSError:
                        continue

                    if st.st_size <= 0 or st.st_size > self.max_file_bytes:
                        continue
                    if since_val > 0.0 and st.st_mtime <= since_val:
                        continue

                    try:
                        raw_text = resolved_file.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue

                    body = raw_text.strip()
                    if not body:
                        continue
                    if contains_sensitive_secret(body):
                        continue

                    title = fpath.stem
                    for line in body.splitlines()[:10]:
                        m_h1 = _MD_H1_RE.match(line)
                        if m_h1:
                            title = m_h1.group(1).strip()
                            break

                    try:
                        rel_posix = resolved_file.relative_to(resolved_vault).as_posix()
                    except ValueError:
                        rel_posix = resolved_file.name

                    source_id = hashlib.sha256(
                        f"{resolved_vault}:{rel_posix}".encode("utf-8", errors="replace")
                    ).hexdigest()[:24]

                    clean_title = redact_secrets(title)
                    clean_body = redact_secrets(body)
                    citation = f"obsidian://{resolved_vault.name}/{rel_posix}"

                    docs.append(
                        ConnectorDocument(
                            source_kind="obsidian",
                            source_id=source_id,
                            title=clean_title,
                            content=clean_body,
                            updated_ts=float(st.st_mtime),
                            citation_path=citation,
                        )
                    )

        return docs


# ---------------------------------------------------------------------------
# Checkpointed Local Connector Manager
# ---------------------------------------------------------------------------


class LocalConnectorManager:
    """Manages checkpointed local connectors and syncs redacted mirrors into ``SecondBrainIndex``."""

    def __init__(
        self,
        *,
        state_path: Optional[Path | str] = None,
        cache_dir: Optional[Path | str] = None,
        apple_notes_enabled: bool = True,
        apple_notes_db_path: Optional[Path | str] = None,
        obsidian_vaults: Optional[list[Path | str]] = None,
    ) -> None:
        self.state_path = Path(
            DEFAULT_CONNECTOR_STATE_PATH if state_path is None else state_path
        ).expanduser()
        self.cache_dir = Path(
            DEFAULT_CONNECTOR_CACHE_DIR if cache_dir is None else cache_dir
        ).expanduser()
        self.apple_notes_enabled = bool(apple_notes_enabled)
        self.apple_notes = AppleNotesConnector(db_path=apple_notes_db_path)
        self.obsidian_vaults: list[Path] = [
            Path(v).expanduser() for v in (obsidian_vaults or []) if str(v or "").strip()
        ]
        self.obsidian = ObsidianConnector(self.obsidian_vaults)
        self._lock = threading.RLock()

    def _load_state(self) -> dict[str, Any]:
        default_state: dict[str, Any] = {"connectors": {}}
        if not self.state_path.is_file():
            return default_state
        try:
            raw = self.state_path.read_text(encoding="utf-8", errors="replace")
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("connectors"), dict):
                return parsed
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("LocalConnectorManager state load fallback: %s", exc)
        return default_state

    def _save_state(self, state: dict[str, Any]) -> None:
        serialized = json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        _atomic_write_text_secure(self.state_path, serialized)

    def _materialize_document(self, doc: ConnectorDocument) -> Optional[Path]:
        """Write one redacted Markdown mirror under ``cache_dir/<source_kind>/<safe_hash>.md``."""
        combined = f"{doc.title}\n{doc.content}"
        if contains_sensitive_secret(combined):
            return None

        safe_kind = re.sub(r"[^a-z0-9_-]+", "_", (doc.source_kind or "local").lower()).strip("_") or "local"
        safe_hash = hashlib.sha256(
            f"{safe_kind}:{doc.source_id}".encode("utf-8", errors="replace")
        ).hexdigest()[:24]

        target_dir = self.cache_dir / safe_kind
        target_path = target_dir / f"{safe_hash}.md"

        clean_title = redact_secrets(doc.title or doc.source_id)
        clean_citation = redact_secrets(doc.citation_path)
        clean_content = redact_secrets(doc.content)

        markdown = (
            f"# {clean_title}\n\n"
            f"- Source: {safe_kind}\n"
            f"- Citation: {clean_citation}\n\n"
            f"{clean_content}\n"
        )
        _atomic_write_text_secure(target_path, markdown)
        return target_path

    def _count_cached_docs(self, source_kind: str) -> int:
        subdir = self.cache_dir / source_kind
        if not subdir.is_dir():
            return 0
        try:
            return sum(1 for p in subdir.iterdir() if p.is_file() and p.suffix.lower() == ".md")
        except OSError:
            return 0

    def sync_into_second_brain(self, rag_index: SecondBrainIndex) -> dict[str, Any]:
        """Fetch updated docs from enabled connectors, mirror as Markdown, and index into ``SecondBrainIndex``."""
        with self._lock:
            state = self._load_state()
            conn_states = state.setdefault("connectors", {})
            by_connector: dict[str, dict[str, Any]] = {}
            total_synced_this_run = 0
            now_ts = time.time()

            connector_runs: list[tuple[str, bool, Any]] = [
                ("apple_notes", self.apple_notes_enabled, self.apple_notes),
                ("obsidian", bool(self.obsidian_vaults), self.obsidian),
            ]

            for kind, enabled, connector in connector_runs:
                entry = conn_states.setdefault(
                    kind,
                    {
                        "last_sync_ts": 0.0,
                        "last_run_ts": 0.0,
                        "total_synced": 0,
                        "last_batch_count": 0,
                        "last_error": "",
                    },
                )
                available = bool(connector.is_available())
                if not enabled or not available:
                    by_connector[kind] = {
                        "enabled": enabled,
                        "available": available,
                        "synced": 0,
                        "cached_docs": self._count_cached_docs(kind),
                        "last_sync_ts": float(entry.get("last_sync_ts", 0.0)),
                    }
                    continue

                since_ts = float(entry.get("last_sync_ts", 0.0))
                written_count = 0
                max_doc_ts = since_ts
                err_msg = ""
                try:
                    docs = connector.fetch_updated(since_ts=since_ts)
                    for doc in docs:
                        written = self._materialize_document(doc)
                        if written is not None:
                            written_count += 1
                            if doc.updated_ts > max_doc_ts:
                                max_doc_ts = float(doc.updated_ts)
                except Exception as exc:
                    err_msg = redact_secrets(str(exc))
                    logger.warning("Local connector '%s' sync error: %s", kind, err_msg)

                cached_total = self._count_cached_docs(kind)
                entry["last_sync_ts"] = max_doc_ts
                entry["last_run_ts"] = now_ts
                entry["last_batch_count"] = written_count
                entry["total_synced"] = cached_total
                entry["last_error"] = err_msg

                total_synced_this_run += written_count
                by_connector[kind] = {
                    "enabled": enabled,
                    "available": available,
                    "synced": written_count,
                    "cached_docs": cached_total,
                    "last_sync_ts": max_doc_ts,
                    **({"error": err_msg} if err_msg else {}),
                }

            self._save_state(state)

            # Ensure cache_dir exists before indexing and preserve any already-indexed folders
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                try:
                    os.chmod(self.cache_dir, 0o700)
                except OSError:
                    pass

            existing_folders = list(rag_index.get_stats().get("indexed_folders") or [])
            folders_to_index: list[str] = []
            seen_folders: set[str] = set()
            for raw_f in [*existing_folders, str(self.cache_dir)]:
                resolved_f = str(Path(raw_f).expanduser().resolve(strict=False))
                if resolved_f not in seen_folders:
                    seen_folders.add(resolved_f)
                    folders_to_index.append(resolved_f)

            stats = rag_index.index_folders(folders_to_index)

            return {
                "ok": True,
                "synced_docs": total_synced_this_run,
                "by_connector": by_connector,
                "indexed_chunks": stats.chunks_written,
                "total_indexed_chunks": stats.total_chunks,
                "total_indexed_files": stats.total_files,
            }

    def status_summary(self) -> dict[str, Any]:
        """Return JSON-safe status summary for Dashboard and diagnostics."""
        with self._lock:
            state = self._load_state()
            conn_states = state.get("connectors") or {}

        an_state = conn_states.get("apple_notes") or {}
        ob_state = conn_states.get("obsidian") or {}
        return {
            "state_path": str(self.state_path),
            "cache_dir": str(self.cache_dir),
            "connectors": {
                "apple_notes": {
                    "enabled": self.apple_notes_enabled,
                    "available": self.apple_notes.is_available(),
                    "db_path": str(self.apple_notes.db_path),
                    "cached_docs": self._count_cached_docs("apple_notes"),
                    "last_sync_ts": float(an_state.get("last_sync_ts", 0.0)),
                    "last_run_ts": float(an_state.get("last_run_ts", 0.0)),
                    "last_batch_count": int(an_state.get("last_batch_count", 0)),
                    "total_synced": int(an_state.get("total_synced", 0)),
                    "last_error": str(an_state.get("last_error", "")),
                },
                "obsidian": {
                    "enabled": bool(self.obsidian_vaults),
                    "available": self.obsidian.is_available(),
                    "vault_dirs": [str(v) for v in self.obsidian_vaults],
                    "cached_docs": self._count_cached_docs("obsidian"),
                    "last_sync_ts": float(ob_state.get("last_sync_ts", 0.0)),
                    "last_run_ts": float(ob_state.get("last_run_ts", 0.0)),
                    "last_batch_count": int(ob_state.get("last_batch_count", 0)),
                    "total_synced": int(ob_state.get("total_synced", 0)),
                    "last_error": str(ob_state.get("last_error", "")),
                },
            },
        }


__all__ = [
    "APPLE_COREDATA_EPOCH_OFFSET",
    "APPLE_NOTES_DEFAULT_DB",
    "DEFAULT_CONNECTOR_CACHE_DIR",
    "DEFAULT_CONNECTOR_STATE_PATH",
    "AppleNotesConnector",
    "ConnectorDocument",
    "LocalConnectorManager",
    "ObsidianConnector",
    "effective_rag_folders",
]
