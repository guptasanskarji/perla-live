"""Zero-heavy-dependency local Document Q&A reader (CSV/TSV, XLSX, PPTX, PDF, TXT/MD/JSON/Code)."""

from __future__ import annotations

import csv
import logging
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from perla.utils.context import read_clipboard

logger = logging.getLogger(__name__)

MAX_DOC_CHARS = 12000
MAX_DOC_FILE_BYTES = 10 * 1024 * 1024  # 10 MB file size cap
MAX_ZIP_ENTRY_BYTES = 10 * 1024 * 1024  # 10 MB per zip entry uncompressed cap
MAX_ZIP_TOTAL_BYTES = 25 * 1024 * 1024  # 25 MB total uncompressed archive cap

_DOC_TRIGGER_PATTERNS: tuple[str, ...] = (
    r"\b(?:is|yeh|ye)\s+(?:pdf|slide|slides|ppt|pptx|deck|sheet|spreadsheet|excel|xlsx|csv|document|doc|file)\s+(?:ko|ke|ka|ki)\s+(?:summarize|summarise|explain|samjhao|samjha\s+do|padho|read\s+karo|total\s+batao|batao|key\s+points|summary|analyze|analyse)\b",
    r"\b(?:summarize|summarise|explain|read|analyze|analyse)\s+(?:this|the|current|my)\s+(?:pdf|slide|slides|ppt|pptx|deck|sheet|spreadsheet|excel|xlsx|csv|document|doc|file)\b",
    r"\b(?:total|sum|average|stats|summary)\s+(?:of|for|in)\s+(?:this|the|current)\s+(?:sheet|spreadsheet|excel|csv|table)\b",
    r"\b(?:is|yeh|ye)\s+(?:sheet|excel|csv)\s+(?:ka|ki|ke)\s+(?:total|sum|average|summary|stats)\b",
)

_DOC_TRIGGER_RE = re.compile("|".join(_DOC_TRIGGER_PATTERNS), re.IGNORECASE)
_DOC_QUESTION_GUARD_RE = re.compile(r"^\s*(?:how\s+does|what\s+is\s+a|why\s+does)\b", re.IGNORECASE)

_SUPPORTED_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".pptx",
        ".xlsx",
        ".csv",
        ".tsv",
        ".txt",
        ".md",
        ".markdown",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".html",
        ".css",
        ".sql",
        ".sh",
        ".log",
        ".xml",
        ".ini",
        ".cfg",
    }
)

_SENSITIVE_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        "secrets.env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "credentials.json",
        "credentials",
        ".npmrc",
        ".netrc",
        ".git-credentials",
        "passwd",
        "shadow",
    }
)
_SENSITIVE_FILE_EXTS: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx"})
_SENSITIVE_DIR_NAMES: frozenset[str] = frozenset({".ssh", ".aws", ".gnupg", ".kube"})
_SENSITIVE_SYSTEM_PATHS: frozenset[str] = frozenset(
    {"/etc/passwd", "/etc/shadow", "/private/etc/passwd", "/private/etc/shadow"}
)

_CELL_COL_RE = re.compile(r"^([A-Za-z]+)")
_SLIDE_NUM_RE = re.compile(r"slide(\d+)\.xml$", re.IGNORECASE)


@dataclass
class DocumentSummary:
    path: str = ""
    file_name: str = ""
    kind: str = ""  # "csv", "tsv", "xlsx", "pptx", "pdf", "text"
    text: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    error: str = ""


def is_document_request(text: str) -> bool:
    """Return True when spoken text asks to summarize/explain/total a local PDF/PPTX/XLSX/CSV/doc."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _DOC_QUESTION_GUARD_RE.search(cleaned):
        return False
    return _DOC_TRIGGER_RE.search(cleaned) is not None


def _is_single_path_sensitive(p: Path) -> bool:
    name = p.name.lower()
    if name in _SENSITIVE_FILE_NAMES or name.startswith(".env.") or name.startswith("secrets."):
        return True
    if p.suffix.lower() in _SENSITIVE_FILE_EXTS:
        return True

    parts_low = [part.lower() for part in p.parts]
    if any(d in parts_low for d in _SENSITIVE_DIR_NAMES):
        return True
    # Block ~/.perla/secrets*
    for idx, part in enumerate(parts_low[:-1]):
        if part == ".perla" and parts_low[idx + 1].startswith("secrets"):
            return True

    posix_str = p.as_posix().lower()
    if posix_str in _SENSITIVE_SYSTEM_PATHS:
        return True

    try:
        home_resolved = Path.home().resolve(strict=False)
        for rel_dir in (".ssh", ".aws", ".gnupg", ".kube"):
            sens_dir = home_resolved / rel_dir
            try:
                p.relative_to(sens_dir)
                return True
            except ValueError:
                pass
        perla_dir = home_resolved / ".perla"
        try:
            rel_perla = p.relative_to(perla_dir)
            if rel_perla.parts and rel_perla.parts[0].lower().startswith("secrets"):
                return True
        except ValueError:
            pass
    except Exception:
        pass

    return False


def is_sensitive_document_path(path: Path) -> bool:
    """Refuse reading secret/key/system files and sensitive directories (resolving symlinks first)."""
    expanded = Path(path).expanduser()
    if _is_single_path_sensitive(expanded):
        return True
    try:
        resolved = expanded.resolve(strict=False)
    except OSError:
        return True
    if _is_single_path_sensitive(resolved):
        return True
    return False


def _validate_zip_safety(zf: zipfile.ZipFile) -> None:
    """Guard against zip bombs by enforcing per-entry and total uncompressed size caps."""
    total_uncompressed = 0
    for info in zf.infolist():
        if info.file_size > MAX_ZIP_ENTRY_BYTES:
            raise ValueError(
                f"Archive entry '{info.filename}' exceeds {MAX_ZIP_ENTRY_BYTES // (1024 * 1024)} MB uncompressed limit."
            )
        total_uncompressed += max(0, int(info.file_size))
        if total_uncompressed > MAX_ZIP_TOTAL_BYTES:
            raise ValueError(
                f"Archive uncompressed size exceeds {MAX_ZIP_TOTAL_BYTES // (1024 * 1024)} MB safety limit."
            )


def _safe_zip_read(zf: zipfile.ZipFile, entry_name: str, max_bytes: int = MAX_ZIP_ENTRY_BYTES) -> bytes:
    """Read a zip entry with strict byte limit even if the zip header lies about file_size."""
    info = zf.getinfo(entry_name)
    if info.file_size > max_bytes:
        raise ValueError(
            f"Archive entry '{entry_name}' exceeds {max_bytes // (1024 * 1024)} MB safety limit."
        )
    with zf.open(info, "r") as fp:
        data = fp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(
            f"Archive entry '{entry_name}' exceeded {max_bytes // (1024 * 1024)} MB while decompressing."
        )
    return data


def _parse_float(raw: str) -> Optional[float]:
    val = (raw or "").strip().replace(",", "")
    if not val:
        return None
    if val[0] in ("$", "€", "£", "₹"):
        val = val[1:].strip()
    if val.endswith("%"):
        val = val[:-1].strip()
    try:
        num = float(val)
        if num != num or num in (float("inf"), float("-inf")):
            return None
        return num
    except ValueError:
        return None


def _summarize_table_rows(
    headers: list[str],
    rows: list[list[str]],
    *,
    max_sample_rows: int = 12,
    max_chars: int = MAX_DOC_CHARS,
) -> tuple[str, dict[str, Any], bool]:
    """Build automatic numeric column summary stats + sample rows for CSV/TSV/XLSX."""
    col_count = max([len(headers)] + [len(r) for r in rows] + [0])
    norm_headers = [
        (headers[i].strip() if i < len(headers) and headers[i].strip() else f"Col{i + 1}")
        for i in range(col_count)
    ]

    numeric_stats: dict[str, dict[str, float | int]] = {}
    for col_idx, col_name in enumerate(norm_headers):
        nums: list[float] = []
        for row in rows:
            if col_idx < len(row):
                parsed = _parse_float(row[col_idx])
                if parsed is not None:
                    nums.append(parsed)
        if nums:
            total = sum(nums)
            numeric_stats[col_name] = {
                "count": len(nums),
                "sum": round(total, 4),
                "mean": round(total / len(nums), 4),
                "min": round(min(nums), 4),
                "max": round(max(nums), 4),
            }

    lines: list[str] = [
        f"Rows: {len(rows)} | Columns ({len(norm_headers)}): {', '.join(norm_headers)}",
    ]
    if numeric_stats:
        lines.append("Numeric column summary:")
        for cname, st in numeric_stats.items():
            lines.append(
                f"  - {cname}: count={st['count']}, sum={st['sum']}, mean={st['mean']}, "
                f"min={st['min']}, max={st['max']}"
            )

    if rows:
        lines.append(f"Sample rows (first {min(len(rows), max_sample_rows)}):")
        for idx, row in enumerate(rows[:max_sample_rows], start=1):
            cells = [str(c).strip() for c in row[: len(norm_headers)]]
            lines.append(f"  {idx}. " + " | ".join(cells))

    body = "\n".join(lines)
    truncated = len(body) > max_chars
    if truncated:
        body = body[:max_chars].rstrip() + "\n... [truncated]"

    stats: dict[str, Any] = {
        "row_count": len(rows),
        "columns": norm_headers,
        "numeric_columns": numeric_stats,
    }
    return body, stats, truncated


def _read_csv_tsv(path: Path, *, delimiter: str = ",", max_chars: int = MAX_DOC_CHARS) -> DocumentSummary:
    raw = path.read_text(encoding="utf-8", errors="replace")
    reader = csv.reader(raw.splitlines(), delimiter=delimiter)
    all_rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not all_rows:
        return DocumentSummary(
            path=str(path),
            file_name=path.name,
            kind="tsv" if delimiter == "\t" else "csv",
            text="Empty spreadsheet/CSV file.",
            stats={"row_count": 0, "columns": [], "numeric_columns": {}},
        )
    headers = all_rows[0]
    data_rows = all_rows[1:]
    text, stats, truncated = _summarize_table_rows(headers, data_rows, max_chars=max_chars)
    return DocumentSummary(
        path=str(path),
        file_name=path.name,
        kind="tsv" if delimiter == "\t" else "csv",
        text=text,
        stats=stats,
        truncated=truncated,
    )


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _read_xlsx_stdlib(path: Path, max_chars: int = MAX_DOC_CHARS) -> DocumentSummary:
    """Pure-stdlib `.xlsx` reader using `zipfile` + `xml.etree.ElementTree`."""
    with zipfile.ZipFile(path, "r") as zf:
        _validate_zip_safety(zf)
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(_safe_zip_read(zf, "xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    parts = [t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t"]
                    shared_strings.append("".join(parts))

        sheet_candidates = sorted(
            n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_candidates:
            return DocumentSummary(
                path=str(path),
                file_name=path.name,
                kind="xlsx",
                error="No worksheet found inside .xlsx archive.",
            )

        sheet_root = ET.fromstring(_safe_zip_read(zf, sheet_candidates[0]))
        parsed_rows: list[list[str]] = []
        for row_el in sheet_root.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            row_cells: dict[int, str] = {}
            seq_idx = 0
            for c_el in row_el:
                if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                    continue
                ref = c_el.attrib.get("r", "")
                m = _CELL_COL_RE.match(ref)
                col_idx = _col_letters_to_index(m.group(1)) if m else seq_idx
                seq_idx = col_idx + 1
                ctype = c_el.attrib.get("t", "")

                val = ""
                if ctype == "inlineStr":
                    val = "".join(
                        t.text or "" for t in c_el.iter() if t.tag.endswith("}t") or t.tag == "t"
                    )
                else:
                    v_el = next(
                        (child for child in c_el if child.tag.endswith("}v") or child.tag == "v"),
                        None,
                    )
                    if v_el is not None and v_el.text is not None:
                        if ctype == "s":
                            try:
                                val = shared_strings[int(v_el.text)]
                            except (ValueError, IndexError):
                                val = v_el.text
                        elif ctype == "b":
                            val = "TRUE" if v_el.text == "1" else "FALSE"
                        else:
                            val = v_el.text
                row_cells[col_idx] = val.strip()

            if row_cells:
                max_c = max(row_cells.keys())
                row_list = [row_cells.get(i, "") for i in range(max_c + 1)]
                if any(cell for cell in row_list):
                    parsed_rows.append(row_list)

    if not parsed_rows:
        return DocumentSummary(
            path=str(path),
            file_name=path.name,
            kind="xlsx",
            text="Empty Excel workbook.",
            stats={"row_count": 0, "columns": [], "numeric_columns": {}},
        )
    text, stats, truncated = _summarize_table_rows(parsed_rows[0], parsed_rows[1:], max_chars=max_chars)
    stats["sheet_count"] = len(sheet_candidates)
    return DocumentSummary(
        path=str(path),
        file_name=path.name,
        kind="xlsx",
        text=text,
        stats=stats,
        truncated=truncated,
    )


def _read_xlsx(path: Path, max_chars: int = MAX_DOC_CHARS) -> DocumentSummary:
    with zipfile.ZipFile(path, "r") as zf:
        _validate_zip_safety(zf)
    try:
        import openpyxl  # type: ignore[import-not-found]

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            ws = wb.active
            all_rows: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                vals = ["" if v is None else str(v).strip() for v in row]
                if any(vals):
                    all_rows.append(vals)
            sheet_count = len(wb.sheetnames)
        finally:
            wb.close()
        if not all_rows:
            return DocumentSummary(
                path=str(path),
                file_name=path.name,
                kind="xlsx",
                text="Empty Excel workbook.",
                stats={"row_count": 0, "columns": [], "numeric_columns": {}, "sheet_count": sheet_count},
            )
        text, stats, truncated = _summarize_table_rows(all_rows[0], all_rows[1:], max_chars=max_chars)
        stats["sheet_count"] = sheet_count
        return DocumentSummary(
            path=str(path),
            file_name=path.name,
            kind="xlsx",
            text=text,
            stats=stats,
            truncated=truncated,
        )
    except ImportError:
        return _read_xlsx_stdlib(path, max_chars=max_chars)
    except Exception:
        return _read_xlsx_stdlib(path, max_chars=max_chars)


def _read_pptx_stdlib(path: Path, max_chars: int = MAX_DOC_CHARS) -> DocumentSummary:
    """Pure-stdlib `.pptx` slide-by-slide text extractor using `zipfile` + `xml.etree.ElementTree`."""
    slides_out: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        _validate_zip_safety(zf)
        slide_entries: list[tuple[int, str]] = []
        for name in zf.namelist():
            if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                m = _SLIDE_NUM_RE.search(name)
                num = int(m.group(1)) if m else 9999
                slide_entries.append((num, name))
        slide_entries.sort(key=lambda pair: pair[0])

        for slide_num, entry_name in slide_entries:
            root = ET.fromstring(_safe_zip_read(zf, entry_name))
            runs = [
                (el.text or "").strip()
                for el in root.iter()
                if (el.tag.endswith("}t") or el.tag == "t") and (el.text or "").strip()
            ]
            if runs:
                slides_out.append(f"Slide {slide_num}: " + " ".join(runs))

    body = "\n".join(slides_out) if slides_out else "No extractable text found in presentation slides."
    truncated = len(body) > max_chars
    if truncated:
        body = body[:max_chars].rstrip() + "\n... [truncated]"
    return DocumentSummary(
        path=str(path),
        file_name=path.name,
        kind="pptx",
        text=body,
        stats={"slide_count": len(slides_out)},
        truncated=truncated,
    )


def _read_pptx(path: Path, max_chars: int = MAX_DOC_CHARS) -> DocumentSummary:
    with zipfile.ZipFile(path, "r") as zf:
        _validate_zip_safety(zf)
    try:
        from pptx import Presentation  # type: ignore[import-not-found]

        prs = Presentation(str(path))
        slides_out: list[str] = []
        for idx, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            for shape in slide.shapes:
                txt = getattr(shape, "text", None)
                if isinstance(txt, str) and txt.strip():
                    parts.append(" ".join(txt.split()))
            if parts:
                slides_out.append(f"Slide {idx}: " + " | ".join(parts))
        body = "\n".join(slides_out) if slides_out else "No extractable text found in presentation slides."
        truncated = len(body) > max_chars
        if truncated:
            body = body[:max_chars].rstrip() + "\n... [truncated]"
        return DocumentSummary(
            path=str(path),
            file_name=path.name,
            kind="pptx",
            text=body,
            stats={"slide_count": len(prs.slides)},
            truncated=truncated,
        )
    except ImportError:
        return _read_pptx_stdlib(path, max_chars=max_chars)
    except Exception:
        return _read_pptx_stdlib(path, max_chars=max_chars)


def _read_pdf(path: Path, max_chars: int = MAX_DOC_CHARS) -> DocumentSummary:
    """Read PDF text via pypdf / pypdfium2 / PyMuPDF / macOS Quartz PDFDocument / pdftotext fallback."""
    extracted = ""
    page_count = 0
    extractor = ""

    # 1. pypdf
    if not extracted:
        try:
            import pypdf  # type: ignore[import-not-found]

            reader = pypdf.PdfReader(str(path))
            page_count = len(reader.pages)
            chunks = [(p.extract_text() or "").strip() for p in reader.pages]
            extracted = "\n\n".join(c for c in chunks if c)
            if extracted:
                extractor = "pypdf"
        except Exception:
            pass

    # 2. pypdfium2
    if not extracted:
        try:
            import pypdfium2 as pdfium  # type: ignore[import-not-found]

            doc = pdfium.PdfDocument(str(path))
            page_count = len(doc)
            chunks = []
            for idx in range(page_count):
                tp = doc[idx].get_textpage()
                txt = (tp.get_text_range() or "").strip()
                if txt:
                    chunks.append(txt)
            extracted = "\n\n".join(chunks)
            if extracted:
                extractor = "pypdfium2"
        except Exception:
            pass

    # 3. PyMuPDF (fitz)
    if not extracted:
        try:
            import fitz  # type: ignore[import-not-found]

            with fitz.open(str(path)) as doc:
                page_count = len(doc)
                chunks = [(page.get_text() or "").strip() for page in doc]
                extracted = "\n\n".join(c for c in chunks if c)
            if extracted:
                extractor = "fitz"
        except Exception:
            pass

    # 4. macOS Quartz PDFDocument (pyobjc if available)
    if not extracted and sys.platform == "darwin":
        try:
            from Foundation import NSURL  # type: ignore[import-not-found]
            from Quartz import PDFDocument  # type: ignore[import-not-found]

            url = NSURL.fileURLWithPath_(str(path))
            pdf_doc = PDFDocument.alloc().initWithURL_(url)
            if pdf_doc is not None:
                page_count = int(pdf_doc.pageCount())
                txt = str(pdf_doc.string() or "").strip()
                if txt:
                    extracted = txt
                    extractor = "quartz"
        except Exception:
            pass

    # 5. pdftotext CLI fallback (poppler)
    if not extracted and shutil.which("pdftotext"):
        try:
            proc = subprocess.run(
                ["pdftotext", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            if proc.returncode == 0 and (proc.stdout or "").strip():
                extracted = proc.stdout.strip()
                extractor = "pdftotext"
        except Exception:
            pass

    if not extracted:
        return DocumentSummary(
            path=str(path),
            file_name=path.name,
            kind="pdf",
            stats={"page_count": page_count, "extractor": "none"},
            error=(
                "Is PDF se text extract nahi ho paya — shayad yeh scanned image PDF hai ya PDF reader library "
                "(pypdf / pdftotext) installed nahi hai. Aap 'screen dekho' bol kar visually samajh sakte ho."
            ),
        )

    truncated = len(extracted) > max_chars
    body = extracted[:max_chars].rstrip() + "\n... [truncated]" if truncated else extracted
    return DocumentSummary(
        path=str(path),
        file_name=path.name,
        kind="pdf",
        text=body,
        stats={"page_count": page_count, "extractor": extractor},
        truncated=truncated,
    )


def _read_plain_text(path: Path, max_chars: int = MAX_DOC_CHARS) -> DocumentSummary:
    raw = path.read_text(encoding="utf-8", errors="replace")
    truncated = len(raw) > max_chars
    body = raw[:max_chars].rstrip() + "\n... [truncated]" if truncated else raw
    return DocumentSummary(
        path=str(path),
        file_name=path.name,
        kind="text",
        text=body,
        stats={"char_count": len(raw), "line_count": raw.count("\n") + (1 if raw else 0)},
        truncated=truncated,
    )


def read_local_document(
    path: str | Path,
    max_chars: int = MAX_DOC_CHARS,
    *,
    max_file_bytes: int = MAX_DOC_FILE_BYTES,
) -> DocumentSummary:
    """Read a local CSV, TSV, XLSX, PPTX, PDF, or text/code file cleanly with zero heavy dependencies."""
    raw_target = Path(path).expanduser()
    if is_sensitive_document_path(raw_target):
        return DocumentSummary(
            path=str(raw_target),
            file_name=raw_target.name,
            error="Privacy ke liye main .env, secrets, private keys ya sensitive system files read nahi karti.",
        )
    target = raw_target.resolve(strict=False)
    if not target.is_file():
        return DocumentSummary(
            path=str(target),
            file_name=target.name,
            error=f"File not found: {target}",
        )
    if is_sensitive_document_path(target):
        return DocumentSummary(
            path=str(target),
            file_name=target.name,
            error="Privacy ke liye main .env, secrets, private keys ya sensitive system files read nahi karti.",
        )
    try:
        file_size = target.stat().st_size
    except OSError as exc:
        return DocumentSummary(
            path=str(target),
            file_name=target.name,
            error=f"Could not inspect {target.name}: {exc}",
        )
    eff_max_bytes = max(1, int(max_file_bytes))
    if file_size > eff_max_bytes:
        return DocumentSummary(
            path=str(target),
            file_name=target.name,
            error=(
                f"File '{target.name}' is too large ({file_size // (1024 * 1024)} MB > "
                f"{eff_max_bytes // (1024 * 1024)} MB safety limit)."
            ),
        )

    ext = target.suffix.lower()
    try:
        if ext == ".csv":
            return _read_csv_tsv(target, delimiter=",", max_chars=max_chars)
        if ext == ".tsv":
            return _read_csv_tsv(target, delimiter="\t", max_chars=max_chars)
        if ext == ".xlsx":
            return _read_xlsx(target, max_chars=max_chars)
        if ext == ".pptx":
            return _read_pptx(target, max_chars=max_chars)
        if ext == ".pdf":
            return _read_pdf(target, max_chars=max_chars)
        return _read_plain_text(target, max_chars=max_chars)
    except Exception as exc:
        logger.debug("Document read failed for %s: %s", target, exc)
        return DocumentSummary(
            path=str(target),
            file_name=target.name,
            error=f"Could not read {target.name}: {exc}",
        )


def _run_osascript_doc(script: str, timeout: float = 1.5) -> str:
    if sys.platform != "darwin":
        return ""
    try:
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return (proc.stdout or "").strip()
    except Exception:
        pass
    return ""


def _parse_file_path_from_text(raw: str) -> Optional[Path]:
    """Return an existing local document Path if ``raw`` contains a valid file path or file:// URI."""
    text = (raw or "").strip().strip('"').strip("'")
    if not text:
        return None
    if text.startswith("file://"):
        import urllib.parse
        import urllib.request

        parsed = urllib.parse.urlparse(text)
        netloc = (parsed.netloc or "").strip()
        if netloc and netloc.lower() != "localhost" and sys.platform == "win32":
            # UNC file://server/share/path
            text = f"//{netloc}{urllib.parse.unquote(parsed.path or '')}"
        else:
            text = urllib.request.url2pathname(parsed.path or "")
    candidate = Path(text).expanduser()
    if candidate.is_file() and (
        candidate.suffix.lower() in _SUPPORTED_DOC_EXTENSIONS or candidate.stat().st_size <= 512 * 1024
    ):
        return candidate
    return None


def find_active_document_path(user_text: str = "") -> Optional[Path]:
    """Detect the active open document path (macOS Preview/Finder/Office/iWork or clipboard path)."""
    # 1. Explicit path mentioned in text (e.g. "/Users/.../report.pdf" or "~/Desktop/data.csv")
    if user_text:
        for token in re.findall(r"(?:~|/|[A-Za-z]:\\)[^\s\"'<>|]+", user_text):
            found = _parse_file_path_from_text(token.rstrip(".,;:!?"))
            if found is not None:
                return found

    # 2. macOS frontmost document apps via AppleScript
    if sys.platform == "darwin":
        front = _run_osascript_doc(
            'tell application "System Events" to get name of first application process whose frontmost is true'
        )
        scripts_by_app: dict[str, str] = {
            "Preview": 'tell application "Preview" to get path of front document',
            "Finder": 'tell application "Finder" to get POSIX path of (item 1 of (get selection) as alias)',
            "Microsoft Excel": 'tell application "Microsoft Excel" to get full name of active workbook',
            "Microsoft PowerPoint": 'tell application "Microsoft PowerPoint" to get full name of active presentation',
            "Numbers": 'tell application "Numbers" to get POSIX path of (file of front document as alias)',
            "Keynote": 'tell application "Keynote" to get POSIX path of (file of front document as alias)',
        }
        if front in scripts_by_app:
            out = _run_osascript_doc(scripts_by_app[front])
            found = _parse_file_path_from_text(out)
            if found is not None:
                return found

    # 3. Clipboard file-path fallback (cross-platform macOS & Windows)
    clip = read_clipboard()
    if clip:
        first_line = clip.strip().splitlines()[0].strip()
        found = _parse_file_path_from_text(first_line)
        if found is not None:
            return found

    return None


def build_document_prompt(user_text: str, doc: DocumentSummary, max_chars: int = 6000) -> str:
    """Build a crisp bounded prompt combining extracted document text/stats and the user's question."""
    req = (user_text or "").strip() or "Summarize this document concisely."
    snippet = (doc.text or "").strip()
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rstrip() + " ... [truncated]"
    snippet_oneline = re.sub(r"\s+", " ", snippet).strip()
    return (
        f"[Local Document — File: {doc.file_name} ({doc.kind or 'doc'}) | Content: {snippet_oneline}] "
        f"User request: {req} Answer concisely in natural spoken English or Roman-Hinglish."
    )
