"""Runtime safety guards for Perla's Standalone Brain tool execution.

Provides:
- Taint tracking (`TaintLabel`, `detect_taint_labels`, `is_outbound_sink_tool`, `TaintTracker`)
  to prevent accidental exfiltration of secrets or PII through outbound network/messaging sinks.
- Tool-call loop detection (`LoopGuard`) catching identical retries, A-B-A-B ping-pong cycles,
  and runaway per-turn tool budgets.
- Deterministic, zero-LLM tool output precompression (`compress_tool_output`) that strips ANSI
  codes, collapses repeated lines, preserves valid compact JSON, and keeps key errors + head/tail
  strictly within `max_chars`.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.parse
from enum import Enum
from typing import Any

from perla.memory.store import contains_sensitive_secret
from perla.utils.logging_manager import SECRET_PATTERNS


class TaintLabel(str, Enum):
    """Data-flow taint labels tracked across tool outputs and outbound tool sinks."""

    SECRET = "SECRET"
    PII = "PII"
    EXTERNAL = "EXTERNAL"

    def __str__(self) -> str:
        return self.value


# ---------------------------------------------------------------------------
# Secret / PII / External detection patterns
# ---------------------------------------------------------------------------

_EXTRA_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.IGNORECASE),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bsk-(?:ant|proj)-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bgh[ousr]_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\b(?:gsk|AIza|nvapi|AKIA)[A-Za-z0-9_-]{10,}\b"),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Candidate payment card numbers (13-19 digits, optionally separated by spaces or hyphens)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

# Phone numbers: international (+CC ...), US/EU 3-3-4, Indian 5-5 / 10-digit formats
_PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]\d{3,4}(?!\w)"
    r"|(?<!\d)\+\d{1,3}[\s.-]?\d{4,5}[\s.-]?\d{4,6}(?!\d)"
    r"|(?<!\d)\+\d{1,3}[\s.-]?\d{8,12}(?!\d)"
    r"|(?<!\d)[6-9]\d{4}[\s-]?\d{5}(?!\d)"
)

# US SSN (excluding invalid area/group/serial zeros)
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")

# Indian Aadhaar (12 digits starting 2-9, optionally grouped 4-4-4) and PAN (AAAAA9999A)
_AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")

_DATE_LIKE_RE = re.compile(r"^\d{4}[-/.]\d{2}[-/.]\d{2}$")
_IP_LIKE_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

_EXTERNAL_TOOL_PREFIXES: tuple[str, ...] = (
    "web_",
    "fetch_",
    "http_",
    "browser_",
    "gmail_",
    "email_",
    "mail_",
    "slack_",
    "telegram_",
    "mcp_",
    "mcp:",
    "mcp.",
    "webhook_",
    "rss_",
    "scrape_",
    "external_",
    "curl_",
    "read_url",
    "search_web",
)

_OUTBOUND_SINK_EXACT: frozenset[str] = frozenset(
    {
        "read_webpage_or_youtube",
        "draft_gmail_email",
        "confirm_gmail_send",
        "gmail_send",
    }
)

_EMAIL_RECIPIENT_KEYS: frozenset[str] = frozenset(
    {
        "to",
        "cc",
        "bcc",
        "recipient",
        "recipients",
    }
)

_OUTBOUND_SINK_PREFIXES: tuple[str, ...] = (
    "http_",
    "web_post",
    "fetch_",
    "send_",
    "gmail_send",
    "telegram_",
    "browser_",
    "slack_",
    "post_",
    "upload_",
    "webhook_",
    "email_send",
    "mail_send",
    "publish_",
    "curl_",
)

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\[[0-9;?]*[ -/]*[@-~]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|\x1b[@-Z\\-_]"
)

_ERROR_WARNING_LINE_RE = re.compile(
    r"\b(?:error|exception|traceback|failed|failure|fatal|critical|warning|warn|panic|denied|blocked|timeout)\b",
    re.IGNORECASE,
)


def _passes_luhn(number: str) -> bool:
    """Return True if `number` contains 13-19 digits passing the Luhn mod-10 checksum."""
    digits = "".join(ch for ch in (number or "") if ch.isdigit())
    if not (13 <= len(digits) <= 19):
        return False
    # Reject trivial all-identical strings such as 0000000000000000
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return (total % 10) == 0


def _extract_luhn_cards(text: str) -> list[str]:
    found: list[str] = []
    for match in _CARD_CANDIDATE_RE.finditer(text):
        raw = match.group(0).strip()
        if _passes_luhn(raw):
            found.append(raw)
    return found


def _extract_phones(text: str) -> list[str]:
    found: list[str] = []
    for match in _PHONE_CANDIDATE_RE.finditer(text):
        raw = match.group(0).strip()
        if _DATE_LIKE_RE.match(raw) or _IP_LIKE_RE.match(raw):
            continue
        digits = "".join(ch for ch in raw if ch.isdigit())
        if 10 <= len(digits) <= 15:
            found.append(raw)
    return found


def _extract_sensitive_tokens(text: str) -> list[str]:
    """Extract matched secret/PII substrings so tainted values can be tracked across a turn."""
    if not text:
        return []
    tokens: list[str] = []
    for pat in (*SECRET_PATTERNS, *_EXTRA_SECRET_PATTERNS):
        for m in pat.finditer(text):
            val = m.group(0).strip()
            if len(val) >= 8:
                tokens.append(val)
    for m in _EMAIL_RE.finditer(text):
        tokens.append(m.group(0).strip())
    tokens.extend(_extract_luhn_cards(text))
    tokens.extend(_extract_phones(text))
    for m in _SSN_RE.finditer(text):
        tokens.append(m.group(0).strip())
    for m in _AADHAAR_RE.finditer(text):
        tokens.append(m.group(0).strip())
    for m in _PAN_RE.finditer(text):
        tokens.append(m.group(0).strip())
    return tokens


def _is_external_source_tool(tool_name: str) -> bool:
    low = (tool_name or "").strip().lower()
    if not low:
        return False
    return low.startswith(_EXTERNAL_TOOL_PREFIXES)


def is_outbound_sink_tool(tool_name: str) -> bool:
    """Return True if `tool_name` is an outbound network, messaging, or external write sink."""
    low = (tool_name or "").strip().lower()
    if not low:
        return False
    candidates = [low]
    if low.startswith("mcp__"):
        parts = low.split("__", 2)
        if len(parts) == 3 and parts[1] and parts[2]:
            server, inner = parts[1], parts[2]
            candidates.append(inner)
            candidates.append(f"{server}_{inner}")
    return any(
        cand in _OUTBOUND_SINK_EXACT or cand.startswith(_OUTBOUND_SINK_PREFIXES)
        for cand in candidates
    )


def _is_email_tool(tool_name: str) -> bool:
    low = (tool_name or "").strip().lower()
    if not low:
        return False
    return (
        low in ("draft_gmail_email", "confirm_gmail_send", "send_email")
        or "gmail" in low
        or "mail" in low
    )


def detect_taint_labels(
    text: str,
    *,
    source_tool: str = "",
    ignore_emails: bool = False,
) -> frozenset[str]:
    """Classify `text` (and optional `source_tool`) into `{SECRET, PII, EXTERNAL}` taint labels."""
    labels: set[str] = set()
    body = str(text or "")

    if _is_external_source_tool(source_tool):
        labels.add(TaintLabel.EXTERNAL.value)

    if body:
        if contains_sensitive_secret(body) or any(p.search(body) for p in _EXTRA_SECRET_PATTERNS):
            labels.add(TaintLabel.SECRET.value)

        has_pii = bool(
            (not ignore_emails and _EMAIL_RE.search(body))
            or _SSN_RE.search(body)
            or _PAN_RE.search(body)
            or _AADHAAR_RE.search(body)
            or _extract_luhn_cards(body)
            or _extract_phones(body)
        )
        if has_pii:
            labels.add(TaintLabel.PII.value)

    return frozenset(labels)


def _split_email_recipient_args(obj: Any) -> tuple[Any, Any]:
    """Split dict/nested tool args into `(non_recipient_part, recipient_part)`."""
    if isinstance(obj, dict):
        non_rec: dict[Any, Any] = {}
        rec: dict[Any, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in _EMAIL_RECIPIENT_KEYS:
                rec[k] = v
            else:
                sub_non, sub_rec = _split_email_recipient_args(v)
                non_rec[k] = sub_non
                if sub_rec is not None and sub_rec != {} and sub_rec != []:
                    rec[k] = sub_rec
        return non_rec, rec
    if isinstance(obj, list):
        non_items: list[Any] = []
        rec_items: list[Any] = []
        for item in obj:
            sn, sr = _split_email_recipient_args(item)
            non_items.append(sn)
            if sr is not None and sr != {} and sr != []:
                rec_items.append(sr)
        return non_items, rec_items
    return obj, None


def _flatten_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        if obj:
            out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k:
                out.append(k)
            out.extend(_flatten_strings(v))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            out.extend(_flatten_strings(item))
    elif obj is not None:
        out.append(str(obj))
    return out


class TaintTracker:
    """Per-turn taint tracker that blocks secret/PII exfiltration through outbound sink tools."""

    def __init__(self, *, max_snippets: int = 128) -> None:
        self._lock = threading.RLock()
        self._max_snippets = max(8, int(max_snippets))
        self._active_labels: set[str] = set()
        # Maps sha256(normalized) -> exact snippet (bounded) for detecting re-emission
        self._snippets: dict[str, str] = {}
        # Maps digit-only normalized card/phone/aadhaar -> sha256 for formatted/unformatted matching
        self._digit_snippets: set[str] = set()

    @property
    def active_labels(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._active_labels)

    def _remember_snippet(self, snippet: str) -> None:
        clean = snippet.strip()
        if len(clean) < 6 or len(clean) > 256:
            return
        digest = hashlib.sha256(clean.encode("utf-8", errors="replace")).hexdigest()
        if digest not in self._snippets and len(self._snippets) >= self._max_snippets:
            oldest_key = next(iter(self._snippets))
            self._snippets.pop(oldest_key, None)
        self._snippets[digest] = clean
        digits = "".join(ch for ch in clean if ch.isdigit())
        if len(digits) >= 10:
            if len(self._digit_snippets) >= self._max_snippets:
                self._digit_snippets.pop()
            self._digit_snippets.add(digits)

    def record_tool_output(self, tool_name: str, output: str) -> frozenset[str]:
        """Inspect a tool's output, record its taint labels & sensitive snippets, and return labels."""
        text = str(output or "")
        labels = detect_taint_labels(text, source_tool=tool_name)
        snippets = _extract_sensitive_tokens(text) if (
            TaintLabel.SECRET.value in labels or TaintLabel.PII.value in labels
        ) else []

        with self._lock:
            self._active_labels.update(labels)
            for snip in snippets:
                self._remember_snippet(snip)
        return labels

    def check_sink(self, tool_name: str, args_dict: dict[str, Any] | str) -> tuple[bool, str]:
        """Return `(True, '')` if allowed, or `(False, reason)` if outbound sink leaks SECRET/PII."""
        if not is_outbound_sink_tool(tool_name):
            return True, ""

        def _safe_json(val: Any) -> str:
            try:
                return json.dumps(val, ensure_ascii=False, sort_keys=True, default=str)
            except Exception:
                return str(val)

        def _check_chunk(chunk: str, *, ignore_emails: bool = False) -> str:
            if not chunk:
                return ""
            for variant in (chunk, urllib.parse.unquote(chunk)):
                labels = detect_taint_labels(variant, ignore_emails=ignore_emails)
                if TaintLabel.SECRET.value in labels:
                    return f"taint_blocked: SECRET detected in outbound sink '{tool_name}'"
                if TaintLabel.PII.value in labels:
                    return f"taint_blocked: PII detected in outbound sink '{tool_name}'"
            return ""

        if isinstance(args_dict, str):
            serialized = args_dict
            leaf_strings = [args_dict]
            combined = args_dict
            reason = _check_chunk(combined, ignore_emails=False)
            if reason:
                return False, reason
        else:
            serialized = _safe_json(args_dict)
            leaf_strings = _flatten_strings(args_dict)
            combined = "\n".join(leaf_strings) if leaf_strings else serialized

            if _is_email_tool(tool_name) and isinstance(args_dict, dict):
                non_rec, rec = _split_email_recipient_args(args_dict)
                non_rec_leaves = _flatten_strings(non_rec)
                non_rec_combined = "\n".join(non_rec_leaves) if non_rec_leaves else ""
                non_rec_serialized = _safe_json(non_rec) if non_rec else ""
                for chunk in (non_rec_combined, non_rec_serialized):
                    reason = _check_chunk(chunk, ignore_emails=False)
                    if reason:
                        return False, reason
                if rec:
                    rec_leaves = _flatten_strings(rec)
                    rec_combined = "\n".join(rec_leaves) if rec_leaves else ""
                    rec_serialized = _safe_json(rec)
                    for chunk in (rec_combined, rec_serialized):
                        reason = _check_chunk(chunk, ignore_emails=True)
                        if reason:
                            return False, reason
            else:
                for chunk in (combined, serialized):
                    reason = _check_chunk(chunk, ignore_emails=False)
                    if reason:
                        return False, reason

        # Check remembered sensitive snippets from earlier in this turn (case-insensitive + URL-decoded)
        with self._lock:
            snippets_snapshot = list(self._snippets.items())
            digit_snapshot = list(self._digit_snippets)

        if snippets_snapshot or digit_snapshot:
            unquoted_combined = urllib.parse.unquote(combined)
            unquoted_serialized = urllib.parse.unquote(serialized)
            haystacks_low = (
                combined.lower(),
                serialized.lower(),
                unquoted_combined.lower(),
                unquoted_serialized.lower(),
            )
            arg_hashes = {
                hashlib.sha256(s.strip().encode("utf-8", errors="replace")).hexdigest()
                for s in leaf_strings
                if s.strip()
            }
            for digest, snip in snippets_snapshot:
                snip_low = snip.lower()
                if digest in arg_hashes or any(snip_low in h for h in haystacks_low):
                    return (
                        False,
                        f"taint_blocked: tainted sensitive value from turn in outbound sink '{tool_name}'",
                    )
            digit_haystacks = (
                "".join(ch for ch in combined if ch.isdigit()),
                "".join(ch for ch in unquoted_combined if ch.isdigit()),
            )
            for dig in digit_snapshot:
                if any(dig in dh for dh in digit_haystacks if dh):
                    return (
                        False,
                        f"taint_blocked: tainted numeric PII from turn in outbound sink '{tool_name}'",
                    )

        return True, ""

    def reset(self) -> None:
        """Clear all per-turn taint labels and remembered sensitive snippets."""
        with self._lock:
            self._active_labels.clear()
            self._snippets.clear()
            self._digit_snippets.clear()


# ---------------------------------------------------------------------------
# Tool-call LoopGuard
# ---------------------------------------------------------------------------

class LoopGuard:
    """Detects identical tool-call retries, A-B-A-B ping-pong cycles, and turn call budget overrun."""

    def __init__(
        self,
        *,
        max_identical: int = 2,
        max_ping_pong: int = 2,
        max_total_calls: int = 12,
    ) -> None:
        self.max_identical = max(1, int(max_identical))
        self.max_ping_pong = max(2, int(max_ping_pong))
        self.max_total_calls = max(1, int(max_total_calls))
        self._lock = threading.RLock()
        self._counts: dict[str, int] = {}
        self._history: list[str] = []
        self._total_calls: int = 0

    @property
    def total_calls(self) -> int:
        with self._lock:
            return self._total_calls

    @staticmethod
    def _signature(tool_name: str, args: dict[str, Any]) -> str:
        canonical = json.dumps(args, sort_keys=True, default=str, ensure_ascii=False)
        payload = f"{(tool_name or '').strip()}:{canonical}".encode("utf-8", errors="replace")
        return hashlib.sha256(payload).hexdigest()

    def check_and_record(
        self,
        tool_name: str,
        args: dict[str, Any],
    ) -> tuple[bool, str]:
        """Validate and record a tool invocation; returns `(True, '')` or `(False, reason)`."""
        norm_args: dict[str, Any]
        if isinstance(args, dict):
            norm_args = args
        elif isinstance(args, str):
            try:
                parsed = json.loads(args)
                norm_args = parsed if isinstance(parsed, dict) else {"_raw": parsed}
            except json.JSONDecodeError:
                norm_args = {"_raw": args}
        elif args is None:
            norm_args = {}
        else:
            norm_args = {"_raw": args}

        sig = self._signature(tool_name, norm_args)

        with self._lock:
            if self._total_calls >= self.max_total_calls:
                return False, "loop_budget_exceeded"

            prior_count = self._counts.get(sig, 0)
            if prior_count >= self.max_identical:
                return False, "loop_identical_tool_call"

            # Check alternating A -> B -> A -> B ping-pong cycle repeating max_ping_pong times
            window = 2 * self.max_ping_pong
            if len(self._history) + 1 >= window:
                tail = (self._history[-(window - 1) :] if window > 1 else []) + [sig]
                a, b = tail[0], tail[1]
                if a != b and all(tail[i] == (a if i % 2 == 0 else b) for i in range(window)):
                    return False, "loop_ping_pong_detected"

            self._total_calls += 1
            self._counts[sig] = prior_count + 1
            self._history.append(sig)
            return True, ""

    def reset(self) -> None:
        """Reset all recorded calls for a new turn."""
        with self._lock:
            self._counts.clear()
            self._history.clear()
            self._total_calls = 0


# ---------------------------------------------------------------------------
# Deterministic Zero-LLM Tool Output Precompression
# ---------------------------------------------------------------------------

def _collapse_consecutive_duplicate_lines(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        return text

    out: list[str] = []
    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx]
        run_end = idx + 1
        while run_end < total and lines[run_end] == line:
            run_end += 1
        run_len = run_end - idx
        if not line.strip():
            # Collapse consecutive blank lines to at most one blank line
            out.append("")
        elif run_len >= 2:
            out.append(line)
            out.append(f"[... repeated {run_len} times ...]")
        else:
            out.append(line)
        idx = run_end
    return "\n".join(out)


def compress_tool_output(text: str, *, max_chars: int = 2400) -> str:
    """Deterministically compress raw tool output to `<= max_chars` with zero LLM calls."""
    if not text or max_chars <= 0:
        return ""

    limit = int(max_chars)
    cleaned = _ANSI_ESCAPE_RE.sub("", str(text))

    # Preserve valid compact JSON intact when it already fits within max_chars
    stripped = cleaned.strip()
    if stripped and stripped[0] in ("{", "[") and stripped[-1] in ("}", "]"):
        try:
            parsed = json.loads(stripped)
            if len(cleaned) <= limit:
                return cleaned
            compact = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            if len(compact) <= limit:
                return compact
            cleaned = compact
        except json.JSONDecodeError:
            pass

    deduped = _collapse_consecutive_duplicate_lines(cleaned)
    if len(deduped) <= limit:
        return deduped

    if limit < 48:
        return deduped[:limit]

    # Reserve marker budget and allocate ~60% head / ~35% tail while preserving key middle errors
    approx_marker_len = len(f"\n... [compressed {len(deduped)} chars] ...\n")
    content_budget = max(1, limit - approx_marker_len)

    head_budget = min(int(limit * 0.60), int(content_budget * 0.63))
    tail_budget = min(int(limit * 0.35), max(0, content_budget - head_budget))

    middle_start = head_budget
    middle_end = len(deduped) - tail_budget if tail_budget > 0 else len(deduped)
    middle_slice = deduped[middle_start:middle_end] if middle_end > middle_start else ""

    # Extract up to 3 unique key error/warning lines from the omitted middle section
    err_lines: list[str] = []
    seen_err: set[str] = set()
    if middle_slice:
        for raw_ln in middle_slice.splitlines():
            ln = raw_ln.strip()
            if not ln or ln in seen_err:
                continue
            if _ERROR_WARNING_LINE_RE.search(ln):
                seen_err.add(ln)
                clipped_ln = ln if len(ln) <= 140 else ln[:137].rstrip() + "..."
                err_lines.append(clipped_ln)
                if len(err_lines) >= 3:
                    break

    err_block = ""
    if err_lines and content_budget >= 120:
        err_max = max(0, int(content_budget * 0.22))
        candidate_lines: list[str] = []
        used = 0
        for ln in err_lines:
            sep = 1 if candidate_lines else 0
            if used + sep + len(ln) <= err_max:
                candidate_lines.append(ln)
                used += sep + len(ln)
        if candidate_lines:
            err_block = "\n".join(candidate_lines) + "\n"
            remaining_for_ends = max(0, content_budget - len(err_block))
            head_budget = int(remaining_for_ends * (0.60 / 0.95))
            tail_budget = max(0, remaining_for_ends - head_budget)

    head_part = deduped[:head_budget]
    tail_part = deduped[-tail_budget:] if tail_budget > 0 else ""

    omitted = max(0, len(deduped) - len(head_part) - len(tail_part) - len(err_block))
    marker = f"\n... [compressed {omitted} chars] ...\n"
    result = f"{head_part}{marker}{err_block}{tail_part}"

    # Strictly enforce <= limit regardless of exact omitted-digit length
    if len(result) > limit:
        overflow = len(result) - limit
        if len(head_part) > overflow:
            head_part = head_part[: len(head_part) - overflow]
            omitted = max(0, len(deduped) - len(head_part) - len(tail_part) - len(err_block))
            marker = f"\n... [compressed {omitted} chars] ...\n"
            result = f"{head_part}{marker}{err_block}{tail_part}"
        if len(result) > limit:
            result = result[:limit]

    return result


__all__ = [
    "TaintLabel",
    "TaintTracker",
    "detect_taint_labels",
    "is_outbound_sink_tool",
    "LoopGuard",
    "compress_tool_output",
    "_passes_luhn",
]
