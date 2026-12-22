"""Rattle-inspired Property-Based Fuzzing & Formal Contract Verification Suite (Hypothesis).

Deterministically verifies mathematical, security, and DSP invariants across Perla's
most critical pure functions using Hypothesis (`derandomize=True`, `max_examples=120`).
"""

from __future__ import annotations

import re
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st

from perla.actions.github_watchdog import validate_repo_slug
from perla.audio.playback import (
    _to_float32,
    normalize_audio_loudness,
    trim_leading_silence,
)
from perla.brain.providers import load_secrets_env
from perla.bridge.telegram import check_remote_safety
from perla.gateway.session_watcher import (
    _is_agy_print_timeout,
    _is_valid_session_id,
)
from perla.memory.clipboard_memory import is_safe_open_url
from perla.setup_wizard import save_secrets_env_atomic
from perla.tts.text_cleaner import (
    apply_tts_pronunciation_lexicon,
    clean_for_speech,
    condense_for_speech,
)
from perla.utils.logging_manager import redact_secrets

CONTRACT_SETTINGS = settings(max_examples=120, deadline=None, derandomize=True)

_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    flags=re.IGNORECASE,
)
_RAW_HEADING_PREFIX_RE = re.compile(r"(?:^|\n)\s{0,3}#{1,6}\s+")

_HEX_CHARS = "0123456789abcdefABCDEF"
_ALNUM_DASH_UNDER = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
_ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_UPPER_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_SLUG_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"


def _uuid_strategy() -> st.SearchStrategy[str]:
    return st.tuples(
        st.text(alphabet=_HEX_CHARS, min_size=8, max_size=8),
        st.text(alphabet=_HEX_CHARS, min_size=4, max_size=4),
        st.text(alphabet=_HEX_CHARS, min_size=4, max_size=4),
        st.text(alphabet=_HEX_CHARS, min_size=4, max_size=4),
        st.text(alphabet=_HEX_CHARS, min_size=12, max_size=12),
    ).map(lambda parts: "-".join(parts))


def _normal_prose_strategy() -> st.SearchStrategy[str]:
    words = st.sampled_from(
        [
            "Perla",
            "please",
            "check",
            "agy",
            "tmux",
            "pytest",
            "oauth",
            "sqlite",
            "jsonl",
            "mcp",
            "vad",
            "stt",
            "tts",
            "onnx",
            "venv",
            "yaml",
            "mlx",
            "pty",
            "cli",
            "regex",
            "sql",
            "ssh",
            "jwt",
            "sdk",
            "toml",
            "achha",
            "accha",
            "samajh",
            "batao",
            "nahi",
            "krdo",
            "abhi",
            "bilkul",
            "shuru",
            "chalo",
            "HN",
            "hn",
            "pls",
            "playlist.pls",
            "status",
            "ready",
            "working",
            "today",
            "tomorrow",
            "server",
            "build",
        ]
    )
    seps = st.sampled_from([" ", " ", " ", ", ", ". ", " - ", " — ", ": ", "... "])
    return st.lists(st.tuples(words, seps), min_size=1, max_size=12).map(
        lambda pairs: "".join(w + s for w, s in pairs).strip()
    )


def _valid_slug_segment() -> st.SearchStrategy[str]:
    return (
        st.text(alphabet=_SLUG_CHARS, min_size=1, max_size=24)
        .filter(lambda s: not s.startswith("-"))
        .filter(lambda s: s not in (".", ".."))
        .filter(lambda s: ".." not in s)
    )


def _non_alnum_padding() -> st.SearchStrategy[str]:
    """Arbitrary Unicode text guaranteed not to fuse into an identifier token."""
    return st.text(max_size=24).map(
        lambda s: s if (not s or not s[-1].isalnum()) else (s + " ")
    )


def _non_alnum_suffix() -> st.SearchStrategy[str]:
    """Arbitrary Unicode suffix guaranteed not to fuse onto the tail of a token."""
    return st.text(max_size=24).map(
        lambda s: s if (not s or not s[0].isalnum()) else (" " + s)
    )


def _synthetic_secrets_strategy() -> st.SearchStrategy[tuple[str, str]]:
    openai = st.text(alphabet=_ALNUM_DASH_UNDER, min_size=8, max_size=32).map(
        lambda body: ("openai", f"sk-{body}")
    )
    github = st.text(alphabet=_ALNUM, min_size=12, max_size=36).map(
        lambda body: ("github", f"ghp_{body}")
    )
    aws = st.text(alphabet=_UPPER_ALNUM, min_size=16, max_size=16).map(
        lambda body: ("aws", f"AKIA{body}")
    )
    google = st.text(alphabet=_ALNUM_DASH_UNDER, min_size=8, max_size=32).map(
        lambda body: ("google", f"AIza{body}")
    )
    telegram = st.tuples(
        st.text(alphabet="0123456789", min_size=8, max_size=12),
        st.text(alphabet=_ALNUM_DASH_UNDER, min_size=30, max_size=42),
    ).map(lambda pair: ("telegram", f"{pair[0]}:{pair[1]}"))
    return st.one_of(openai, github, aws, google, telegram)


def _audio_array_strategy() -> st.SearchStrategy[np.ndarray]:
    float_elems = st.one_of(
        st.floats(allow_nan=True, allow_infinity=True, width=32),
        st.sampled_from(
            [
                float("nan"),
                float("inf"),
                float("-inf"),
                0.0,
                -0.0,
                1.0,
                -1.0,
                1e38,
                -1e38,
                1e-7,
            ]
        ),
    )
    int16_elems = st.integers(min_value=-32768, max_value=32767)

    arr_1d_f32 = st.lists(float_elems, min_size=0, max_size=128).map(
        lambda xs: np.array(xs, dtype=np.float32)
    )
    arr_2d_f32 = st.lists(
        st.tuples(float_elems, float_elems), min_size=0, max_size=96
    ).map(
        lambda rows: np.array(rows, dtype=np.float32)
        if rows
        else np.zeros((0, 2), dtype=np.float32)
    )
    arr_1d_i16 = st.lists(int16_elems, min_size=0, max_size=128).map(
        lambda xs: np.array(xs, dtype=np.int16)
    )
    arr_2d_i16 = st.lists(
        st.tuples(int16_elems, int16_elems), min_size=0, max_size=96
    ).map(
        lambda rows: np.array(rows, dtype=np.int16)
        if rows
        else np.zeros((0, 2), dtype=np.int16)
    )
    return st.one_of(arr_1d_f32, arr_2d_f32, arr_1d_i16, arr_2d_i16)


# ==============================================================================
# 1. Speech Cleaning & Condensation Invariants (perla/tts/text_cleaner.py)
# ==============================================================================


class TestSpeechCleaningContracts:
    @CONTRACT_SETTINGS
    @given(
        text=st.text(max_size=400),
        mode=st.sampled_from(["normal", "brief", "study", "focus"]),
    )
    def test_condense_for_speech_total_and_non_empty_preservation(
        self, text: str, mode: str
    ) -> None:
        cleaned = clean_for_speech(text)
        condensed = condense_for_speech(text, mode=mode)
        assert isinstance(condensed, str)
        if cleaned:
            assert condensed != "", (
                f"condense_for_speech returned empty string for non-empty cleaned text "
                f"(mode={mode!r}, cleaned={cleaned!r})"
            )
        else:
            assert condensed == ""

    @CONTRACT_SETTINGS
    @given(
        heading=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "Zs")),
            min_size=1,
            max_size=40,
        ).filter(lambda s: s.strip() != ""),
        hashes=st.integers(min_value=1, max_value=6),
        code_body=st.text(
            alphabet=st.characters(blacklist_characters="`"),
            min_size=0,
            max_size=80,
        ),
        prose=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "Zs")),
            min_size=1,
            max_size=80,
        ).filter(lambda s: s.strip() != ""),
        uid=_uuid_strategy(),
        mode=st.sampled_from(["normal", "brief", "study", "focus"]),
    )
    def test_condense_for_speech_never_leaks_fences_headings_or_uuids(
        self,
        heading: str,
        hashes: int,
        code_body: str,
        prose: str,
        uid: str,
        mode: str,
    ) -> None:
        doc = (
            f"{'#' * hashes} {heading.strip()}\n\n"
            f"```python\n{code_body}\n```\n\n"
            f"{prose.strip()} ref {uid} done."
        )
        out = condense_for_speech(doc, mode=mode)
        assert isinstance(out, str)
        assert out != ""
        assert "```" not in out
        assert not _RAW_HEADING_PREFIX_RE.search(out)
        assert uid.lower() not in out.lower()
        assert not _UUID_RE.search(out)

    @CONTRACT_SETTINGS
    @given(text=st.text(max_size=300))
    def test_apply_tts_pronunciation_lexicon_total_on_arbitrary_unicode(
        self, text: str
    ) -> None:
        out = apply_tts_pronunciation_lexicon(text)
        assert isinstance(out, str)

    @CONTRACT_SETTINGS
    @given(
        stem=st.text(alphabet=_ALNUM, min_size=1, max_size=20),
        prefix=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "Zs")),
            max_size=30,
        ),
        suffix=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "Zs")),
            max_size=30,
        ),
    )
    def test_apply_tts_pronunciation_lexicon_preserves_uppercase_hn_and_pls_ext(
        self, stem: str, prefix: str, suffix: str
    ) -> None:
        text_hn = f"{prefix.strip()} HN {suffix.strip()}".strip()
        out_hn = apply_tts_pronunciation_lexicon(text_hn)
        assert "HN" in out_hn

        filename = f"{stem}.pls"
        text_pls = f"Open {filename} now"
        out_pls = apply_tts_pronunciation_lexicon(text_pls)
        assert filename in out_pls
        assert f"{stem}.please" not in out_pls

    @CONTRACT_SETTINGS
    @given(prose=_normal_prose_strategy())
    def test_apply_tts_pronunciation_lexicon_idempotent_on_prose(
        self, prose: str
    ) -> None:
        once = apply_tts_pronunciation_lexicon(prose)
        twice = apply_tts_pronunciation_lexicon(once)
        assert twice == once


# ==============================================================================
# 2. Secret Redaction & Env-File Injection Safety
# ==============================================================================


class TestSecretRedactionAndEnvContracts:
    @CONTRACT_SETTINGS
    @example(prefix="key=", secret_pair=("openai", "sk-abcdef1-"), suffix=" end")
    @example(prefix="key=", secret_pair=("google", "AIza1234567-"), suffix=" end")
    @given(
        prefix=_non_alnum_padding(),
        secret_pair=_synthetic_secrets_strategy(),
        suffix=_non_alnum_suffix(),
    )
    def test_redact_secrets_never_leaks_synthetic_tokens(
        self,
        prefix: str,
        secret_pair: tuple[str, str],
        suffix: str,
    ) -> None:
        kind, secret = secret_pair
        # Avoid concatenating an underscore onto a word boundary where prefix ends with `_`
        # for token patterns that begin with letters, or digits onto Telegram token IDs.
        if prefix.endswith("_"):
            prefix = prefix + " "
        if suffix.startswith(("_", "-")):
            suffix = " " + suffix
        payload = f"{prefix}{secret}{suffix}"
        redacted = redact_secrets(payload)
        assert isinstance(redacted, str)
        assert secret not in redacted, f"Leaked {kind} secret in redact_secrets({payload!r}) -> {redacted!r}"

    @CONTRACT_SETTINGS
    @example(val='""')
    @example(val="''")
    @example(val='"\n"')
    @given(
        val=st.one_of(
            st.text(max_size=200),
            st.sampled_from(['""', "''", '"   "', "'   '", '"\n"', "'\r\n'"]),
            st.tuples(
                st.text(max_size=40),
                st.sampled_from(
                    ["\r", "\n", "\r\n", "\u2028", "\u2029", "\v", "\f", "\x00", "=", "'", '"']
                ),
                st.text(max_size=40),
            ).map(lambda t: f"{t[0]}{t[1]}EVIL_INJECTED_KEY=pwned{t[2]}"),
        )
    )
    def test_save_secrets_env_atomic_zero_injected_keys(self, val: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            sec_path = Path(td) / "secrets.env"
            saved = save_secrets_env_atomic(sec_path, {"VALID_SECRET_KEY": val})
            loaded = load_secrets_env(sec_path)
            # Zero extra injected keys EVER
            assert set(loaded.keys()) <= {"VALID_SECRET_KEY"}, (
                f"Injected extra keys! val={val!r}, loaded={loaded!r}"
            )
            if saved:
                assert saved == ["VALID_SECRET_KEY"]
                assert list(loaded.keys()) == ["VALID_SECRET_KEY"], (
                    f"Saved VALID_SECRET_KEY for val={val!r} but load_secrets_env parsed {loaded!r}"
                )
            else:
                assert loaded == {}


# ==============================================================================
# 3. Repo Slug & URL Scheme Safety
# ==============================================================================


class TestRepoSlugAndUrlSafetyContracts:
    @CONTRACT_SETTINGS
    @given(owner=_valid_slug_segment(), repo=_valid_slug_segment())
    def test_validate_repo_slug_always_accepts_valid_slugs(
        self, owner: str, repo: str
    ) -> None:
        slug = f"{owner}/{repo}"
        assert validate_repo_slug(slug) == slug

    @CONTRACT_SETTINGS
    @given(s=st.text(max_size=120))
    def test_validate_repo_slug_output_satisfies_strict_safety_invariants(
        self, s: str
    ) -> None:
        res = validate_repo_slug(s)
        if res is not None:
            assert res.count("/") == 1
            owner, repo = res.split("/", 1)
            assert owner and repo
            assert not owner.startswith("-") and not repo.startswith("-")
            assert ".." not in res
            assert owner not in (".", "..") and repo not in (".", "..")
            for forbidden in (";", "|", "&", "`", "$", "'", '"', "?", "#"):
                assert forbidden not in res
            assert not any(ch.isspace() for ch in res)

    @CONTRACT_SETTINGS
    @example(owner="acme", repo="app", bad_char=" ", pos="lead")
    @example(owner="acme", repo="app", bad_char="\n", pos="trail")
    @given(
        owner=_valid_slug_segment(),
        repo=_valid_slug_segment(),
        bad_char=st.sampled_from(
            [";", "|", "&", "`", "$", " ", "\t", "\n", "\r", "'", '"', "?", "#", "\\"]
        ),
        pos=st.sampled_from(
            [
                "lead",
                "trail",
                "mid_owner",
                "mid_repo",
                "extra_slash",
                "lead_dash_owner",
                "lead_dash_repo",
                "traversal",
            ]
        ),
    )
    def test_validate_repo_slug_never_accepts_injection_or_traversal(
        self, owner: str, repo: str, bad_char: str, pos: str
    ) -> None:
        if pos == "lead":
            cand = f"{bad_char}{owner}/{repo}"
        elif pos == "trail":
            cand = f"{owner}/{repo}{bad_char}"
        elif pos == "mid_owner":
            cand = f"{owner}{bad_char}x/{repo}"
        elif pos == "mid_repo":
            cand = f"{owner}/{repo}{bad_char}x"
        elif pos == "extra_slash":
            cand = f"{owner}/{repo}/extra"
        elif pos == "lead_dash_owner":
            cand = f"-{owner}/{repo}"
        elif pos == "lead_dash_repo":
            cand = f"{owner}/-{repo}"
        else:
            cand = f"{owner}/{repo}..evil"
        assert validate_repo_slug(cand) is None

    @CONTRACT_SETTINGS
    @given(
        scheme=st.sampled_from(["file", "FILE", "javascript", "JavaScript", "data", "ftp", "ssh", "vbscript"]),
        rest=st.text(max_size=80),
    )
    def test_is_safe_open_url_blocks_dangerous_schemes(
        self, scheme: str, rest: str
    ) -> None:
        assert is_safe_open_url(f"{scheme}:{rest}") is False
        assert is_safe_open_url(f"{scheme}://{rest}") is False

    @CONTRACT_SETTINGS
    @example(host="0", bad_ch=" ", where="lead")
    @example(host="0", bad_ch="\n", where="trail")
    @example(host="0", bad_ch="\x7f", where="mid")
    @example(host="0", bad_ch="\x80", where="mid")
    @given(
        host=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=20).filter(
            lambda h: not h.startswith("-") and not h.endswith("-")
        ),
        bad_ch=st.sampled_from(
            [" ", "\t", "\n", "\r", "\x00", "\x07", "\x1b", "\x7f", "\x80", "\x9f", "\u2028"]
        ),
        where=st.sampled_from(["lead", "mid", "trail"]),
    )
    def test_is_safe_open_url_rejects_control_chars_and_whitespace(
        self, host: str, bad_ch: str, where: str
    ) -> None:
        base = f"https://{host}.example.com/path"
        if where == "lead":
            url = bad_ch + base
        elif where == "mid":
            url = f"https://{host}.example.com/pa{bad_ch}th"
        else:
            url = base + bad_ch
        assert is_safe_open_url(url) is False, f"Accepted unsafe URL with {bad_ch!r} at {where}: {url!r}"

    @CONTRACT_SETTINGS
    @given(u=st.text(max_size=150))
    def test_is_safe_open_url_only_accepts_http_https_with_host(self, u: str) -> None:
        if is_safe_open_url(u):
            low = u.lower()
            assert low.startswith(("http://", "https://"))
            assert not any(ch.isspace() or unicodedata.category(ch) == "Cc" for ch in u)


# ==============================================================================
# 4. Remote SafetyGate & Session ID Validation
# ==============================================================================


class TestRemoteSafetyAndSessionContracts:
    @CONTRACT_SETTINGS
    @given(
        prefix=_non_alnum_padding(),
        base_cmd=st.sampled_from(["rm -rf", "sudo ", "shutdown", "reboot", "mkfs"]),
        case_bits=st.lists(st.booleans(), min_size=12, max_size=12),
        suffix=_non_alnum_suffix(),
    )
    def test_check_remote_safety_always_blocks_dangerous_families(
        self,
        prefix: str,
        base_cmd: str,
        case_bits: list[bool],
        suffix: str,
    ) -> None:
        cased = "".join(
            ch.upper() if case_bits[i % len(case_bits)] else ch.lower()
            for i, ch in enumerate(base_cmd)
        )
        cmd = f"{prefix}{cased}{suffix}"
        ok, reason = check_remote_safety(cmd)
        assert ok is False, f"SafetyGate failed to block {cmd!r}"
        assert isinstance(reason, str) and reason != ""

    @CONTRACT_SETTINGS
    @given(text=st.text(max_size=250))
    def test_check_remote_safety_total_on_arbitrary_unicode(self, text: str) -> None:
        ok, reason = check_remote_safety(text)
        assert isinstance(ok, bool)
        assert isinstance(reason, str)
        if not ok:
            assert reason != ""

    @CONTRACT_SETTINGS
    @example(sid="0..")
    @example(sid="0 ")
    @example(sid=" abc\n")
    @given(
        sid=st.one_of(
            st.text(max_size=160),
            st.tuples(
                st.text(alphabet=_ALNUM, min_size=1, max_size=12),
                st.sampled_from(
                    ["/", "\\", "..", " ", "\t", "\n", ";", "|", "&", "`", "$", "'", '"', "(", ")"]
                ),
                st.text(alphabet=_ALNUM, min_size=0, max_size=12),
            ).map(lambda t: f"{t[0]}{t[1]}{t[2]}"),
            st.text(alphabet=_ALNUM, min_size=1, max_size=12).map(lambda s: f"-{s}"),
            st.text(alphabet=_ALNUM, min_size=1, max_size=12).map(lambda s: f" {s} "),
        )
    )
    def test_is_valid_session_id_rejects_traversal_flags_spaces_and_metachars(
        self, sid: str
    ) -> None:
        valid = _is_valid_session_id(sid)
        if valid:
            assert "/" not in sid and "\\" not in sid
            assert ".." not in sid
            assert not sid.startswith("-")
            assert not any(ch.isspace() for ch in sid)
            for meta in (";", "|", "&", "`", "$", "'", '"', "(", ")", "<", ">", "*", "?", "\x00"):
                assert meta not in sid

    @CONTRACT_SETTINGS
    @given(
        head=st.text(alphabet=_ALNUM, min_size=1, max_size=1),
        tail=st.text(alphabet=_SLUG_CHARS, min_size=0, max_size=40).filter(lambda s: ".." not in s),
    )
    def test_is_valid_session_id_accepts_clean_ids(self, head: str, tail: str) -> None:
        sid = head + tail
        assert _is_valid_session_id(sid) is True

    @CONTRACT_SETTINGS
    @given(
        stdout=st.one_of(
            st.text(max_size=200),
            st.text(max_size=60).map(lambda s: f"{s} print_timeout DEADLINE_EXCEEDED {s}"),
        ),
        stderr=st.one_of(
            st.text(max_size=200),
            st.text(max_size=60).map(lambda s: f"{s} DEADLINE_EXCEEDED print timeout {s}"),
        ),
    )
    def test_is_agy_print_timeout_always_false_for_rc_zero(
        self, stdout: str, stderr: str
    ) -> None:
        assert _is_agy_print_timeout(0, stdout, stderr) is False
        assert _is_agy_print_timeout(3, stdout, stderr) is True


# ==============================================================================
# 5. Audio DSP NaN / Inf / Shape / Ceiling Safety (perla/audio/playback.py)
# ==============================================================================


class TestAudioDspSafetyContracts:
    @CONTRACT_SETTINGS
    @given(
        arr=_audio_array_strategy(),
        sr=st.integers(min_value=1, max_value=96000),
    )
    def test_audio_dsp_functions_return_finite_bounded_1d_float32(
        self, arr: np.ndarray, sr: int
    ) -> None:
        for fn_name, out in (
            ("_to_float32", _to_float32(arr)),
            ("trim_leading_silence", trim_leading_silence(arr, sr)),
            ("normalize_audio_loudness", normalize_audio_loudness(arr)),
        ):
            assert isinstance(out, np.ndarray), f"{fn_name} did not return ndarray"
            assert out.ndim == 1, f"{fn_name} returned ndim={out.ndim}"
            assert out.dtype == np.float32, f"{fn_name} returned dtype={out.dtype}"
            assert np.all(np.isfinite(out)), f"{fn_name} produced non-finite values"
            if out.size > 0:
                assert float(np.min(out)) >= -1.0, f"{fn_name} exceeded -1.0 floor: {np.min(out)}"
                assert float(np.max(out)) <= 1.0, f"{fn_name} exceeded +1.0 ceiling: {np.max(out)}"
