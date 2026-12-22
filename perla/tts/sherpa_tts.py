"""100% Offline Neural TTS via `sherpa-onnx` (Piper VITS Hindi / Kokoro-82M).

Cross-platform (macOS, Windows, Linux), zero-cost offline speech synthesis:
  - Auto-discovers installed Piper VITS (`vits-piper-*` with `*.onnx`, `tokens.txt`,
    `espeak-ng-data`) OR Kokoro (`kokoro-*` with `model.onnx`, `voices.bin`,
    `tokens.txt`, `espeak-ng-data`) under `~/.perla/models/` (or explicit `model_dir`).
  - Safe no-op (`is_loaded == False`) when `sherpa_onnx` or model files are absent.
  - Pure-Python Roman-Hindi -> Devanagari transliteration helper for ~190 common
    Hinglish conversational words while preserving English & technical terms untouched.
  - Thread-safe lock guarding all `sherpa_onnx` calls, with cooperative `cancel_event`
    support inside generation callbacks and clean idempotent `close()`.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from perla.tts.text_cleaner import split_sentences
from perla.utils.model_provisioner import get_models_dir

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 22050
_STREAM_CHUNK_SAMPLES = 4096

# Protected patterns skipped by Roman-Hindi transliteration (URLs, emails, paths, code tokens)
_PROTECTED_SPAN_RE = re.compile(
    r"https?://\S+|www\.\S+|\S+@\S+\.\S+|(?:~|\.\.?|/)[\w./-]+|[A-Za-z0-9]+_[A-Za-z0-9_]+|[A-Za-z]+-[A-Za-z0-9-]+"
)
_WORD_RE = re.compile(r"\b[A-Za-z]+\b")

# Common Roman-Hindi -> Devanagari multi-word phrases (applied before single-word lookup
# so particles like "do"/"ho"/"so" only transliterate inside unambiguous Hindi phrases).
_HINGLISH_PHRASE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bkar\s+do\b", re.IGNORECASE), "कर दो"),
    (re.compile(r"\bkar\s+de\b", re.IGNORECASE), "कर दे"),
    (re.compile(r"\bkar\s+dena\b", re.IGNORECASE), "कर देना"),
    (re.compile(r"\bkar\s+diya\b", re.IGNORECASE), "कर दिया"),
    (re.compile(r"\bbata\s+do\b", re.IGNORECASE), "बता दो"),
    (re.compile(r"\bbata\s+de\b", re.IGNORECASE), "बता दे"),
    (re.compile(r"\bdikha\s+do\b", re.IGNORECASE), "दिखा दो"),
    (re.compile(r"\bsamjha\s+do\b", re.IGNORECASE), "समझा दो"),
    (re.compile(r"\bhata\s+do\b", re.IGNORECASE), "हटा दो"),
    (re.compile(r"\bbhej\s+do\b", re.IGNORECASE), "भेज दो"),
    (re.compile(r"\bbhej\s+dena\b", re.IGNORECASE), "भेज देना"),
    (re.compile(r"\bkhol\s+do\b", re.IGNORECASE), "खोल दो"),
    (re.compile(r"\bband\s+kar\s+do\b", re.IGNORECASE), "बंद कर दो"),
    (re.compile(r"\bchalu\s+kar\s+do\b", re.IGNORECASE), "चालू कर दो"),
    (re.compile(r"\bso\s+jao\b", re.IGNORECASE), "सो जाओ"),
    (re.compile(r"\bpadh\s+lo\b", re.IGNORECASE), "पढ़ लो"),
    (re.compile(r"\bsun\s+lo\b", re.IGNORECASE), "सुन लो"),
    (re.compile(r"\bdekh\s+lo\b", re.IGNORECASE), "देख लो"),
    (re.compile(r"\bho\s+gaya\b", re.IGNORECASE), "हो गया"),
    (re.compile(r"\bho\s+gayi\b", re.IGNORECASE), "हो गई"),
    (re.compile(r"\bho\s+gaye\b", re.IGNORECASE), "हो गए"),
    (re.compile(r"\bho\s+raha\b", re.IGNORECASE), "हो रहा"),
    (re.compile(r"\bho\s+rahi\b", re.IGNORECASE), "हो रही"),
    (re.compile(r"\bho\s+sakta\b", re.IGNORECASE), "हो सकता"),
    (re.compile(r"\bho\s+sakti\b", re.IGNORECASE), "हो सकती"),
)

# ~195 unambiguous common Roman-Hindi conversational words (deliberately excluding
# high-frequency English words like "do", "so", "to", "in", "me", "no", "go", "or",
# "on", "is", "it", "us", "by", "as", "at", "be", "he", "we", "my", "are", "car", "main"->handled carefully).
# Note: "main" is intentionally omitted because "main branch" / "main function" is common in dev speech;
# "mein" and "mai" transliterate cleanly to "में" / "मैं".
ROMAN_HINDI_TO_DEVANAGARI: dict[str, str] = {
    # Greetings & politeness
    "namaste": "नमस्ते",
    "namaskar": "नमस्कार",
    "shukriya": "शुक्रिया",
    "dhanyawad": "धन्यवाद",
    "dhanyavaad": "धन्यवाद",
    "maaf": "माफ़",
    "kripya": "कृपया",
    "swagat": "स्वागत",
    "alvida": "अलविदा",
    # Affirmatives / negatives / discourse
    "haan": "हाँ",
    "hanji": "हाँजी",
    "nahi": "नहीं",
    "nahin": "नहीं",
    "nhi": "नहीं",
    "theek": "ठीक",
    "thik": "ठीक",
    "achha": "अच्छा",
    "accha": "अच्छा",
    "acha": "अच्छा",
    "bilkul": "बिल्कुल",
    "zaroor": "ज़रूर",
    "jaroor": "ज़रूर",
    "shayad": "शायद",
    "matlab": "मतलब",
    "waise": "वैसे",
    "kyunki": "क्योंकि",
    "lekin": "लेकिन",
    "magar": "मगर",
    "parantu": "परंतु",
    "agar": "अगर",
    "toh": "तो",
    "phir": "फिर",
    "fir": "फिर",
    "aur": "और",
    "bhi": "भी",
    "sirf": "सिर्फ़",
    "bas": "बस",
    "chalo": "चलो",
    "chaliye": "चलिए",
    "arrey": "अरे",
    "bhai": "भाई",
    "yaar": "यार",
    "dost": "दोस्त",
    # Pronouns & demonstratives
    "mai": "मैं",
    "mera": "मेरा",
    "meri": "मेरी",
    "mere": "मेरे",
    "mujhe": "मुझे",
    "mujhko": "मुझको",
    "mujhse": "मुझसे",
    "hum": "हम",
    "hamara": "हमारा",
    "hamari": "हमारी",
    "hamare": "हमारे",
    "humein": "हमें",
    "tum": "तुम",
    "tumhara": "तुम्हारा",
    "tumhari": "तुम्हारी",
    "tumhe": "तुम्हें",
    "tumko": "तुमको",
    "aap": "आप",
    "aapka": "आपका",
    "aapki": "आपकी",
    "aapke": "आपके",
    "aapko": "आपको",
    "aapse": "आपसे",
    "yeh": "यह",
    "woh": "वह",
    "iska": "इसका",
    "iski": "इसकी",
    "iske": "इसके",
    "isko": "इसको",
    "isme": "इसमें",
    "ismein": "इसमें",
    "uska": "उसका",
    "uski": "उसकी",
    "uske": "उसके",
    "usko": "उसको",
    "usme": "उसमें",
    "usmein": "उसमें",
    "unke": "उनके",
    "unka": "उनका",
    "unki": "उनकी",
    "apna": "अपना",
    "apni": "अपनी",
    "apne": "अपने",
    "khud": "खुद",
    "koi": "कोई",
    "kuch": "कुछ",
    "kuchh": "कुछ",
    "sab": "सब",
    "sabhi": "सभी",
    "sabse": "सबसे",
    "sabko": "सबको",
    # Postpositions & particles
    "mein": "में",
    "par": "पर",
    "ke": "के",
    "ka": "का",
    "ki": "की",
    "ko": "को",
    "se": "से",
    "tak": "तक",
    "liye": "लिए",
    "saath": "साथ",
    "sath": "साथ",
    "baare": "बारे",
    "bare": "बारे",
    "pehle": "पहले",
    "pahle": "पहले",
    "baad": "बाद",
    "andar": "अंदर",
    "bahar": "बाहर",
    "upar": "ऊपर",
    "niche": "नीचे",
    "neeche": "नीचे",
    "paas": "पास",
    "door": "दूर",
    "bina": "बिना",
    "taraf": "तरफ़",
    "wala": "वाला",
    "wali": "वाली",
    "wale": "वाले",
    # Question words
    "kya": "क्या",
    "kaun": "कौन",
    "kon": "कौन",
    "kaise": "कैसे",
    "kaisa": "कैसा",
    "kaisi": "कैसी",
    "kahan": "कहाँ",
    "kaha": "कहाँ",
    "kab": "कब",
    "kyun": "क्यों",
    "kyon": "क्यों",
    "kitna": "कितना",
    "kitni": "कितनी",
    "kitne": "कितने",
    "kaunsa": "कौनसा",
    "kaunsi": "कौनसी",
    # Auxiliaries & common verbs
    "hai": "है",
    "hain": "हैं",
    "hoon": "हूँ",
    "hun": "हूँ",
    "tha": "था",
    "thi": "थी",
    "thee": "थी",
    "hoga": "होगा",
    "hogi": "होगी",
    "honge": "होंगे",
    "raha": "रहा",
    "rahi": "रही",
    "rahe": "रहे",
    "kar": "कर",
    "karo": "करो",
    "karna": "करना",
    "karni": "करनी",
    "karne": "करने",
    "karke": "करके",
    "karta": "करता",
    "karti": "करती",
    "karte": "करते",
    "kiya": "किया",
    "kiye": "किए",
    "kardo": "करदो",
    "gaya": "गया",
    "gayi": "गई",
    "gaye": "गए",
    "diya": "दिया",
    "diye": "दिए",
    "liya": "लिया",
    "mila": "मिला",
    "mili": "मिली",
    "mile": "मिले",
    "bata": "बता",
    "batao": "बताओ",
    "batana": "बताना",
    "bataya": "बताया",
    "dikhao": "दिखाओ",
    "dekho": "देखो",
    "dekhna": "देखना",
    "dekha": "देखा",
    "suno": "सुनो",
    "sunna": "सुनना",
    "suna": "सुना",
    "bolo": "बोलो",
    "bolna": "बोलना",
    "bola": "बोला",
    "likho": "लिखो",
    "likhna": "लिखना",
    "likha": "लिखा",
    "padho": "पढ़ो",
    "padhna": "पढ़ना",
    "samjhao": "समझाओ",
    "samjha": "समझा",
    "samajh": "समझ",
    "kholo": "खोलो",
    "kholna": "खोलना",
    "band": "बंद",
    "chalu": "चालू",
    "ruko": "रुको",
    "rukna": "रुकना",
    "dhundo": "ढूँढो",
    "dhoondo": "ढूँढो",
    "hatao": "हटाओ",
    "bhejo": "भेजो",
    "bhejna": "भेजना",
    "bheja": "भेजा",
    "jao": "जाओ",
    "jaana": "जाना",
    "aao": "आओ",
    "aana": "आना",
    "aaya": "आया",
    "aayi": "आई",
    "rakho": "रखो",
    "rakhna": "रखना",
    "rakha": "रखा",
    "bhool": "भूल",
    "yaad": "याद",
    "chahiye": "चाहिए",
    "chahta": "चाहता",
    "chahti": "चाहती",
    "sakta": "सकता",
    "sakti": "सकती",
    "sakte": "सकते",
    "lagta": "लगता",
    "lagti": "लगती",
    "pata": "पता",
    "chal": "चल",
    "chalta": "चलता",
    "chalti": "चलती",
    "milta": "मिलता",
    "milti": "मिलती",
    "banana": "बनाना",
    "banao": "बनाओ",
    "banaya": "बनाया",
    "saaf": "साफ़",
    # Time, frequency & quantities
    "abhi": "अभी",
    "aaj": "आज",
    "kal": "कल",
    "parso": "परसों",
    "subah": "सुबह",
    "dopahar": "दोपहर",
    "shaam": "शाम",
    "sham": "शाम",
    "raat": "रात",
    "baje": "बजे",
    "ghanta": "घंटा",
    "ghante": "घंटे",
    "waqt": "वक़्त",
    "samay": "समय",
    "mahina": "महीना",
    "saal": "साल",
    "roz": "रोज़",
    "rozana": "रोज़ाना",
    "hamesha": "हमेशा",
    "kabhi": "कभी",
    "jaldi": "जल्दी",
    "dheere": "धीरे",
    "turant": "तुरंत",
    "pichle": "पिछले",
    "pichla": "पिछला",
    "pichli": "पिछली",
    "agla": "अगला",
    "agli": "अगली",
    "agle": "अगले",
    "naya": "नया",
    "nayi": "नई",
    "naye": "नए",
    "purana": "पुराना",
    "purani": "पुरानी",
    "bahut": "बहुत",
    "zyada": "ज़्यादा",
    "jyada": "ज़्यादा",
    "thoda": "थोड़ा",
    "thodi": "थोड़ी",
    "kaafi": "काफ़ी",
    "poora": "पूरा",
    "poori": "पूरी",
    "aadha": "आधा",
    "baar": "बार",
    # Numbers & everyday nouns/adjectives
    "ek": "एक",
    "teen": "तीन",
    "chaar": "चार",
    "paanch": "पाँच",
    "chhe": "छह",
    "saat": "सात",
    "aath": "आठ",
    "nau": "नौ",
    "das": "दस",
    "bees": "बीस",
    "tees": "तीस",
    "sau": "सौ",
    "hazaar": "हज़ार",
    "lakh": "लाख",
    "kaam": "काम",
    "baat": "बात",
    "ghar": "घर",
    "shahar": "शहर",
    "mausam": "मौसम",
    "khana": "खाना",
    "paani": "पानी",
    "chai": "चाय",
    "neend": "नींद",
    "khushi": "खुशी",
    "madad": "मदद",
    "zaroori": "ज़रूरी",
    "aasan": "आसान",
    "mushkil": "मुश्किल",
    "sahi": "सही",
    "galat": "ग़लत",
    "bada": "बड़ा",
    "badi": "बड़ी",
    "chota": "छोटा",
    "choti": "छोटी",
    "yahan": "यहाँ",
    "wahan": "वहाँ",
    "idhar": "इधर",
    "udhar": "उधर",
    "jab": "जब",
    "tab": "तब",
    "saari": "सारी",
    "saare": "सारे",
    "saara": "सारा",
}


def transliterate_hinglish_for_hindi_tts(text: str) -> str:
    """Convert common Roman-Hindi words to Devanagari while preserving English & tech terms.

    - Leaves URLs, file paths, emails, snake_case/hyphenated identifiers, ALL-CAPS acronyms,
      CamelCase symbols, and English technical words completely untouched.
    - Applies multi-word Hindi verb phrases first (`kar do`, `bata do`, `ho gaya`), then
      word-level lookup across ~200+ common Roman-Hindi words.
    """
    if not text or not text.strip():
        return text

    out_parts: list[str] = []
    cursor = 0
    for m in _PROTECTED_SPAN_RE.finditer(text):
        start, end = m.span()
        if start > cursor:
            out_parts.append(_transliterate_plain_segment(text[cursor:start]))
        out_parts.append(m.group(0))
        cursor = end
    if cursor < len(text):
        out_parts.append(_transliterate_plain_segment(text[cursor:]))
    return "".join(out_parts)


def _transliterate_plain_segment(segment: str) -> str:
    if not segment:
        return segment

    work = segment
    for pat, repl in _HINGLISH_PHRASE_MAP:
        work = pat.sub(repl, work)

    def _replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        # Preserve ALL-CAPS acronyms (API, CLI, URL, JSON, HTTP, RAM, OTP, etc.)
        if len(word) >= 2 and word.isupper():
            return word
        # Preserve interior CamelCase identifiers (e.g., FastAPI, macOS, PyTorch)
        if any(ch.isupper() for ch in word[1:]):
            return word
        mapped = ROMAN_HINDI_TO_DEVANAGARI.get(word.lower())
        return mapped if mapped is not None else word

    return _WORD_RE.sub(_replace_word, work)


@dataclass(frozen=True)
class OfflineTTSModelLayout:
    """Discovered on-disk layout for a sherpa-onnx Piper VITS or Kokoro offline TTS model."""

    kind: str  # "vits" | "kokoro"
    model_dir: Path
    model_path: Path
    tokens_path: Path
    data_dir: Optional[Path] = None
    voices_path: Optional[Path] = None
    lexicon_path: Optional[Path] = None
    is_hindi: bool = False


def inspect_offline_tts_dir(model_dir: Path) -> Optional[OfflineTTSModelLayout]:
    """Inspect a single directory and return its Piper VITS or Kokoro layout if valid."""
    if not model_dir.is_dir():
        return None
    tokens = model_dir / "tokens.txt"
    if not tokens.is_file():
        return None

    espeak_dir = model_dir / "espeak-ng-data"
    data_dir = espeak_dir if espeak_dir.is_dir() else None
    lexicon = model_dir / "lexicon.txt"
    lexicon_path = lexicon if lexicon.is_file() else None

    # 1. Kokoro layout: model.onnx + voices.bin + tokens.txt + espeak-ng-data
    kokoro_model = model_dir / "model.onnx"
    kokoro_voices = model_dir / "voices.bin"
    if (
        kokoro_model.is_file()
        and kokoro_model.stat().st_size > 0
        and kokoro_voices.is_file()
        and kokoro_voices.stat().st_size > 0
        and data_dir is not None
    ):
        return OfflineTTSModelLayout(
            kind="kokoro",
            model_dir=model_dir,
            model_path=kokoro_model,
            tokens_path=tokens,
            data_dir=data_dir,
            voices_path=kokoro_voices,
            lexicon_path=lexicon_path,
            is_hindi=False,
        )

    # 2. Piper VITS layout: *.onnx + tokens.txt + espeak-ng-data
    onnx_candidates = sorted(
        p for p in model_dir.glob("*.onnx") if p.is_file() and p.stat().st_size > 0
    )
    if onnx_candidates and data_dir is not None:
        # Prefer non-int8/fp16 or primary model matching directory name if multiple exist
        chosen = onnx_candidates[0]
        lname_dir = model_dir.name.lower()
        lname_file = chosen.name.lower()
        is_hindi = any(tok in lname_dir or tok in lname_file for tok in ("hi_in", "hi-in", "hindi"))
        return OfflineTTSModelLayout(
            kind="vits",
            model_dir=model_dir,
            model_path=chosen,
            tokens_path=tokens,
            data_dir=data_dir,
            lexicon_path=lexicon_path,
            is_hindi=is_hindi,
        )
    return None


def discover_offline_tts_layout(
    model_dir: Optional[str | Path] = None,
    *,
    models_dir: Optional[str | Path] = None,
) -> Optional[OfflineTTSModelLayout]:
    """Auto-discover a Piper VITS or Kokoro offline TTS model from explicit dir or `~/.perla/models/`."""
    if model_dir is not None and str(model_dir).strip():
        explicit = Path(model_dir).expanduser()
        layout = inspect_offline_tts_dir(explicit)
        if layout is not None:
            return layout
        # Also allow passing a parent directory containing vits-piper-* or kokoro-*
        if explicit.is_dir():
            return _scan_models_root(explicit)
        return None

    root = get_models_dir(models_dir)
    if not root.is_dir():
        return None
    return _scan_models_root(root)


def _scan_models_root(root: Path) -> Optional[OfflineTTSModelLayout]:
    # Prefer the provisioned Hindi Piper model, then other Piper VITS, then Kokoro
    preferred = root / "vits-piper-hi_IN-priyamvada-medium"
    layout = inspect_offline_tts_dir(preferred)
    if layout is not None:
        return layout

    for prefix in ("vits-piper-", "kokoro-"):
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.lower().startswith(prefix):
                found = inspect_offline_tts_dir(child)
                if found is not None:
                    return found

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        lname = child.name.lower()
        if "piper" in lname or "kokoro" in lname or "tts" in lname:
            found = inspect_offline_tts_dir(child)
            if found is not None:
                return found
    return None


def _parse_speed(base_speed: float, rate: Optional[str | float]) -> float:
    """Convert numeric speed or Edge-TTS percentage string (e.g. '+10%', '-5%') into sherpa speed."""
    speed = float(base_speed) if base_speed else 1.0
    if rate is None:
        return max(0.5, min(2.0, speed))
    if isinstance(rate, (int, float)):
        return max(0.5, min(2.0, float(rate)))
    raw = str(rate).strip()
    if not raw:
        return max(0.5, min(2.0, speed))
    if raw.endswith("%"):
        try:
            pct = float(raw[:-1].strip())
            return max(0.5, min(2.0, speed * (1.0 + pct / 100.0)))
        except ValueError:
            return max(0.5, min(2.0, speed))
    try:
        return max(0.5, min(2.0, float(raw)))
    except ValueError:
        return max(0.5, min(2.0, speed))


def _import_sherpa_onnx() -> Any:
    try:
        import sherpa_onnx  # type: ignore[import-untyped]

        return sherpa_onnx
    except Exception:
        return None


class SherpaOfflineTTSEngine:
    """100% offline neural TTS engine powered by `sherpa-onnx` (Piper VITS & Kokoro-82M)."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        *,
        models_dir: Optional[str | Path] = None,
        speed: float = 1.0,
        sid: int = 0,
        num_threads: int = 2,
        provider: str = "cpu",
        transliterate_hinglish: bool = True,
        tts_factory: Optional[Callable[[OfflineTTSModelLayout, Any], Any]] = None,
    ) -> None:
        self.model_dir = str(model_dir).strip() if model_dir is not None and str(model_dir).strip() else None
        self.models_dir = Path(models_dir).expanduser() if models_dir is not None else None
        self.speed = max(0.5, min(2.0, float(speed)))
        self.sid = max(0, int(sid))
        self.num_threads = max(1, int(num_threads))
        self.provider = (provider or "cpu").strip() or "cpu"
        self.transliterate_hinglish = bool(transliterate_hinglish)
        self._tts_factory = tts_factory

        self._lock = threading.Lock()
        self._tts: Any = None
        self._layout: Optional[OfflineTTSModelLayout] = None
        self._sample_rate: int = _DEFAULT_SAMPLE_RATE
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return bool(self._loaded and self._tts is not None)

    @property
    def layout(self) -> Optional[OfflineTTSModelLayout]:
        return self._layout

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def discover_model(self) -> Optional[OfflineTTSModelLayout]:
        """Discover a valid Piper VITS or Kokoro model without initializing ONNX."""
        return discover_offline_tts_layout(self.model_dir, models_dir=self.models_dir)

    def load(self) -> bool:
        """Load the discovered `sherpa-onnx` offline TTS model. Safe no-op if unavailable."""
        with self._lock:
            if self._loaded and self._tts is not None:
                return True

            layout = self.discover_model()
            if layout is None:
                self._loaded = False
                self._layout = None
                self._tts = None
                logger.debug("SherpaOfflineTTSEngine: no offline TTS model found (safe no-op)")
                return False

            if self._tts_factory is not None:
                try:
                    tts = self._tts_factory(layout, None)
                except Exception as exc:
                    logger.warning("SherpaOfflineTTSEngine custom factory failed: %s", exc)
                    self._loaded = False
                    self._tts = None
                    return False
                if tts is None:
                    self._loaded = False
                    self._tts = None
                    return False
                self._tts = tts
                self._layout = layout
                self._sample_rate = int(getattr(tts, "sample_rate", _DEFAULT_SAMPLE_RATE) or _DEFAULT_SAMPLE_RATE)
                self._loaded = True
                return True

            sherpa_onnx = _import_sherpa_onnx()
            if sherpa_onnx is None or not hasattr(sherpa_onnx, "OfflineTts"):
                self._loaded = False
                self._layout = layout
                self._tts = None
                logger.debug("SherpaOfflineTTSEngine: sherpa_onnx not installed (safe no-op)")
                return False

            try:
                config = self._build_sherpa_config(sherpa_onnx, layout)
                tts = sherpa_onnx.OfflineTts(config)
            except Exception as exc:
                logger.warning("SherpaOfflineTTSEngine failed to load %s: %s", layout.model_dir, exc)
                self._loaded = False
                self._tts = None
                return False

            self._tts = tts
            self._layout = layout
            self._sample_rate = int(getattr(tts, "sample_rate", _DEFAULT_SAMPLE_RATE) or _DEFAULT_SAMPLE_RATE)
            self._loaded = True
            logger.info(
                "Loaded SherpaOfflineTTSEngine (%s) from %s (sr=%d)",
                layout.kind,
                layout.model_dir,
                self._sample_rate,
            )
            return True

    def _build_sherpa_config(self, sherpa_onnx: Any, layout: OfflineTTSModelLayout) -> Any:
        if layout.kind == "kokoro":
            kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(layout.model_path),
                voices=str(layout.voices_path or ""),
                tokens=str(layout.tokens_path),
                data_dir=str(layout.data_dir or ""),
                lexicon=str(layout.lexicon_path or ""),
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                kokoro=kokoro_cfg,
                num_threads=self.num_threads,
                provider=self.provider,
                debug=False,
            )
        else:
            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(layout.model_path),
                tokens=str(layout.tokens_path),
                data_dir=str(layout.data_dir or ""),
                lexicon=str(layout.lexicon_path or ""),
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits_cfg,
                num_threads=self.num_threads,
                provider=self.provider,
                debug=False,
            )
        return sherpa_onnx.OfflineTtsConfig(model=model_cfg, max_num_sentences=1)

    def _prepare_text(self, text: str) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return ""
        if self.transliterate_hinglish and self._layout is not None and self._layout.is_hindi:
            return transliterate_hinglish_for_hindi_tts(cleaned)
        return cleaned

    def _generate_locked(
        self,
        text: str,
        *,
        speed: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[np.ndarray, int]:
        if self._tts is None:
            raise RuntimeError("SherpaOfflineTTSEngine is not loaded.")
        if cancel_event is not None and cancel_event.is_set():
            return np.zeros(0, dtype=np.float32), self._sample_rate

        def _callback(_samples: Any, _progress: float) -> int:
            if cancel_event is not None and cancel_event.is_set():
                return 0
            return 1

        try:
            audio = self._tts.generate(
                text,
                sid=self.sid,
                speed=speed,
                callback=_callback,
            )
        except TypeError:
            # Compatibility with minimal test doubles that do not accept callback/sid/speed
            audio = self._tts.generate(text)

        if cancel_event is not None and cancel_event.is_set():
            return np.zeros(0, dtype=np.float32), self._sample_rate

        samples = getattr(audio, "samples", audio)
        sr = int(getattr(audio, "sample_rate", self._sample_rate) or self._sample_rate)
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        return arr, sr

    def synthesize(
        self,
        text: str,
        *,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[np.ndarray, int]:
        """Synthesize `text` offline into `(float32_samples, sample_rate)`."""
        _ = pitch  # sherpa-onnx VITS/Kokoro controls prosody via speed/length_scale
        if not self.is_loaded:
            if not self.load():
                raise RuntimeError("SherpaOfflineTTSEngine model is not available.")

        if cancel_event is not None and cancel_event.is_set():
            return np.zeros(0, dtype=np.float32), self._sample_rate

        prepared = self._prepare_text(text)
        if not prepared:
            return np.zeros(0, dtype=np.float32), self._sample_rate

        eff_speed = _parse_speed(self.speed, rate)
        with self._lock:
            if not self._loaded or self._tts is None:
                raise RuntimeError("SherpaOfflineTTSEngine is closed.")
            return self._generate_locked(prepared, speed=eff_speed, cancel_event=cancel_event)

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield `(float32_chunk, sample_rate)` incrementally with cooperative cancellation."""
        _ = pitch
        if not self.is_loaded:
            if not self.load():
                raise RuntimeError("SherpaOfflineTTSEngine model is not available.")

        cleaned = (text or "").strip()
        if not cleaned:
            return

        sentences = split_sentences(cleaned) or [cleaned]
        eff_speed = _parse_speed(self.speed, rate)

        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return
            prepared = self._prepare_text(sentence)
            if not prepared:
                continue
            with self._lock:
                if not self._loaded or self._tts is None:
                    return
                samples, sr = self._generate_locked(
                    prepared,
                    speed=eff_speed,
                    cancel_event=cancel_event,
                )
            if samples.size == 0:
                continue
            for offset in range(0, samples.size, _STREAM_CHUNK_SAMPLES):
                if cancel_event is not None and cancel_event.is_set():
                    return
                chunk = samples[offset : offset + _STREAM_CHUNK_SAMPLES]
                if chunk.size > 0:
                    yield chunk, sr

    def close(self) -> None:
        """Release ONNX TTS resources cleanly (idempotent)."""
        with self._lock:
            self._tts = None
            self._loaded = False
