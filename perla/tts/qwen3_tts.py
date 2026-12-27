"""Local Apple Silicon MLX Qwen3-TTS engine (VoiceDesign, CustomVoice, or Base cloning)."""

from __future__ import annotations

import gc
import inspect
import logging
import math
import os
import re
import threading
import time
from typing import Any, Callable, Iterator, Optional

import numpy as np

from perla.stt.whisper_mlx import (
    DEFAULT_MLX_CACHE_LIMIT_MB,
    clear_mlx_cache,
    configure_mlx_cache_limit,
)
from perla.tts.text_cleaner import normalize_speech_entities, split_sentences
from perla.utils.stdio_guard import suppress_library_stdio

logger = logging.getLogger(__name__)

DEFAULT_QWEN3_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit"
DEFAULT_QWEN3_INSTRUCT = (
    "A warm, friendly young Indian woman speaking naturally and cheerfully "
    "in a clear, relaxed conversational tone."
)
DEFAULT_QWEN3_STREAMING_INTERVAL = 0.5
DEFAULT_QWEN3_TEMPERATURE = 0.6
DEFAULT_QWEN3_TOP_P = 0.85
DEFAULT_QWEN3_REPETITION_PENALTY = 1.08

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_PROTECTED_SPAN_RE = re.compile(
    r"https?://\S+"
    r"|www\.\S+"
    r"|(?<!\S)[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|(?<![A-Za-z0-9_./])(?:~/|\.\.?/|/)[\w./-]+"
    r"|\b[A-Za-z0-9_-]+\.(?:py|js|ts|tsx|jsx|json|yaml|yml|toml|md|txt|sh|go|rs|java|cpp|c|h|html|css|sql|env|log|csv|wav|mp3|onnx|db)\b"
    r"|[A-Za-z0-9]+_[A-Za-z0-9_]+"
    r"|[A-Za-z]+-[A-Za-z0-9-]+"
)
_CLAUSE_SPLIT_RE = re.compile(r"([!?;\n]+|(?:(?<!\d)[.:]|[.:](?!\d)))")
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[\u0900-\u097f]+")

# Multi-word Hindi verb phrases applied before single-word lookup so particles
# like "do"/"de"/"lo"/"band"/"mat" only convert in unambiguous Hindi phrases.
_DUAL_SCRIPT_PHRASE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bband\s+kar\s+do\b", re.IGNORECASE), "बंद कर दो"),
    (re.compile(r"\bchalu\s+kar\s+do\b", re.IGNORECASE), "चालू कर दो"),
    (re.compile(r"\blaga\s+do\b", re.IGNORECASE), "लगा दो"),
    (re.compile(r"\blaga\s+de\b", re.IGNORECASE), "लगा दे"),
    (re.compile(r"\blaga\s+dena\b", re.IGNORECASE), "लगा देना"),
    (re.compile(r"\bkar\s+do\b", re.IGNORECASE), "कर दो"),
    (re.compile(r"\bkar\s+de\b", re.IGNORECASE), "कर दे"),
    (re.compile(r"\bkar\s+dena\b", re.IGNORECASE), "कर देना"),
    (re.compile(r"\bkar\s+diya\b", re.IGNORECASE), "कर दिया"),
    (re.compile(r"\bkar\s+lo\b", re.IGNORECASE), "कर लो"),
    (re.compile(r"\bbata\s+do\b", re.IGNORECASE), "बता दो"),
    (re.compile(r"\bbata\s+de\b", re.IGNORECASE), "बता दे"),
    (re.compile(r"\bdikha\s+do\b", re.IGNORECASE), "दिखा दो"),
    (re.compile(r"\bsamjha\s+do\b", re.IGNORECASE), "समझा दो"),
    (re.compile(r"\bhata\s+do\b", re.IGNORECASE), "हटा दो"),
    (re.compile(r"\bbhej\s+do\b", re.IGNORECASE), "भेज दो"),
    (re.compile(r"\bbhej\s+dena\b", re.IGNORECASE), "भेज देना"),
    (re.compile(r"\bkhol\s+do\b", re.IGNORECASE), "खोल दो"),
    (re.compile(r"\brakh\s+do\b", re.IGNORECASE), "रख दो"),
    (re.compile(r"\bbol\s+do\b", re.IGNORECASE), "बोल दो"),
    (re.compile(r"\blikh\s+do\b", re.IGNORECASE), "लिख दो"),
    (re.compile(r"\brok\s+do\b", re.IGNORECASE), "रोक दो"),
    (re.compile(r"\bchhod\s+do\b", re.IGNORECASE), "छोड़ दो"),
    (re.compile(r"\bde\s+do\b", re.IGNORECASE), "दे दो"),
    (re.compile(r"\bde\s+dena\b", re.IGNORECASE), "दे देना"),
    (re.compile(r"\bde\s+diya\b", re.IGNORECASE), "दे दिया"),
    (re.compile(r"\ble\s+lo\b", re.IGNORECASE), "ले लो"),
    (re.compile(r"\bso\s+jao\b", re.IGNORECASE), "सो जाओ"),
    (re.compile(r"\bpadh\s+lo\b", re.IGNORECASE), "पढ़ लो"),
    (re.compile(r"\bsun\s+lo\b", re.IGNORECASE), "सुन लो"),
    (re.compile(r"\bdekh\s+lo\b", re.IGNORECASE), "देख लो"),
    (re.compile(r"\bmat\s+karo\b", re.IGNORECASE), "मत करो"),
    (re.compile(r"\bmat\s+karna\b", re.IGNORECASE), "मत करना"),
    (re.compile(r"\bmat\s+bolo\b", re.IGNORECASE), "मत बोलो"),
    (re.compile(r"\bmat\s+jao\b", re.IGNORECASE), "मत जाओ"),
    (re.compile(r"\bband\s+karo\b", re.IGNORECASE), "बंद करो"),
    (re.compile(r"\bband\s+hai\b", re.IGNORECASE), "बंद है"),
    (re.compile(r"\bho\s+gaya\b", re.IGNORECASE), "हो गया"),
    (re.compile(r"\bho\s+gayi\b", re.IGNORECASE), "हो गई"),
    (re.compile(r"\bho\s+gaye\b", re.IGNORECASE), "हो गए"),
    (re.compile(r"\bho\s+raha\b", re.IGNORECASE), "हो रहा"),
    (re.compile(r"\bho\s+rahi\b", re.IGNORECASE), "हो रही"),
    (re.compile(r"\bho\s+rahe\b", re.IGNORECASE), "हो रहे"),
    (re.compile(r"\bho\s+sakta\b", re.IGNORECASE), "हो सकता"),
    (re.compile(r"\bho\s+sakti\b", re.IGNORECASE), "हो सकती"),
    (re.compile(r"\bho\s+sakte\b", re.IGNORECASE), "हो सकते"),
)

# Unambiguous non-English Roman-Hindi anchors -> Devanagari.
# ONLY keys in this map (plus Devanagari / multi-word Hindi phrases) set
# `clause_has_hindi = True`. All English dictionary homographs live in
# `ENGLISH_HOMOGRAPH_HINDI_MAP` below so pure English prose is never corrupted.
ROMAN_HINDI_DUAL_SCRIPT_MAP: dict[str, str] = {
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
    # Affirmatives, negatives & discourse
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
    "toh": "तो",
    "phir": "फिर",
    "aur": "और",
    "bhi": "भी",
    "sirf": "सिर्फ़",
    "chalo": "चलो",
    "chaliye": "चलिए",
    "arrey": "अरे",
    "arre": "अरे",
    "bhai": "भाई",
    "yaar": "यार",
    "dost": "दोस्त",
    "ji": "जी",
    "warna": "वरना",
    "balki": "बल्कि",
    "yaani": "यानी",
    "yani": "यानी",
    "sach": "सच",
    "pakka": "पक्का",
    "badhiya": "बढ़िया",
    "badiya": "बढ़िया",
    "shabash": "शाबाश",
    "waah": "वाह",
    # Pronouns & demonstratives
    "mai": "मैं",
    "mera": "मेरा",
    "meri": "मेरी",
    "mujhe": "मुझे",
    "mujhko": "मुझको",
    "mujhse": "मुझसे",
    "hamara": "हमारा",
    "hamari": "हमारी",
    "hamare": "हमारे",
    "humein": "हमें",
    "humko": "हमको",
    "humse": "हमसे",
    "humne": "हमने",
    "tum": "तुम",
    "tumhara": "तुम्हारा",
    "tumhari": "तुम्हारी",
    "tumhare": "तुम्हारे",
    "tumhe": "तुम्हें",
    "tumhein": "तुम्हें",
    "tumko": "तुमको",
    "tumse": "तुमसे",
    "tumne": "तुमने",
    "aap": "आप",
    "aapka": "आपका",
    "aapki": "आपकी",
    "aapke": "आपके",
    "aapko": "आपको",
    "aapse": "आपसे",
    "aapne": "आपने",
    "yeh": "यह",
    "woh": "वह",
    "iska": "इसका",
    "iski": "इसकी",
    "iske": "इसके",
    "isko": "इसको",
    "isme": "इसमें",
    "ismein": "इसमें",
    "isne": "इसने",
    "uska": "उसका",
    "uski": "उसकी",
    "uske": "उसके",
    "usko": "उसको",
    "usme": "उसमें",
    "usmein": "उसमें",
    "usne": "उसने",
    "unka": "उनका",
    "unki": "उनकी",
    "unke": "उनके",
    "unko": "उनको",
    "unhone": "उन्होंने",
    "inka": "इनका",
    "inki": "इनकी",
    "inke": "इनके",
    "apna": "अपना",
    "apni": "अपनी",
    "apne": "अपने",
    "khud": "खुद",
    "kisi": "किसी",
    "kisne": "किसने",
    "kuch": "कुछ",
    "kuchh": "कुछ",
    "sab": "सब",
    "sabhi": "सभी",
    "sabse": "सबसे",
    "sabko": "सबको",
    "sabne": "सबने",
    "yahi": "यही",
    "yehi": "यही",
    "wahi": "वही",
    "wohi": "वही",
    # Postpositions & particles
    "ka": "का",
    "ki": "की",
    "ke": "के",
    "ko": "को",
    "tak": "तक",
    "liye": "लिए",
    "saath": "साथ",
    "sath": "साथ",
    "baare": "बारे",
    "pehle": "पहले",
    "pahle": "पहले",
    "baad": "बाद",
    "andar": "अंदर",
    "bahar": "बाहर",
    "upar": "ऊपर",
    "neeche": "नीचे",
    "paas": "पास",
    "bina": "बिना",
    "taraf": "तरफ़",
    "wala": "वाला",
    "wali": "वाली",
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
    "kyu": "क्यों",
    "kitna": "कितना",
    "kitni": "कितनी",
    "kitne": "कितने",
    "kaunsa": "कौनसा",
    "kaunsi": "कौनसी",
    "kidhar": "किधर",
    # Auxiliaries & verbs
    "hai": "है",
    "hain": "हैं",
    "hoon": "हूँ",
    "tha": "था",
    "thi": "थी",
    "hoga": "होगा",
    "hogi": "होगी",
    "honge": "होंगे",
    "hota": "होता",
    "hoti": "होती",
    "hote": "होते",
    "hona": "होना",
    "raha": "रहा",
    "rahi": "रही",
    "rahe": "रहे",
    "rahna": "रहना",
    "raho": "रहो",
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
    "karunga": "करूँगा",
    "karungi": "करूँगी",
    "karega": "करेगा",
    "karegi": "करेगी",
    "karenge": "करेंगे",
    "karoge": "करोगे",
    "gaya": "गया",
    "gayi": "गई",
    "gaye": "गए",
    "diya": "दिया",
    "diye": "दिए",
    "liya": "लिया",
    "mili": "मिली",
    "milta": "मिलता",
    "milti": "मिलती",
    "milte": "मिलते",
    "milna": "मिलना",
    "bata": "बता",
    "batao": "बताओ",
    "batana": "बताना",
    "bataya": "बताया",
    "batayi": "बताई",
    "bataye": "बताए",
    "dikha": "दिखा",
    "dikhao": "दिखाओ",
    "dikhana": "दिखाना",
    "dekh": "देख",
    "dekho": "देखो",
    "dekhna": "देखना",
    "dekha": "देखा",
    "dekhi": "देखी",
    "dekhe": "देखे",
    "dekhta": "देखता",
    "dekhti": "देखती",
    "suno": "सुनो",
    "sunna": "सुनना",
    "suna": "सुना",
    "suni": "सुनी",
    "sune": "सुने",
    "sunta": "सुनता",
    "sunti": "सुनती",
    "bolna": "बोलना",
    "boli": "बोली",
    "bolta": "बोलता",
    "bolti": "बोलती",
    "bolte": "बोलते",
    "likh": "लिख",
    "likho": "लिखो",
    "likhna": "लिखना",
    "likha": "लिखा",
    "likhi": "लिखी",
    "likhe": "लिखे",
    "padh": "पढ़",
    "padho": "पढ़ो",
    "padhna": "पढ़ना",
    "padha": "पढ़ा",
    "padhi": "पढ़ी",
    "pada": "पड़ा",
    "padi": "पड़ी",
    "pade": "पड़े",
    "padega": "पड़ेगा",
    "padegi": "पड़ेगी",
    "padenge": "पड़ेंगे",
    "padta": "पड़ता",
    "padti": "पड़ती",
    "padte": "पड़ते",
    "samajh": "समझ",
    "samjho": "समझो",
    "samjhao": "समझाओ",
    "samjha": "समझा",
    "samjhi": "समझी",
    "samjhe": "समझे",
    "samajhna": "समझना",
    "khol": "खोल",
    "kholo": "खोलो",
    "kholna": "खोलना",
    "khola": "खोला",
    "chalu": "चालू",
    "ruko": "रुको",
    "ruk": "रुक",
    "rukna": "रुकना",
    "ruka": "रुका",
    "dhundo": "ढूँढो",
    "dhoondo": "ढूँढो",
    "hatao": "हटाओ",
    "hatana": "हटाना",
    "hataya": "हटाया",
    "bhej": "भेज",
    "bhejo": "भेजो",
    "bhejna": "भेजना",
    "bheja": "भेजा",
    "bheji": "भेजी",
    "jao": "जाओ",
    "jaana": "जाना",
    "jata": "जाता",
    "jati": "जाती",
    "jate": "जाते",
    "jaunga": "जाऊँगा",
    "jaungi": "जाऊँगी",
    "jayega": "जाएगा",
    "jayegi": "जाएगी",
    "jayenge": "जाएँगे",
    "aao": "आओ",
    "aana": "आना",
    "aaya": "आया",
    "aayi": "आई",
    "aaye": "आए",
    "aata": "आता",
    "aati": "आती",
    "aate": "आते",
    "aaunga": "आऊँगा",
    "aaungi": "आऊँगी",
    "aayega": "आएगा",
    "aayegi": "आएगी",
    "aayenge": "आएँगे",
    "rakh": "रख",
    "rakho": "रखो",
    "rakhna": "रखना",
    "rakha": "रखा",
    "rakhi": "रखी",
    "rakhe": "रखे",
    "bhool": "भूल",
    "bhoolna": "भूलना",
    "bhoola": "भूला",
    "yaad": "याद",
    "chahiye": "चाहिए",
    "chahta": "चाहता",
    "chahti": "चाहती",
    "chahte": "चाहते",
    "sakta": "सकता",
    "sakti": "सकती",
    "sakte": "सकते",
    "laga": "लगा",
    "lagi": "लगी",
    "lage": "लगे",
    "lagta": "लगता",
    "lagti": "लगती",
    "lagte": "लगते",
    "lagana": "लगाना",
    "lagao": "लगाओ",
    "lagaya": "लगाया",
    "lagayi": "लगाई",
    "lagaye": "लगाए",
    "pata": "पता",
    "chal": "चल",
    "chalta": "चलता",
    "chalti": "चलती",
    "chalte": "चलते",
    "chalna": "चलना",
    "chalega": "चलेगा",
    "banao": "बनाओ",
    "banaya": "बनाया",
    "banayi": "बनाई",
    "banaye": "बनाए",
    "banta": "बनता",
    "banti": "बनती",
    "dena": "देना",
    "deta": "देता",
    "deti": "देती",
    "dete": "देते",
    "dunga": "दूँगा",
    "dungi": "दूँगी",
    "dega": "देगा",
    "degi": "देगी",
    "denge": "देंगे",
    "leta": "लेता",
    "leti": "लेती",
    "lete": "लेते",
    "lunga": "लूँगा",
    "lungi": "लूँगी",
    "lega": "लेगा",
    "legi": "लेगी",
    "lenge": "लेंगे",
    "seekh": "सीख",
    "seekho": "सीखो",
    "seekhna": "सीखना",
    "seekha": "सीखा",
    "sikhana": "सिखाना",
    "sikhao": "सिखाओ",
    "puch": "पूछ",
    "pucho": "पूछो",
    "poocho": "पूछो",
    "puchna": "पूछना",
    "poochna": "पूछना",
    "pucha": "पूछा",
    "poocha": "पूछा",
    "shuru": "शुरू",
    "khatam": "ख़त्म",
    "khtm": "ख़त्म",
    "roko": "रोको",
    "rokna": "रोकना",
    "chhod": "छोड़",
    "chhodo": "छोड़ो",
    "chhodna": "छोड़ना",
    "soch": "सोच",
    "socho": "सोचो",
    "sochna": "सोचना",
    "socha": "सोचा",
    # Time, numbers & everyday words
    "abhi": "अभी",
    "aaj": "आज",
    "parso": "परसों",
    "subah": "सुबह",
    "dopahar": "दोपहर",
    "shaam": "शाम",
    "raat": "रात",
    "baje": "बजे",
    "ghanta": "घंटा",
    "ghante": "घंटे",
    "waqt": "वक़्त",
    "samay": "समय",
    "hafta": "हफ़्ता",
    "hafte": "हफ़्ते",
    "mahina": "महीना",
    "mahine": "महीने",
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
    "purane": "पुराने",
    "bahut": "बहुत",
    "bohot": "बहुत",
    "zyada": "ज़्यादा",
    "jyada": "ज़्यादा",
    "thoda": "थोड़ा",
    "thodi": "थोड़ी",
    "thode": "थोड़े",
    "kaafi": "काफ़ी",
    "kafi": "काफ़ी",
    "poora": "पूरा",
    "poori": "पूरी",
    "poore": "पूरे",
    "pura": "पूरा",
    "puri": "पूरी",
    "aadha": "आधा",
    "aadhi": "आधी",
    "baar": "बार",
    "ek": "एक",
    "chaar": "चार",
    "paanch": "पाँच",
    "panch": "पाँच",
    "chhah": "छह",
    "chhe": "छह",
    "cheh": "छह",
    "saat": "सात",
    "aath": "आठ",
    "nau": "नौ",
    "sau": "सौ",
    "hazaar": "हज़ार",
    "hazar": "हज़ार",
    "lakh": "लाख",
    "kaam": "काम",
    "baat": "बात",
    "baatein": "बातें",
    "ghar": "घर",
    "shahar": "शहर",
    "mausam": "मौसम",
    "khana": "खाना",
    "paani": "पानी",
    "pani": "पानी",
    "neend": "नींद",
    "khushi": "खुशी",
    "madad": "मदद",
    "zaroori": "ज़रूरी",
    "jaroori": "ज़रूरी",
    "aasan": "आसान",
    "asan": "आसान",
    "mushkil": "मुश्किल",
    "sahi": "सही",
    "galat": "ग़लत",
    "bada": "बड़ा",
    "badi": "बड़ी",
    "chota": "छोटा",
    "choti": "छोटी",
    "chote": "छोटे",
    "chhota": "छोटा",
    "chhoti": "छोटी",
    "chhote": "छोटे",
    "yahan": "यहाँ",
    "yaha": "यहाँ",
    "wahan": "वहाँ",
    "waha": "वहाँ",
    "idhar": "इधर",
    "udhar": "उधर",
    "saara": "सारा",
    "saari": "सारी",
    "saare": "सारे",
    "taiyaari": "तैयारी",
    "taiyari": "तैयारी",
    "tayari": "तैयारी",
    "taiyaar": "तैयार",
    "taiyar": "तैयार",
    "tayar": "तैयार",
    "dhyan": "ध्यान",
    "koshish": "कोशिश",
    "khayal": "ख़याल",
    "khabar": "ख़बर",
    "saaf": "साफ़",
    "alag": "अलग",
    "khaas": "ख़ास",
    "khas": "ख़ास",
    "behtar": "बेहतर",
    "behtareen": "बेहतरीन",
    "zabardast": "ज़बरदस्त",
    "shandaar": "शानदार",
}

# English dictionary homographs / loanwords / proper nouns that also exist in
# Roman-Hindi. These NEVER set `clause_has_hindi = True`; they only convert
# when an unambiguous Hindi anchor is already present in the clause AND the
# token is not part of a known English collocation.
ENGLISH_HOMOGRAPH_HINDI_MAP: dict[str, str] = {
    "ab": "अब",
    "agar": "अगर",
    "age": "आगे",
    "bad": "बाद",
    "bade": "बड़े",
    "ban": "बन",
    "banana": "बनाना",
    "bar": "बार",
    "bare": "बारे",
    "bas": "बस",
    "bat": "बात",
    "bees": "बीस",
    "bol": "बोल",
    "bola": "बोला",
    "bole": "बोले",
    "bolo": "बोलो",
    "bus": "बस",
    "chai": "चाय",
    "char": "चार",
    "das": "दस",
    "der": "देर",
    "din": "दिन",
    "door": "दूर",
    "fir": "फिर",
    "ho": "हो",
    "hum": "हम",
    "hun": "हूँ",
    "jab": "जब",
    "jana": "जाना",
    "kal": "कल",
    "kam": "कम",
    "kar": "कर",
    "koi": "कोई",
    "lag": "लग",
    "lena": "लेना",
    "log": "लोग",
    "maine": "मैंने",
    "man": "मन",
    "mast": "मस्त",
    "mat": "मत",
    "mein": "में",
    "mere": "मेरे",
    "mila": "मिला",
    "mile": "मिले",
    "ne": "ने",
    "niche": "नीचे",
    "par": "पर",
    "pass": "पास",
    "pooch": "पूछ",
    "rat": "रात",
    "sat": "सात",
    "se": "से",
    "sham": "शाम",
    "sir": "सिर",
    "so": "सो",
    "sun": "सुन",
    "teen": "तीन",
    "tees": "तीस",
    "thee": "थी",
    "wah": "वाह",
    "wale": "वाले",
    "wo": "वो",
    "ye": "ये",
}

# English collocation guards for `ENGLISH_HOMOGRAPH_HINDI_MAP`:
# Maps homograph -> (blocked_preceding_words, blocked_following_words).
_HOMOGRAPH_ENGLISH_COLLOCATIONS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "ab": (
        frozenset({"an", "the", "core"}),
        frozenset({"workout", "workouts", "crunch", "crunches", "muscles", "exercise", "exercises"}),
    ),
    "agar": (
        frozenset({"nutrient", "blood", "petri"}),
        frozenset({"plate", "plates", "gel", "medium", "powder", "agar"}),
    ),
    "bade": (
        frozenset(),
        frozenset({"farewell", "goodbye", "him", "her", "them", "us", "me"}),
    ),
    "banana": (
        frozenset({"a", "the", "one", "eat", "ate", "eating", "ripe", "yellow", "green"}),
        frozenset({"split", "bread", "shake", "smoothie", "peel", "republic", "tree", "chip", "chips"}),
    ),
    "bare": (
        frozenset(),
        frozenset(
            {
                "metal",
                "minimum",
                "hands",
                "feet",
                "bones",
                "necessities",
                "truth",
                "facts",
                "wall",
                "floor",
                "ground",
                "skin",
            }
        ),
    ),
    "bees": (
        frozenset({"honey", "bumble", "killer", "worker", "queen", "the"}),
        frozenset({"wax", "hive", "sting", "buzzing", "knees"}),
    ),
    "bola": (
        frozenset({"a", "the"}),
        frozenset({"tie", "ties"}),
    ),
    "bolo": (
        frozenset({"a", "the"}),
        frozenset({"tie", "ties", "alert", "knife"}),
    ),
    "chai": (
        frozenset({"iced", "spiced", "dirty"}),
        frozenset({"latte", "tea"}),
    ),
    "das": (
        frozenset(),
        frozenset({"kapital", "boot"}),
    ),
    "din": (
        frozenset({"a", "the", "loud", "deafening", "constant"}),
        frozenset(),
    ),
    "door": (
        frozenset(
            {
                "open",
                "close",
                "closed",
                "shut",
                "back",
                "front",
                "next",
                "main",
                "side",
                "trap",
                "revolving",
                "sliding",
                "glass",
                "locked",
                "the",
                "a",
                "my",
                "your",
                "our",
                "this",
                "that",
            }
        ),
        frozenset(
            {
                "lock",
                "bell",
                "knob",
                "handle",
                "frame",
                "step",
                "mat",
                "way",
                "open",
                "closed",
                "shut",
                "please",
            }
        ),
    ),
    "fir": (
        frozenset({"a", "the", "douglas", "balsam", "silver", "white", "red"}),
        frozenset({"tree", "trees", "forest", "wood", "needles"}),
    ),
    "ho": (
        frozenset({"land", "westward", "heave", "yo", "ho"}),
        frozenset({"ho"}),
    ),
    "hum": (
        frozenset({"low", "soft", "faint", "constant", "background", "electrical", "static", "a", "the"}),
        frozenset({"from", "in", "of", "noise", "sound"}),
    ),
    "jab": (
        frozenset({"a", "the", "left", "right", "quick", "sharp", "vaccine", "flu", "booster"}),
        frozenset(),
    ),
    "koi": (
        frozenset(),
        frozenset({"fish", "pond", "carp"}),
    ),
    "lag": (
        frozenset(
            {
                "zero",
                "no",
                "low",
                "high",
                "network",
                "audio",
                "video",
                "input",
                "latency",
                "time",
                "jet",
                "cpu",
                "gpu",
                "frame",
                "render",
                "server",
                "client",
                "main",
                "the",
                "a",
            }
        ),
        frozenset({"spike", "spikes", "time", "issue", "issues", "problem", "fixed", "free", "in", "on", "is", "was"}),
    ),
    "maine": (
        frozenset({"in", "from", "to", "of", "visit", "visited", "state"}),
        frozenset({"coon", "lobster", "state", "coast"}),
    ),
    "mast": (
        frozenset({"ship", "boat", "main", "half", "full", "the", "a"}),
        frozenset({"broke", "head", "sail"}),
    ),
    "mein": (
        frozenset({"chow", "lo"}),
        frozenset(),
    ),
    "mere": (
        frozenset({"a", "the", "by", "with"}),
        frozenset(
            {
                "seconds",
                "minutes",
                "milliseconds",
                "ms",
                "fact",
                "fraction",
                "percent",
                "overhead",
                "presence",
                "chance",
                "coincidence",
                "mortal",
            }
        ),
    ),
    "mile": (
        frozenset({"extra", "one", "half", "quarter", "last", "first", "square", "nautical", "per", "a", "the"}),
        frozenset({"high", "long", "run", "marker", "radius"}),
    ),
    "niche": (
        frozenset({"a", "the", "this", "that", "its", "their", "our", "very", "small", "tiny"}),
        frozenset(
            {
                "market",
                "markets",
                "problem",
                "problems",
                "tool",
                "tools",
                "product",
                "audience",
                "area",
                "topic",
                "use",
                "case",
                "field",
                "domain",
                "community",
            }
        ),
    ),
    "par": (
        frozenset({"on", "above", "below", "under", "at", "up", "sub"}),
        frozenset({"value", "score", "for", "with"}),
    ),
    "pooch": (
        frozenset({"my", "your", "the", "a", "cute", "little", "poor"}),
        frozenset(),
    ),
    "se": (
        frozenset({"per"}),
        frozenset(),
    ),
    "sham": (
        frozenset({"a", "the", "total", "complete", "utter"}),
        frozenset({"trial", "election", "marriage", "company", "deal"}),
    ),
    "teen": (
        frozenset({"the", "a", "my", "your", "early", "late", "pre"}),
        frozenset({"years", "age", "aged", "ager", "agers", "idol", "drama", "movie"}),
    ),
    "thee": (
        frozenset({"with", "to", "for", "of", "unto", "thank", "beseech"}),
        frozenset(),
    ),
    "ye": (
        frozenset({"hear"}),
        frozenset({"olde"}),
    ),
    # Tier 2 high-frequency noun/verb homograph collocation guards
    "age": (
        frozenset(
            {
                "my",
                "your",
                "his",
                "her",
                "our",
                "their",
                "its",
                "the",
                "a",
                "an",
                "this",
                "that",
                "old",
                "young",
                "new",
                "golden",
                "dark",
                "middle",
                "stone",
                "bronze",
                "iron",
                "ice",
                "modern",
                "digital",
                "information",
                "space",
                "atomic",
                "ai",
                "same",
                "right",
                "legal",
                "min",
                "max",
                "cache",
                "minimum",
                "maximum",
                "average",
                "median",
                "exact",
                "real",
                "true",
                "mental",
                "working",
                "retirement",
                "school",
                "voting",
                "driving",
                "drinking",
                "coming",
                "of",
                "at",
                "by",
                "with",
                "under",
                "over",
                "for",
                "from",
            }
        ),
        frozenset(
            {
                "group",
                "groups",
                "limit",
                "limits",
                "range",
                "gap",
                "check",
                "verification",
                "old",
                "bracket",
                "factor",
                "related",
                "appropriate",
                "is",
                "was",
                "of",
            }
        ),
    ),
    "bad": (
        frozenset(
            {
                "not",
                "so",
                "very",
                "too",
                "really",
                "pretty",
                "quite",
                "super",
                "a",
                "the",
                "that",
                "this",
                "is",
                "was",
                "are",
                "were",
                "looks",
                "look",
                "sounds",
                "sound",
                "feels",
                "feel",
                "feeling",
                "seems",
                "seem",
                "got",
                "went",
                "gone",
                "turn",
                "turned",
                "my",
                "your",
                "our",
                "his",
                "her",
                "its",
                "their",
                "no",
                "good",
                "from",
                "for",
            }
        ),
        frozenset(
            {
                "request",
                "requests",
                "gateway",
                "idea",
                "news",
                "day",
                "luck",
                "habit",
                "habits",
                "mood",
                "weather",
                "health",
                "memory",
                "sector",
                "block",
                "blocks",
                "state",
                "data",
                "input",
                "output",
                "format",
                "syntax",
                "token",
                "tokens",
                "code",
                "design",
                "practice",
                "boy",
                "guy",
                "thing",
                "things",
                "sign",
                "dream",
                "trip",
                "experience",
                "performance",
                "quality",
                "latency",
                "audio",
                "voice",
                "ux",
                "ui",
                "result",
                "results",
                "score",
                "word",
                "words",
                "joke",
                "timing",
                "hair",
                "taste",
                "smell",
                "vibe",
                "vibes",
                "for",
                "at",
                "with",
            }
        ),
    ),
    "ban": (
        frozenset(
            {
                "a",
                "the",
                "this",
                "that",
                "total",
                "full",
                "complete",
                "partial",
                "temporary",
                "permanent",
                "shadow",
                "ip",
                "account",
                "user",
                "chat",
                "trade",
                "travel",
                "import",
                "export",
                "weapon",
                "smoking",
                "plastic",
                "lift",
                "lifted",
                "impose",
                "imposed",
                "face",
                "facing",
                "got",
                "get",
                "will",
                "could",
                "should",
                "may",
                "to",
            }
        ),
        frozenset(
            {
                "on",
                "from",
                "list",
                "appeal",
                "hammer",
                "wave",
                "evasion",
                "users",
                "accounts",
                "him",
                "her",
                "them",
                "it",
                "this",
                "that",
            }
        ),
    ),
    "bar": (
        frozenset(
            {
                "progress",
                "menu",
                "status",
                "search",
                "tool",
                "title",
                "side",
                "nav",
                "navigation",
                "scroll",
                "task",
                "address",
                "tab",
                "top",
                "bottom",
                "action",
                "command",
                "loading",
                "health",
                "volume",
                "energy",
                "gold",
                "iron",
                "steel",
                "metal",
                "candy",
                "chocolate",
                "protein",
                "granola",
                "soap",
                "wine",
                "sports",
                "cocktail",
                "rooftop",
                "coffee",
                "juice",
                "snack",
                "salad",
                "sushi",
                "open",
                "mini",
                "foo",
                "the",
                "a",
                "my",
                "this",
                "that",
                "high",
                "low",
                "raise",
                "raised",
                "set",
                "sets",
            }
        ),
        frozenset(
            {
                "chart",
                "charts",
                "graph",
                "graphs",
                "plot",
                "code",
                "codes",
                "stool",
                "stools",
                "tender",
                "bell",
                "exam",
                "association",
                "height",
                "width",
                "color",
                "style",
                "icon",
                "item",
                "button",
                "menu",
            }
        ),
    ),
    "bat": (
        frozenset(
            {
                "a",
                "the",
                "my",
                "your",
                "cricket",
                "baseball",
                "softball",
                "wooden",
                "plastic",
                "vampire",
                "fruit",
                "flying",
                "black",
                "blind",
                "at",
                "off",
                "right",
                "swing",
                "hit",
                "new",
                "old",
                "heavy",
                "light",
                "batch",
            }
        ),
        frozenset(
            {
                "man",
                "cave",
                "mobile",
                "signal",
                "wing",
                "wings",
                "swing",
                "ball",
                "file",
                "script",
                "computer",
                "radar",
                "echolocation",
                "is",
                "was",
            }
        ),
    ),
    "bus": (
        frozenset(
            {
                "a",
                "the",
                "my",
                "our",
                "school",
                "city",
                "local",
                "express",
                "night",
                "shuttle",
                "tour",
                "charter",
                "public",
                "electric",
                "red",
                "blue",
                "yellow",
                "next",
                "last",
                "first",
                "catch",
                "caught",
                "missed",
                "miss",
                "take",
                "took",
                "board",
                "ride",
                "by",
                "on",
                "in",
                "data",
                "address",
                "memory",
                "system",
                "event",
                "message",
                "service",
                "control",
                "can",
                "usb",
                "pci",
                "serial",
                "i2c",
                "spi",
                "audio",
            }
        ),
        frozenset(
            {
                "stop",
                "stops",
                "station",
                "stations",
                "stand",
                "route",
                "routes",
                "driver",
                "ticket",
                "tickets",
                "pass",
                "fare",
                "ride",
                "trip",
                "service",
                "line",
                "schedule",
                "timing",
                "number",
                "seat",
                "window",
                "door",
                "lane",
                "depot",
                "terminal",
                "speed",
                "width",
                "error",
                "fault",
                "architecture",
                "protocol",
                "interface",
                "controller",
            }
        ),
    ),
    "char": (
        frozenset(
            {
                "a",
                "the",
                "const",
                "unsigned",
                "signed",
                "wchar",
                "wide",
                "single",
                "next",
                "last",
                "first",
                "null",
                "ascii",
                "utf",
                "unicode",
                "special",
                "escape",
                "new",
                "each",
                "every",
                "per",
                "max",
                "min",
                "type",
                "dtype",
                "cast",
                "to",
                "as",
                "from",
                "of",
            }
        ),
        frozenset(
            {
                "array",
                "arrays",
                "pointer",
                "pointers",
                "ptr",
                "buffer",
                "buf",
                "string",
                "str",
                "type",
                "types",
                "set",
                "sets",
                "code",
                "codes",
                "map",
                "count",
                "limit",
                "length",
                "len",
                "index",
                "at",
                "coal",
                "grill",
                "grilled",
                "broiled",
            }
        ),
    ),
    "log": (
        frozenset(
            {
                "error",
                "debug",
                "info",
                "warn",
                "warning",
                "console",
                "server",
                "access",
                "audit",
                "system",
                "event",
                "crash",
                "build",
                "git",
                "commit",
                "chat",
                "call",
                "change",
                "work",
                "activity",
                "query",
                "trace",
                "full",
                "raw",
                "new",
                "old",
                "last",
                "latest",
                "recent",
                "check",
                "read",
                "view",
                "tail",
                "grep",
                "dump",
                "clear",
                "save",
                "write",
                "print",
                "output",
                "metric",
                "metrics",
                "data",
                "stats",
                "o",
                "of",
                "n",
                "m",
                "k",
                "v",
                "e",
                "the",
                "a",
                "this",
                "that",
                "my",
                "your",
                "it",
            }
        ),
        frozenset(
            {
                "file",
                "files",
                "output",
                "outputs",
                "line",
                "lines",
                "entry",
                "entries",
                "message",
                "messages",
                "level",
                "levels",
                "in",
                "out",
                "on",
                "off",
                "into",
                "onto",
                "back",
                "n",
                "m",
                "k",
                "v",
                "e",
                "x",
                "scale",
                "loss",
                "prob",
                "probs",
                "likelihood",
                "softmax",
                "dir",
                "path",
                "folder",
                "rotation",
                "stream",
                "format",
                "parser",
                "viewer",
            }
        ),
    ),
    "man": (
        frozenset(
            {
                "a",
                "the",
                "good",
                "old",
                "young",
                "new",
                "big",
                "tall",
                "nice",
                "wise",
                "rich",
                "poor",
                "smart",
                "strong",
                "brave",
                "honest",
                "kind",
                "great",
                "best",
                "right",
                "wrong",
                "last",
                "first",
                "only",
                "one",
                "every",
                "any",
                "no",
                "that",
                "this",
                "my",
                "hey",
                "oh",
                "come",
                "on",
                "ok",
                "okay",
                "yeah",
                "yes",
                "bro",
                "iron",
                "spider",
                "bat",
                "super",
                "ant",
                "aqua",
                "pac",
                "snow",
                "fire",
                "police",
                "post",
                "mail",
                "sales",
                "business",
                "gentle",
                "middle",
                "wing",
                "front",
                "hit",
                "con",
                "stunt",
                "camera",
                "anchor",
                "fresh",
                "chair",
                "spokes",
                "watch",
                "craft",
                "sports",
                "fish",
                "run",
                "git",
            }
        ),
        frozenset(
            {
                "page",
                "pages",
                "command",
                "made",
                "kind",
                "power",
                "hours",
                "cave",
                "bun",
                "flu",
                "hunt",
                "handle",
                "hole",
                "slaughter",
                "of",
                "in",
                "on",
                "with",
                "who",
                "is",
                "was",
                "has",
                "said",
            }
        ),
    ),
    "mat": (
        frozenset(
            {
                "door",
                "yoga",
                "bath",
                "floor",
                "welcome",
                "rubber",
                "foam",
                "gym",
                "exercise",
                "sleeping",
                "place",
                "table",
                "desk",
                "mouse",
                "cutting",
                "car",
                "prayer",
                "the",
                "a",
                "my",
                "your",
                "this",
                "that",
                "new",
                "old",
                "wet",
                "dirty",
                "clean",
            }
        ),
        frozenset({"finish", "surface", "floor", "pad", "board", "cutter"}),
    ),
    "pass": (
        frozenset(
            {
                "tests",
                "test",
                "checks",
                "check",
                "all",
                "will",
                "should",
                "must",
                "can",
                "could",
                "would",
                "did",
                "didn't",
                "don't",
                "not",
                "to",
                "single",
                "multi",
                "first",
                "second",
                "forward",
                "backward",
                "low",
                "high",
                "band",
                "free",
                "boarding",
                "bus",
                "rail",
                "train",
                "metro",
                "day",
                "season",
                "guest",
                "vip",
                "press",
                "backstage",
                "hall",
                "mountain",
                "hard",
                "easy",
                "quick",
                "fast",
                "clean",
                "short",
                "long",
                "no",
                "a",
                "the",
                "this",
                "that",
                "my",
                "your",
                "please",
                "just",
                "let",
                "lets",
                "let's",
            }
        ),
        frozenset(
            {
                "the",
                "a",
                "an",
                "it",
                "this",
                "that",
                "them",
                "him",
                "her",
                "me",
                "us",
                "you",
                "by",
                "on",
                "out",
                "away",
                "through",
                "over",
                "down",
                "up",
                "in",
                "into",
                "to",
                "for",
                "with",
                "kar",
                "कर",
                "karo",
                "karna",
                "karni",
                "karne",
                "karke",
                "kiya",
                "kiye",
                "ho",
                "हो",
                "hua",
                "hui",
                "hue",
                "hoga",
                "hogi",
                "honge",
                "hota",
                "hoti",
                "hote",
                "rate",
                "filter",
                "phrase",
                "code",
                "key",
                "word",
                "check",
                "checks",
                "test",
                "tests",
                "fail",
                "or",
            }
        ),
    ),
    "rat": (
        frozenset(
            {
                "a",
                "the",
                "lab",
                "white",
                "black",
                "brown",
                "giant",
                "big",
                "small",
                "little",
                "dead",
                "dirty",
                "street",
                "sewer",
                "pet",
                "gym",
                "mall",
                "pack",
                "rug",
                "hood",
                "river",
                "musk",
                "kangaroo",
                "smell",
                "like",
            }
        ),
        frozenset(
            {
                "race",
                "trap",
                "poison",
                "hole",
                "tail",
                "king",
                "pack",
                "fink",
                "out",
                "on",
                "is",
                "was",
            }
        ),
    ),
    "sat": (
        frozenset(
            {
                "i",
                "we",
                "you",
                "they",
                "he",
                "she",
                "it",
                "who",
                "just",
                "all",
                "both",
                "still",
                "quietly",
                "silently",
                "down",
                "back",
                "up",
                "there",
                "here",
                "next",
                "beside",
                "near",
                "by",
                "on",
                "in",
                "at",
                "for",
                "and",
                "then",
                "also",
                "never",
                "always",
                "often",
                "already",
                "finally",
                "have",
                "has",
                "had",
                "my",
                "the",
                "a",
                "fri",
                "friday",
            }
        ),
        frozenset(
            {
                "down",
                "up",
                "back",
                "on",
                "in",
                "at",
                "by",
                "next",
                "beside",
                "near",
                "still",
                "quietly",
                "silently",
                "there",
                "here",
                "through",
                "out",
                "around",
                "together",
                "alone",
                "exam",
                "exams",
                "score",
                "scores",
                "prep",
                "test",
                "math",
                "solver",
                "problem",
                "sun",
                "sunday",
            }
        ),
    ),
    "sir": (
        frozenset(
            {
                "yes",
                "no",
                "thank",
                "thanks",
                "you",
                "hello",
                "hi",
                "hey",
                "ok",
                "okay",
                "sure",
                "sorry",
                "excuse",
                "pardon",
                "good",
                "morning",
                "afternoon",
                "evening",
                "dear",
                "mr",
                "respect",
                "ji",
                "haan",
                "hanji",
                "namaste",
                "namaskar",
                "please",
                "welcome",
                "alright",
                "understood",
                "right",
                "roger",
                "copy",
            }
        ),
        frozenset(
            {
                "please",
                "ji",
                "thank",
                "thanks",
                "i",
                "we",
                "you",
                "this",
                "that",
                "here",
                "aap",
                "tum",
                "kya",
                "haan",
                "nahi",
                "theek",
                "ready",
                "done",
                "is",
                "are",
                "was",
                "will",
                "can",
                "could",
                "would",
                "should",
                "name",
                "names",
            }
        ),
    ),
    "so": (
        frozenset(
            {
                "and",
                "or",
                "but",
                "not",
                "just",
                "even",
                "only",
                "do",
                "does",
                "did",
                "doing",
                "think",
                "hope",
                "guess",
                "suppose",
                "believe",
                "say",
                "said",
                "told",
                "if",
                "ever",
                "more",
                "less",
                "every",
                "also",
                "still",
                "yet",
                "then",
                "now",
                "well",
                "ok",
                "okay",
                "yeah",
                "yes",
                "no",
                "right",
            }
        ),
        frozenset(
            {
                "good",
                "bad",
                "fast",
                "slow",
                "much",
                "many",
                "far",
                "long",
                "short",
                "big",
                "small",
                "easy",
                "hard",
                "cool",
                "nice",
                "great",
                "awesome",
                "clean",
                "clear",
                "simple",
                "quick",
                "smooth",
                "close",
                "high",
                "low",
                "loud",
                "quiet",
                "hot",
                "cold",
                "warm",
                "tired",
                "happy",
                "sad",
                "sorry",
                "busy",
                "ready",
                "sure",
                "true",
                "wrong",
                "weird",
                "funny",
                "cute",
                "sweet",
                "smart",
                "strong",
                "heavy",
                "light",
                "late",
                "early",
                "soon",
                "well",
                "that",
                "we",
                "you",
                "i",
                "it",
                "this",
                "they",
                "he",
                "she",
                "what",
                "how",
                "why",
                "when",
                "where",
                "if",
                "let",
                "lets",
                "let's",
                "please",
                "maybe",
                "basically",
                "actually",
                "literally",
                "really",
                "very",
                "pretty",
                "quite",
                "just",
                "now",
                "here",
                "there",
                "first",
                "next",
                "then",
                "yeah",
                "yes",
                "no",
                "on",
                "forth",
                "called",
                "to",
                "for",
                "with",
                "in",
                "as",
            }
        ),
    ),
    "sun": (
        frozenset(
            {
                "the",
                "a",
                "bright",
                "hot",
                "warm",
                "morning",
                "evening",
                "setting",
                "rising",
                "afternoon",
                "midday",
                "direct",
                "full",
                "under",
                "in",
                "like",
                "out",
                "red",
                "yellow",
                "golden",
                "sat",
                "saturday",
            }
        ),
        frozenset(
            {
                "shine",
                "light",
                "ray",
                "rays",
                "beam",
                "beams",
                "burn",
                "burned",
                "burnt",
                "block",
                "screen",
                "cream",
                "glasses",
                "glass",
                "hat",
                "set",
                "sets",
                "setting",
                "rise",
                "rises",
                "rising",
                "flower",
                "flowers",
                "roof",
                "room",
                "deck",
                "dial",
                "spot",
                "spots",
                "stroke",
                "tan",
                "bathing",
                "lit",
                "up",
                "down",
                "is",
                "was",
                "shining",
                "mon",
                "monday",
            }
        ),
    ),
}

# Tier 1 high-risk English/Roman-Hindi function-word homograph guard sets.
# Every Tier 1 rule requires `clause_has_hindi = True` plus strict contextual checks.
_USE_ENGLISH_PRECEDERS = frozenset(
    {
        "to",
        "can",
        "will",
        "should",
        "must",
        "could",
        "would",
        "may",
        "might",
        "please",
        "dont",
        "don't",
        "can't",
        "won't",
        "doesn't",
        "didn't",
        "we",
        "you",
        "they",
        "i",
        "a",
        "the",
        "my",
        "your",
        "our",
        "his",
        "her",
        "its",
        "their",
        "no",
        "good",
        "best",
        "niche",
        "daily",
        "easy",
        "in",
        "for",
        "of",
        "memory",
        "ram",
        "cpu",
        "gpu",
        "disk",
    }
)
_USE_ENGLISH_FOLLOWERS = frozenset(
    {
        "kar",
        "कर",
        "karo",
        "karna",
        "karni",
        "karne",
        "karke",
        "karta",
        "karti",
        "karte",
        "kiya",
        "kiye",
        "karega",
        "karegi",
        "karenge",
        "karunga",
        "karungi",
        "karoge",
        "kardo",
        "karlo",
        "mat",
        "मत",
        "hota",
        "hoti",
        "hote",
        "hua",
        "hui",
        "hue",
        "ho",
        "हो",
        "it",
        "this",
        "that",
        "them",
        "the",
        "a",
        "an",
        "my",
        "your",
        "our",
        "his",
        "her",
        "its",
        "their",
        "case",
        "cases",
        "python",
        "docker",
        "git",
        "sql",
        "api",
        "mlx",
        "lora",
        "colab",
    }
)

_THE_HINDI_PRECEDERS = frozenset(
    {
        "rahe",
        "रहे",
        "gaye",
        "गए",
        "aaye",
        "आए",
        "hue",
        "हुए",
        "kiye",
        "किए",
        "liye",
        "लिए",
        "diye",
        "दिए",
        "kar",
        "कर",
        "bol",
        "बोल",
        "dekh",
        "देख",
        "chal",
        "चल",
        "ban",
        "बन",
        "mil",
        "मिल",
        "sun",
        "सुन",
        "likh",
        "लिख",
        "padh",
        "पढ़",
        "baith",
        "बैठ",
        "baithe",
        "बैठे",
        "khade",
        "खड़े",
        "aate",
        "आते",
        "jaate",
        "जाते",
        "jate",
        "karte",
        "करते",
        "bolte",
        "बोलते",
        "dekhte",
        "देखते",
        "sunte",
        "सुनते",
        "rehte",
        "रहते",
        "rahte",
        "hote",
        "होते",
    }
)

_DO_HINDI_PRECEDERS = frozenset(
    {
        "kar",
        "कर",
        "bata",
        "बता",
        "bhej",
        "भेज",
        "dekh",
        "देख",
        "likh",
        "लिख",
        "padh",
        "पढ़",
        "sun",
        "सुन",
        "bol",
        "बोल",
        "chhod",
        "छोड़",
        "rakh",
        "रख",
        "daal",
        "dal",
        "hata",
        "हटा",
        "khol",
        "खोल",
        "band",
        "बंद",
        "fix",
        "push",
        "pull",
        "merge",
        "run",
        "check",
        "test",
        "save",
        "send",
        "wire",
        "start",
        "stop",
        "update",
        "delete",
        "clear",
        "reset",
        "set",
        "add",
        "show",
        "open",
        "close",
        "play",
        "explain",
        "teach",
        "samjha",
        "समझा",
        "dikha",
        "दिखा",
        "suna",
        "सुना",
        "laga",
        "लगा",
        "mila",
        "मिला",
        "bana",
        "बना",
        "pila",
        "khila",
        "dila",
        "chala",
        "gira",
        "kata",
        "mota",
        "de",
        "दे",
    }
)
_DO_HINDI_FOLLOWERS = frozenset(
    {
        "minute",
        "minutes",
        "second",
        "seconds",
        "ghante",
        "घंटे",
        "din",
        "दिन",
        "baar",
        "बार",
        "bar",
        "cheez",
        "cheezein",
        "option",
        "options",
        "clip",
        "clips",
        "file",
        "files",
        "line",
        "lines",
        "model",
        "models",
        "step",
        "steps",
        "baje",
        "बजे",
        "hazar",
        "हज़ार",
        "hazaar",
        "lakh",
        "लाख",
        "tarah",
        "log",
        "लोग",
    }
)
_DO_ENGLISH_PRECEDERS = frozenset(
    {
        "you",
        "we",
        "they",
        "i",
        "to",
        "will",
        "can",
        "should",
        "would",
        "could",
        "must",
        "what",
        "how",
        "why",
        "where",
        "when",
        "please",
        "just",
        "let",
        "dont",
        "don't",
        "doesn't",
        "didn't",
        "does",
        "did",
        "not",
        "never",
        "always",
    }
)
_DO_ENGLISH_FOLLOWERS = frozenset(
    {
        "you",
        "we",
        "they",
        "i",
        "it",
        "this",
        "that",
        "not",
        "anything",
        "something",
        "nothing",
        "everything",
        "research",
        "work",
        "well",
        "better",
        "best",
        "more",
        "less",
        "have",
        "need",
        "want",
        "know",
        "think",
        "like",
    }
)

_TO_ENGLISH_PRECEDERS = frozenset(
    {
        "go",
        "try",
        "trying",
        "tried",
        "want",
        "wants",
        "wanted",
        "need",
        "needs",
        "needed",
        "have",
        "has",
        "had",
        "used",
        "able",
        "unable",
        "ready",
        "going",
        "how",
        "what",
        "where",
        "when",
        "why",
        "who",
        "switch",
        "back",
        "up",
        "down",
        "due",
        "next",
        "close",
        "closer",
        "connect",
        "connected",
        "connecting",
        "upload",
        "uploaded",
        "push",
        "pushed",
        "commit",
        "committed",
        "add",
        "added",
        "send",
        "sent",
        "talk",
        "talking",
        "listen",
        "listening",
        "welcome",
        "convert",
        "converted",
        "compare",
        "compared",
        "equal",
        "set",
        "point",
        "pointing",
        "reply",
        "respond",
        "return",
        "move",
        "moved",
        "access",
        "key",
        "way",
        "time",
        "easy",
        "easier",
        "hard",
        "harder",
        "good",
        "nice",
        "happy",
        "glad",
        "sorry",
        "thanks",
        "according",
        "related",
        "similar",
        "open",
        "lead",
        "leads",
        "refer",
        "link",
        "linked",
        "bind",
        "bound",
        "write",
        "written",
        "save",
        "saved",
        "copy",
        "copied",
        "export",
        "import",
        "migrate",
        "upgrade",
        "downgrade",
        "fallback",
        "default",
        "defaults",
        "map",
        "mapped",
        "pass",
        "passed",
        "apply",
        "applied",
        "attach",
        "attached",
        "from",
    }
)

_ME_ENGLISH_PRECEDERS = frozenset(
    {
        "tell",
        "told",
        "telling",
        "give",
        "gave",
        "giving",
        "show",
        "showed",
        "showing",
        "help",
        "helped",
        "helping",
        "let",
        "lets",
        "let's",
        "ask",
        "asked",
        "asking",
        "for",
        "with",
        "to",
        "from",
        "at",
        "by",
        "of",
        "about",
        "like",
        "love",
        "hate",
        "know",
        "hear",
        "heard",
        "see",
        "saw",
        "call",
        "called",
        "ping",
        "pinged",
        "text",
        "texted",
        "message",
        "messaged",
        "email",
        "emailed",
        "send",
        "sent",
        "remind",
        "reminded",
        "teach",
        "taught",
        "update",
        "updated",
        "trust",
        "believe",
        "join",
        "joined",
        "follow",
        "excuse",
        "pardon",
        "between",
        "near",
        "beside",
        "behind",
        "without",
        "against",
        "thank",
        "grill",
        "beat",
        "find",
        "found",
        "keep",
        "leave",
        "left",
        "make",
        "made",
        "meet",
        "met",
        "pay",
        "paid",
        "stop",
        "watch",
        "wait",
        "is",
        "was",
        "dm",
        "tag",
        "assign",
        "notify",
    }
)
_ME_ENGLISH_FOLLOWERS = frozenset({"too"})

_IS_ENGLISH_PRECEDERS = frozenset(
    {
        "this",
        "it",
        "that",
        "there",
        "here",
        "what",
        "who",
        "where",
        "when",
        "why",
        "how",
        "which",
        "he",
        "she",
        "everything",
        "nothing",
        "something",
        "everyone",
        "someone",
        "perla",
        "model",
        "voice",
        "file",
        "code",
        "error",
        "bug",
        "server",
        "test",
        "status",
        "loss",
        "latency",
        "config",
        "path",
        "result",
        "output",
        "score",
        "threshold",
        "system",
        "app",
        "script",
        "branch",
        "repo",
        "api",
        "gpu",
        "cpu",
        "audio",
        "stream",
        "cache",
        "memory",
        "build",
        "run",
        "version",
        "issue",
        "pr",
        "commit",
    }
)
_IS_HINDI_FOLLOWERS = frozenset(
    {
        "file",
        "model",
        "code",
        "baar",
        "बार",
        "bar",
        "waqt",
        "वक़्त",
        "time",
        "tarah",
        "liye",
        "लिए",
        "ke",
        "के",
        "ka",
        "का",
        "ki",
        "की",
        "ko",
        "को",
        "se",
        "से",
        "me",
        "mein",
        "में",
        "par",
        "पर",
        "pe",
        "sab",
        "सब",
        "run",
        "version",
        "step",
        "line",
        "case",
        "week",
        "din",
        "दिन",
        "saal",
        "साल",
        "mahine",
        "महीने",
        "prompt",
        "clip",
        "voice",
        "script",
        "test",
        "bug",
        "error",
        "issue",
        "commit",
        "branch",
        "repo",
        "folder",
        "page",
        "screen",
        "tab",
        "app",
        "system",
        "device",
        "laptop",
        "phone",
        "hafte",
        "हफ़्ते",
        "cheez",
        "kaam",
        "काम",
        "baat",
        "बात",
        "topic",
        "project",
        "task",
        "feature",
        "function",
        "class",
        "method",
        "module",
        "server",
        "endpoint",
        "table",
        "query",
        "dataset",
        "checkpoint",
    }
)

_IN_ENGLISH_PRECEDERS = frozenset(
    {"log", "sign", "plug", "built", "check", "fill", "drop", "opt", "tune", "zoom", "lock", "fade"}
)
_IN_HINDI_FOLLOWERS = frozenset(
    {
        "sab",
        "सब",
        "sabko",
        "सबको",
        "sabhi",
        "सभी",
        "dono",
        "teeno",
        "chaaro",
        "logo",
        "logon",
        "cheezon",
        "words",
        "files",
        "models",
        "options",
        "clips",
        "steps",
        "me",
        "mein",
        "में",
        "ke",
        "के",
        "ka",
        "का",
        "ki",
        "की",
        "ko",
        "को",
        "se",
        "से",
        "par",
        "पर",
    }
)

_OR_ENGLISH_PRECEDERS = frozenset(
    {
        "yes",
        "true",
        "on",
        "left",
        "read",
        "up",
        "in",
        "before",
        "fast",
        "short",
        "local",
        "english",
        "either",
        "whether",
    }
)
_OR_HINDI_EXTRA_FOLLOWERS = frozenset(
    {"fir", "ab", "bas", "kal", "wo", "ye", "hum", "koi", "kam", "jab", "agar"}
)

_ARE_ENGLISH_PRECEDERS = frozenset(
    {
        "we",
        "you",
        "they",
        "these",
        "those",
        "there",
        "here",
        "who",
        "what",
        "where",
        "how",
        "tests",
        "models",
        "files",
        "things",
        "people",
        "all",
        "both",
    }
)
_ARE_HINDI_FOLLOWERS = frozenset(
    {
        "yaar",
        "यार",
        "waah",
        "वाह",
        "wah",
        "bhai",
        "भाई",
        "haan",
        "हाँ",
        "nahi",
        "नहीं",
        "nahin",
        "dekho",
        "देखो",
        "suno",
        "सुनो",
        "baap",
        "re",
        "raman",
        "kya",
        "क्या",
        "tum",
        "तुम",
        "aap",
        "आप",
        "chhod",
        "छोड़",
        "chhodo",
        "छोड़ो",
        "ruko",
        "रुको",
        "arre",
        "अरे",
        "arrey",
    }
)

_HE_HINDI_PRECEDERS = frozenset(
    {
        "ek",
        "एक",
        "wo",
        "वो",
        "ye",
        "ये",
        "yeh",
        "यह",
        "woh",
        "वह",
        "ab",
        "अब",
        "abhi",
        "अभी",
        "tab",
        "tabhi",
        "yahin",
        "wahin",
        "aisi",
        "waise",
        "वैसे",
        "aise",
        "itna",
        "utna",
        "pehle",
        "पहले",
        "pahle",
        "baad",
        "बाद",
        "sirf",
        "सिर्फ़",
        "bas",
        "बस",
        "khud",
        "खुद",
        "apne",
        "अपने",
        "tum",
        "तुम",
        "hum",
        "हम",
        "aap",
        "आप",
        "main",
        "मैं",
        "maine",
        "मैंने",
        "mujhe",
        "मुझे",
        "usse",
        "use",
        "is",
        "us",
        "sab",
        "सब",
        "kuch",
        "कुछ",
        "bilkul",
        "बिल्कुल",
        "seedha",
        "turant",
        "तुरंत",
        "jaldi",
        "जल्दी",
        "aaj",
        "आज",
        "kal",
        "कल",
        "roz",
        "रोज़",
        "hamesha",
        "हमेशा",
        "kabhi",
        "कभी",
        "kahan",
        "कहाँ",
        "yahan",
        "यहाँ",
        "wahan",
        "वहाँ",
        "kam",
        "कम",
        "zyada",
        "ज़्यादा",
        "thoda",
        "थोड़ा",
        "bahut",
        "बहुत",
        "poora",
        "पूरा",
        "pura",
        "saath",
        "साथ",
    }
)
_HE_ENGLISH_FOLLOWERS = frozenset(
    {
        "is",
        "was",
        "has",
        "had",
        "said",
        "says",
        "will",
        "would",
        "can",
        "could",
        "should",
        "did",
        "does",
        "went",
        "came",
        "got",
        "made",
        "told",
        "asked",
        "knows",
        "wants",
        "needs",
    }
)

_US_ENGLISH_PRECEDERS = frozenset(
    {
        "for",
        "with",
        "to",
        "from",
        "let",
        "tell",
        "give",
        "show",
        "help",
        "join",
        "ask",
        "call",
        "send",
        "about",
        "between",
        "among",
        "near",
        "without",
        "against",
        "around",
        "like",
        "love",
        "know",
        "see",
        "hear",
        "of",
        "in",
        "at",
        "by",
        "contact",
    }
)
_US_HINDI_FOLLOWERS = frozenset(
    {
        "ke",
        "के",
        "ka",
        "का",
        "ki",
        "की",
        "ko",
        "को",
        "se",
        "से",
        "me",
        "mein",
        "में",
        "par",
        "पर",
        "pe",
        "time",
        "waqt",
        "वक़्त",
        "din",
        "दिन",
        "baar",
        "बार",
        "bar",
        "tarah",
        "file",
        "model",
        "code",
        "line",
        "step",
        "clip",
        "voice",
        "script",
        "branch",
        "commit",
        "error",
        "bug",
        "case",
        "folder",
        "page",
        "screen",
    }
)

_UN_HINDI_FOLLOWERS = frozenset(
    {
        "sab",
        "सब",
        "sabko",
        "सबको",
        "sabhi",
        "सभी",
        "dono",
        "logo",
        "logon",
        "ke",
        "के",
        "ka",
        "का",
        "ki",
        "की",
        "ko",
        "को",
        "se",
        "से",
        "me",
        "mein",
        "में",
        "par",
        "पर",
    }
)

_MAIN_ENGLISH_FOLLOWERS = frozenset(
    {
        "branch",
        "function",
        "file",
        "method",
        "class",
        "thread",
        "loop",
        "page",
        "window",
        "server",
        "menu",
        "screen",
        "module",
        "process",
        "script",
        "app",
        "repo",
        "repository",
        "service",
        "component",
        "database",
        "table",
        "endpoint",
        "route",
        "pipeline",
        "model",
        "node",
        "cluster",
        "container",
        "config",
        "directory",
        "folder",
        "entry",
        "frame",
        "view",
        "layout",
        "content",
        "body",
        "header",
        "footer",
        "panel",
        "tab",
        "bar",
        "button",
        "point",
        "idea",
        "reason",
        "goal",
        "issue",
        "problem",
        "thing",
        "part",
        "difference",
        "feature",
        "cause",
        "focus",
        "topic",
        "question",
        "answer",
        "task",
        "project",
        "event",
        "error",
        "bug",
        "code",
        "test",
        "commit",
        "pr",
        "host",
        "port",
        "memory",
        "disk",
        "cpu",
        "gpu",
        "stream",
        "queue",
        "channel",
        "buffer",
        "cache",
        "store",
        "state",
        "context",
        "driver",
        "engine",
        "worker",
        "agent",
        "client",
        "api",
        "ui",
        "ux",
        "line",
        "road",
        "street",
        "gate",
        "door",
        "room",
        "hall",
        "office",
        "building",
        "city",
        "course",
        "stage",
        "switch",
        "board",
        "lag",
        "banana",
    }
)

_MAIN_ENGLISH_PRECEDERS = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "my",
        "your",
        "our",
        "their",
        "his",
        "her",
        "its",
        "in",
        "on",
        "to",
        "from",
        "into",
        "onto",
        "of",
        "with",
        "for",
        "by",
        "at",
        "checkout",
        "merge",
        "rebase",
        "pull",
        "push",
        "fetch",
        "diff",
        "reset",
        "switch",
        "branch",
        "origin",
        "upstream",
        "git",
    }
)


def _is_preserved_identifier(word: str) -> bool:
    """Return True for ALL-CAPS acronyms (len>=2) or interior CamelCase identifiers."""
    if len(word) >= 2 and word.isupper():
        return True
    return any(ch.isupper() for ch in word[1:])


def _is_hindi_anchor_token(token: Optional[str]) -> bool:
    """Return True only for Devanagari or unambiguous non-English Roman-Hindi anchors."""
    if not token or "'" in token:
        return False
    if _DEVANAGARI_RE.search(token):
        return True
    if _is_preserved_identifier(token):
        return False
    return token.lower() in ROMAN_HINDI_DUAL_SCRIPT_MAP


def _is_hindi_or_homograph_token(token: Optional[str]) -> bool:
    if _is_hindi_anchor_token(token):
        return True
    if not token or "'" in token or _is_preserved_identifier(token):
        return False
    return token.lower() in ENGLISH_HOMOGRAPH_HINDI_MAP


def _is_english_collocation(low: str, prev_low: str, next_low: str) -> bool:
    guards = _HOMOGRAPH_ENGLISH_COLLOCATIONS.get(low)
    if guards is None:
        return False
    blocked_prev, blocked_next = guards
    return (bool(prev_low) and prev_low in blocked_prev) or (
        bool(next_low) and next_low in blocked_next
    )


def _convert_dual_script_clause(clause: str) -> str:
    if not clause:
        return clause

    work = clause
    for pat, repl in _DUAL_SCRIPT_PHRASE_MAP:
        work = pat.sub(repl, work)

    tokens = list(_TOKEN_RE.finditer(work))
    if not tokens:
        return work

    token_texts = [m.group(0) for m in tokens]
    # ONLY unambiguous non-English anchors (or Devanagari from Hindi verb phrases)
    # activate Hindi context for homographs, "main", and "hi".
    clause_has_hindi = any(_is_hindi_anchor_token(tok) for tok in token_texts)

    out_parts: list[str] = []
    cursor = 0
    for idx, match in enumerate(tokens):
        start, end = match.span()
        if start > cursor:
            out_parts.append(work[cursor:start])

        word = match.group(0)
        if _DEVANAGARI_RE.search(word) or "'" in word or _is_preserved_identifier(word):
            out_parts.append(word)
            cursor = end
            continue

        low = word.lower()
        prev_match = tokens[idx - 1] if idx > 0 else None
        next_match = tokens[idx + 1] if (idx + 1) < len(tokens) else None
        prev_tok = token_texts[idx - 1] if prev_match is not None else None
        next_tok = token_texts[idx + 1] if next_match is not None else None
        prev_low = prev_tok.lower() if prev_tok else ""
        next_low = next_tok.lower() if next_tok else ""
        between_prev = work[prev_match.end() : start] if prev_match is not None else work[:start]
        between_next = work[end : next_match.start()] if next_match is not None else work[end:]
        has_comma_before = "," in between_prev
        has_comma_after = "," in between_next

        if low == "main":
            if (
                clause_has_hindi
                and next_low not in _MAIN_ENGLISH_FOLLOWERS
                and prev_low not in _MAIN_ENGLISH_PRECEDERS
            ):
                out_parts.append("मैं")
            else:
                out_parts.append(word)
        elif low == "hi":
            trailing = work[end : end + 1]
            if (
                clause_has_hindi
                and word == "hi"
                and prev_tok is not None
                and not has_comma_before
                and trailing not in (",", "!")
                and (
                    _is_hindi_or_homograph_token(prev_tok)
                    or _is_hindi_or_homograph_token(next_tok)
                )
            ):
                out_parts.append("ही")
            else:
                out_parts.append(word)
        elif low == "use":
            if (
                clause_has_hindi
                and prev_low not in _USE_ENGLISH_PRECEDERS
                and next_low not in _USE_ENGLISH_FOLLOWERS
            ):
                out_parts.append("उसे")
            else:
                out_parts.append(word)
        elif low == "the":
            if (
                clause_has_hindi
                and not has_comma_before
                and prev_low in _THE_HINDI_PRECEDERS
            ):
                out_parts.append("थे")
            else:
                out_parts.append(word)
        elif low == "do":
            if (
                clause_has_hindi
                and prev_low not in _DO_ENGLISH_PRECEDERS
                and next_low not in _DO_ENGLISH_FOLLOWERS
                and (
                    (not has_comma_before and prev_low in _DO_HINDI_PRECEDERS)
                    or (not has_comma_after and next_low in _DO_HINDI_FOLLOWERS)
                )
            ):
                out_parts.append("दो")
            else:
                out_parts.append(word)
        elif low == "to":
            recent_prev = [
                token_texts[j].lower()
                for j in range(max(0, idx - 4), idx)
            ]
            in_from_to = "from" in recent_prev and not has_comma_before
            numeric_range = (
                any(ch.isdigit() for ch in between_prev)
                and any(ch.isdigit() for ch in between_next)
            )
            if (
                clause_has_hindi
                and not in_from_to
                and not numeric_range
                and (has_comma_before or prev_low not in _TO_ENGLISH_PRECEDERS)
                and (
                    _is_hindi_or_homograph_token(next_tok)
                    or has_comma_before
                    or _is_hindi_or_homograph_token(prev_tok)
                )
            ):
                out_parts.append("तो")
            else:
                out_parts.append(word)
        elif low == "me":
            if (
                clause_has_hindi
                and prev_tok is not None
                and not has_comma_before
                and prev_low not in _ME_ENGLISH_PRECEDERS
                and next_low not in _ME_ENGLISH_FOLLOWERS
            ):
                out_parts.append("में")
            else:
                out_parts.append(word)
        elif low == "is":
            if (
                clause_has_hindi
                and not has_comma_after
                and (has_comma_before or prev_low not in _IS_ENGLISH_PRECEDERS)
                and next_low in _IS_HINDI_FOLLOWERS
            ):
                out_parts.append("इस")
            else:
                out_parts.append(word)
        elif low == "in":
            if (
                clause_has_hindi
                and not has_comma_after
                and (has_comma_before or prev_low not in _IN_ENGLISH_PRECEDERS)
                and next_low in _IN_HINDI_FOLLOWERS
            ):
                out_parts.append("इन")
            else:
                out_parts.append(word)
        elif low == "or":
            if (
                clause_has_hindi
                and prev_low not in _OR_ENGLISH_PRECEDERS
                and (
                    _is_hindi_anchor_token(next_tok)
                    or next_low in _OR_HINDI_EXTRA_FOLLOWERS
                )
            ):
                out_parts.append("और")
            else:
                out_parts.append(word)
        elif low == "are":
            if (
                clause_has_hindi
                and (has_comma_before or prev_low not in _ARE_ENGLISH_PRECEDERS)
                and next_low in _ARE_HINDI_FOLLOWERS
            ):
                out_parts.append("अरे")
            else:
                out_parts.append(word)
        elif low == "he":
            if (
                clause_has_hindi
                and not has_comma_before
                and prev_low in _HE_HINDI_PRECEDERS
                and next_low not in _HE_ENGLISH_FOLLOWERS
            ):
                out_parts.append("ही")
            else:
                out_parts.append(word)
        elif low == "us":
            if (
                clause_has_hindi
                and not has_comma_after
                and (has_comma_before or prev_low not in _US_ENGLISH_PRECEDERS)
                and next_low in _US_HINDI_FOLLOWERS
            ):
                out_parts.append("उस")
            else:
                out_parts.append(word)
        elif low == "un":
            if (
                clause_has_hindi
                and not has_comma_after
                and next_low in _UN_HINDI_FOLLOWERS
            ):
                out_parts.append("उन")
            else:
                out_parts.append(word)
        elif low in ROMAN_HINDI_DUAL_SCRIPT_MAP:
            out_parts.append(ROMAN_HINDI_DUAL_SCRIPT_MAP[low])
        elif low in ENGLISH_HOMOGRAPH_HINDI_MAP:
            if clause_has_hindi and not _is_english_collocation(low, prev_low, next_low):
                out_parts.append(ENGLISH_HOMOGRAPH_HINDI_MAP[low])
            else:
                out_parts.append(word)
        else:
            out_parts.append(word)

        cursor = end

    if cursor < len(work):
        out_parts.append(work[cursor:])
    return "".join(out_parts)


def _convert_dual_script_plain_segment(segment: str) -> str:
    if not segment:
        return segment
    parts = _CLAUSE_SPLIT_RE.split(segment)
    out: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
        else:
            out.append(_convert_dual_script_clause(part))
    return "".join(out)


def roman_hinglish_to_dual_script(text: str) -> str:
    """Convert common Roman-Hindi words to Devanagari while keeping English/tech terms intact.

    Zero-dependency, deterministic, ~1ms pre-processor for Qwen3-TTS:
    - Preserves original punctuation, whitespace, numbers, URLs, paths, emails,
      contractions/possessives, snake_case/kebab-case tokens, acronyms, and English/tech terms.
    - Leaves text that already contains Devanagari untouched (idempotent Dual-Script).
    - Keeps English homographs untouched in English prose and English collocations,
      converting them only inside Hindi-anchored clauses.
    """
    if not text or not text.strip():
        return text
    if _DEVANAGARI_RE.search(text):
        return normalize_speech_entities(text)

    out_parts: list[str] = []
    cursor = 0
    for match in _PROTECTED_SPAN_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            segment = normalize_speech_entities(text[cursor:start])
            out_parts.append(_convert_dual_script_plain_segment(segment))
        out_parts.append(match.group(0))
        cursor = end
    if cursor < len(text):
        segment = normalize_speech_entities(text[cursor:])
        out_parts.append(_convert_dual_script_plain_segment(segment))
    return "".join(out_parts)


def _estimate_max_tokens(text: str) -> int:
    """Estimate a safe proportional 12Hz codec token cap for Qwen3-TTS.

    Qwen3-TTS emits 12 codec frames/sec while natural speech runs ~10-15 chars/sec
    (~0.8-1.2 tokens/char). Scaling at 2.8 tokens/char clamped to [96, 480]
    (8s-40s) provides ~2.5x headroom so normal speech is never clipped while
    preventing runaway EOS-miss repetition loops (default 2048 tokens ≈ 170s).
    """
    return min(480, max(96, int(math.ceil(len((text or "").strip()) * 2.8))))


def _build_generate_kwargs(
    gen_fn: Any,
    *,
    text: str,
    lang_code: str,
    voice: Optional[str],
    instruct: str,
    ref_audio: Optional[str],
    ref_text: Optional[str],
    streaming_interval: float,
    temperature: Optional[float],
    top_p: Optional[float],
    repetition_penalty: Optional[float],
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Filter generation kwargs safely against `model.generate` signature."""
    resolved_max_tokens = (
        _estimate_max_tokens(text) if max_tokens is None else int(max_tokens)
    )
    candidates: dict[str, Any] = {
        "text": text,
        "lang_code": lang_code,
        "verbose": False,
        "stream": True,
        "streaming_interval": float(streaming_interval),
        "max_tokens": resolved_max_tokens,
    }
    if voice:
        candidates["voice"] = voice
    if instruct:
        candidates["instruct"] = instruct
    if ref_audio:
        candidates["ref_audio"] = ref_audio
    if ref_text:
        candidates["ref_text"] = ref_text
    if temperature is not None:
        candidates["temperature"] = float(temperature)
    if top_p is not None:
        candidates["top_p"] = float(top_p)
    if repetition_penalty is not None:
        candidates["repetition_penalty"] = float(repetition_penalty)

    try:
        sig = inspect.signature(gen_fn)
    except (TypeError, ValueError):
        return candidates

    params = sig.parameters
    keyword_params = {
        name
        for name, p in params.items()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    if "max_tokens" not in keyword_params and "max_new_tokens" in keyword_params:
        candidates.pop("max_tokens", None)
        candidates["max_new_tokens"] = resolved_max_tokens

    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return candidates
    return {k: v for k, v in candidates.items() if k in keyword_params}


def _safe_close_gen(gen: Any) -> None:
    if gen is not None and hasattr(gen, "close"):
        try:
            with suppress_library_stdio(logger=logger):
                gen.close()
        except Exception:
            pass


def _safe_reset_decoder_state(model: Any) -> None:
    if model is None:
        return
    try:
        tokenizer = getattr(model, "speech_tokenizer", None)
        decoder = getattr(tokenizer, "decoder", None) if tokenizer is not None else None
        reset_fn = getattr(decoder, "reset_streaming_state", None) if decoder is not None else None
        if callable(reset_fn):
            reset_fn()
    except Exception:
        pass


class Qwen3TTSEngine:
    """
    100% free, local Apple Silicon MLX Qwen3-TTS synthesizer via `mlx-audio`.

    Supports all three Qwen3-TTS model types automatically via `model.generate()`:
    - VoiceDesign (`1.7B-VoiceDesign-4bit`): describe the target voice in `instruct`.
    - CustomVoice (`0.6B/1.7B-CustomVoice-4bit`): pick a built-in `voice` + style `instruct`.
    - Base (`0.6B/1.7B-Base-4bit`): zero-shot voice cloning via `ref_audio` + `ref_text`.
    """

    supports_concurrent_prefetch: bool = False

    def __init__(
        self,
        model: str = DEFAULT_QWEN3_MODEL,
        voice: Optional[str] = None,
        instruct: str = DEFAULT_QWEN3_INSTRUCT,
        lang_code: str = "english",
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        *,
        idle_unload_seconds: float = 0.0,
        streaming_interval: float = DEFAULT_QWEN3_STREAMING_INTERVAL,
        dual_script_hinglish: bool = False,
        temperature: Optional[float] = DEFAULT_QWEN3_TEMPERATURE,
        top_p: Optional[float] = DEFAULT_QWEN3_TOP_P,
        repetition_penalty: Optional[float] = DEFAULT_QWEN3_REPETITION_PENALTY,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.model_name = model
        self.voice = voice
        self.instruct = instruct
        self.lang_code = lang_code
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self.idle_unload_seconds = max(0.0, float(idle_unload_seconds))
        self.streaming_interval = max(0.05, float(streaming_interval))
        self.dual_script_hinglish = bool(dual_script_hinglish)
        self.temperature = None if temperature is None else float(temperature)
        self.top_p = None if top_p is None else float(top_p)
        self.repetition_penalty = (
            None if repetition_penalty is None else float(repetition_penalty)
        )
        self._clock_fn = clock_fn or time.monotonic
        self._model = None
        self._last_used_at: float = 0.0
        self._active_stream_id: int = 0
        self._active_gen: Any = None
        self._active_owner_tid: Optional[int] = None
        self._lock = threading.Lock()
        self._stream_cond = threading.Condition(self._lock)

    def load(self) -> bool:
        """Load the MLX Qwen3-TTS model into unified memory (downloads once if missing)."""
        with self._lock:
            if self._model is not None:
                self._last_used_at = float(self._clock_fn())
                return True
            try:
                from mlx_audio.tts.utils import load_model

                configure_mlx_cache_limit(DEFAULT_MLX_CACHE_LIMIT_MB * 1024 * 1024)
                model_source = (
                    os.path.expanduser(self.model_name)
                    if isinstance(self.model_name, str) and self.model_name.startswith("~")
                    else self.model_name
                )
                logger.info("Loading Qwen3-TTS MLX model: %s", model_source)
                with suppress_library_stdio(logger=logger):
                    model = load_model(model_source)
                clear_mlx_cache()
            except Exception as exc:
                logger.warning("Qwen3-TTS MLX model failed to load %s: %s", self.model_name, exc)
                self._model = None
                return False
            if model is None:
                self._model = None
                return False
            self._model = model
            self._last_used_at = float(self._clock_fn())
            logger.info("Qwen3-TTS MLX model ready (sr=%s)", getattr(self._model, "sample_rate", 24000))
            return True

    def _unload_locked(self) -> bool:
        if self._model is None and self._active_gen is None:
            return False
        self._active_stream_id += 1
        if self._active_gen is not None:
            _safe_close_gen(self._active_gen)
            self._active_gen = None
        self._active_owner_tid = None
        self._stream_cond.notify_all()
        if self._model is None:
            return False
        _safe_reset_decoder_state(self._model)
        self._model = None
        gc.collect()
        clear_mlx_cache()
        logger.info("Unloaded Qwen3-TTS MLX model to reclaim RAM")
        return True

    def unload(self) -> bool:
        """Release Qwen3-TTS MLX weights and Metal cache buffers."""
        with self._lock:
            return self._unload_locked()

    def maybe_unload_if_idle(self, now: Optional[float] = None) -> bool:
        """Unload Qwen3-TTS MLX weights when unused longer than `idle_unload_seconds` (0 disables)."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if (
                self._model is None
                or self._active_gen is not None
                or self.idle_unload_seconds <= 0.0
                or self._last_used_at <= 0.0
            ):
                return False
            current = float(self._clock_fn()) if now is None else float(now)
            if (current - self._last_used_at) >= self.idle_unload_seconds:
                return self._unload_locked()
            return False
        finally:
            self._lock.release()

    def close(self) -> None:
        """Close Qwen3-TTS engine cleanly (idempotent)."""
        self.unload()

    def _stream_sentence_chunks(
        self,
        sentence: str,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield `(audio_f32, sample_rate)` chunk-by-chunk without holding `_lock` across `yield`."""
        if cancel_event is not None and cancel_event.is_set():
            return

        spoken = (
            roman_hinglish_to_dual_script(sentence)
            if self.dual_script_hinglish
            else sentence
        )

        my_tid = threading.get_ident()
        gen: Any = None
        my_id: int = 0
        sr: int = 24000
        started = False

        try:
            with self._lock:
                while (
                    self._active_gen is not None
                    and self._active_owner_tid != my_tid
                    and self._model is not None
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    self._stream_cond.wait(timeout=0.05)

                model = self._model
                if model is None or (cancel_event is not None and cancel_event.is_set()):
                    return
                sr = int(getattr(model, "sample_rate", 24000) or 24000)
                self._active_stream_id += 1
                my_id = self._active_stream_id
                if self._active_gen is not None and self._active_owner_tid == my_tid:
                    _safe_close_gen(self._active_gen)
                    self._active_gen = None
                    self._active_owner_tid = None
                _safe_reset_decoder_state(model)

                kwargs = _build_generate_kwargs(
                    model.generate,
                    text=spoken,
                    lang_code=self.lang_code or "auto",
                    voice=self.voice,
                    instruct=self.instruct,
                    ref_audio=self.ref_audio,
                    ref_text=self.ref_text,
                    streaming_interval=self.streaming_interval,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    repetition_penalty=self.repetition_penalty,
                    max_tokens=_estimate_max_tokens(spoken),
                )
                started = True
                with suppress_library_stdio(logger=logger):
                    gen = iter(model.generate(**kwargs))
                self._active_gen = gen
                self._active_owner_tid = my_tid

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    break

                with self._lock:
                    if (
                        self._active_stream_id != my_id
                        or self._model is None
                        or (cancel_event is not None and cancel_event.is_set())
                    ):
                        break
                    try:
                        with suppress_library_stdio(logger=logger):
                            result = next(gen)
                    except StopIteration:
                        break
                    if getattr(result, "sample_rate", None):
                        sr = int(result.sample_rate)
                    audio = np.asarray(result.audio, dtype=np.float32).reshape(-1)

                if audio.size > 0:
                    yield audio, sr
                    if cancel_event is not None and cancel_event.is_set():
                        break
        finally:
            if started:
                with self._lock:
                    _safe_close_gen(gen)
                    if self._active_stream_id == my_id and self._model is not None:
                        _safe_reset_decoder_state(self._model)
                    if self._active_gen is gen:
                        self._active_gen = None
                        self._active_owner_tid = None
                        self._stream_cond.notify_all()
                    self._last_used_at = float(self._clock_fn())
                    clear_mlx_cache()

    def synthesize_stream(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield `(audio_f32, sample_rate)` progressively per audio chunk with instant barge-in cancel."""
        _ = (rate, pitch)
        if cancel_event is not None and cancel_event.is_set():
            return

        cleaned = (text or "").strip()
        if not cleaned:
            return

        if self._model is None:
            if self.load() is False or self._model is None:
                raise RuntimeError("Qwen3-TTS not loaded. Call load() first.")

        sentences = split_sentences(cleaned, max_chars=220) or [cleaned]
        for sentence in sentences:
            if cancel_event is not None and cancel_event.is_set():
                return
            yield from self._stream_sentence_chunks(
                sentence,
                cancel_event=cancel_event,
            )

    def synthesize(
        self,
        text: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        rate: Optional[str | float] = None,
        pitch: Optional[str] = None,
    ) -> tuple[np.ndarray, int]:
        """
        Synthesize speech audio locally on Apple Silicon Metal.

        Returns:
            (audio_samples_float32, sample_rate)
        """
        sr = int(getattr(self._model, "sample_rate", 24000))
        cleaned = (text or "").strip()
        if not cleaned or (cancel_event is not None and cancel_event.is_set()):
            return np.zeros(0, dtype=np.float32), sr

        if self._model is None:
            if self.load() is False or self._model is None:
                raise RuntimeError("Qwen3-TTS not loaded. Call load() first.")
            sr = int(getattr(self._model, "sample_rate", 24000))

        chunks: list[np.ndarray] = []
        for audio, chunk_sr in self.synthesize_stream(
            cleaned,
            cancel_event=cancel_event,
            rate=rate,
            pitch=pitch,
        ):
            sr = chunk_sr
            if audio.size > 0:
                chunks.append(audio)

        if not chunks:
            return np.zeros(0, dtype=np.float32), sr
        if len(chunks) == 1:
            return chunks[0].astype(np.float32, copy=False), sr
        return np.concatenate(chunks).astype(np.float32), sr

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def sample_rate(self) -> int:
        return int(getattr(self._model, "sample_rate", 24000) or 24000)
