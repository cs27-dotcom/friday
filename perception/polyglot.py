"""
FRIDAY Polyglot Engine — भारतीय बहुभाषी इंजन
====================================================
Central भाषा प्रबंधन module जो सब कुछ एक जगह रखता है:
  - detect_language(text): input की भाषा पहचाने
  - translate(text, target): भारतीय भाषाओं में अनुवाद
  - SUPPORTED_LANGS: हर भाषा का code + native name + TTS voice
  - session_language cache: user जिस भाषा में बोले, FRIDAY उसी में जवाब दे

Strategy: auto-detect + mirror — user Tamil में बोलेगा तो FRIDAY Tamil में जवाब देगा।
Default Hinglish रहेगा (backwards compatible), पर किसी भी भाषा में switch हो सकता है।
"""

from __future__ import annotations

import os
import logging
import re
import threading
from typing import Optional

logger = logging.getLogger("FRIDAY.Polyglot")

# ─── API key (lazy loaded from env) ─────────────────────────────────────
_SARVAM_KEY = ""
def _load_key():
    global _SARVAM_KEY
    if not _SARVAM_KEY:
        _SARVAM_KEY = os.getenv("SARVAM_API_KEY", "")
    return _SARVAM_KEY

# ─── Supported Languages ────────────────────────────────────────────────
# Sarvam-supported भारतीय भाषाएँ + native name + default TTS speaker (bulbul:v2/v3)
# language_code: Sarvam code; name: display; native: उस भाषा में नाम; speaker: default voice
SUPPORTED_LANGS: dict[str, dict] = {
    "hi-IN": {"name": "Hindi",     "native": "हिन्दी",      "speaker": "manisha"},
    "en-IN": {"name": "English",   "native": "English",    "speaker": "abhilash"},
    "ta-IN": {"name": "Tamil",     "native": "தமிழ்",       "speaker": "anushka"},
    "te-IN": {"name": "Telugu",    "native": "తెలుగు",      "speaker": "anushka"},
    "kn-IN": {"name": "Kannada",   "native": "ಕನ್ನಡ",       "speaker": "anushka"},
    "ml-IN": {"name": "Malayalam", "native": "മലയാളം",     "speaker": "anushka"},
    "mr-IN": {"name": "Marathi",   "native": "मराठी",      "speaker": "anushka"},
    "bn-IN": {"name": "Bengali",   "native": "বাংলা",       "speaker": "anushka"},
    "gu-IN": {"name": "Gujarati",  "native": "ગુજરાતી",     "speaker": "anushka"},
    "pa-IN": {"name": "Punjabi",   "native": "ਪੰਜਾਬੀ",      "speaker": "anushka"},
    "od-IN": {"name": "Odia",      "native": "ଓଡ଼ିଆ",       "speaker": "anushka"},
    "ur-IN": {"name": "Urdu",      "native": "اردو",       "speaker": "anushka"},
    "as-IN": {"name": "Assamese",  "native": "অসমীয়া",    "speaker": "anushka"},
    "ne-IN": {"name": "Nepali",    "native": "नेपाली",     "speaker": "anushka"},
    "sa-IN": {"name": "Sanskrit",  "native": "संस्कृतम्",   "speaker": "anushka"},
}

# Edge-TTS voice IDs per language (fallback layer). hi → Swara, others → first available.
EDGE_VOICES: dict[str, str] = {
    "hi-IN": "hi-IN-SwaraNeural",
    "en-IN": "en-IN-NeerjaNeural",
    "ta-IN": "ta-IN-PallaviNeural",
    "te-IN": "te-IN-ShrutiNeural",
    "kn-IN": "kn-IN-SapnaNeural",
    "ml-IN": "ml-IN-SobhanaNeural",
    "mr-IN": "mr-IN-AarohiNeural",
    "bn-IN": "bn-IN-TanishaaNeural",
    "gu-IN": "gu-IN-DhwaniNeural",
    "pa-IN": "pa-IN-NeerjaNeural",
    "ur-IN": "ur-IN-GulNeural",
}

# ElevenLabs handles all these via multilingual_v2 model (one voice covers all).
# For non-Hinglish Indian languages, Sarvam gives better native accent.

# ─── Hinglish detection (Latin-script Hindi — special case) ─────────────
# Hinglish = Roman letters but Hindi vocabulary/structure. Detect via keywords.
_HINGLISH_HINTS = re.compile(
    r"\b(kya|hai|ho|karo|kholo|bhejo|chalao|band|batao|kaise|kaun|kahan|"
    r"nahi|haan|theek|accha|bahut|thoda|zyada|matlab|abhi|kal|aaj|"
    r"phir|jab|tab|kyunki|agar|toh|bhi|sirf|sab|ek|do|teen|nahi)\b",
    re.IGNORECASE,
)

# Unicode script ranges for fast offline language guess (fallback when no API)
_SCRIPT_RANGES = {
    "Deva":  (0x0900, 0x097F),   # Hindi, Marathi, Sanskrit, Nepali
    "Beng":  (0x0980, 0x09FF),   # Bengali, Assamese
    "Guru":  (0x0A00, 0x0A7F),   # Punjabi
    "Gujr":  (0x0A80, 0x0AFF),   # Gujarati
    "Taml":  (0x0B80, 0x0BFF),   # Tamil
    "Telu":  (0x0C00, 0x0C7F),   # Telugu
    "Knda":  (0x0C80, 0x0CFF),   # Kannada
    "Mlym":  (0x0D00, 0x0D7F),   # Malayalam
    "Orya":  (0x0B00, 0x0B7F),   # Odia
    "Arab":  (0x0600, 0x06FF),   # Urdu/Arabic
}

_SCRIPT_TO_LANG = {
    "Deva": "hi-IN", "Beng": "bn-IN", "Guru": "pa-IN", "Gujr": "gu-IN",
    "Taml": "ta-IN", "Telu": "te-IN", "Knda": "kn-IN", "Mlym": "ml-IN",
    "Orya": "od-IN", "Arab": "ur-IN",
}


def _guess_script(text: str) -> Optional[str]:
    """Offline: dominant Indic script in text, or None if mostly Latin."""
    counts = {name: 0 for name in _SCRIPT_RANGES}
    latin = 0
    for ch in text:
        cp = ord(ch)
        matched = False
        for name, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[name] += 1
                matched = True
                break
        if not matched and ch.isalpha():
            latin += 1
    indic_total = sum(counts.values())
    if indic_total == 0:
        return None  # pure Latin
    dominant = max(counts, key=counts.get)
    return dominant if counts[dominant] > 0 else None


# ─── Session Language (thread-safe cache) ───────────────────────────────
# User जिस भाषा में बात करे, वह session भर याद रहेगी ताकि हर बार detection API न बुलाना पड़े।

class _SessionLanguage:
    """Thread-safe session language state."""
    def __init__(self):
        self._lang = "hi-IN"  # default Hinglish (backwards compatible)
        self._lock = threading.Lock()

    def get(self) -> str:
        with self._lock:
            return self._lang

    def set(self, lang: str):
        if lang in SUPPORTED_LANGS or lang == "hinglish":
            with self._lock:
                self._lang = lang
            logger.info("Session language set → %s", lang)

    def reset(self):
        with self._lock:
            self._lang = "hi-IN"


session = _SessionLanguage()


# ─── Language Detection ─────────────────────────────────────────────────

def detect_language(text: str, use_api: bool = True) -> str:
    """
    Input text की भाषा पहचाने। Returns language_code (hi-IN, ta-IN, ...)
    या 'hinglish' (Latin-script Hindi).

    Strategy:
      1. Offline script-based guess (instant, free)
      2. Hinglish keyword check (Latin but Hindi words)
      3. Sarvam API for ambiguous cases (when use_api=True)
    """
    if not text or not text.strip():
        return session.get()

    # 1. Offline script detection
    script = _guess_script(text)
    if script:
        lang = _SCRIPT_TO_LANG.get(script)
        if lang:
            return lang

    # 2. Hinglish detection (Latin + Hindi keywords)
    if _HINGLISH_HINTS.search(text):
        return "hinglish"

    # 3. Pure English check (common English words, no Hindi)
    #    — treat as Hinglish default since FRIDAY is India-focused
    #    (unless user explicitly wants English)

    # 4. Sarvam API for ambiguous Latin text
    if use_api and _load_key():
        try:
            from sarvamai import SarvamAI
            client = SarvamAI(api_subscription_key=_SARVAM_KEY)
            r = client.text.identify_language(input=text[:500])
            code = getattr(r, "language_code", None)
            if code:
                # Sarvam returns Latin-script Hindi as hi-IN with script=Latn
                script_code = getattr(r, "script_code", "")
                if code == "hi-IN" and script_code == "Latn":
                    return "hinglish"
                return code
        except Exception as e:
            logger.debug("Sarvam language detection failed: %s", e)

    # Fallback: current session language
    return session.get()


def detect_and_cache(text: str) -> str:
    """Detect language और session में cache कर दे। Returns the detected lang."""
    lang = detect_language(text)
    session.set(lang)
    return lang


# ─── Translation ────────────────────────────────────────────────────────

def translate(text: str, target_lang: str, source_lang: str = "auto") -> Optional[str]:
    """
    Sarvam mayura:v1 से अनुवाद। 23 भारतीय भाषाएँ supported।
    Returns translated text, या None पर failure (caller original use करे)।
    """
    if not text or not text.strip():
        return text
    if target_lang not in SUPPORTED_LANGS:
        return text  # no-op for unsupported langs
    if not _load_key():
        return None

    # Hinglish → treat source as auto (Sarvam detects)
    if source_lang == "hinglish":
        source_lang = "auto"

    try:
        from sarvamai import SarvamAI
        client = SarvamAI(api_subscription_key=_SARVAM_KEY)
        r = client.text.translate(
            input=text[:1000],
            source_language_code=source_lang,
            target_language_code=target_lang,
            speaker_gender="Female",
            mode="code-mixed",       # handles Hinglish/codemix naturally
            model="mayura:v1",
        )
        result = getattr(r, "translated_text", None)
        if result:
            logger.info("Translate %s→%s: '%s' → '%s'",
                        source_lang, target_lang, text[:30], result[:30])
        return result
    except Exception as e:
        logger.warning("Translation failed (%s→%s): %s", source_lang, target_lang, e)
        return None


# ─── Prompt Language Instruction ────────────────────────────────────────
# System prompts में inject होने वाला भाषा instruction।
# Hinglish default, पर किसी भी भाषा के लिए native instruction दे सकता है।

_LANG_INSTRUCTIONS = {
    "hinglish": (
        "Respond in Hinglish (Hindi + English mix, Roman script). "
        "Examples: 'Kya help chahiye?', 'Chrome khol raha hoon boss', "
        "'Ho gaya, master!'. Keep it natural and conversational."
    ),
    "hi-IN": "हिंदी में जवाब दें। सरल, स्पष्ट और विनम्र भाषा में बात करें।",
    "en-IN": "Respond in clear Indian English. Be concise and warm.",
    "ta-IN": "தமிழில் பதிலளிக்கவும். எளிமையான, தெளிவான மொழியில் பேசவும்.",
    "te-IN": "తెలుగులో సమాధానం ఇవ్వండి. సరళమైన, స్పష్టమైన భాషలో మాట్లాడండి.",
    "kn-IN": "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ. ಸರಳ, ಸ್ಪಷ್ಟ ಭಾಷೆಯಲ್ಲಿ ಮಾತನಾಡಿ.",
    "ml-IN": "മലയാളത്തിൽ മറുപടി നൽകുക. ലളിതമായ, വ്യക്തമായ ഭാഷയിൽ സംസാരിക്കുക.",
    "mr-IN": "मराठीत उत्तर द्या. सोप्या, स्पष्ट भाषेत बोला.",
    "bn-IN": "বাংলায় উত্তর দিন। সহজ, পরিষ্কার ভাষায় কথা বলুন।",
    "gu-IN": "ગુજરાતીમાં જવાબ આપો. સરળ, સ્પષ્ટ ભાષામાં વાત કરો.",
    "pa-IN": "ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦਿਓ. ਸਧਾਰਨ, ਸਪਸ਼ਟ ਭਾਸ਼ਾ ਵਿੱਚ ਗੱਲ ਕਰੋ.",
    "od-IN": "ଓଡ଼ିଆରେ ଉତ୍ତର ଦିଅନ୍ତୁ. ସରଳ, ସ୍ପଷ୍ଟ ଭାଷାରେ କଥା ହୁଅନ୍ତୁ.",
    "ur-IN": "اردو میں جواب دیں۔ آسان، واضح زبان میں بات کریں۔",
    "sa-IN": "संस्कृतभाषया उत्तरं ददातु।",
}


def get_language_instruction(lang: str | None = None) -> str:
    """System prompt में inject होने वाला भाषा instruction।
    lang=None हो तो current session language use करता है।"""
    if lang is None:
        lang = session.get()
    return _LANG_INSTRUCTIONS.get(lang, _LANG_INSTRUCTIONS["hinglish"])


def get_response_language() -> str:
    """वर्तमान session language लौटाए (TTS के लिए)। hinglish → hi-IN mapping के साथ।"""
    lang = session.get()
    if lang == "hinglish":
        return "hi-IN"
    return lang


def get_tts_speaker(lang: str | None = None) -> str:
    """किसी भाषा के लिए default Sarvam TTS speaker।"""
    if lang is None:
        lang = get_response_language()
    info = SUPPORTED_LANGS.get(lang)
    return info["speaker"] if info else "anushka"


def get_edge_voice(lang: str | None = None) -> str:
    """Edge-TTS fallback voice ID किसी भाषा के लिए।"""
    if lang is None:
        lang = get_response_language()
    return EDGE_VOICES.get(lang, "hi-IN-SwaraNeural")


# ─── Greetings per language ─────────────────────────────────────────────
# Boot greeting और exit messages हर भाषा में।

GREETINGS = {
    "hinglish": "Namaste Master Ayush. FRIDAY online. Sab systems ready. Aapka command boliye.",
    "hi-IN":    "नमस्ते मास्टर आयुष। फ्राइडे ऑनलाइन है। सभी सिस्टम तैयार हैं। आपका कमांड बोलिए।",
    "en-IN":    "Hello Master Ayush. FRIDAY online. All systems ready. Your command, please.",
    "ta-IN":    "வணக்கம் மாஸ்டர் அயூஷ். ஃப்ரைடே ஆன்லைன். அனைத்தும் தயார். உங்கள் கட்டளையைச் சொல்லுங்கள்.",
    "te-IN":    "నమస్తే మాస్టర్ ఆయుష్. ఫ్రైడే ఆన్‌లైన్. అన్నీ సిద్ధం. మీ ఆదేశం చెప్పండి.",
    "kn-IN":    "ನಮಸ್ಕಾರ ಮಾಸ್ಟರ್ ಆಯುಷ್. ಫ್ರೈಡೇ ಆನ್‌ಲೈನ್. ಎಲ್ಲವೂ ಸಿದ್ಧ. ನಿಮ್ಮ ಆಜ್ಞೆ ಹೇಳಿ.",
    "ml-IN":    "നമസ്കാരം മാസ്റ്റർ അയൂഷ്. ഫ്രൈഡേ ഓൺലൈൻ. എല്ലാം തയ്യാർ. നിങ്ങളുടെ കമാൻഡ് പറയൂ.",
    "mr-IN":    "नमस्कार मास्टर आयुष. फ्रायडे ऑनलाइन. सगळं तयार आहे. तुमची आज्ञा सांगा.",
    "bn-IN":    "নমস্কার মাস্টার আয়ুষ। ফ্রাইডে অনলাইন। সব প্রস্তুত। আপনার কমান্ড বলুন।",
    "gu-IN":    "નમસ્તે માસ્ટર આયુશ. ફ્રાઇડે ઑનલાઇન. બધું તૈયાર છે. તમારો આદેશ કહો.",
    "pa-IN":    "ਨਮਸਤੇ ਮਾਸਟਰ ਆਯੁਸ਼. ਫਰਾਈਡੇ ਆਨਲਾਈਨ. ਸਭ ਤਿਆਰ ਹੈ. ਤੁਹਾਡਾ ਹੁਕਮ ਦੱਸੋ.",
    "od-IN":    "ନମସ୍କାର ମାଷ୍ଟର ଆୟୁଷ୍. ଫ୍ରାଇଡେ ଅନଲାଇନ୍. ସବୁ ପ୍ରସ୍ତୁତ. ଆପଣଙ୍କ ନିର୍ଦ୍ଦେଶ କୁହନ୍ତୁ.",
    "ur-IN":    "نماتے ماسٹر آیوش۔ فرائیڈے آن لائن۔ سب تیار ہے۔ اپنا حکم بتائیں۔",
    "sa-IN":    "नमस्ते श्रीयमान् आयुष। फ्राइडे सम्प्रकृतिः। सर्वं सिद्धम्। आज्ञां वदतु।",
}

GOODBYES = {
    "hinglish": "Alvida master! Phir milte hain.",
    "hi-IN":    "अलविदा मास्टर! फिर मिलेंगे।",
    "en-IN":    "Goodbye master! See you again.",
    "ta-IN":    "பிரியாவிடை மாஸ்டர்! மீண்டும் சந்திப்போம்.",
    "te-IN":    "వీడ్కోలు మాస్టర్! మళ్లీ కలుద్దాం.",
    "mr-IN":    "अलविदा मास्टर! पुन्हा भेटूया.",
    "bn-IN":    "বিদায় মাস্টার! আবার দেখা হবে।",
    "gu-IN":    "આવજો માસ્ટર! ફરી મળીશું.",
    "pa-IN":    "ਅਲਵਿਦਾ ਮਾਸਟਰ! ਮੁੜ ਮਿਲਾਂਗੇ।",
}


def get_greeting(lang: str | None = None) -> str:
    if lang is None:
        lang = session.get()
    return GREETINGS.get(lang, GREETINGS["hinglish"])


def get_goodbye(lang: str | None = None) -> str:
    if lang is None:
        lang = session.get()
    return GOODBYES.get(lang, GOODBYES["hinglish"])


# ─── Convenience: full polyglot response prep ───────────────────────────

def prepare_for_response(user_text: str) -> str:
    """
    User input के लिए भाषा detect करके session cache करे।
    Voice pipeline इसे listen() के बाद, process से पहले बुलाएगा।
    Returns detected language code।
    """
    return detect_and_cache(user_text)
