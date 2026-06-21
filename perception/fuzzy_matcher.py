import re
import logging
from typing import Callable

logger = logging.getLogger("FRIDAY.Perception.Fuzzy")

# ── Common misspellings / STT errors for command keywords ──
KNOWN_ALIASES = {
    "chrome": ["chrome", "crone", "crome", "crhome", "kroam", "chroam", "chrm",
               "क्रोम", "क्रोमे"],
    "notepad": ["notepad", "note pad", "notepd", "nootpad", "नोटपैड"],
    "calculator": ["calculator", "calc", "calclator", "kalkulator",
                   "कैलकुलेटर", "कैल्क"],
    "explorer": ["explorer", "file manager", "filemanager", "files", "my computer",
                 "एक्सप्लोरर", "फाइल मैनेजर"],
    "terminal": ["terminal", "cmd", "command prompt", "commandprompt",
                 "टर्मिनल", "कमांड प्रॉम्प्ट"],
    "whatsapp": ["whatsapp", "whats app", "watsapp", "watzapp", "wats up", "what sapp",
                 "व्हाट्सएप", "व्हाट्सअप", "वाट्सएप"],
    "youtube": ["youtube", "you tube", "yutub", "utub", "yo tube",
                "यूट्यूब", "युटुब"],
    "vscode": ["vscode", "vs code", "code", "visual studio", "visualstudio",
               "वीएस कोड"],
    "slack": ["slack", "slak", "slck", "lack"],
    "gmail": ["gmail", "jmail", "google mail", "gmai"],
    "google": ["google", "goggle", "gugul", "gogal", "googl",
               "गूगल", "गूगोल"],
    "outlook": ["outlook", "out lock", "look"],
    "spotify": ["spotify", "spotifi", "spotfy", "spoteefy",
                "स्पॉटिफाई"],
    "telegram": ["telegram", "tele gram", "teligram", "talegram",
                 "टेलीग्राम"],
    "calendar": ["calendar", "calender", "calandar", "kelendar",
                 "कैलेंडर", "कैलंडर"],
    "screenshot": ["screenshot", "screen shot", "screen short", "screen cap", "capture",
                   "स्क्रीनशॉट", "स्क्रीन शॉट", "स्क्रिनशॉट"],
    "message": ["message", "masage", "massage", "mesage", "mesaj",
                "मैसेज", "मेसेज", "संदेश"],
    "search": ["search", "serch", "surch", "sarch", "saarch",
               "सर्च", "सरच", "खोज"],
    "email": ["email", "e mail", "imel", "emal", "meil",
              "ईमेल", "ई मेल", "मेल"],
    "browser": ["browser", "browzer", "brawser", "internet",
                "ब्राउज़र", "ब्राउजर"],
    "settings": ["settings", "setting", "setings", "setngs",
                 "सेटिंग्स", "सेटिंग"],
    "download": ["download", "downlode", "downlod", "dwnload",
                 "डाउनलोड"],
    "photos": ["photos", "photo", "fotos", "pictures", "images",
               "फोटो", "फ़ोटो", "तस्वीरें"],
    "music": ["music", "musik", "muzik", "mausik", "song",
              "म्यूजिक", "संगीत", "गाना", "gaana", "gana", "gaan"],
    "help": ["help", "halp", "hlp", "hepl",
             "मदद", "सहायता"],
    "close": ["close", "cloze", "klose", "clos",
              "बंद", "क्लोज"],
    "open": ["open", "opn", "opln", "opne",
             "खोलो", "खोले"],
    "volume": ["volume", "volum", "vol", "वॉल्यूम", "आवाज़", "आवाज"],
    "weather": ["weather", "weat her", "मौसम", "वेदर"],
    "time": ["time", "टाइम", "समय", "समे"],
    "today": ["today", "आज", "टुडे"],
    "tomorrow": ["tomorrow", "कल", "टुमॉरो"],
    "yesterday": ["yesterday", "कल", "यस्टडे"],
    "morning": ["morning", "सुबह", "मॉर्निंग"],
    "evening": ["evening", "शाम", "ईवनिंग"],
    "night": ["night", "रात", "नाइट"],
    "screen": ["screen", "स्क्रीन", "स्क्रिन"],
    "window": ["window", "विंडो", "विन्डो"],
    "folder": ["folder", "फोल्डर", "फ़ोल्डर", "डायरेक्टरी"],
    "file": ["file", "फाइल", "फ़ाइल"],
    "keyboard": ["keyboard", "कीबोर्ड", "की-बोर्ड"],
    "mouse": ["mouse", "माउस"],
    "printer": ["printer", "प्रिंटर", "print"],
    "camera": ["camera", "कैमरा", "cam"],
    "battery": ["battery", "बैटरी", "बटरी", "बैट्री"],
    "wifi": ["wifi", "वाईफाई", "वायफाय", "wi-fi"],
    "bluetooth": ["bluetooth", "ब्लूटूथ", "ब्लुटूथ"],
}

# ── Action verbs for intent classification ──
ACTION_VERBS = {
    "open": ["open", "opn", "launch", "start", "run", "execute",
             "khole", "kholo", "khol", "kholna", "kholta", "kholte",
             "kholo", "kholiye", "kholdo", "kholke"],
    "close": ["close", "cloze", "exit", "quit", "band", "bandh",
              "hatao", "hata", "nikal", "nikalo", "nikalna",
              "hatana", "hatado", "mitao"],
    "search": ["search", "serch", "google", "find", "look up",
               "dhundo", "dhundho", "dhundhe", "khojo", "talash",
               "dhoondh", "dhundhna", "search karo", "google karo"],
    "send": ["send", "message", "whatsapp", "email", "bhejo",
             "bhej", "bhejna", "bhejdo", "bhejde", "bhejo na",
             "paat", "patha do", "pathao"],
    "play": ["play", "start", "chaliao", "bajao",
             "chalao", "chalu", "shuru", "play karo", "bajado",
             "chala do", "bajao na", "chalu karo", "bajo", "play kare"],
    "create": ["create", "make", "new", "add", "banao",
               "bana", "banaao", "banaye", "likho", "likh",
               "banado", "banalo", "taiyar", "prepare", "design"],
    "delete": ["delete", "remove", "erase", "hatao",
               "mitao", "kat", "kato", "delete karo", "remove karo",
               "hata do", "nikal do"],
    "check": ["check", "show", "status", "read", "dekho",
              "dekhe", "dikha", "batana", "batao", "dikhao",
              "dekhte", "dekhenge", "check karo", "pata karo",
              "maloom karo", "sunao", "padho"],
    "take": ["take", "lo", "le", "lelo", "kheecho", "khiche",
             "kheench", "len", "capture", "record"],
    "increase": ["increase", "badhao", "barhao", "badha", "up",
                 "up karo", "zyada karo", "tez karo", "speed up"],
    "decrease": ["decrease", "ghatao", "ghata", "kam karo",
                 "down karo", "slow karo", "dheema karo"],
    "stop": ["stop", "rok", "roko", "band karo", "ruko", "ruk",
             "stop karo", "halt", "pause", "thamo"],
    "wait": ["wait", "ruk", "ruko", "tharo", "zara ruko",
             "wait karo", "ek minute", "ek second"],
    "greeting": ["namaste", "namaskar", "hello", "hi", "hey",
                 "namaste", "pranam", "good morning", "good afternoon",
                 "good evening", "good night", "suprabhat"],
    "thank": ["thanks", "thankyou", "thank you", "shukriya",
              "dhanyavaad", "thnx", "ty"],
}

# ── Hinglish stop words to strip ──
STOP_WORDS = [
    "karo", "kar", "kare", "karke", "karna", "karta",
    "hai", "hain", "ho", "hu", "the", "thi", "tha",
    "mein", "ko", "ka", "ke", "ki", "se", "par", "pe",
    "aur", "ya", "or", "please", "pls", "can", "could",
    "would", "should", "will", "shall", "may", "might",
    "please", "please", "kindly", "please",
    "aap", "tum", "tu", "main", "hum", "mujhe", "tumhe",
    "yeh", "ye", "woh", "vo", "jo", "us", "iss",
    "for", "the", "a", "an", "to", "in", "of", "at", "by",
    "with", "from", "and", "but", "or", "so", "if", "then",
]

# ── Constrained Intent Decoding Map ──
# Maps noisy STT output → canonical intent name using fuzzy matching.
# When confidence >= 80%, raw transcript is replaced with clean intent code.
INTENT_MAP = {
    "whatsapp": ["whatsapp kholo", "whats app open karo", "msg bhejo",
                 "message bhejo", "watsapp kholo", "whatsapp send"],
    "browser": ["chrome chalao", "google kholo", "search karo",
                "browser kholo", "internet kholo"],
    "system": ["kya hal hai", "battery check karo", "system status",
               "kaise ho", "sab theek hai"],
    "calculator": ["calculator kholo", "calc kholo", "kalkulator",
                   "calculator chalao"],
    "notepad": ["notepad kholo", "note pad kholo", "notepad chalao"],
    "youtube": ["youtube kholo", "you tube chalao", "yutub kholo"],
    "music": ["gaana bajao", "music bajao", "gaana chalao",
              "song play karo", "music play karo"],
    "time": ["kya time hua", "time batao", "samay kya hai"],
    "date": ["aaj kaunsa din", "aaj ki tarikh", "kya date hai"],
    "email": ["email kholo", "gmail kholo", "mail check karo"],
    "weather": ["mausam kaisa hai", "weather batao", "aaj mausam"],
    "close": ["band karo", "close karo", "window band karo"],
    "stop": ["roko", "rok do", "band kar do", "ruko"],
    "vscode": ["vscode kholo", "vs code chalao", "code kholo"],
    "settings": ["settings kholo", "setting kholo", "setings kholo"],
}

_rapidfuzz_available = False
try:
    import rapidfuzz
    _rapidfuzz_available = True
except ImportError:
    pass


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_stop_words(text: str) -> str:
    words = text.split()
    words = [w for w in words if w not in STOP_WORDS]
    return " ".join(words)


def extract_core_command(text: str) -> str:
    text = normalize_text(text)
    text = strip_stop_words(text)
    return text


def exact_match(text: str, targets: list[str]) -> str | None:
    text_norm = normalize_text(text)
    for target in targets:
        if target in text_norm:
            return target
    return None


def fuzzy_match(text: str, targets: list[str], threshold: float = 0.65) -> str | None:
    if not _rapidfuzz_available:
        return None
    text_norm = normalize_text(text)
    best_score = 0.0
    best_target = None
    for target in targets:
        score = rapidfuzz.fuzz.token_sort_ratio(text_norm, target) / 100.0
        if score > best_score:
            best_score = score
            best_target = target
    return best_target if best_score >= threshold else None


def phonetic_match(text: str, targets: list[str]) -> str | None:
    text_lower = text.lower().strip()
    text_words = text_lower.split()
    for target in targets:
        target_lower = target.lower()
        for word in text_words:
            if _simple_phonetic_similar(word, target_lower):
                return target
        if target_lower in text_lower:
            return target
    return None


def _simple_phonetic_similar(a: str, b: str) -> bool:
    a = a.lower().strip()
    b = b.lower().strip()
    if a == b:
        return True
    if len(a) < 2 or len(b) < 2:
        return False
    a_sub = _substitute_phonetic(a)
    b_sub = _substitute_phonetic(b)
    return a_sub == b_sub


def _substitute_phonetic(word: str) -> str:
    subs = {
        "k": "c", "c": "k",
        "ph": "f", "f": "ph",
        "w": "v", "v": "w",
        "z": "s", "s": "z",
        "j": "g", "g": "j",
        "t": "d", "d": "t",
        "b": "p", "p": "b",
        "sh": "s", "ch": "c",
        "aa": "a", "ee": "i", "oo": "u",
    }
    result = word
    for old, new in subs.items():
        result = result.replace(old, new)
    return result


def match_alias(text: str) -> tuple[str, str] | None:
    text_norm = normalize_text(text)
    text_words = text_norm.split()
    best_canonical = None
    best_alias = None
    best_score = 0.0
    for canonical, aliases in KNOWN_ALIASES.items():
        for alias in aliases:
            alias_words = alias.split()
            if len(alias_words) <= 2:
                for word in text_words:
                    score = _word_similarity(word, alias)
                    if score > best_score:
                        best_score = score
                        best_canonical = canonical
                        best_alias = alias
            alias_in_text = alias in text_norm
            if alias_in_text:
                return (canonical, alias)
    if best_score >= 0.7:
        return (best_canonical, best_alias)
    return None


def _word_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not _rapidfuzz_available:
        return 0.0
    return rapidfuzz.fuzz.ratio(a, b) / 100.0


def classify_action(text: str) -> str | None:
    text_norm = normalize_text(text)
    for action, verbs in ACTION_VERBS.items():
        for verb in verbs:
            if verb in text_norm:
                return action
            if _rapidfuzz_available:
                for word in text_norm.split():
                    score = rapidfuzz.fuzz.ratio(word, verb) / 100.0
                    if score >= 0.75:
                        return action
    return None


def match_command(text: str) -> dict:
    result = {
        "command": None,
        "action": None,
        "target": None,
        "confidence": 0.0,
        "method": None,
    }
    text_norm = normalize_text(text)
    if not text_norm:
        return result

    # Skip short/generic queries that are not commands
    _non_command_keywords = ["time", "date", "today", "day", "hello", "hi", "hey",
                              "thanks", "thank", "bye", "goodbye", "good", "morning",
                              "evening", "night", "how", "what", "who", "where", "why"]
    text_words = set(text_norm.split())
    if text_words & set(_non_command_keywords):
        # Check if it's purely a non-command
        command_keywords_found = any(v in text_norm for verbs in ACTION_VERBS.values() for v in verbs)
        if not command_keywords_found:
            return result

    action = classify_action(text_norm)
    if action:
        result["action"] = action
        result["confidence"] = 0.6
        result["method"] = "action_classify"

    alias_match = match_alias(text_norm)
    if alias_match:
        canonical, matched_alias = alias_match
        result["target"] = canonical
        result["confidence"] = max(result["confidence"], 0.8)
        result["method"] = "alias_match"
        result["command"] = f"{result.get('action', 'open')}_{canonical}"

    if _rapidfuzz_available:
        for canonical, aliases in KNOWN_ALIASES.items():
            for alias in aliases:
                score = rapidfuzz.fuzz.partial_ratio(text_norm, alias) / 100.0
                if score > 0.85 and score > result["confidence"]:
                    # Skip partial matches on very short aliases (false positives)
                    if len(alias) < 3:
                        continue
                    result["target"] = canonical
                    result["confidence"] = score
                    result["method"] = "fuzzy_partial"
                    result["command"] = f"{result.get('action', 'open')}_{canonical}"

    logger.info("FuzzyMatch: text=%s → action=%s target=%s conf=%.2f method=%s",
                text[:30], result["action"], result["target"], result["confidence"], result["method"])
    return result


def match_intent(text: str) -> str:
    """
    Constrained Intent Decoding:
    Maps noisy STT output to clean canonical intent name using INTENT_MAP.
    Uses token_sort_ratio fuzzy matching. If confidence >= 80%, returns the
    intent name (e.g. "whatsapp", "browser"). Otherwise returns original text.
    This eliminates model hallucination — output is always a pre-defined intent.
    """
    text_norm = normalize_text(text)
    if not text_norm:
        return text

    best_intent = None
    best_score = 0.0

    for intent, phrases in INTENT_MAP.items():
        for phrase in phrases:
            if _rapidfuzz_available:
                phrase_norm = normalize_text(phrase)
                score = rapidfuzz.fuzz.token_sort_ratio(text_norm, phrase_norm) / 100.0
                if score > best_score:
                    best_score = score
                    best_intent = intent

    if best_intent and best_score >= 0.80:
        logger.info("IntentDecode: '%s' → '%s' (score=%.2f)", text[:40], best_intent, best_score)
        return best_intent

    return text
