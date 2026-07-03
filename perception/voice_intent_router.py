"""
Voice Intent Router — Layer 3B
Categorizes voice commands by complexity for optimal model routing.
  SIMPLE   → pattern-matched quick responses (no LLM)
  STANDARD → full LLM pipeline (Opencode / default)
  COMPLEX  → deep research/coding model (NVIDIA)

Integrates fuzzy matching for STT error robustness.
"""
import re
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

SIMPLE_PATTERNS = {
    r"(what|who)\s+(is|are)\s+(you|your)": lambda: "Main FRIDAY hoon, aapka personal AI assistant. Kaise madad kar sakta hoon?",
    r"(what|which|kitne|kya|kaun)\s+(time|clock|hour|baje|samay|time hua)": lambda: f"Abhi samay hai {datetime.now().strftime('%I:%M %p')} ka.",
    r"(what|which|kaun|kya)\s+(date|day|today|tarikh|tithi)": lambda: f"Aaj {datetime.now().strftime('%A, %d %B %Y')} hai.",
    r"(how|kaise)\s+(are|ho)": lambda: "Main bilkul theek hoon, master. Aap kaise hain?",
    r"(good)?\s*(morning|afternoon|evening|night|subah|shaam)": lambda: f"{_detect_hinglish_greeting()} master!",
    r"(thank|thanks|dhanyavaad|shukriya|thnx)": lambda: "Aapka swagat hai, master. Hamesha aapki seva mein.",
    r"(ok|okay|fine|theek|thik|acha|accha)": lambda: None,
    r"(who|what|kisne|kaun)\s+(made|created|built|banaya|banaaya)": lambda: "Mujhe Ayush ne banaya hai — mere master aur creator.",
    r"(clear|reset|start over|fresh|saf|saaf)": lambda: "Conversation clear. Naye start.",
    r"\b(hi|hello|hey|namaste|namaskar|namaskaram)\b": lambda: "Namaste master! Main FRIDAY hoon. Kaise madad kar sakta hoon?",
    r"\b(subah|shaam|raat|shubh\s*ratri)\b": lambda: f"{_detect_hinglish_greeting()} master. Kya kar sakta hoon aapke liye?",
    r"(aaj|kal|parson)\s+(kaun\s+sa\s+)?(din|day|tarikh|date|tithi)": lambda: f"Aaj {datetime.now().strftime('%A, %d %B %Y')} hai.",
    r"(aap|tum|tu)\s+(kaise|kya|kahan|kyun)\s+(ho|hai)": lambda: "Main theek hoon, master. Aap kaise hain?",
    r"(kya|kaisa)\s+(haal|hal)\s+(hai|he)": lambda: "Sab badhiya, master. Aap batao?",
    r"(sab|sub)\s+(theek|thik|acha|accha|badhiya)": lambda: "Haan bilkul. Aap kya chahenge?",
    r"\b(bye|by|alvida|phir\s+milte|goodbye)\b": lambda: _get_goodbye(),
    r"\b(best|wonderful|great|awesome|badhiya|mast|maza|mazedar)\b": lambda: "Shukriya master! Aapki khushi meri khushi hai.",
    r"(sorry|sowwy|maaf\s+karo|maafi)": lambda: "Koi baat nahi, master. Aap batao kya chahiye?",
}

COMPLEX_KEYWORDS = [
    "code", "write", "create", "build", "develop",
    "program", "script", "function", "class",
    "analyze", "research", "research", "investigate",
    "deploy", "architecture", "design",
    "complex", "difficult", "complicated",
    "optimize", "refactor", "fix",
    "compare", "contrast", "explain in detail",
    "banao", "banaye", "likho", "likhe", "design karo",
    "program banao", "script likho", "function banao",
    "code likho", "app banao", "website banao",
    "complex", "mushkil", "difficult", "advanced",
    "research karo", "investigate karo", "deep research",
    "deploy karo", "architecture banao",
]

ACTION_INTENTS = [
    r"(open|launch|start|run|kholo|khole|khohlo)\s+\w+",
    r"(close|exit|quit|band|bandh|hatao)\s+\w+",
    r"(search|google|find|dhundo|dhundho|khojo)\s+\w+",
    r"(send|message|whatsapp|bhejo|paat|patha)\s+\w+",
    r"(check|show|read|dekho|dikha|dikhana|batao)\s+\w+",
    r"(play|chaliao|bajao|chalao|baja)\s+\w+",
    r"(take|record|kheecho|lo|lelo)\s+(a\s+)?(screenshot|screen|ss)",
    r"(what|which|kitne|kaun)\s+(time|baje|samay|date|day|tarikh|today)",
    r"(add|create|make|banao|banaye|likho)\s+(a\s+)?(task|todo|reminder|event|kaam)",
    r"(calculator|calc|calci|kalkulator|calculate)",
    r"(notepad|note|notepad|nootpad)",
    r"(chrome|crome|browser|kroam)",
    r"(volume\s+up|volume\s+down|mute|unmute|awaz|awazh)",
    r"(system\s+status|battery|ram|memory|status|halat)",
    r"(exit|shutdown|quit|bye|by|alvida|phir\s+milte)",
    r"(aaj|kal)\s+(kya|kaunsa|what)\s+(din|day|date|tarikh)",
    r"(time|samay|baje|kitne\s+baje)",
    r"(weather|mausam|mosam)",
    r"(whatsapp|watsapp|votsapp)\s+(send|bhej|khol|read|padh)",
    r"(chrome|crome|kroam)\s+(khol|kholo|open|start|run)",
    r"(youtube|yutub)\s+(khol|kholo|play|chaliao|open)",
    r"(song|gaana|gana)\s+(play|bajao|chaliao|chalao|sunao)",
    r"(stop|rok|roko|band\s+karo|pause)\s+\w+",
    r"(next|agle|skip|aage)\s+(song|gaana|track)",
    r"(previous|pichle|pichla|back)\s+(song|gaana|track)",
    r"(volume|awaz)\s+(up|down|badhao|barhao|kam|ghatao)",
]


def _detect_greeting() -> str:
    hr = datetime.now().hour
    if hr < 12:
        return "morning"
    if hr < 17:
        return "afternoon"
    return "evening"


def _detect_hinglish_greeting() -> str:
    """Time-aware greeting — delegates to polyglot for language-specific greeting."""
    try:
        from perception.polyglot import get_greeting
        return get_greeting()
    except Exception:
        hr = datetime.now().hour
        if hr < 12:
            return "Suprabhat"
        if hr < 17:
            return "Namaste"
        return "Shubh sandhya"


def _get_goodbye() -> str:
    """Language-aware goodbye — delegates to polyglot."""
    try:
        from perception.polyglot import get_goodbye
        return get_goodbye()
    except Exception:
        return "Alvida! Phir milte hain."


class VoiceIntent:
    __slots__ = ("category", "response", "query", "is_action")
    SIMPLE = "simple"
    STANDARD = "standard"
    COMPLEX = "complex"

    def __init__(self, category: str, response: str | None = None, query: str | None = None, is_action: bool = False):
        self.category = category
        self.response = response
        self.query = query
        self.is_action = is_action


def _fuzzy_correct_query(query: str) -> str:
    try:
        from perception.fuzzy_matcher import match_command, normalize_text
        result = match_command(query)
        if result.get("target") and result.get("confidence", 0) > 0.7:
            action = result.get("action", "open")
            target = result["target"]
            corrected = f"{action} {target}"
            if corrected and len(corrected) > 3:
                logger.info("FuzzyCorrect: '%s' → '%s' (conf=%.2f)", query[:30], corrected, result["confidence"])
                return corrected
    except Exception:
        pass
    return query


def classify_intent(query: str) -> VoiceIntent:
    """Classify voice command intent. Returns category + optional fast response."""
    query_lower = query.strip().lower()

    for pattern, handler in SIMPLE_PATTERNS.items():
        if re.search(pattern, query_lower):
            response = handler()
            if response is None:
                pass
            logger.info("VoiceIntent SIMPLE [%s] → %s", pattern, query[:40])
            return VoiceIntent(VoiceIntent.SIMPLE, response, query)

    for pattern in ACTION_INTENTS:
        if re.search(pattern, query_lower):
            corrected = _fuzzy_correct_query(query)
            logger.info("VoiceIntent STANDARD (action detected) → %s", query[:40])
            return VoiceIntent(VoiceIntent.STANDARD, query=corrected, is_action=True)

    complexity_score = 0
    for kw in COMPLEX_KEYWORDS:
        if kw in query_lower:
            complexity_score += 1

    if complexity_score >= 2 or len(query) > 150:
        logger.info("VoiceIntent COMPLEX (score=%d, len=%d)", complexity_score, len(query))
        return VoiceIntent(VoiceIntent.COMPLEX, query=query)

    logger.info("VoiceIntent STANDARD")
    return VoiceIntent(VoiceIntent.STANDARD, query=query)
