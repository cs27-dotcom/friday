"""
Semantic Turn Detection — Lowers VAD silence wait by detecting complete utterances.
===================================================================================
Problem: Pure VAD waits a fixed 1.0s of silence before declaring turn complete.
         Short commands like "chrome kholo" or "kya time hua" waste 0.8s+ waiting.

Solution: Hybrid approach:
  1. Quick silence threshold (0.3s) → check semantic completeness
  2. If transcript looks complete (ends with verb/question/known pattern) → end turn NOW
  3. If not complete → continue listening up to 1.5s max silence

Benefit: Cuts 200-400ms per turn for short commands, no regression for long queries.

Works with both voice_engine.py (sequential) and pipecat_bridge.py (streaming).
"""

import logging
from typing import Optional

logger = logging.getLogger("FRIDAY.SemanticTurn")

# ── Completion markers for Hinglish voice commands ──
# Ends with these suffixes → utterance is likely complete
_COMPLETE_SUFFIXES = {
    # Punctuation
    "?", "!", ".", "।",
    # Action commands (karo / imperative)
    "karo", "karo?", "karo.",
    "kholo", "kholo.", "kholo?",
    "chalao", "chalao.", "chalao?",
    "bhejo", "bhejo.", "bhejo?",
    "dhundo", "dhundo.", "dhundo?",
    "khojo", "khojo.", "khojo?",
    "bajao", "bajao.", "bajao?",
    "banao", "banao.", "banao?",
    "likho", "likho.", "likho?",
    "rok", "rok.", "rok?",
    "roko", "roko.", "roko?",
    "ruk", "ruk.",
    "ruko", "ruko.", "ruko?",
    "hatao", "hatao.", "hatao?",
    "batao", "batao.", "batao?",
    "dekho", "dekho.", "dekho?",
    "dikhao", "dikhao.", "dikhao?",
    "padho", "padho.", "padho?",
    "sunao", "sunao.", "sunao?",
    "nikalo", "nikalo.", "nikalo?",
    "chalu", "chalu.", "chalu?",
    "band", "band.", "band?",
    # Statement completions (hai / hain / tha etc.)
    "hai", "hai.", "hai?",
    "hain", "hain.", "hain?",
    "tha", "tha.", "tha?",
    "the", "the.", "the?",
    "thi", "thi.", "thi?",
    "ho", "ho?", "ho.",
    "hu", "hu.",
    "hoga", "hoga.", "hoga?",
    "hog", "hog?",
    "sakta", "sakta.", "sakta?",
    "sakti", "sakti.", "sakti?",
    "sakte", "sakte.", "sakte?",
    "chahiye", "chahiye.", "chahiye?",
    # Time/date markers
    "hua", "hua?", "hua.",
    "hue", "hue?", "hue.",
    "baje", "baje.", "baje?",
    "saal", "mahina", "hafta",
    # Greetings/farewells
    "namaste", "namaskar", "pranam",
    "alvida", "bye", "goodbye",
    "shukriya", "dhanyavaad",
    # Confirmation
    "theek", "thik", "acha", "accha",
    "haan", "nahi", "hmm",
}

# Phrases that are clearly continuation markers (utterance NOT complete)
_CONTINUATION_MARKERS = [
    "aur", "or", "and", "ya", "fir", "phir",
    "toh", "to", "tab", "lekin", "magar",
    "parantu", "kyunki", "because", "agar",
    "yadi", "jaise", "jaisa", "jese",
    "toh phir", "achha toh", "theek hai toh",
    "ek minute", "ek second", "zara", "thoda",
]

# First-word markers that indicate continuation when no verb follows
# e.g., "yeh chrome" (this chrome...) → incomplete
_DEMONSTRATIVE_STARTERS = {
    "yeh", "ye", "ye", "woh", "vo", "us", "iss", "in", "un",
    "is", "woh", "unka", "inka", "uska", "iska",
    "mera", "tera", "aapka", "tumhara", "humara",
    "kuch", "koi", "kaun", "kya", "kis", "kise",
    "kahan", "kab", "kyu", "kyun", "kaise",
    "jaise", "jaisa", "jese", "jitna",
}


def _ends_with_complete_marker(text: str) -> bool:
    """Check if text ends with a known completion suffix."""
    text_lower = text.lower().strip()
    for suffix in _COMPLETE_SUFFIXES:
        if text_lower.endswith(suffix):
            return True
    return False


def _looks_like_continuation(text: str) -> bool:
    """Check if text looks like a continuation (not a complete thought)."""
    text_lower = text.lower().strip()
    for marker in _CONTINUATION_MARKERS:
        if text_lower.endswith(marker) or text_lower.endswith(f"{marker} "):
            return True
    if text_lower.endswith("to "):
        return True

    words = text_lower.split()
    if len(words) == 0:
        return False

    # "yeh/woh/kaun + noun" without verb → incomplete
    if len(words) >= 2:
        first = words[0]
        if first in _DEMONSTRATIVE_STARTERS:
            # Check if second word is NOT an action verb
            from perception.fuzzy_matcher import match_command
            result = match_command(text_lower)
            if not result.get("action"):
                return True

    # Single word that's a demonstrative → incomplete
    if len(words) == 1 and words[0] in _DEMONSTRATIVE_STARTERS:
        return True

    return False


def is_semantically_complete(text: str) -> bool:
    """
    Main check: returns True if the utterance looks complete.

    Uses 4 layers:
      1. Suffix check — ends with known completion marker
      2. Continuation check — ends with continuation marker → NOT complete
      3. Intent match — fuzzy_matcher recognized a complete intent
      4. Action match — action orchestrator matched a known pattern

    Designed to be fast (~0.1ms) — no ML models needed.
    """
    if not text or len(text) < 2:
        return False

    text_stripped = text.strip()

    # Layer 1: Ends with punctuation → always complete
    if text_stripped.endswith(("?", "!", "।")):
        return True

    # Layer 2: Ends with known completion suffix → complete
    # (checked BEFORE continuation to avoid false rejections like "kya time hua")
    if _ends_with_complete_marker(text):
        logger.debug("SemanticTurn: suffix match — complete")
        return True

    # Layer 3: Intent/action pattern match
    try:
        from perception.fuzzy_matcher import match_intent, match_command
        intent_result = match_intent(text)
        if intent_result != text:
            logger.debug("SemanticTurn: intent matched — complete")
            return True

        # Check if text starts with demonstrative (yeh/woh → incomplete without verb)
        first_word = text.lower().strip().split()[0] if text.strip() else ""
        requires_action = first_word in _DEMONSTRATIVE_STARTERS

        cmd_result = match_command(text)
        if cmd_result.get("target") and cmd_result.get("confidence", 0) > 0.7:
            if requires_action and not cmd_result.get("action"):
                # "yeh chrome" — has target but no action → incomplete
                logger.debug("SemanticTurn: demonstrative + target (no action) — incomplete")
            else:
                logger.debug("SemanticTurn: command matched (%.2f) — complete",
                             cmd_result["confidence"])
                return True

        from perception.voice_action_orchestrator import plan_action
        plan = plan_action(text)
        if plan is not None and plan.confidence > 0.5:
            logger.debug("SemanticTurn: action plan matched — complete")
            return True

    except Exception:
        pass

    # Layer 4: Continuation check — only if nothing above matched
    if _looks_like_continuation(text):
        logger.debug("SemanticTurn: continuation detected — keep listening")
        return False

    return False
