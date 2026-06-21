"""
Voice Action Orchestrator — Layer 3C
Maps common voice commands directly to tool execution graph.
Avoids LLM roundtrip for known action patterns.
Integrates fuzzy matching for STT error robustness.

Flow: voice → classify → plan → execute → respond
"""
import re
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

ACTION_PATTERNS = {
    # Desktop launch patterns
    r"(open|launch|start|run|khole|kholo|khol|kholna)\s+(chrome|browser|crome|kroam)": ("desktop_launch", {"app": "chrome"}),
    r"(open|launch|start|run|khole|kholo)\s+(notepad|editor|note|nootpad)": ("desktop_launch", {"app": "notepad"}),
    r"(open|launch|start|run|khole|kholo)\s+(calculator|calc|calci|kalkulator)": ("desktop_launch", {"app": "calc"}),
    r"(open|launch|start|run|khole|kholo)\s+(explorer|file\s*manager|my\s*computer|files)": ("desktop_launch", {"app": "explorer"}),
    r"(open|launch|start|run|khole|kholo)\s+(terminal|cmd|command\s*prompt|powershell)": ("desktop_launch", {"app": "cmd"}),
    r"(open|launch|start|run|khole|kholo)\s+(youtube|yutub|you\s*tube)": ("desktop_launch", {"app": "youtube"}),
    r"(open|launch|start|run|khole|kholo)\s+(vscode|vs\s*code|code|visual\s*studio)": ("desktop_launch", {"app": "vscode"}),
    r"(open|launch|start|run|khole|kholo)\s+(whatsapp|watsapp)": ("desktop_launch", {"app": "whatsapp"}),
    r"(open|launch|start|run|khole|kholo)\s+(spotify|spoteefy|song|gaana)": ("desktop_launch", {"app": "spotify"}),
    r"(open|launch|start|run|khole|kholo)\s+(settings|setting)": ("desktop_launch", {"app": "settings"}),
    r"(open|launch|start|run|khole|kholo)\s+(gmail|mail|email)": ("desktop_launch", {"app": "email"}),
    r"(open|launch|start|run|khole|kholo)\s+(camera|photo|photos)": ("desktop_launch", {"app": "camera"}),

    # Desktop scan / what's on screen
    r"(what|what'?s|kya)\s+(on|in|hai)\s+(my\s+)?(screen|display|desktop)": ("desktop_scan", {}),
    r"(scan|read|tell|dekho|dikha|batao)\s+(screen|display|desktop)": ("desktop_scan", {}),

    # Vision-based screen action (fallback when UIA fails)
    r"(click|tap|press|daba|dabao)\s+(on\s+)?(the\s+)?(.+)": ("screen_action", {"target": "{target}"}),
    r"(find|search|locate|dhundo|dhundho|khojo)\s+(the\s+)?(.+)": ("screen_action_find", {}),
    r"(describe|what|kya)\s+(is|hai|does|karta)\s+(on|dikhta|display)\s+(screen|yeh)": ("screen_describe", {}),
    r"(dekh|dekho|dikha|show)\s+(screen|desktop|display)": ("screen_describe", {}),
    r"(tap|click)\s+(on\s+)?(number|nambar)\s+(\d+)": ("screen_action_number", {}),

    # Web search
    r"(search|google|find|dhundo|dhundho|khojo|look\s*up)\s+(for\s+)?(.+)": ("web_search", {"query": "{query}"}),
    r"(what|who|where|when|why|how|kya|kaun|kahan|kab|kyu|kyun)\s+(is|are|was|were|does|do|hai|hain|the|tha)\s+(.+)": ("web_search", {"query": "{query}"}),

    # WhatsApp
    r"(send|message|whatsapp|bhejo|bhej|paat|patha)\s+(.+?)\s*(that|saying|message|text|yeh|ye|woh|ki|ye)?\s*(.+)": ("whatsapp_send", {}),
    r"(read|check|dekho|padho|padh)\s+(my\s+)?(whatsapp|messages|messages)": ("whatsapp_read", {}),

    # Calendar / Personal OS
    r"(check|show|what'?s\s+on|dekho|dikha|batao)\s+(my\s+)?(calendar|schedule|calender)": ("calendar_list", {}),
    r"(add|create|make|banao|banaye|banado)\s+(an?\s+)?(event|appointment|meeting|meeting)": ("calendar_add_event", {}),
    r"(add|create|make|banao|banaye|banalo)\s+(a\s+)?(task|todo|reminder|kaam|work)": ("calendar_add_task", {}),
    r"(what|kya)\s+(is|hai)\s+(my\s+)?(schedule|plan|program|kaam)": ("calendar_list", {}),

    # Email
    r"(send|bhejo|bhej|pathao|likho|likh)\s+(an?\s+)?(email|mail|message)\s+(to|ko)\s+(.+)": ("email_send", {}),
    r"(check|read|dekho|padho|padh|dekhta)\s+(my\s+)?(inbox|email|mail|emails|mails)": ("email_inbox", {}),
    r"(open|dikha|dikhao|batao)\s+(my\s+)?(inbox|email|mail)": ("email_inbox", {}),
    r"(search|find|dhundo|khojo)\s+(email|mail)\s+(for|about|mein|main|related)\s+(.+)": ("email_search", {}),
    r"(search|find|dhundo|khojo)\s+(in|mein)\s+(email|mail|inbox)\s+(.+)": ("email_search", {}),

    # Time / Date
    r"(what|which|kitne|kya|kaun)\s+(time|clock|hour|date|day|baje|samay|tarikh)": ("get_time_date", {}),
    r"(aaj|today)\s+(kya|kaun\s*sa)\s+(din|day|date|tarikh)": ("get_time_date", {}),
    r"(time|samay)\s+(kya|batao)": ("get_time_date", {}),

    # System
    r"(check|show|dekho|batao)\s+(my\s+)?(ram|memory|battery|system|halat|status)": ("system_status", {}),
    r"(take|record|lo|kheecho|khiche)\s+(a\s+)?(screenshot|screen\s*capture|screen\s*short|ss)": ("take_screenshot", {}),

    # Volume
    r"(volume|sound|awaz|awazh)\s+(up|increase|badhao|barhao|tez)": ("system_volume", {"level": "up"}),
    r"(volume|sound|awaz|awazh)\s+(down|decrease|kam|ghatao|dheema)": ("system_volume", {"level": "down"}),
    r"(mute|silent|chup|shant)": ("system_volume", {"level": "mute"}),
    r"(unmute|unmute\s*sound|awaz\s*wapas)": ("system_volume", {"level": "unmute"}),
}


def _fuzzy_preprocess(query: str) -> str:
    """Apply fuzzy matching to correct STT errors in action patterns."""
    try:
        from perception.fuzzy_matcher import match_command, normalize_text
        result = match_command(query)
        if result.get("target") and result.get("action"):
            action = result["action"]
            target = result["target"]
            if result["confidence"] > 0.75:
                logger.info("FuzzyPreprocess: '%s' → '%s %s'", query[:25], action, target)
                return f"{action} {target}"
    except Exception:
        pass
    return query

# Tools that need special argument extraction
ARG_EXTRACTORS = {
    "web_search": {
        "query": lambda text: _extract_search_query(text),
    },
}


def _extract_search_query(text: str) -> str:
    """Extract the actual search query from a voice command."""
    patterns = [
        r"search\s+(?:for\s+)?(.+)",
        r"google\s+(.+)",
        r"find\s+(?:out\s+)?(.+)",
        r"look\s+up\s+(.+)",
        r"(?:what|who|where|when|why|how)\s+(?:is|are|was|were|does|do)\s+(.+)",
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return text


class VoiceActionPlan:
    __slots__ = ("action", "tool_name", "params", "response_text", "confidence")

    def __init__(self, action: str, tool_name: str | None = None,
                 params: dict | None = None,
                 response_text: str | None = None,
                 confidence: float = 0.0):
        self.action = action
        self.tool_name = tool_name
        self.params = params or {}
        self.response_text = response_text
        self.confidence = confidence


def plan_action(query: str) -> VoiceActionPlan | None:
    """Match voice command to action plan. Returns None if no match.

    Uses 3-layer matching:
      1. Direct regex (as before)
      2. Fuzzy preprocessed attempt
      3. Alias-based matching via fuzzy_matcher
    """
    query_lower = query.strip().lower()

    for pattern, (action, base_params) in ACTION_PATTERNS.items():
        m = re.search(pattern, query_lower)
        if not m:
            continue

        params = dict(base_params)
        # Apply arg extractors
        if action in ARG_EXTRACTORS:
            for key, extractor in ARG_EXTRACTORS[action].items():
                params[key] = extractor(query)

        # Build natural response based on action
        response = _action_response(action, params, query)
        confidence = 0.7 + (0.05 * len(m.groups()))  # more specific = higher confidence

        logger.info("ActionPlan %s (conf=%.2f): %s", action, confidence, query[:50])
        return VoiceActionPlan(
            action=action,
            tool_name=action if action != "get_time_date" else None,
            params=params,
            response_text=response,
            confidence=min(confidence, 0.95),
        )

    fuzzy_query = _fuzzy_preprocess(query)
    if fuzzy_query != query.lower().strip():
        fuzzy_lower = fuzzy_query.lower().strip()
        for pattern, (action, base_params) in ACTION_PATTERNS.items():
            m = re.search(pattern, fuzzy_lower)
            if not m:
                continue
            params = dict(base_params)
            if action in ARG_EXTRACTORS:
                for key, extractor in ARG_EXTRACTORS[action].items():
                    params[key] = extractor(query)
            response = _action_response(action, params, query)
            confidence = 0.65
            logger.info("FuzzyActionPlan %s (conf=%.2f, fuzzy): %s", action, confidence, query[:40])
            return VoiceActionPlan(
                action=action,
                tool_name=action if action != "get_time_date" else None,
                params=params,
                response_text=response,
                confidence=confidence,
            )

    return None


def _action_response(action: str, params: dict, original_query: str) -> str:
    """Generate a natural language acknowledgment for the action in Hinglish."""
    responses = {
        "desktop_launch": lambda: f"{params.get('app', 'application')} khol raha hoon.",
        "desktop_scan": lambda: "Screen scan kar raha hoon.",
        "web_search": lambda: f"Search kar raha hoon '{params.get('query', '')}' ke liye.",
        "whatsapp_send": lambda: "WhatsApp message bhej raha hoon.",
        "whatsapp_read": lambda: "WhatsApp messages check kar raha hoon.",
        "calendar_list": lambda: "Calendar fetch kar raha hoon.",
        "calendar_add_event": lambda: "Event bana raha hoon.",
        "calendar_add_task": lambda: "Task add kar raha hoon.",
        "get_time_date": lambda: datetime.now().strftime("Abhi %I:%M %p hai, %A %d %B %Y."),
        "system_status": lambda: "System status check kar raha hoon.",
        "take_screenshot": lambda: "Screenshot le raha hoon.",
        "screen_action": lambda: f"{params.get('target', 'element')} click kar raha hoon (vision fallback).",
        "screen_action_find": lambda: "Element dhundh raha hoon screen par.",
        "screen_describe": lambda: "Screen describe kar raha hoon.",
        "screen_action_number": lambda: f"Number {params.get('number', '')} click kar raha hoon.",
        "email_send": lambda: "Email bhej raha hoon.",
        "email_inbox": lambda: "Inbox check kar raha hoon.",
        "email_search": lambda: f"Email search kar raha hoon '{original_query}' ke liye.",
    }
    handler = responses.get(action)
    return handler() if handler else f"{action} kar raha hoon."
