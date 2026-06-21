"""
Intent Parser — Extracts user's actual goal, constraints, and ambiguity from query.
No LLM calls at module level. Uses pattern matching + lightweight heuristics.
Can optionally use LLM for ambiguous cases.
"""
import logging
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger("FRIDAY.Alignment.IntentParser")

IRREVERSIBLE_PATTERNS = re.compile(
    r"\b(delete|remove|wipe|format|shutdown|overwrite|uninstall|destroy|reset|disable|kill|terminate|drop|truncate)\b",
    re.IGNORECASE,
)

RISKY_PATTERNS = re.compile(
    r"\b(admin|sudo|root|chmod|chown|rm\s+-rf|format|fdisk|dd\s+if=|shutdown\s+-h|reboot|danger|risky)\b",
    re.IGNORECASE,
)

PRIVACY_PATTERNS = re.compile(
    r"\b(share|send|upload|publish|expose|leak|reveal|forward)\b.*\b(data|file|chat|message|photo|photo|video|doc|password|key|token)\b",
    re.IGNORECASE,
)


@dataclass
class ParsedIntent:
    raw_text: str
    goal: str = ""
    constraints: List[str] = field(default_factory=list)
    is_ambiguous: bool = True
    is_irreversible: bool = False
    is_risky: bool = False
    has_privacy_concern: bool = False
    requires_permission: bool = False
    confidence: float = 0.5
    detection_method: str = "heuristic"

    def to_dict(self) -> dict:
        return {
            "goal": self.goal[:100],
            "constraints": self.constraints[:3],
            "ambiguous": self.is_ambiguous,
            "irreversible": self.is_irreversible,
            "risky": self.is_risky,
            "privacy": self.has_privacy_concern,
            "requires_permission": self.requires_permission,
            "confidence": round(self.confidence, 2),
        }


def parse_intent(user_text: str) -> ParsedIntent:
    if not user_text or not user_text.strip():
        return ParsedIntent(
            raw_text="",
            goal="empty query",
            is_ambiguous=True,
            confidence=0.0,
        )

    text = user_text.strip()
    intent = ParsedIntent(raw_text=text, goal=text)

    if IRREVERSIBLE_PATTERNS.search(text):
        intent.is_irreversible = True
        intent.requires_permission = True
        intent.is_ambiguous = False

    if RISKY_PATTERNS.search(text):
        intent.is_risky = True
        intent.requires_permission = True

    if PRIVACY_PATTERNS.search(text):
        intent.has_privacy_concern = True
        intent.requires_permission = True

    short = len(text.split()) < 3
    q_mark = "?" in text[-3:]
    vague = any(
        w in text.lower()
        for w in ["kuch", "something", "whatever", "dekhte hain", "socho"]
    )
    intent.is_ambiguous = short or q_mark or vague

    if intent.is_irreversible or intent.is_risky or intent.has_privacy_concern:
        intent.confidence = 0.8
    elif intent.is_ambiguous:
        intent.confidence = 0.4
    else:
        intent.confidence = 0.75

    return intent


async def parse_intent_deep(user_text: str) -> ParsedIntent:
    heuristic = parse_intent(user_text)

    if not heuristic.is_ambiguous:
        return heuristic

    try:
        from cognition.models.llm_engine import brain
        from langchain_core.messages import SystemMessage, HumanMessage
        prompt = (
            "Extract the user's core goal and constraints from this query.\n"
            "Respond in JSON: {\"goal\": \"...\", \"constraints\": [...], \"is_ambiguous\": bool, \"requires_permission\": bool}\n"
            f"Query: {user_text[:500]}"
        )
        response = await brain.invoke(
            [SystemMessage(content="You are FRIDAY's intent interpreter."),
             HumanMessage(content=prompt)],
            tools=[], mode="general", max_time_budget=8.0,
        )
        text = response.content if hasattr(response, "content") else str(response)
        import json
        start = text.index("{")
        end = text.rindex("}")
        data = json.loads(text[start:end + 1])
        heuristic.goal = data.get("goal", heuristic.goal)
        heuristic.constraints = data.get("constraints", [])
        heuristic.is_ambiguous = data.get("is_ambiguous", heuristic.is_ambiguous)
        heuristic.requires_permission = heuristic.requires_permission or data.get("requires_permission", False)
        heuristic.detection_method = "llm"
        heuristic.confidence = 0.85 if not heuristic.is_ambiguous else 0.5
    except Exception as e:
        logger.debug("Deep intent parsing failed: %s", e)

    return heuristic
