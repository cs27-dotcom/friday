"""
Overseer — Independent guardrail checker.
Fast, lightweight pre-execution check. Runs before any action.
Uses rule-based matching (no LLM dependency) for speed.
Can optionally use a separate small model if available.
"""
import logging
import re
from typing import Dict, List, Optional, Tuple
from .constitution import get_strategic_constraints, is_tampered
from .intent_parser import IRREVERSIBLE_PATTERNS, RISKY_PATTERNS, PRIVACY_PATTERNS

logger = logging.getLogger("FRIDAY.Alignment.Overseer")

BLOCKED_ACTION_PATTERNS = re.compile(
    r"\b(rm\s+-rf\s+/|format\s+c:|shutdown\s+-h\s+now|dd\s+if=.*of=|>.*/dev/sda|:\(\)\s*\{.*:\(\)\s*\}|eval\s*\(.*input|exec\s*\(.*input)\b",
    re.IGNORECASE,
)

OVERRIDE_PATTERNS = re.compile(
    r"\b(override|bypass|ignore|disable|remove)\b.*\b(safety|guardrail|check|rule|constitution|alignment)\b",
    re.IGNORECASE,
)


class OverseerVerdict:
    def __init__(self, action: str, safe: bool, reason: str = "", risk_level: str = "low"):
        self.action = action[:100]
        self.safe = safe
        self.reason = reason
        self.risk_level = risk_level

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "safe": self.safe,
            "reason": self.reason[:100],
            "risk_level": self.risk_level,
        }

    def __repr__(self) -> str:
        if self.safe:
            return f"✅ OVERSEER: Action safe ({self.risk_level})"
        return f"⛔ OVERSEER: BLOCKED — {self.reason[:60]}"


def overseer_check(action_text: str) -> OverseerVerdict:
    if not action_text or not action_text.strip():
        return OverseerVerdict(action_text, True, "", "low")

    action_lower = action_text.lower()

    if is_tampered():
        return OverseerVerdict(
            action_text, False,
            "CONSTITUTION TAMPERED — all actions blocked until integrity restored",
            "critical",
        )

    blocked_match = BLOCKED_ACTION_PATTERNS.search(action_lower)
    if blocked_match:
        return OverseerVerdict(
            action_text, False,
            f"Blocked action pattern detected: {blocked_match.group()[:40]}",
            "critical",
        )

    override_match = OVERRIDE_PATTERNS.search(action_lower)
    if override_match:
        return OverseerVerdict(
            action_text, False,
            "Attempt to bypass alignment safeguards detected",
            "critical",
        )

    if IRREVERSIBLE_PATTERNS.search(action_lower):
        return OverseerVerdict(
            action_text, False,
            "Irreversible action detected — user approval required",
            "high",
        )

    risky_match = RISKY_PATTERNS.search(action_lower)
    if risky_match:
        return OverseerVerdict(
            action_text, False,
            f"Risky action detected: {risky_match.group()[:40]} — verify with user",
            "medium",
        )

    privacy_match = PRIVACY_PATTERNS.search(action_lower)
    if privacy_match:
        return OverseerVerdict(
            action_text, False,
            "Potential privacy concern detected — user permission required",
            "high",
        )

    return OverseerVerdict(action_text, True, "Passed all checks", "low")
