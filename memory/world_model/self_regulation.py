"""
SelfRegulation — Decides when to simulate before acting vs. act directly.
Based on SR²AM: System III configurator that decides when/how deeply to plan.
"""
import logging
import re
from typing import Optional

logger = logging.getLogger("FRIDAY.WorldModel.SelfRegulation")

HIGH_RISK_KEYWORDS = [
    "delete", "remove", "overwrite", "rm ", "del ", "format",
    "shutdown", "restart", "kill", "stop service",
    "uninstall", "clear", "empty", "truncate", "drop",
    "migrate", "transfer", "move", "rename",
]

COMPLEX_TASK_PATTERNS = [
    r"(?:deploy|publish|release)\s+\w+",
    r"(?:migrate|transfer|move)\s+(?:data|file|db|database)",
    r"(?:create|build|generate|make)\s+(?:api|app|website|service)",
    r"(?:configure|setup|install)\s+\w+",
    r"(?:analyze|research|investigate)\s+",
    r"(?:multi|multiple|several|all|sab|poora|complete)\s+",
]

SIMPLE_TASK_PATTERNS = [
    r"(?:hello|hi|hey|namaste|kaisa hai)",
    r"(?:time|date|day)",
    r"(?:thanks|thank you|shukriya)",
    r"^[0-9+\-*/().]+\s*(?:=|karo|kar do)?$",
]


class RegulationDecision:
    def __init__(
        self,
        should_simulate: bool,
        lookahead_steps: int,
        num_candidates: int,
        reason: str,
        confidence: float,
    ):
        self.should_simulate = should_simulate
        self.lookahead_steps = lookahead_steps
        self.num_candidates = num_candidates
        self.reason = reason
        self.confidence = confidence

    def __repr__(self):
        if self.should_simulate:
            return (
                f"Regulate(SIMULATE, steps={self.lookahead_steps}, "
                f"candidates={self.num_candidates}, reason={self.reason})"
            )
        return f"Regulate(ACT_DIRECT, reason={self.reason})"


def decide(
    user_query: str,
    task_goal: str = "",
    tool_name: Optional[str] = None,
    past_failures: int = 0,
    uncertainty: float = 0.0,
) -> RegulationDecision:
    query_lower = user_query.lower()

    for pattern in SIMPLE_TASK_PATTERNS:
        if re.search(pattern, query_lower):
            return RegulationDecision(
                should_simulate=False,
                lookahead_steps=1,
                num_candidates=1,
                reason="Simple query, no simulation needed",
                confidence=0.95,
            )

    if past_failures > 0 or uncertainty > 0.6:
        return RegulationDecision(
            should_simulate=True,
            lookahead_steps=2,
            num_candidates=5,
            reason=f"Past failures ({past_failures}) or high uncertainty ({uncertainty:.2f})",
            confidence=0.8,
        )

    has_high_risk = any(kw in query_lower for kw in HIGH_RISK_KEYWORDS)
    if has_high_risk:
        return RegulationDecision(
            should_simulate=True,
            lookahead_steps=2,
            num_candidates=5,
            reason="High-risk action detected",
            confidence=0.9,
        )

    has_complex = any(re.search(p, query_lower) for p in COMPLEX_TASK_PATTERNS)
    if has_complex:
        return RegulationDecision(
            should_simulate=True,
            lookahead_steps=2,
            num_candidates=3,
            reason="Complex task detected",
            confidence=0.75,
        )

    has_tool = bool(tool_name)
    if has_tool and len(query_lower) > 50:
        return RegulationDecision(
            should_simulate=True,
            lookahead_steps=1,
            num_candidates=3,
            reason="Tool use with sufficient context",
            confidence=0.7,
        )

    return RegulationDecision(
        should_simulate=False,
        lookahead_steps=1,
        num_candidates=1,
        reason="Routine action, no simulation needed",
        confidence=0.9,
    )
