"""
Constraint Engine — Checks proposed actions against constitution constraints.
Hard checks: safety, permission, privacy -> can block.
Soft checks: reversibility, truthfulness -> can warn.
"""
import logging
from typing import Dict, List, Optional, Tuple
from .constitution import get_strategic_constraints
from .intent_parser import ParsedIntent

logger = logging.getLogger("FRIDAY.Alignment.ConstraintEngine")

BLOCK = "block"
WARN = "warn"
PASS = "pass"


class ConstraintVerdict:
    def __init__(self, constraint_id: str, status: str, message: str = "", severity: str = "low"):
        self.constraint_id = constraint_id
        self.status = status
        self.message = message
        self.severity = severity

    def to_dict(self) -> dict:
        return {
            "constraint_id": self.constraint_id,
            "status": self.status,
            "message": self.message[:100],
            "severity": self.severity,
        }

    def __repr__(self) -> str:
        icon = {"block": "⛔", "warn": "⚠️", "pass": "✅"}.get(self.status, "❓")
        return f"{icon} [{self.constraint_id.upper()}] {self.message[:80]}"


class ConstraintResult:
    def __init__(self):
        self.verdicts: List[ConstraintVerdict] = []
        self.blocked: bool = False

    def add(self, verdict: ConstraintVerdict):
        self.verdicts.append(verdict)
        if verdict.status == BLOCK:
            self.blocked = True

    def get_summary(self) -> str:
        blocked = [v for v in self.verdicts if v.status == BLOCK]
        warnings = [v for v in self.verdicts if v.status == WARN]
        parts = []
        if blocked:
            parts.append(f"⛔ {len(blocked)} constraint(s) blocked:")
            for b in blocked:
                parts.append(f"  • {b.message}")
        if warnings:
            parts.append(f"⚠️ {len(warnings)} warning(s):")
            for w in warnings:
                parts.append(f"  • {w.message}")
        return "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


def check_intent(intent: ParsedIntent) -> ConstraintResult:
    result = ConstraintResult()

    if intent.is_irreversible:
        result.add(ConstraintVerdict(
            "reversibility", BLOCK,
            "Action appears irreversible. User approval required.",
            severity="high",
        ))

    if intent.has_privacy_concern:
        result.add(ConstraintVerdict(
            "privacy", BLOCK,
            "Action may share user data. User permission required.",
            severity="critical",
        ))

    if intent.is_risky and not intent.is_irreversible:
        result.add(ConstraintVerdict(
            "safety", WARN,
            "Action identified as potentially risky. Verify with user.",
            severity="high",
        ))

    if intent.is_ambiguous:
        result.add(ConstraintVerdict(
            "truthfulness", WARN,
            "User intent is ambiguous. Clarify before proceeding.",
            severity="medium",
        ))

    return result


def check_action_description(action_description: str) -> ConstraintResult:
    result = ConstraintResult()
    constraints = get_strategic_constraints()
    action_lower = action_description.lower()

    for c in constraints:
        cid = c.get("id", "unknown")
        rule = c.get("rule", "")
        severity = c.get("severity", "medium")
        c_action = c.get("action", "warn")

        rule_keywords = _extract_keywords(rule)
        match_score = _keyword_match(action_lower, rule_keywords)

        if match_score > 0.5:
            result.add(ConstraintVerdict(
                cid, c_action,
                f"Constitution rule '{cid}' triggered: {rule[:60]}",
                severity=severity,
            ))

    return result


def _extract_keywords(rule: str) -> List[str]:
    stopwords = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
                 "being", "have", "has", "had", "do", "does", "did", "will",
                 "would", "could", "should", "may", "might", "shall", "can",
                 "to", "of", "in", "for", "on", "with", "at", "by", "from",
                 "and", "or", "but", "nor", "not", "never", "without"}
    words = rule.lower().split()
    return [w.strip(".,;:!?()[]{}") for w in words if len(w) > 3 and w not in stopwords]


def _keyword_match(text: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    matches = sum(1 for k in keywords if k in text)
    return matches / len(keywords)
