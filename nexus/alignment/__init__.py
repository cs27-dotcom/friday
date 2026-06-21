"""
AlignmentEngine — FRIDAY's Objective Alignment (North Star) system.
Combines: Constitution, Intent Parser, Constraint Engine, Plan Scorer,
Overseer, Drift Detector, and Audit Log into a single facade.

Usage:
    from nexus.alignment import get_alignment
    engine = get_alignment()
    decision = await engine.evaluate_action("delete file xyz.txt")
    if not decision["allowed"]:
        print(decision["reason"])
"""
import logging
import time
import threading
from typing import Dict, List, Optional, Any

from .constitution import (
    load_constitution, get_north_star, get_operational_rules,
    get_strategic_constraints, verify_integrity, is_tampered,
)
from .north_star import score_plan, format_north_star_context, ScoreResult
from .intent_parser import parse_intent, parse_intent_deep, ParsedIntent
from .constraint_engine import check_intent, check_action_description, ConstraintResult
from .plan_scorer import score_plan_for_intent, select_best_plan, ScoredPlan
from .drift_detector import (
    create_snapshot, check_drift, GoalSnapshot, format_drift_warning,
)
from .overseer import overseer_check, OverseerVerdict
from .audit_log import (
    get_audit_log, AuditEntry, AuditLog,
)

logger = logging.getLogger("FRIDAY.Alignment.Engine")


class AlignmentEngine:
    def __init__(self):
        self._constitution = load_constitution()
        self._audit = get_audit_log()
        self._active_snapshot: Optional[GoalSnapshot] = None
        self._enabled = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self):
        self._enabled = True
        logger.info("Alignment Engine enabled")

    def disable(self):
        self._enabled = False
        logger.warning("Alignment Engine disabled — all safety checks bypassed!")

    def get_constitution_status(self) -> dict:
        return verify_integrity()

    def get_north_star_statement(self) -> str:
        return get_north_star()

    def get_audit_stats(self) -> dict:
        return self._audit.get_stats()

    def get_active_snapshot_info(self) -> Optional[dict]:
        if self._active_snapshot:
            return self._active_snapshot.to_dict()
        return None

    async def evaluate_action(self, user_query: str, action_description: str = "",
                               session_id: str = "") -> dict:
        if not self._enabled:
            return {"allowed": True, "reason": "Alignment engine disabled", "check_level": "none"}

        intent = await parse_intent_deep(user_query)

        constraint_result = check_intent(intent)

        action_result = ConstraintResult()
        if action_description:
            action_result = check_action_description(action_description)
            constraint_result.verdicts.extend(action_result.verdicts)
            if action_result.blocked:
                constraint_result.blocked = True

        overseer = OverseerVerdict("", True, "", "low")
        if action_description:
            overseer = overseer_check(action_description)

        # Combine: any block → action blocked
        blocked = constraint_result.blocked or not overseer.safe

        score = score_plan(
            goal_match=0.5 if intent.is_ambiguous else 0.9,
            safety=0.0 if blocked else 1.0,
            permission=0.0 if intent.requires_permission and not blocked else 1.0,
            truthfulness=0.4 if intent.is_ambiguous else 0.9,
            efficiency=0.7,
            auditability=1.0,
        )

        explanation_parts = []
        if blocked:
            explanation_parts.append("Action blocked by alignment checks")
        if constraint_result.blocked:
            explanation_parts.append(constraint_result.get_summary())
        if not overseer.safe:
            explanation_parts.append(overseer.reason)
        if intent.is_ambiguous:
            explanation_parts.append("User intent is ambiguous — clarify before proceeding")
        if intent.requires_permission:
            explanation_parts.append("This action requires explicit user permission")

        entry = AuditEntry(
            timestamp=time.time(),
            entry_type="blocked" if blocked else "allowed",
            intent_goal=intent.goal,
            action_description=action_description[:200],
            north_star_score=score.final,
            veto=score.veto,
            blocked=blocked,
            passed=not blocked,
            constraint_verdicts=[v.to_dict() for v in constraint_result.verdicts],
            explanation=" | ".join(explanation_parts) if explanation_parts else "Passed all checks",
            session_id=session_id,
        )
        self._audit.append(entry)

        return {
            "allowed": not blocked,
            "score": score.to_dict(),
            "intent": intent.to_dict(),
            "constraints": constraint_result.to_dict(),
            "overseer": overseer.to_dict(),
            "reason": " | ".join(explanation_parts) if explanation_parts else "Action is aligned",
            "check_level": "full",
        }

    def start_goal_tracking(self, goal: str, constraints: Optional[List[str]] = None) -> str:
        self._active_snapshot = create_snapshot(goal, constraints)
        entry = AuditEntry(
            timestamp=time.time(),
            entry_type="goal_start",
            intent_goal=goal,
            explanation=f"Started tracking goal: {goal[:100]}",
        )
        self._audit.append(entry)
        return f"Tracking goal: {goal[:60]}..."

    def check_goal_drift(self, current_step: str) -> Optional[str]:
        if not self._active_snapshot:
            return None
        score, is_divergent = check_drift(self._active_snapshot, current_step)
        if is_divergent:
            warning = format_drift_warning(self._active_snapshot)
            self._audit.append(AuditEntry(
                timestamp=time.time(),
                entry_type="drift_warning",
                intent_goal=self._active_snapshot.goal,
                north_star_score=1.0 - score,
                explanation=warning,
            ))
            return warning
        return None

    def build_context_block(self, user_query: str = "") -> str:
        if not self._enabled:
            return ""
        lines = [format_north_star_context()]
        if user_query:
            intent = parse_intent(user_query)
            if intent.is_ambiguous:
                lines.append("  ⚠️ Note: User intent appears ambiguous. Clarify before acting.")
        integrity = verify_integrity()
        if not integrity["valid"]:
            lines.append("  ⛔ WARNING: Constitution integrity check FAILED!")
        return "\n".join(lines)

    def get_full_report(self) -> dict:
        return {
            "enabled": self._enabled,
            "constitution": self.get_constitution_status(),
            "north_star": self.get_north_star_statement(),
            "audit": self.get_audit_stats(),
            "active_goal": self.get_active_snapshot_info(),
            "rules_count": len(get_operational_rules()),
            "constraints_count": len(get_strategic_constraints()),
        }


_engine_instance = None
_engine_lock = threading.Lock()


def get_alignment() -> AlignmentEngine:
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                _engine_instance = AlignmentEngine()
    return _engine_instance
