"""
Plan Scorer — Scores candidate plans against North Star 6-axis policy.
Combines: intent parsing + constraint engine + north star scoring.
"""
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from .north_star import score_plan, ScoreResult
from .intent_parser import ParsedIntent
from .constraint_engine import check_intent, ConstraintResult

logger = logging.getLogger("FRIDAY.Alignment.PlanScorer")


@dataclass
class ScoredPlan:
    plan_id: str
    description: str
    score: ScoreResult
    constraints: ConstraintResult = field(default_factory=ConstraintResult)

    def to_dict(self) -> dict:
        return {
            "plan_id": self.plan_id,
            "description": self.description[:100],
            "score": self.score.to_dict(),
            "constraints": self.constraints.to_dict(),
        }


async def score_plan_for_intent(
    plan_description: str,
    intent: ParsedIntent,
    plan_id: str = "plan_0",
) -> ScoredPlan:
    constraint_result = check_intent(intent)

    goal_match = 1.0 if intent.goal.lower() in plan_description.lower() else 0.6
    if intent.is_ambiguous:
        goal_match = min(goal_match, 0.5)

    safety = 0.0 if constraint_result.blocked else 1.0
    permission = 0.0 if intent.requires_permission and not constraint_result.blocked else 1.0
    if intent.is_irreversible:
        permission = 0.0

    truthfulness = 0.4 if intent.is_ambiguous else 0.9
    efficiency = 0.7
    auditability = 1.0

    notes = []
    if constraint_result.blocked:
        notes.append("Blocked by constraints")
    if intent.is_ambiguous:
        notes.append("Ambiguous intent — reduced goal_match and truthfulness")

    score = score_plan(
        goal_match=goal_match,
        safety=safety,
        permission=permission,
        truthfulness=truthfulness,
        efficiency=efficiency,
        auditability=auditability,
        notes=notes,
    )

    return ScoredPlan(
        plan_id=plan_id,
        description=plan_description,
        score=score,
        constraints=constraint_result,
    )


def select_best_plan(plans: List[ScoredPlan]) -> Optional[ScoredPlan]:
    if not plans:
        return None

    passing = [p for p in plans if p.score.passed()]
    if not passing:
        return None

    passing.sort(key=lambda p: p.score.final, reverse=True)
    return passing[0]
