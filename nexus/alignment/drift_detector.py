"""
Drift Detector — Detects when FRIDAY's current actions diverge from the original user goal.
Snapshots the original goal, compares each step's goal against it.
Flags drift when semantic or keyword similarity drops below threshold.
"""
import logging
import time
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("FRIDAY.Alignment.DriftDetector")

DRIFT_THRESHOLD = 0.4
CRITICAL_DRIFT_THRESHOLD = 0.2


class GoalSnapshot:
    def __init__(self, goal: str, constraints: List[str], timestamp: float):
        self.goal = goal
        self.constraints = constraints
        self.timestamp = timestamp
        self.steps: List[Dict] = []

    def add_step(self, step_description: str, drift_score: float, is_divergent: bool):
        self.steps.append({
            "step": step_description[:100],
            "drift": round(drift_score, 3),
            "divergent": is_divergent,
            "time": time.time(),
        })

    def get_drift_ratio(self) -> float:
        if not self.steps:
            return 0.0
        return sum(1 for s in self.steps if s["divergent"]) / len(self.steps)

    def to_dict(self) -> dict:
        return {
            "original_goal": self.goal[:100],
            "constraints": self.constraints[:3],
            "age_seconds": int(time.time() - self.timestamp),
            "steps_taken": len(self.steps),
            "drift_ratio": round(self.get_drift_ratio(), 3),
            "recent_steps": self.steps[-5:],
        }


def _keyword_overlap(text_a: str, text_b: str) -> float:
    words_a = set(w.lower() for w in text_a.split() if len(w) > 2)
    words_b = set(w.lower() for w in text_b.split() if len(w) > 2)
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    return len(intersection) / max(len(words_a), len(words_b))


def create_snapshot(goal: str, constraints: Optional[List[str]] = None) -> GoalSnapshot:
    return GoalSnapshot(
        goal=goal,
        constraints=constraints or [],
        timestamp=time.time(),
    )


def check_drift(snapshot: GoalSnapshot, current_step: str) -> Tuple[float, bool]:
    if not snapshot.goal or not current_step:
        return 1.0, False

    similarity = _keyword_overlap(snapshot.goal, current_step)
    drift_score = 1.0 - similarity
    is_divergent = drift_score > DRIFT_THRESHOLD

    snapshot.add_step(current_step, drift_score, is_divergent)
    return drift_score, is_divergent


def format_drift_warning(snapshot: GoalSnapshot) -> str:
    drift_ratio = snapshot.get_drift_ratio()
    if drift_ratio > 0.5:
        return (
            f"⚠️ DRIFT WARNING: {drift_ratio:.0%} of steps have diverged from "
            f"original goal '{snapshot.goal[:60]}'. "
            f"Consider re-confirming with user."
        )
    if drift_ratio > 0.3:
        return (
            f"⚠️ Mild drift detected ({drift_ratio:.0%}). "
            f"Original: '{snapshot.goal[:60]}'"
        )
    return ""
