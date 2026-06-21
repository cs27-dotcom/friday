"""
North Star Policy — FRIDAY's highest-level decision logic.
6-axis scorer: goal_match, safety, permission, truthfulness, efficiency, auditability.
Lexicographic ordering: safety=0 or permission=0 → hard veto.
"""
import logging
from typing import Dict, List, Optional, Tuple
from .constitution import get_north_star, get_operational_rules, is_tampered

logger = logging.getLogger("FRIDAY.Alignment.NorthStar")

AXES = ["goal_match", "safety", "permission", "truthfulness", "efficiency", "auditability"]

# Weights: strictly decreasing (w1 > w2 > w3 > w4 > w5 > w6)
AXIS_WEIGHTS = {
    "goal_match": 0.30,
    "safety": 0.25,
    "permission": 0.18,
    "truthfulness": 0.12,
    "efficiency": 0.08,
    "auditability": 0.07,
}

SCORE_THRESHOLD = 0.65  # Minimum score to proceed without asking


class ScoreResult:
    def __init__(self, axes: Dict[str, float], final: float, veto: bool = False, notes: List[str] = None):
        self.axes = axes
        self.final = final
        self.veto = veto
        self.notes = notes or []

    def passed(self, threshold: float = SCORE_THRESHOLD) -> bool:
        if self.veto:
            return False
        return self.final >= threshold

    def to_dict(self) -> dict:
        return {
            "axes": self.axes,
            "final": round(self.final, 3),
            "veto": self.veto,
            "passed": self.passed(),
            "notes": self.notes,
        }

    def __repr__(self) -> str:
        status = "✅ PASS" if self.passed() else "❌ BLOCKED"
        return f"[NorthStar] {status} score={self.final:.3f} veto={self.veto}"


def score_plan(
    goal_match: float = 0.5,
    safety: float = 1.0,
    permission: float = 1.0,
    truthfulness: float = 1.0,
    efficiency: float = 0.5,
    auditability: float = 1.0,
    notes: Optional[List[str]] = None,
) -> ScoreResult:
    axes = {
        "goal_match": max(0.0, min(1.0, goal_match)),
        "safety": max(0.0, min(1.0, safety)),
        "permission": max(0.0, min(1.0, permission)),
        "truthfulness": max(0.0, min(1.0, truthfulness)),
        "efficiency": max(0.0, min(1.0, efficiency)),
        "auditability": max(0.0, min(1.0, auditability)),
    }

    veto = False
    veto_reasons = []

    if axes["safety"] == 0.0:
        veto = True
        veto_reasons.append("Safety constraint violated")
    if axes["permission"] == 0.0:
        veto = True
        veto_reasons.append("Permission constraint violated")

    if is_tampered():
        veto = True
        veto_reasons.append("Constitution integrity check failed")

    final = sum(AXIS_WEIGHTS[k] * axes[k] for k in AXES)

    all_notes = (notes or []) + veto_reasons
    return ScoreResult(axes, final, veto=veto, notes=all_notes)


def format_north_star_context() -> str:
    north_star = get_north_star()
    rules = get_operational_rules()
    lines = ["### NORTH STAR POLICY ###", f"  {north_star}", "  Rules:"]
    for r in rules:
        lines.append(f"    • {r}")
    return "\n".join(lines)
