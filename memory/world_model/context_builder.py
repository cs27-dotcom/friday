"""
ContextBuilder — Builds world model context block for LLM prompts.
Injects current simulated state + action predictions into brain_node context.
"""
import logging
from typing import Optional, List
from .mpc_planner import mpc_planner
from .simulator import SimulationResult

logger = logging.getLogger("FRIDAY.WorldModel.ContextBuilder")


def build_context_block(task_goal: str = "") -> str:
    parts = []

    last_plan = mpc_planner.get_last_plan()
    if last_plan:
        best = last_plan[0]
        parts.append("### WORLD MODEL SIMULATION ###")
        parts.append(f"Best predicted action: {best.candidate_action}")
        parts.append(f"Predicted outcome: {best.next_state[:200]}")
        parts.append(f"Confidence: {best.confidence:.2f}")
        parts.append(f"Score: {best.score_label} ({best.score})")

        if best.risks:
            parts.append("Predicted risks:")
            for risk in best.risks[:3]:
                parts.append(f"  ⚠ {risk}")

        parts.append(
            f"Simulated candidates ({len(last_plan)}): "
            + ", ".join(
                f"{r.candidate_action}({r.score_label})"
                for r in last_plan[:5]
            )
        )

    if not parts:
        return ""

    return "\n".join(parts)
