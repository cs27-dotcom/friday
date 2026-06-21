"""
MPCPlanner — Model Predictive Control planning engine for FRIDAY.
Proposes candidate actions → simulates each → scores → picks best → executes.
Receding horizon: plan H steps, execute 1, re-plan.
"""
import logging
import asyncio
import json
from typing import Optional, List, Tuple, Dict, Any, Callable

from .state_encoder import state_encoder
from .simulator import simulate_batch, SimulationResult, SCORE_ON_TRACK
from .self_regulation import decide as regulate, RegulationDecision

logger = logging.getLogger("FRIDAY.WorldModel.MPC")


def _propose_candidates(
    current_state: str,
    task_goal: str,
    available_tools: List[Any],
    num_candidates: int = 3,
) -> List[Tuple[str, str, Optional[Dict]]]:
    candidates = []
    used_names = set()

    for tool in available_tools:
        if len(candidates) >= num_candidates:
            break
        name = getattr(tool, "name", "")
        if name in used_names or not name:
            continue

        description = getattr(tool, "description", "") or ""
        relevance_score = _compute_relevance(name, description, task_goal, current_state)

        if relevance_score > 0.3:
            candidates.append((
                f"{name}: {description[:100]}",
                name,
                {},
            ))
            used_names.add(name)

    if not candidates:
        candidates.append((
            "execute_system_command: General system command execution",
            "execute_system_command",
            {},
        ))

    return candidates


def _compute_relevance(tool_name: str, description: str, goal: str, state: str) -> float:
    text = f"{tool_name} {description}".lower()
    goal_lower = goal.lower()
    state_lower = state.lower()

    score = 0.0

    goal_words = set(goal_lower.split())
    for word in goal_words:
        if len(word) > 3 and word in text:
            score += 0.2

    if tool_name.replace("_", " ") in goal_lower:
        score += 0.5

    if any(kw in text for kw in ["open", "launch", "start", "run"]):
        if any(kw in goal_lower for kw in ["open", "kholo", "launch", "start"]):
            score += 0.4

    if any(kw in text for kw in ["file", "save", "write", "create"]):
        if any(kw in goal_lower for kw in ["file", "banao", "save", "likho"]):
            score += 0.4

    return score


class MPCPlanner:
    def __init__(self):
        self._last_plan: Optional[List[SimulationResult]] = None
        self._plan_step: int = 0

    async def plan_and_execute(
        self,
        user_query: str,
        task_goal: str,
        available_tools: List[Any],
        execute_action: Callable,
        uncertainty: float = 0.0,
        past_failures: int = 0,
    ) -> Tuple[Optional[SimulationResult], RegulationDecision]:
        regulation = regulate(
            user_query=user_query,
            task_goal=task_goal,
            past_failures=past_failures,
            uncertainty=uncertainty,
        )

        if not regulation.should_simulate:
            return None, regulation

        current_state = await state_encoder.encode(
            user_query=user_query,
            memory_context=task_goal,
        )

        candidates = _propose_candidates(
            current_state=current_state,
            task_goal=task_goal,
            available_tools=available_tools,
            num_candidates=regulation.num_candidates,
        )

        logger.info(
            "MPC: Simulating %d candidates (%d-step lookahead) for: %s",
            len(candidates), regulation.lookahead_steps, task_goal[:60]
        )

        results = await simulate_batch(
            current_state=current_state,
            candidates=candidates,
            task_goal=task_goal,
        )

        if not results:
            return None, regulation

        results.sort(key=lambda r: (r.score, r.confidence), reverse=True)
        best = results[0]

        self._last_plan = results
        self._plan_step = 0

        logger.info(
            "MPC: Best action=%s score=%s conf=%.2f",
            best.candidate_action, best.score_label, best.confidence
        )

        return best, regulation

    def get_last_plan(self) -> Optional[List[SimulationResult]]:
        return self._last_plan


mpc_planner = MPCPlanner()
