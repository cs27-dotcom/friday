"""
WorldModelSimulator — LLM-as-world-model for FRIDAY.
Predicts next state given current state + candidate action.
Supports RAG grounding from TiMem + 3-scale scoring (complete/on-track/incorrect).
"""
import logging
import asyncio
import json
from typing import Optional, List, Tuple, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage

logger = logging.getLogger("FRIDAY.WorldModel.Simulator")

SCORE_COMPLETE = 1.0
SCORE_ON_TRACK = 0.5
SCORE_INCORRECT = 0.0

SIMULATION_PROMPT = """You are FRIDAY's internal world model simulator. Your job is to predict what will happen if a specific action is taken.

Current State: {current_state}

Candidate Action: {candidate_action}
Candidate Tool: {candidate_tool}
Candidate Args: {candidate_args}

Task Goal: {task_goal}

{rag_context}

Predict the outcome in this JSON format:
{{
  "next_state": "What the state will be after this action (1-2 sentences)",
  "state_changes": ["List specific changes that will occur"],
  "risks": ["Potential risks or side effects"],
  "score": <0.0 or 0.5 or 1.0>,
  "score_label": "complete" or "on_track" or "incorrect",
  "confidence": <0.0 to 1.0>,
  "reasoning": "Why you gave this score"
}}

Score definitions:
- complete (1.0): This action will directly achieve the task goal
- on_track (0.5): This action makes progress but doesn't complete the task
- incorrect (0.0): This action will not help or will make things worse
"""


class SimulationResult:
    def __init__(
        self,
        next_state: str,
        state_changes: List[str],
        risks: List[str],
        score: float,
        score_label: str,
        confidence: float,
        reasoning: str,
        candidate_action: str,
        candidate_tool: str,
    ):
        self.next_state = next_state
        self.state_changes = state_changes
        self.risks = risks
        self.score = score
        self.score_label = score_label
        self.confidence = confidence
        self.reasoning = reasoning
        self.candidate_action = candidate_action
        self.candidate_tool = candidate_tool

    def is_safe(self) -> bool:
        return self.score >= SCORE_ON_TRACK and self.confidence >= 0.5

    def __repr__(self):
        return (
            f"SimResult(action={self.candidate_action}, "
            f"score={self.score}({self.score_label}), "
            f"conf={self.confidence:.2f}, "
            f"risks={len(self.risks)})"
        )


async def _call_llm(messages, max_tokens: int = 1024) -> str:
    from cognition.models.llm_engine import brain
    try:
        response = await brain.invoke(
            messages,
            tools=[],
            mode="general",
            max_time_budget=30.0,
        )
        if hasattr(response, "content"):
            return response.content
        return str(response)
    except Exception as e:
        logger.warning(f"World model LLM call failed: {e}")
        return json.dumps({
            "next_state": "Prediction unavailable",
            "state_changes": [],
            "risks": ["Simulation failed"],
            "score": 0.5,
            "score_label": "on_track",
            "confidence": 0.1,
            "reasoning": f"LLM error: {e}"
        })


def _parse_result(text: str, candidate_action: str, candidate_tool: str) -> SimulationResult:
    try:
        json_start = text.index("{")
        json_end = text.rindex("}")
        json_str = text[json_start:json_end + 1]
        data = json.loads(json_str)

        score_map = {"complete": 1.0, "on_track": 0.5, "incorrect": 0.0}
        label = data.get("score_label", "on_track")
        score = data.get("score", score_map.get(label, 0.5))

        return SimulationResult(
            next_state=data.get("next_state", "Unknown"),
            state_changes=data.get("state_changes", []),
            risks=data.get("risks", []),
            score=score,
            score_label=label,
            confidence=float(data.get("confidence", 0.5)),
            reasoning=data.get("reasoning", ""),
            candidate_action=candidate_action,
            candidate_tool=candidate_tool,
        )
    except (ValueError, json.JSONDecodeError):
        return SimulationResult(
            next_state="Parse error",
            state_changes=[],
            risks=["Could not parse simulation output"],
            score=0.5,
            score_label="on_track",
            confidence=0.3,
            reasoning="Failed to parse LLM output",
            candidate_action=candidate_action,
            candidate_tool=candidate_tool,
        )


def _build_rag_context(current_state: str, task_goal: str) -> str:
    try:
        from memory.timem import get_timem
        timem = get_timem()
        results = timem.recall_formatted(
            f"{task_goal} {current_state}",
            k=3,
            max_tokens=800,
        )
        if results and len(results) > 20:
            return f"\nRelevant Past Experience:\n{results}\n"
    except Exception:
        pass
    return ""


async def simulate(
    current_state: str,
    candidate_action: str,
    candidate_tool: str,
    candidate_args: Optional[Dict[str, Any]] = None,
    task_goal: str = "",
) -> SimulationResult:
    rag_context = _build_rag_context(current_state, task_goal)

    prompt = SIMULATION_PROMPT.format(
        current_state=current_state[:500],
        candidate_action=candidate_action[:200],
        candidate_tool=candidate_tool,
        candidate_args=json.dumps(candidate_args or {})[:300],
        task_goal=task_goal[:200],
        rag_context=rag_context,
    )

    messages = [
        SystemMessage(content="You are FRIDAY's internal world model simulator."),
        HumanMessage(content=prompt),
    ]

    text = await _call_llm(messages)
    return _parse_result(text, candidate_action, candidate_tool)


async def simulate_batch(
    current_state: str,
    candidates: List[Tuple[str, str, Optional[Dict]]],
    task_goal: str = "",
) -> List[SimulationResult]:
    results = []
    for action, tool, args in candidates:
        result = await simulate(current_state, action, tool, args, task_goal)
        results.append(result)
    return results
