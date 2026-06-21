"""
World Model — Simulation Before Execution for FRIDAY.

Architecture (based on Dyna-Think + WebDreamer + SR²AM research):
  1. StateEncoder   → Compresses current context into compact NL state (S_current)
  2. Simulator      → LLM-as-world-model: predicts S_next = F(S_current, Action)
  3. MPCPlanner     → Propose N candidates → simulate each → score → execute best
  4. SelfRegulation → Decide when to simulate vs. act directly (SR²AM System III)
  5. ContextBuilder → Injects world model state into LLM prompts

Usage:
  from memory.world_model import get_world_model
  wm = get_world_model()
  best_action, decision = await wm.plan_and_execute(
      user_query="Chrome kholo",
      task_goal="Open Chrome browser",
      available_tools=tools,
      execute_action=my_executor,
  )
"""
import logging
import threading
import time
from typing import Optional, Any

from .state_encoder import state_encoder
from .simulator import simulate, simulate_batch, SimulationResult
from .mpc_planner import mpc_planner
from .self_regulation import decide as regulate
from .context_builder import build_context_block

logger = logging.getLogger("FRIDAY.WorldModel")


class WorldModelEngine:
    def __init__(self):
        self._last_simulation_time: float = 0.0
        self._total_simulations: int = 0
        self._enabled: bool = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self):
        self._enabled = True
        logger.info("World Model enabled")

    def disable(self):
        self._enabled = False
        logger.info("World Model disabled")

    def get_stats(self) -> dict:
        return {
            "enabled": self._enabled,
            "total_simulations": self._total_simulations,
            "last_simulation_time": self._last_simulation_time,
        }

    async def plan_and_execute(self, *args, **kwargs):
        self._total_simulations += 1
        self._last_simulation_time = time.time()
        return await mpc_planner.plan_and_execute(*args, **kwargs)

    async def simulate_action(self, *args, **kwargs) -> SimulationResult:
        self._total_simulations += 1
        return await simulate(*args, **kwargs)

    def get_best_action(self) -> Optional[Any]:
        plan = mpc_planner.get_last_plan()
        if plan:
            return plan[0]
        return None

    def build_context_block(self, task_goal: str = "") -> str:
        return build_context_block(task_goal)


_wm_instance = None
_wm_lock = threading.Lock()


def get_world_model() -> WorldModelEngine:
    global _wm_instance
    if _wm_instance is None:
        with _wm_lock:
            if _wm_instance is None:
                _wm_instance = WorldModelEngine()
    return _wm_instance
