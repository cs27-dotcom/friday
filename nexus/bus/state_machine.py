import time
import logging
from enum import Enum
from typing import Optional, Callable, Dict, Any

logger = logging.getLogger("FRIDAY.Nexus.StateMachine")

class AgentState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    INTENT_LOCKED = "intent_locked"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    RESPONDING = "responding"
    DONE = "done"
    ERROR = "error"

_VALID_TRANSITIONS = {
    AgentState.IDLE: {AgentState.LISTENING},
    AgentState.LISTENING: {AgentState.TRANSCRIBING, AgentState.IDLE},
    AgentState.TRANSCRIBING: {AgentState.INTENT_LOCKED, AgentState.LISTENING, AgentState.ERROR},
    AgentState.INTENT_LOCKED: {AgentState.EXECUTING, AgentState.ERROR},
    AgentState.EXECUTING: {AgentState.VERIFYING, AgentState.RESPONDING, AgentState.ERROR},
    AgentState.VERIFYING: {AgentState.RESPONDING, AgentState.EXECUTING, AgentState.DONE, AgentState.ERROR},
    AgentState.RESPONDING: {AgentState.DONE, AgentState.ERROR},
    AgentState.DONE: {AgentState.IDLE, AgentState.LISTENING},
    AgentState.ERROR: {AgentState.IDLE, AgentState.LISTENING},
}

class EngineStateMachine:
    def __init__(self, on_transition: Optional[Callable] = None):
        self._state = AgentState.IDLE
        self._start_time = time.time()
        self._state_start = self._start_time
        self._history: list[dict] = []
        self._context: Dict[str, Any] = {}
        self._on_transition = on_transition
        self._lock = False

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def elapsed(self) -> float:
        return time.time() - self._start_time

    @property
    def state_elapsed(self) -> float:
        return time.time() - self._state_start

    @property
    def context(self) -> Dict[str, Any]:
        return self._context

    def set_context(self, key: str, value: Any):
        self._context[key] = value

    def clear_context(self):
        self._context = {}

    def transition(self, target: AgentState) -> bool:
        if self._lock and target != AgentState.ERROR:
            logger.warning(f"State machine locked, rejecting {target.value}")
            return False
        if target not in _VALID_TRANSITIONS.get(self._state, set()):
            logger.warning(f"Invalid transition: {self._state.value} -> {target.value}")
            return False
        prev = self._state
        self._state = target
        now = time.time()
        duration = now - self._state_start
        self._state_start = now
        self._history.append({
            "from": prev.value,
            "to": target.value,
            "duration_s": round(duration, 3),
            "timestamp": now,
        })
        if self._on_transition:
            try:
                self._on_transition(prev.value, target.value, duration)
            except Exception as e:
                logger.debug(f"Transition callback error: {e}")
        logger.debug(f"State: {prev.value} -> {target.value} ({duration:.2f}s)")
        return True

    def reset(self):
        self._state = AgentState.IDLE
        self._start_time = time.time()
        self._state_start = self._start_time
        self._history = []
        self._context = {}
        self._lock = False

    def lock(self):
        self._lock = True

    def unlock(self):
        self._lock = False

    def get_stats(self) -> dict:
        return {
            "state": self._state.value,
            "elapsed_s": round(self.elapsed, 2),
            "transitions": len(self._history),
            "history": self._history[-10:],
        }
