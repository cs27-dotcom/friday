"""
StateEncoder — Compresses current context into a compact natural-language state summary.
Uses TiMem context + screen state + recent tool results to build S_current.
"""
import logging
import time
from typing import Optional, Dict, Any

logger = logging.getLogger("FRIDAY.WorldModel.StateEncoder")


class StateEncoder:
    def __init__(self):
        self._last_state: Optional[str] = None
        self._last_update: float = 0.0
        self._state_ttl: float = 2.0

    async def encode(
        self,
        user_query: str,
        tool_results: Optional[list] = None,
        screen_summary: Optional[str] = None,
        memory_context: Optional[str] = None,
    ) -> str:
        now = time.time()
        if self._last_state and (now - self._last_update) < self._state_ttl:
            return self._last_state

        parts = []
        parts.append(f"User intent: {user_query[:200]}")

        if screen_summary:
            parts.append(f"Screen: {screen_summary[:300]}")
        else:
            parts.append("Screen: No visual context")

        if memory_context:
            parts.append(f"Context: {memory_context[:400]}")

        if tool_results:
            last_result = tool_results[-1] if tool_results else None
            if last_result:
                parts.append(f"Last action result: {str(last_result)[:300]}")

        state = " | ".join(parts)
        self._last_state = state
        self._last_update = now
        return state

    def invalidate(self):
        self._last_state = None
        self._last_update = 0.0


state_encoder = StateEncoder()
