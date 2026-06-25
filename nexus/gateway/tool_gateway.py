import time
import logging
import asyncio
from typing import Any, Optional, Callable
from collections import defaultdict

from nexus.observability.agent_metrics import metrics

logger = logging.getLogger("FRIDAY.Gateway.ToolGateway")

_RISK_LEVELS = {
    "read": 0,
    "soft_write": 1,
    "hard_action": 2,
    "destructive": 3,
}

_CONFIRMATION_TOOLS = {
    "delete", "remove", "wipe", "clear", "format", "overwrite",
    "execute_system_command", "run_shell_command",
    "send_whatsapp", "whatsapp_native_send",
    "phone_send_sms", "phone_make_call",
    "dev_deploy", "dev_deploy_rollback",
}

class CircuitBreaker:
    def __init__(self, threshold: int = 3, reset_after: float = 60.0):
        self._threshold = threshold
        self._reset_after = reset_after
        self._failures: dict[str, list[float]] = defaultdict(list)

    def record_failure(self, tool_name: str):
        now = time.time()
        self._failures[tool_name].append(now)
        recent = [t for t in self._failures[tool_name] if now - t < self._reset_after]
        self._failures[tool_name] = recent
        if len(recent) >= self._threshold:
            logger.warning(f"Circuit breaker opened for tool: {tool_name}")
            return True
        return False

    def is_open(self, tool_name: str) -> bool:
        now = time.time()
        recent = [t for t in self._failures.get(tool_name, []) if now - t < self._reset_after]
        return len(recent) >= self._threshold

    def reset(self, tool_name: str):
        self._failures[tool_name] = []

_circuit = CircuitBreaker()

class ToolGateway:
    def __init__(self, tools: list, permission_check: Optional[Callable] = None):
        self._tools = {t.name if hasattr(t, "name") else str(t): t for t in tools}
        self._permission = permission_check or (lambda n, a: True)
        self._audit: list[dict] = []

    def get_tools(self) -> list:
        return list(self._tools.values())

    def get_tool(self, name: str):
        return self._tools.get(name)

    async def execute(self, tool_name: str, args: dict, trace_id: Optional[str] = None) -> dict:
        start = time.time()
        result = {"success": False, "output": None, "error": None, "needs_confirmation": False}
        if _circuit.is_open(tool_name):
            result["error"] = f"Tool '{tool_name}' is temporarily unavailable (circuit breaker open)"
            metrics.count("gateway.circuit_breaker_blocked")
            return result
        tool = self._tools.get(tool_name)
        if not tool:
            result["error"] = f"Unknown tool: {tool_name}"
            metrics.count("gateway.unknown_tool")
            return result
        if not self._permission(tool_name, args):
            result["error"] = f"Permission denied for tool: {tool_name}"
            metrics.count("gateway.permission_denied")
            return result
        if tool_name in _CONFIRMATION_TOOLS:
            result["needs_confirmation"] = True
        self._audit.append({
            "tool": tool_name,
            "args": args,
            "time": time.time(),
            "trace_id": trace_id,
        })
        try:
            if hasattr(tool, "ainvoke"):
                output = await tool.ainvoke(args)
            elif hasattr(tool, "_arun"):
                output = await tool._arun(**args)
            elif hasattr(tool, "_run"):
                if asyncio.iscoroutinefunction(tool._run):
                    output = await tool._run(**args)
                else:
                    output = tool._run(**args)
            elif asyncio.iscoroutinefunction(tool):
                output = await tool(**args)
            else:
                output = tool(**args)
            result["success"] = True
            result["output"] = output
            metrics.record_latency(tool_name, time.time() - start)
        except Exception as e:
            logger.error(f"Tool '{tool_name}' failed: {e}")
            metrics.record_error(tool_name)
            _circuit.record_failure(tool_name)
            result["error"] = str(e)
        return result

    def get_audit_log(self, limit: int = 50) -> list:
        return self._audit[-limit:]

    def get_tool_stats(self) -> dict:
        stats = {}
        for name in list(_circuit._failures.keys()) + list(self._tools.keys()):
            stats[name] = {
                "available": not _circuit.is_open(name),
                "total_calls": sum(1 for a in self._audit if a["tool"] == name),
            }
        return stats