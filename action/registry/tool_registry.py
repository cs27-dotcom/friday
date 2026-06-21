"""
Tool Registry — FRIDAY 2030 Layer 1
====================================
Explicit registry of every callable capability with metadata.
Agent ko raw .py files nahi, registered actions dikhni chahiye.
"""
import logging
import time
import importlib
import inspect
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional, Any

logger = logging.getLogger("FRIDAY.ToolRegistry")


@dataclass
class ToolEntry:
    name: str
    description: str
    file_path: str
    function_name: str
    category: str                    # "voice" | "text" | "gui" | "memory" | "system" | "code"
    enabled: bool = True
    dependencies: list[str] = field(default_factory=list)
    health_ok: Optional[bool] = None
    health_error: str = ""
    last_health_check: float = 0.0
    latency_ms: float = 0.0


class ToolRegistry:
    """Central registry of all FRIDAY capabilities."""

    def __init__(self):
        self._tools: dict[str, ToolEntry] = {}
        self._func_map: dict[str, Callable] = {}

    def register(
        self,
        name: str,
        func: Callable,
        description: str = "",
        category: str = "system",
        dependencies: list[str] = None,
        enabled: bool = True,
    ) -> None:
        file_path = "unknown"
        function_name = name
        try:
            fn = getattr(func, 'func', func)
            module = inspect.getmodule(fn)
            file_path = getattr(module, "__file__", "unknown")
            function_name = getattr(fn, "__name__", name)
        except Exception:
            pass
        doc = description or getattr(func, 'description', None) or getattr(func, '__doc__', None) or ''
        entry = ToolEntry(
            name=name,
            description=str(doc).strip()[:200],
            file_path=file_path,
            function_name=function_name,
            category=category,
            enabled=enabled,
            dependencies=dependencies or [],
        )
        self._tools[name] = entry
        self._func_map[name] = func
        logger.debug("Tool registered: %s (%s) [%s]", name, category, file_path)

    def get(self, name: str) -> Optional[ToolEntry]:
        return self._tools.get(name)

    def get_func(self, name: str) -> Optional[Callable]:
        return self._func_map.get(name)

    def list_tools(self, category: str = "", enabled_only: bool = True) -> list[dict]:
        results = []
        for name, entry in self._tools.items():
            if enabled_only and not entry.enabled:
                continue
            if category and entry.category != category:
                continue
            results.append(asdict(entry))
        return results

    def list_categories(self) -> list[str]:
        return list({t.category for t in self._tools.values()})

    def count(self, enabled_only: bool = True) -> int:
        if enabled_only:
            return sum(1 for t in self._tools.values() if t.enabled)
        return len(self._tools)

    def disable(self, name: str) -> bool:
        if name in self._tools:
            self._tools[name].enabled = False
            logger.info("Tool disabled: %s", name)
            return True
        return False

    def enable(self, name: str) -> bool:
        if name in self._tools:
            self._tools[name].enabled = True
            logger.info("Tool enabled: %s", name)
            return True
        return False

    def health_check(self, name: str, timeout: float = 5.0) -> bool:
        entry = self._tools.get(name)
        if not entry:
            return False
        func = self._func_map.get(name)
        if func is None:
            entry.health_ok = False
            entry.health_error = "No function mapped"
            return False
        try:
            start = time.time()
            import asyncio
            if asyncio.iscoroutinefunction(func):
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(func("__health__"))
                loop.close()
            else:
                result = func("__health__")
            latency = (time.time() - start) * 1000
            entry.latency_ms = latency
            entry.health_ok = True
            entry.health_error = ""
            entry.last_health_check = time.time()
            return True
        except Exception as e:
            entry.health_ok = False
            entry.health_error = str(e)
            entry.last_health_check = time.time()
            return False

    def health_check_all(self) -> dict[str, bool]:
        results = {}
        for name in self._tools:
            results[name] = self.health_check(name)
        return results

    def export_json(self) -> list[dict]:
        return [asdict(e) for e in self._tools.values()]


# Module-level singleton
_registry = ToolRegistry()


def get_registry() -> ToolRegistry:
    return _registry


def register_tool(
    name: str = "",
    category: str = "system",
    dependencies: list[str] = None,
    enabled: bool = True,
):
    """Decorator: auto-register a function as a FRIDAY tool."""
    def decorator(func: Callable):
        tool_name = name or func.__name__
        _registry.register(
            name=tool_name,
            func=func,
            description=func.__doc__ or "",
            category=category,
            dependencies=dependencies,
            enabled=enabled,
        )
        return func
    return decorator
