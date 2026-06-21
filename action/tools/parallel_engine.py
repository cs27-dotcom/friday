"""
FRIDAY Phase 6 — Parallel Tool Calling Engine
Run multiple FRIDAY tools simultaneously using asyncio.

Features:
- asyncio.gather() for true parallel execution
- Tool result caching (DiskCache)
- Error recovery with auto-retry
- Dynamic tool creation (LATM pattern)
- Streaming-friendly design
"""

import asyncio
import hashlib
import json
import logging
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("FRIDAY.ParallelTools")

# ─── Disk Cache ───────────────────────────────────────────────────────────────

_CACHE_DIR = Path("./data/tool_cache")
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _cache_key(tool_name: str, args: dict) -> str:
    """Create deterministic cache key."""
    data = json.dumps({"tool": tool_name, "args": args}, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()[:16]

def _cache_read(key: str, ttl: int) -> Optional[Any]:
    """Read from disk cache if not expired."""
    cache_file = _CACHE_DIR / f"{key}.json"
    if not cache_file.exists():
        return None
    try:
        with open(cache_file, encoding="utf-8") as f:
            entry = json.load(f)
        if time.time() - entry["ts"] < ttl:
            return entry["result"]
    except Exception:
        pass
    return None

def _cache_write(key: str, result: Any):
    """Write result to disk cache."""
    cache_file = _CACHE_DIR / f"{key}.json"
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "result": result}, f)
    except Exception:
        pass


# ─── Parallel Executor ────────────────────────────────────────────────────────

async def _run_tool_async(
    tool_fn: Callable,
    args: dict,
    tool_name: str,
    cache_ttl: int = 0
) -> Tuple[str, Any, Optional[str]]:
    """
    Run a single tool asynchronously.
    Returns (tool_name, result, error).
    """
    # Check cache
    if cache_ttl > 0:
        key    = _cache_key(tool_name, args)
        cached = _cache_read(key, cache_ttl)
        if cached is not None:
            logger.debug(f"Cache HIT: {tool_name}")
            return tool_name, cached, None

    try:
        # Run blocking tool in thread pool
        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: tool_fn.invoke(args))

        # Cache if requested
        if cache_ttl > 0:
            _cache_write(key, result)

        return tool_name, result, None

    except Exception as e:
        logger.error(f"Tool {tool_name} failed: {e}")
        return tool_name, None, str(e)


async def parallel_invoke(
    tool_calls: List[Dict],
    cache_ttl: int = 300,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """
    Run multiple FRIDAY tools in PARALLEL.

    Args:
        tool_calls: List of {"tool": tool_fn, "name": str, "args": dict}
        cache_ttl:  Cache results for N seconds (0 = no cache)
        timeout:    Max seconds to wait for all tools

    Returns:
        Dict mapping tool_name → result

    Example:
        results = await parallel_invoke([
            {"tool": web_search_fn, "name": "web_search", "args": {"query": "python 2025"}},
            {"tool": calc_fn,       "name": "calculate",  "args": {"expr": "2**10"}},
        ])
    """
    tasks = [
        _run_tool_async(tc["tool"], tc.get("args", {}), tc["name"], cache_ttl)
        for tc in tool_calls
    ]

    logger.info(f"Parallel execute: {[tc['name'] for tc in tool_calls]}")

    try:
        results_list = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=False),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        logger.warning(f"Parallel timeout after {timeout}s")
        return {tc["name"]: f"[TIMEOUT after {timeout}s]" for tc in tool_calls}

    output = {}
    for name, result, error in results_list:
        if error:
            output[name] = f"[ERROR: {error}]"
        else:
            output[name] = result

    logger.info(f"Parallel complete: {list(output.keys())}")
    return output


def parallel_invoke_sync(
    tool_calls: List[Dict],
    cache_ttl: int = 300,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Synchronous wrapper for parallel_invoke. Use from non-async code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Already in async context — create new event loop in thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(
                    asyncio.run,
                    parallel_invoke(tool_calls, cache_ttl, timeout)
                )
                return future.result(timeout=timeout + 5)
        else:
            return loop.run_until_complete(
                parallel_invoke(tool_calls, cache_ttl, timeout)
            )
    except Exception as e:
        logger.error(f"parallel_invoke_sync error: {e}")
        # Fallback to sequential
        results = {}
        for tc in tool_calls:
            try:
                results[tc["name"]] = tc["tool"].invoke(tc.get("args", {}))
            except Exception as ex:
                results[tc["name"]] = f"[ERROR: {ex}]"
        return results


# ─── Dynamic Tool Creator (LATM) ──────────────────────────────────────────────

_DYNAMIC_TOOLS_DIR = Path("./action/sandbox/scratch")

class DynamicToolFactory:
    """
    LATM (LLMs as Tool Makers) Pattern:
    FRIDAY generates Python tools at runtime and caches them to disk.
    """

    def __init__(self):
        self.tool_dir = _DYNAMIC_TOOLS_DIR
        self.tool_dir.mkdir(parents=True, exist_ok=True)
        self._tool_cache: Dict[str, Callable] = {}

    def _best_model(self) -> str:
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=2)
            installed = [m["name"] for m in r.json().get("models", [])]
            for c in ["llama3.1:8b", "qwen3:latest", "qwen3.5:2b"]:
                if c in installed:
                    return c
        except Exception:
            pass
        return "qwen3.5:2b"

    def _generate_tool_code(self, description: str, tool_name: str) -> str:
        """Ask LLM to write a Python tool function."""
        import httpx
        prompt = f"""Write a single Python function named `{tool_name}` for this task:

TASK: {description}

Rules:
1. Function must have type hints
2. Complete docstring with Args and Returns
3. Self-contained — no external imports beyond stdlib
4. Handle errors gracefully
5. Return a string result

Return ONLY the Python code in ```python ... ``` block:"""

        try:
            r = httpx.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": self._best_model(),
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False
                },
                timeout=60
            )
            content = r.json()["message"]["content"]
            # Extract from code block
            import re
            m = re.search(r"```python\n(.*?)```", content, re.DOTALL)
            return m.group(1).strip() if m else content.strip()
        except Exception as e:
            logger.error(f"Tool generation failed: {e}")
            return ""

    def _safe_compile(self, code: str, tool_name: str):
        """Compile generated code in restricted namespace."""
        import ast as ast_mod

        # Danger check
        dangerous = ["import os", "import subprocess", "__import__", "exec(", "eval("]
        for d in dangerous:
            if d in code:
                raise ValueError(f"Unsafe code pattern: {d}")

        # Syntax check
        ast_mod.parse(code)

        # Execute in limited namespace
        namespace = {
            "__builtins__": {
                "len": len, "range": range, "str": str, "int": int, "float": float,
                "list": list, "dict": dict, "tuple": tuple, "bool": bool,
                "print": print, "round": round, "abs": abs, "min": min, "max": max,
                "sum": sum, "enumerate": enumerate, "zip": zip, "isinstance": isinstance,
                "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
            }
        }
        exec(code, namespace)

        if tool_name not in namespace:
            raise ValueError(f"Function '{tool_name}' not found in generated code")

        return namespace[tool_name]

    def get_or_create(self, description: str, tool_name: str):
        """Get a cached tool or generate a new one via LATM."""
        # Check in-memory cache
        if tool_name in self._tool_cache:
            logger.debug(f"LATM cache hit: {tool_name}")
            return self._tool_cache[tool_name]

        # Check disk cache
        tool_file = self.tool_dir / f"{tool_name}.py"
        if tool_file.exists():
            logger.info(f"LATM disk load: {tool_name}")
            code = tool_file.read_text(encoding="utf-8")
        else:
            logger.info(f"LATM generating: {tool_name}")
            code = self._generate_tool_code(description, tool_name)
            if not code:
                raise RuntimeError(f"Failed to generate code for: {tool_name}")
            tool_file.write_text(code, encoding="utf-8")

        fn = self._safe_compile(code, tool_name)
        self._tool_cache[tool_name] = fn
        logger.info(f"LATM tool ready: {tool_name}")
        return fn

    def create_tool_description(self, tool_name: str, description: str) -> str:
        """Convenience: create tool and return its description."""
        try:
            fn = self.get_or_create(description, tool_name)
            return f"✅ Tool '{tool_name}' created and ready!\nDescription: {fn.__doc__ or description}"
        except Exception as e:
            return f"❌ Tool creation failed: {e}"


# Singleton factory
latm_factory = DynamicToolFactory()


# ─── Retry Wrapper ────────────────────────────────────────────────────────────

def with_retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Decorator for automatic retry with exponential backoff."""
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            current_delay = delay
            last_error = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt < max_attempts:
                        logger.warning(f"{fn.__name__} attempt {attempt} failed: {e}. Retry in {current_delay:.1f}s")
                        time.sleep(current_delay)
                        current_delay *= backoff
            raise RuntimeError(f"{fn.__name__} failed after {max_attempts} attempts: {last_error}")
        return wrapper
    return decorator


# ─── Tool Selection (Semantic RAG for Tools) ──────────────────────────────────

class ToolSelector:
    """
    Selects the most relevant FRIDAY tools for a query.
    Uses keyword matching (lightweight, no extra deps).
    """

    def __init__(self, tool_list: list):
        self.tools = {t.name: t for t in tool_list if hasattr(t, "name")}
        self._build_index()

    def _build_index(self):
        """Build keyword → tool index."""
        self._index: Dict[str, List[str]] = {}
        for name, tool in self.tools.items():
            doc = (tool.description or "").lower()
            for word in doc.split():
                word = word.strip(".,;:()[]")
                if len(word) > 3:
                    self._index.setdefault(word, []).append(name)

    def select(self, query: str, top_k: int = 4) -> list:
        """Return top-K most relevant tools for query."""
        query_words = [w.lower().strip(".,;:()") for w in query.split() if len(w) > 3]
        scores: Dict[str, int] = {}

        for word in query_words:
            for tool_name in self._index.get(word, []):
                scores[tool_name] = scores.get(tool_name, 0) + 1

        sorted_tools = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        selected = [self.tools[name] for name, _ in sorted_tools[:top_k] if name in self.tools]

        logger.debug(f"ToolSelector: '{query[:40]}' → {[t.name for t in selected]}")
        return selected


# ─── Public Interface ─────────────────────────────────────────────────────────

def run_parallel_tasks(tasks: List[Tuple[str, str]], tool_map: dict) -> str:
    """
    Simple interface: run multiple (tool_name, input) pairs in parallel.
    
    Args:
        tasks: List of (tool_name, input_string) tuples
        tool_map: Dict mapping tool_name → tool_fn
    
    Returns:
        Formatted results string
    """
    tool_calls = []
    for tool_name, input_val in tasks:
        if tool_name in tool_map:
            tool_calls.append({
                "tool": tool_map[tool_name],
                "name": tool_name,
                "args": {"input": input_val}
            })
        else:
            logger.warning(f"Tool not found: {tool_name}")

    if not tool_calls:
        return "No valid tools found for parallel execution."

    results = parallel_invoke_sync(tool_calls, cache_ttl=300)

    lines = [f"⚡ Parallel Results ({len(results)} tools):"]
    for name, result in results.items():
        lines.append(f"\n[{name}]\n{str(result)[:300]}")

    return "\n".join(lines)
