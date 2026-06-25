from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

load_dotenv("system_internal/.env", override=True)

logger = logging.getLogger("FRIDAY.Cognition.Brain")
_obs = None

CONFIG_PATH = "system_internal/config/models.json"


def _get_obs():
    global _obs
    if _obs is None:
        try:
            import sys
            import os as _os

            sys.path.insert(0, _os.getcwd())
            from nexus.watchdog.observability import observability

            _obs = observability
        except Exception:
            _obs = None
    return _obs


def _load_models_config() -> dict:
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    logger.warning("models.json not found; using empty config.")
    return {"version": "0", "providers": {}, "mode_routing": {}}


_MODELS_ROOT = _load_models_config()
MODELS_CONFIG = _MODELS_ROOT.get("providers", {})
MODE_ROUTING = _MODELS_ROOT.get("mode_routing", {})


_shared_http_client = None


def _get_http_client(timeout_s: int = 180):
    global _shared_http_client
    if _shared_http_client is None:
        import httpx as _httpx
        _shared_http_client = _httpx.AsyncClient(
            timeout=_httpx.Timeout(timeout_s),
            limits=_httpx.Limits(max_keepalive_connections=5, max_connections=50),
        )
    return _shared_http_client


class DirectOpenAIProvider:
    """Custom provider using raw openai SDK — no langchain ChatOpenAI dependency.
    Skips the httpx connection pool lock issue on Python 3.13 + Windows.
    Uses shared HTTP client with keep-alive for 500ms-2s savings per call.
    """

    def __init__(self, model: str, api_key: str, base_url: str,
                 temperature: float = 0.2, timeout_s: int = 180,
                 max_retries: int = 0):
        self.model_name = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout = timeout_s
        self._max_retries = max_retries
        self._tools = []

    def bind_tools(self, tools: List[Any]):
        import copy
        new = copy.copy(self)
        new._tools = list(tools) if tools else []
        return new

    async def ainvoke(self, messages):
        from openai import AsyncOpenAI
        from langchain_core.messages import AIMessage, SystemMessage

        openai_messages = []
        for msg in messages:
            role = "assistant" if isinstance(msg, AIMessage) else \
                   "system" if isinstance(msg, SystemMessage) else "user"
            content = msg.content if hasattr(msg, "content") else str(msg)
            openai_messages.append({"role": role, "content": str(content)})

        openai_tools = None
        if self._tools:
            openai_tools = []
            for tool in self._tools:
                name = getattr(tool, "name", str(tool))
                desc = getattr(tool, "description", "")
                schema = {"type": "object", "properties": {}}
                if hasattr(tool, "args_schema") and tool.args_schema:
                    try:
                        schema = tool.args_schema.schema()
                    except Exception:
                        pass
                openai_tools.append({
                    "type": "function",
                    "function": {"name": name, "description": desc, "parameters": schema},
                })

        http_client = _get_http_client()
        client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            http_client=http_client,
            max_retries=self._max_retries,
        )
        kwargs = dict(
            model=self.model_name,
            messages=openai_messages,
            temperature=self._temperature,
        )
        if openai_tools:
            kwargs["tools"] = openai_tools

        resp = await client.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        content = choice.message.content or ""
        tool_calls = getattr(choice.message, "tool_calls", None)
        lc_tool_calls = []
        if tool_calls:
            for tc in tool_calls:
                import json as _json
                try:
                    parsed_args = _json.loads(tc.function.arguments)
                except Exception:
                    parsed_args = {}
                lc_tool_calls.append({
                    "name": tc.function.name,
                    "args": parsed_args,
                    "id": tc.id,
                    "type": "tool_call",
                })

        input_tok = resp.usage.prompt_tokens if resp.usage else 0
        output_tok = resp.usage.completion_tokens if resp.usage else 0
        return AIMessage(
            content=content,
            tool_calls=lc_tool_calls if lc_tool_calls else [],
            response_metadata={"provider": "direct"},
            usage_metadata={
                "input_tokens": input_tok,
                "output_tokens": output_tok,
                "total_tokens": input_tok + output_tok,
            },
        )


class HiveBrain:
    """
    FRIDAY Hive Brain v2
    - lazy provider initialization
    - provider-specific rate limiting
    - mode-aware routing
    - benchmark / latency / cost-aware scoring
    - context-aware routing
    - tool-aware routing
    - provider cooldown on repeated failure
    - explicit fallback execution with real provider tracking
    """

    def __init__(self):
        self.providers: Dict[str, Dict[str, Any]] = {}
        self.provider_health: Dict[str, Dict[str, Any]] = {}
        self.provider_cooldowns: Dict[str, float] = {}
        self._ollama_online_cache: Tuple[float, bool] = (0.0, False)
        try:
            self._initialize_providers()
        except Exception as e:
            logger.warning(f"HiveBrain init failed: {e}")
            self.providers = {}
            self.provider_health = {}
            self.provider_cooldowns = {}

    def _initialize_providers(self):
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            ChatOllama = None
        from openai import AsyncOpenAI as OpenAIAsyncClient

        def make_api_provider(cfg: dict, env_key: str) -> Any:
            """Create DirectOpenAIProvider instead of langchain ChatOpenAI."""
            key = (os.getenv(env_key) or "").strip()
            if not key or not cfg:
                return None
            return DirectOpenAIProvider(
                model=cfg.get("model_id"),
                api_key=key,
                base_url=cfg.get("base_url"),
                temperature=cfg.get("temperature", 0.2),
                timeout_s=cfg.get("timeout", 180),
                max_retries=cfg.get("max_retries", 0),
            )

        def register_provider(name: str, model: Any, cfg: dict):
            self.providers[name] = {
                "model": model,
                "config": cfg,
            }
            self.provider_health.setdefault(
                name,
                {
                    "calls": 0,
                    "success": 0,
                    "failures": 0,
                    "avg_latency_ms": cfg.get("avg_latency_ms", 0),
                    "last_error": "",
                    "last_used": 0.0,
                    "cooldown_until": 0.0,
                },
            )

        # 1) OLLAMA
        cfg = MODELS_CONFIG.get("ollama", {})
        if cfg:
            best_model = self._pick_best_ollama_model(cfg)
            if best_model and ChatOllama:
                register_provider(
                    "ollama",
                    ChatOllama(
                        model=best_model,
                        temperature=cfg.get("temperature", 0.2),
                        num_ctx=cfg.get("context_window", 8192),
                        num_thread=cfg.get("num_thread", 6),
                    ),
                    cfg,
                )

        # 1) ZENMUX — GLM-5.2 Free (best overall model, priority #1)
        try:
            provider = make_api_provider(MODELS_CONFIG.get("zenmux", {}), "ZENMUX_API_KEY")
            if provider:
                register_provider("zenmux", provider, MODELS_CONFIG.get("zenmux", {}))
        except Exception as e:
            logger.debug(f"ZenMux provider init skipped: {e}")

        # 2) GITHUB
        try:
            provider = make_api_provider(MODELS_CONFIG.get("github", {}), "GITHUB_TOKEN")
            if provider:
                register_provider("github", provider, MODELS_CONFIG.get("github", {}))
        except Exception as e:
            logger.debug(f"GitHub provider init skipped: {e}")

        # 3) OPENROUTER
        try:
            provider = make_api_provider(MODELS_CONFIG.get("openrouter", {}), "OPENROUTER_API_KEY")
            if provider:
                register_provider("openrouter", provider, MODELS_CONFIG.get("openrouter", {}))
        except Exception as e:
            logger.debug(f"OpenRouter provider init skipped: {e}")

        # 4) OPENCODE
        try:
            provider = make_api_provider(MODELS_CONFIG.get("opencode", {}), "OPENCODE_API_KEY")
            if provider:
                register_provider("opencode", provider, MODELS_CONFIG.get("opencode", {}))
        except Exception as e:
            logger.debug(f"Opencode provider init skipped: {e}")

        # 5) NVIDIA NIM
        try:
            provider = make_api_provider(MODELS_CONFIG.get("nvidia", {}), "NVIDIA_API_KEY")
            if provider:
                register_provider("nvidia", provider, MODELS_CONFIG.get("nvidia", {}))
        except Exception as e:
            logger.debug(f"NVIDIA provider init skipped: {e}")

        logger.info("Brain providers loaded: %s", list(self.providers.keys()))

    def _pick_best_ollama_model(self, cfg: dict) -> Optional[str]:
        preferred = [cfg.get("model_id")] + cfg.get("fallback_models", [])
        preferred = [m for m in preferred if m]

        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get("http://localhost:11434/api/tags")
                if resp.status_code == 200:
                    data = resp.json()
                    installed = [m.get("name") for m in data.get("models", []) if m.get("name")]

                    for model in preferred:
                        if model in installed:
                            return model

                    for model in preferred:
                        for installed_model in installed:
                            if installed_model.startswith(model.split(":")[0]):
                                return installed_model

                    for model in installed:
                        if "embed" not in model.lower():
                            return model
        except Exception:
            pass

        return None

    def _is_ollama_online(self) -> bool:
        now = time.time()
        last_ts, last_status = self._ollama_online_cache
        if now - last_ts < 5:
            return last_status

        online = False
        try:
            with httpx.Client(timeout=1.0) as client:
                resp = client.get("http://localhost:11434/api/tags")
                online = resp.status_code == 200
        except Exception:
            online = False

        self._ollama_online_cache = (now, online)
        return online

    def _sanitize_tools(self, tools: Optional[List[Any]]) -> List[Any]:
        if not tools:
            return []

        valid_tools = []
        for tool in tools:
            if hasattr(tool, "name") or callable(tool):
                valid_tools.append(tool)
        return valid_tools

    def _tool_names(self, tools: Optional[List[Any]]) -> List[str]:
        names: List[str] = []
        for t in tools or []:
            name = getattr(t, "name", getattr(t, "__name__", ""))
            if name:
                names.append(name)
        return names

    def _is_provider_available(self, provider_name: str) -> bool:
        if provider_name not in self.providers:
            return False
        if provider_name == "ollama":
            return self._is_ollama_online()
        return True

    def _is_provider_cooled_down(self, provider_name: str) -> bool:
        return time.time() < self.provider_cooldowns.get(provider_name, 0.0)

    def _set_cooldown(self, provider_name: str, seconds: int):
        until = time.time() + max(1, int(seconds))
        self.provider_cooldowns[provider_name] = until
        if provider_name in self.provider_health:
            self.provider_health[provider_name]["cooldown_until"] = until

    def _record_success(self, provider_name: str, latency_ms: float):
        stats = self.provider_health.setdefault(
            provider_name,
            {
                "calls": 0,
                "success": 0,
                "failures": 0,
                "avg_latency_ms": 0,
                "last_error": "",
                "last_used": 0.0,
                "cooldown_until": 0.0,
            },
        )
        stats["calls"] += 1
        stats["success"] += 1
        prev = stats.get("avg_latency_ms", 0) or 0
        if prev <= 0:
            stats["avg_latency_ms"] = latency_ms
        else:
            stats["avg_latency_ms"] = round((prev * 0.7) + (latency_ms * 0.3), 2)
        stats["last_error"] = ""
        stats["last_used"] = time.time()
        stats["cooldown_until"] = 0.0
        if provider_name in self.provider_cooldowns:
            self.provider_cooldowns.pop(provider_name, None)

    def _record_provider_health(self, provider_name: str) -> bool:
        if not self._is_provider_available(provider_name):
            return False
        if self._is_provider_cooled_down(provider_name):
            if getattr(self, "_rank_emergency", False):
                return True
            return False
        return True

    def _record_failure(self, provider_name: str, error: Exception):
        stats = self.provider_health.setdefault(
            provider_name,
            {
                "calls": 0,
                "success": 0,
                "failures": 0,
                "avg_latency_ms": 0,
                "last_error": "",
                "last_used": 0.0,
                "cooldown_until": 0.0,
            },
        )
        stats["calls"] += 1
        stats["failures"] += 1
        stats["last_error"] = str(error)
        stats["last_used"] = time.time()

        cfg = self.providers.get(provider_name, {}).get("config", {})
        threshold = int(cfg.get("failure_threshold", 1))
        cooldown_seconds = int(cfg.get("cooldown_seconds", 60))
        if stats["failures"] >= threshold:
            self._set_cooldown(provider_name, cooldown_seconds)

    def _compute_cost(self, provider_name: str, input_tok: int, output_tok: int) -> float:
        cfg = self.providers.get(provider_name, {}).get("config", {})
        cost_per_1k = float(cfg.get("cost_per_1k_tokens", 0.0))
        if cost_per_1k <= 0:
            return 0.0
        return round((input_tok + output_tok) * cost_per_1k / 1000, 6)

    def _score_provider(
        self,
        provider_name: str,
        cfg: dict,
        mode: str,
        expected_ctx_tokens: int,
        tools_count: int,
        heavy_tool_use: bool,
        needs_local_safety: bool,
    ) -> Optional[int]:
        if not self._is_provider_available(provider_name):
            return None

        is_cooled = self._is_provider_cooled_down(provider_name)
        under_emergency = getattr(self, "_rank_emergency", False)

        if is_cooled and not under_emergency:
            return None

        context_window = int(cfg.get("context_window", 8000))
        if expected_ctx_tokens > context_window:
            return None

        max_tools = int(cfg.get("max_tools", 999999))
        if tools_count > max_tools:
            return None

        if needs_local_safety and not cfg.get("is_local") and provider_name not in ("github", "opencode", "openrouter"):
            return None

        mode_cfg = MODE_ROUTING.get(mode, {})
        preferred = mode_cfg.get("preferred", [])
        min_benchmark = int(mode_cfg.get("min_benchmark", 0))
        benchmark = int(cfg.get("benchmark_score", 0))

        if benchmark < min_benchmark:
            return None

        score = 0

        if provider_name in preferred:
            score += max(0, 30 - (preferred.index(provider_name) * 8))

        capabilities = set(cfg.get("capabilities", []))
        strengths = set(cfg.get("strengths", []))
        priority = int(cfg.get("priority", 10))
        avg_latency = int(cfg.get("avg_latency_ms", 2000))
        cost = float(cfg.get("cost_per_1k_tokens", 0.0))
        mode_preference = set(cfg.get("mode_preference", []))

        score += max(0, benchmark - min_benchmark)
        score += max(0, 16 - (priority * 2))
        score -= min(12, avg_latency // 500)

        if cost == 0:
            score += 3

        if mode in mode_preference:
            score += 8

        if "text" in capabilities:
            score += 1

        if mode == "dev":
            if "coding" in capabilities:
                score += 14
            if provider_name == "opencode":
                score += 6

        elif mode == "research":
            if "reasoning" in capabilities:
                score += 10
            if "long_ctx" in capabilities:
                score += 6
            if "research" in strengths:
                score += 5

        elif mode == "long_ctx":
            if "long_ctx" in capabilities:
                score += 18
            score += min(12, context_window // 100000)

        elif mode == "vision":
            if "vision" in capabilities:
                score += 18
            if "multimodal" in capabilities:
                score += 8

        elif mode == "lifestyle":
            if cfg.get("is_local"):
                score += 10
            if "privacy" in strengths:
                score += 8

        elif mode == "general":
            score += 4
            if cfg.get("is_local"):
                score += 4

        if tools_count > 0:
            if "tools" in capabilities:
                score += 8
            else:
                score -= 6

        if heavy_tool_use and cfg.get("is_local"):
            score += 18

        if expected_ctx_tokens > 32000 and "long_ctx" in capabilities:
            score += 10

        health = self.provider_health.get(provider_name, {})
        calls = int(health.get("calls", 0))
        success = int(health.get("success", 0))
        failures = int(health.get("failures", 0))
        if calls >= 3:
            health_latency = health.get("avg_latency_ms", 0)
            if health_latency > 0:
                score -= min(12, int(health_latency) // 500)
            success_rate = success / max(1, calls)
            score += int(success_rate * 10)
            score -= min(8, failures)

        return score

    def _rank_providers(
        self,
        tools: Optional[List[Any]] = None,
        mode: str = "general",
        expected_ctx_tokens: int = 1000,
    ) -> List[Tuple[int, str, Any]]:
        valid_tools = self._sanitize_tools(tools)
        tool_names = self._tool_names(valid_tools)

        sensitive_tools = {
            "executesafecode",
            "execute_safe_code",
            "executesystemcommand",
            "execute_system_command",
            "scanscreencontent",
            "scan_screen_content",
            "autonomouscode",
            "installnewskill",
            "createtoolondemand",
        }

        heavy_tool_use = any(name in sensitive_tools for name in tool_names) or len(valid_tools) >= 10
        needs_local_safety = any(name in sensitive_tools for name in tool_names)

        candidates: List[Tuple[int, str, Any]] = []

        for provider_name, pdata in self.providers.items():
            cfg = pdata["config"]
            model = pdata["model"]

            score = self._score_provider(
                provider_name=provider_name,
                cfg=cfg,
                mode=mode,
                expected_ctx_tokens=expected_ctx_tokens,
                tools_count=len(valid_tools),
                heavy_tool_use=heavy_tool_use,
                needs_local_safety=needs_local_safety,
            )
            if score is None:
                continue

            candidates.append((score, provider_name, model))

        candidates.sort(key=lambda x: x[0], reverse=True)

        if not candidates:
            if not getattr(self, "_rank_emergency", False):
                logger.warning("No providers match constraints — retrying with cooldown bypass")
                self._rank_emergency = True
                return self._rank_providers(tools, mode, expected_ctx_tokens)
            raise RuntimeError("CRITICAL: No AI providers match the current routing constraints.")

        logger.info(
            "Routing Path: %s | Mode: %s | Ctx: %s | Tools: %s",
            [c[1] for c in candidates],
            mode,
            expected_ctx_tokens,
            tool_names,
        )

        return candidates

    def _bind_tools_to_model(self, model: Any, tools: Optional[List[Any]]):
        valid_tools = self._sanitize_tools(tools)
        if not valid_tools:
            return model
        try:
            return model.bind_tools(valid_tools)
        except Exception as e:
            logger.warning("Tool bind failed, using raw model: %s", e)
            return model

    def get_provider_health(self) -> Dict[str, Dict[str, Any]]:
        snapshot = {}
        now = time.time()
        for name, stats in self.provider_health.items():
            row = dict(stats)
            cooldown_until = self.provider_cooldowns.get(name, 0.0)
            row["cooldown_remaining_s"] = max(0, int(cooldown_until - now))
            snapshot[name] = row
        return snapshot

    async def invoke(
        self,
        messages,
        tools: Optional[List[Any]] = None,
        mode: str = "general",
        expected_ctx_tokens: int = 1000,
        max_time_budget: float = 300.0,
    ):
        started = time.time()
        success = False
        used_provider = "unknown"
        input_tok = 0
        output_tok = 0
        final_error = ""
        attempt_errors: List[str] = []
        self._rank_emergency = False

        ranked = self._rank_providers(
            tools=tools,
            mode=mode,
            expected_ctx_tokens=expected_ctx_tokens,
        )

        for attempt_idx, (_score, provider_name, model) in enumerate(ranked):
            elapsed = time.time() - started
            remaining_budget = max_time_budget - elapsed
            if remaining_budget <= 2.0:
                attempt_errors.append(f"{provider_name}: skipped (budget exhausted, {remaining_budget:.1f}s remain)")
                continue

            if not self._record_provider_health(provider_name):
                if not getattr(self, "_rank_emergency", False):
                    attempt_errors.append(f"{provider_name}: unavailable/cooldown")
                    continue

            # Exponential backoff with jitter before this attempt
            if attempt_idx > 0:
                delay = min(2.0 ** attempt_idx, 8.0) * (0.5 + random.random() * 0.5)
                logger.debug("Provider backoff %.1fs before %s (attempt %d)", delay, provider_name, attempt_idx)
                await asyncio.sleep(min(delay, remaining_budget * 0.2))

            cfg = self.providers.get(provider_name, {}).get("config", {})
            provider_timeout = min(int(cfg.get("timeout", 180)), 300)
            per_provider_budget = min(provider_timeout, max(5.0, remaining_budget - 1.0))

            runnable = self._bind_tools_to_model(model, tools)
            attempt_start = time.time()

            try:
                response = await asyncio.wait_for(
                    runnable.ainvoke(messages),
                    timeout=per_provider_budget,
                )
                used_provider = provider_name
                success = True

                try:
                    usage = getattr(response, "usage_metadata", None) or {}
                    input_tok = int(usage.get("input_tokens", 0) or 0)
                    output_tok = int(usage.get("output_tokens", 0) or 0)
                except Exception:
                    pass

                self._record_success(provider_name, (time.time() - attempt_start) * 1000)
                logger.info("BRAIN: response received from %s in %.1fs", provider_name, time.time() - attempt_start)
                try:
                    if hasattr(response, 'response_metadata'):
                        response.response_metadata = response.response_metadata or {}
                        response.response_metadata["provider"] = provider_name
                except Exception:
                    pass
                return response

            except asyncio.TimeoutError:
                self._record_failure(provider_name, TimeoutError(f"timeout after {per_provider_budget:.1f}s"))
                attempt_errors.append(f"{provider_name}: timeout ({per_provider_budget:.1f}s)")
                logger.warning("Provider %s timeout (%.1fs budget, %.1fs remaining)", provider_name, per_provider_budget, remaining_budget)

            except Exception as e:
                self._record_failure(provider_name, e)
                attempt_errors.append(f"{provider_name}: {e}")
                logger.debug("Provider %s failure trace:\n%s", provider_name, traceback.format_exc())

        # Emergency last-chance local fallback
        if "ollama" in self.providers and self._is_ollama_online():
            try:
                used_provider = "ollama"
                attempt_start = time.time()
                response = await self.providers["ollama"]["model"].ainvoke(messages)
                success = True

                try:
                    usage = getattr(response, "usage_metadata", None) or {}
                    input_tok = int(usage.get("input_tokens", 0) or 0)
                    output_tok = int(usage.get("output_tokens", 0) or 0)
                except Exception:
                    pass

                self._record_success("ollama", (time.time() - attempt_start) * 1000)
                logger.warning("Emergency fallback -> Ollama direct succeeded")
                return response

            except Exception as e:
                self._record_failure("ollama", e)
                attempt_errors.append(f"ollama_emergency: {e}")
                logger.debug("Ollama emergency fallback failure:\n%s", traceback.format_exc())

        final_error = " | ".join(attempt_errors) if attempt_errors else "Unknown routing failure"
        logger.error("All providers failed: %s", final_error)
        raise RuntimeError(f"CRITICAL: All providers failed. {final_error}")

        # no finally here because return/raise already handled below

    async def ainvoke(
        self,
        messages,
        tools: Optional[List[Any]] = None,
        mode: str = "general",
        expected_ctx_tokens: int = 1000,
        max_time_budget: float = 300.0,
    ):
        started = time.time()
        used_provider = "unknown"
        success = False
        input_tok = 0
        output_tok = 0
        error_msg = ""

        try:
            response = await self.invoke(
                messages=messages,
                tools=tools,
                mode=mode,
                expected_ctx_tokens=expected_ctx_tokens,
                max_time_budget=max_time_budget,
            )
            success = True

            try:
                usage = getattr(response, "usage_metadata", None) or {}
                input_tok = int(usage.get("input_tokens", 0) or 0)
                output_tok = int(usage.get("output_tokens", 0) or 0)
            except Exception:
                pass

            try:
                meta = getattr(response, "response_metadata", None) or {}
                used_provider = meta.get("provider", "unknown")
            except Exception:
                pass

            return response

        except Exception as e:
            error_msg = str(e)
            raise

        finally:
            latency_ms = (time.time() - started) * 1000
            tool_names = self._tool_names(tools)
            cost = self._compute_cost(used_provider, input_tok, output_tok)
            obs = _get_obs()
            if obs:
                try:
                    obs.log_invocation(
                        provider=used_provider,
                        mode=mode,
                        latency_ms=latency_ms,
                        input_tokens=input_tok,
                        output_tokens=output_tok,
                        tools=tool_names,
                        success=success,
                        error_msg=error_msg,
                        query_preview=str(messages[-1].content)[:120] if messages else "",
                        cost=cost,
                    )
                except Exception:
                    pass


class _LazyBrain:
    """Lazy proxy for HiveBrain."""

    _instance: Optional[HiveBrain] = None

    def _get(self) -> HiveBrain:
        if self._instance is None:
            logger.info("Lazy-loading HiveBrain (first use)...")
            self._instance = HiveBrain()
        return self._instance

    def __getattr__(self, name: str):
        return getattr(self._get(), name)

    def __repr__(self) -> str:
        if self._instance is None:
            return "<HiveBrain: not yet initialised>"
        return repr(self._instance)

    async def invoke(
        self,
        messages,
        tools: Optional[List[Any]] = None,
        mode: str = "general",
        expected_ctx_tokens: int = 1000,
        max_time_budget: float = 120.0,
    ):
        return await self._get().invoke(
            messages=messages,
            tools=tools,
            mode=mode,
            expected_ctx_tokens=expected_ctx_tokens,
            max_time_budget=max_time_budget,
        )

    async def ainvoke(
        self,
        messages,
        tools: Optional[List[Any]] = None,
        mode: str = "general",
        expected_ctx_tokens: int = 1000,
        max_time_budget: float = 120.0,
    ):
        return await self._get().ainvoke(
            messages=messages,
            tools=tools,
            mode=mode,
            expected_ctx_tokens=expected_ctx_tokens,
            max_time_budget=max_time_budget,
        )


brain = _LazyBrain()