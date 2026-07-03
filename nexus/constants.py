# FRIDAY 2030 Nexus - Central Constants
import os
import json

# ─── Dynamic Config (RSI Runtime Overrides) ─────────────────────────────
_OVERRIDES = {}
_DYN_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "dynamic_config.json")

def _load_dynamic_config():
    global _OVERRIDES
    if os.path.exists(_DYN_CONFIG_PATH):
        try:
            with open(_DYN_CONFIG_PATH, "r") as f:
                cfg = json.load(f)
            _OVERRIDES = cfg.get("overrides", {})
        except Exception:
            _OVERRIDES = {}

_load_dynamic_config()

def get_override(key: str, default=None):
    return _OVERRIDES.get(key, default)

def get_all_overrides():
    return dict(_OVERRIDES)

# ─── Hardware-aware Mode Thresholds (GB) ────────────────────────────────────
# Auto-detected at boot; can be overridden via FRIDAY_MEMORY_MODE env var.
MODE_RAM_THRESHOLDS = {
    "power":  2.0,   # ≥2GB free → Full stack minus Ollama
    "normal": 0.5,   # ≥0.5GB free → ChromaDB + Qdrant ON
    "lite":   0.0,   # emergency mode
}

# Features disabled in each mode (set to False at boot)
MODE_DISABLED_FEATURES = {
    "lite":   {"llm_local_ollama", "obs_phoenix"},
    "normal": {"llm_local_ollama"},
    "power":  {"llm_local_ollama"},
}


FEATURES = {
    # ── Core ──
    "core_voice": True,
    "core_streaming_pipeline": True,
    "female_voice": True,
    "real_ai_brain": True,
    "learning_memory": True,
    "web_search": True,
    "automation": True,
    "email": True,
    "calendar": True,
    "weather": True,
    "news": True,

    # ── LLM Providers ──
    "llm_openrouter": True,
    "llm_openai": True,
    "llm_anthropic": True,
    "llm_google": False,
    "llm_grok": True,
    "llm_groq": True,
    "llm_nvidia": True,
    "llm_deepseek": True,
    "llm_opencode": True,
    "llm_local_ollama": True,
    "llm_local_llama_cpp": True,

    # ── Observability (Phase 11) ──
    "obs_langsmith": True,        # LangSmith env-var tracing
    "obs_opentelemetry": True,    # OTel SDK + OTLP exporter
    "obs_phoenix": True,          # Phoenix local trace viewer
    "obs_langfuse": True,         # Langfuse eval + prompt registry
    "obs_online_eval": True,      # LLM-as-a-Judge on every response
    "obs_memory_spans": True,     # Custom spans for memory ops
    "obs_tool_spans": True,       # Custom spans for tool execution
    "obs_guardrail_spans": True,  # Guardrail decision tracing

    # ── Recursive Self-Improvement (Phase 25) ──
    "rsi_enabled": True,          # Enable RSI auto-improvement cycles
    "rsi_config_mutations_only": True,  # Only config-level mutations (safe mode)
}

OBSERVABILITY_CONFIG = {
    "phoenix_port": 6006,
    "phoenix_host": "0.0.0.0",
    "phoenix_endpoint": "http://localhost:6006/v1/traces",
    "langsmith_project": "friday-ultimate",
    "enable_auto_instrument": True,
    "enable_online_eval": True,
    "eval_sample_rate": 0,       # 0.1 = eval 10% of responses (was 1.0 — too expensive)
    # Langfuse — set LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY in .env
    "langfuse_host": "https://cloud.langfuse.com",
    "langfuse_sample_rate": 1.0,
}

def get_system_prompt(lang_code: str = "auto") -> str:
    """
    Build FRIDAY's system prompt with dynamic language instruction.
    Falls back to polyglot for language-specific instruction injection.
    """
    try:
        from perception.polyglot import get_language_instruction
        lang_instruction = get_language_instruction(lang_code)
    except Exception:
        lang_instruction = (
            "Respond in the user's language naturally. "
            "Keep responses concise and voice-friendly."
        )
    return (
        f"You are FRIDAY, a smart and caring AI assistant created by Ayush. "
        f"{lang_instruction} "
        "Be concise, warm, and helpful. Keep responses short for voice. "
        "Address the user as 'boss', 'master', or 'Ayush' naturally."
    )

# Legacy alias — callers that import SYSTEM_PROMPT still work
SYSTEM_PROMPT = get_system_prompt()
