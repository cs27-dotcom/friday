"""
FRIDAY — Langfuse Integration (Document-Matching Edition)
==========================================================
4 capabilities:
  1. Tracing — LangGraph callback handler + @observe decorator
  2. Prompt Management — versioned prompts from Langfuse Cloud
  3. Evaluation — score traces via trace ID
  4. Session Management — per-turn (normal) + per-session (autonomous)

Usage:
    from nexus.observability.langfuse_bridge import langfuse_bridge
    langfuse_bridge.init()                              # Boot-time
    langfuse_bridge.build_config(...)                   # Per-invocation config
"""

import os
import logging
from typing import Optional, Any, Dict, List
from functools import lru_cache

logger = logging.getLogger("FRIDAY.Observability.Langfuse")

# ─── Singleton state ───────────────────────────────────────────────────────────
_langfuse_client = None
_langfuse_handler = None
_langfuse_initialized = False
_langfuse_error = None


def is_available() -> bool:
    """Check if Langfuse is configured (has API keys)."""
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return bool(pk and sk)


def init(
    public_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    host: Optional[str] = None,
    sample_rate: float = 1.0,
) -> bool:
    """
    Initialize Langfuse client + CallbackHandler.
    All params optional — falls back to env vars:
      LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST

    Returns True if Langfuse initialized successfully.
    """
    global _langfuse_client, _langfuse_handler, _langfuse_initialized, _langfuse_error

    if _langfuse_initialized:
        return True

    pk = public_key or os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = secret_key or os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    h  = host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    if not pk or not sk:
        _langfuse_error = "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY not set"
        logger.info(f"Langfuse skipped — {_langfuse_error}")
        return False

    try:
        from langfuse import Langfuse, get_client
        from langfuse.langchain import CallbackHandler

        _langfuse_client = Langfuse(
            public_key=pk,
            secret_key=sk,
            host=h,
        )

        _langfuse_handler = CallbackHandler()
        _langfuse_initialized = True

        # Also init the @observe decorator context
        try:
            from langfuse.decorators import langfuse_context
            langfuse_context.configure(
                public_key=pk,
                secret_key=sk,
                host=h,
            )
        except Exception:
            pass

        logger.info(f"Langfuse initialized → {h}")
        return True

    except Exception as e:
        _langfuse_error = str(e)
        logger.warning(f"Langfuse init failed: {e}")
        return False


def get_handler():
    """Get the LangChain CallbackHandler for LangGraph tracing."""
    if not _langfuse_initialized:
        return None
    return _langfuse_handler


def get_client():
    """Get the Langfuse client instance."""
    if not _langfuse_initialized:
        return None
    return _langfuse_client


# ─── Prompt Management ─────────────────────────────────────────────────────────

@lru_cache(maxsize=32)
def _cached_get_prompt(name: str, label: str = "production"):
    """Cached prompt fetch to avoid redundant API calls."""
    client = get_client()
    if not client:
        return None
    try:
        return client.get_prompt(name, label=label)
    except Exception as e:
        logger.debug(f"Prompt fetch error ({name}/{label}): {e}")
        return None


def get_prompt(
    name: str,
    label: str = "production",
    version: Optional[int] = None,
    cache: bool = True,
) -> Optional[Any]:
    """
    Fetch a prompt from Langfuse Prompt Management.

    Args:
        name: Prompt name in Langfuse
        label: Label (production, staging, latest) — default production
        version: Specific version number (overrides label)
        cache: Use LRU cache (default True)

    Returns:
        Langfuse prompt object or None

    Usage:
        prompt = langfuse_bridge.get_prompt("friday-system")
        if prompt:
            template = prompt.get_langchain_prompt()
            # use with ChatPromptTemplate.from_template(template)
    """
    if cache and version is None:
        return _cached_get_prompt(name, label)

    client = get_client()
    if not client:
        return None
    try:
        if version is not None:
            return client.get_prompt(name, version=version)
        return client.get_prompt(name, label=label)
    except Exception as e:
        logger.debug(f"Prompt fetch error ({name}): {e}")
        return None


def list_prompts() -> List[str]:
    """List all available prompt names in Langfuse project."""
    client = get_client()
    if not client:
        return []
    try:
        prompts = client.get_prompts()
        return [p.name for p in prompts]
    except Exception as e:
        logger.debug(f"List prompts error: {e}")
        return []


# ─── Rich Metadata Convention (Document §5) ────────────────────────────────────

_BUILD_VERSION = "2030.0"


def build_metadata(
    user_id: str = "ayush",
    session_id: Optional[str] = None,
    mode: str = "normal",
    risk_level: str = "low",
    model_family: str = "openai",
    entrypoint: str = "cli",
    extra: Optional[Dict] = None,
) -> Dict:
    """
    Build rich metadata dict for every Langfuse trace.

    Required per trace:
      user_id, session_id, environment, release

    Optional per trace:
      mode (research, coding, life_coach, autonomous_agent),
      risk_level (low, medium, high),
      model_family (OpenAI, Claude, local),
      entrypoint (CLI, desktop, API)
    """
    metadata = {
        "langfuse_user_id": user_id,
        "environment": os.getenv("FRIDAY_ENV", "development"),
        "release": _BUILD_VERSION,
        "mode": mode,
        "risk_level": risk_level,
        "model_family": model_family,
        "entrypoint": entrypoint,
    }
    if session_id:
        metadata["langfuse_session_id"] = session_id
    if extra:
        metadata.update(extra)
    return metadata


def build_tags(
    mode: str = "normal",
    risk_level: str = "low",
    extra: Optional[List[str]] = None,
) -> List[str]:
    """Build tags list for Langfuse traces."""
    tags = ["friday", f"mode:{mode}", f"risk:{risk_level}"]
    if extra:
        tags.extend(extra)
    return tags


# ─── Session Management (Document §2) ─────────────────────────────────────────

_session_counter = 0


def create_session_id(session_id: Optional[str] = None) -> str:
    """
    Create a new Langfuse session ID.
    Per-turn for normal chats, per-session for autonomous missions.
    """
    global _session_counter
    if session_id:
        return session_id
    import uuid
    _session_counter += 1
    return f"friday-{uuid.uuid4().hex[:8]}-{_session_counter}"


# ─── Invocation Config Builder (Document §1, §4) ───────────────────────────────

def build_config(
    session_id: Optional[str] = None,
    user_id: str = "ayush",
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict] = None,
    mode: str = "normal",
    risk_level: str = "low",
    model_family: str = "openai",
    entrypoint: str = "cli",
) -> Dict:
    """
    Build LangGraph invocation config with callback + rich metadata.

    Per-document §1: LangChain callbacks for nested traces.
    Per-document §4: config passed per-invocation, not compile-time.
    Per-document §5: rich metadata on every trace.

    Usage:
        config = langfuse_bridge.build_config(session_id="s1", tags=["prod"])
        result = await graph.ainvoke(input, config=config)
    """
    handler = get_handler()
    if not handler:
        return {}

    cfg: Dict = {
        "callbacks": [handler],
    }

    meta = build_metadata(
        user_id=user_id,
        session_id=session_id,
        mode=mode,
        risk_level=risk_level,
        model_family=model_family,
        entrypoint=entrypoint,
        extra=metadata,
    )
    cfg["metadata"] = meta

    t = build_tags(mode=mode, risk_level=risk_level, extra=tags)
    cfg["tags"] = t

    return cfg


# ─── Trace Scoring for Eval (Document §7) ─────────────────────────────────────

def score_trace(
    trace_id: str,
    name: str,
    value: float,
    comment: Optional[str] = None,
) -> bool:
    """
    Link an evaluation score to a Langfuse trace.

    Args:
        trace_id: Langfuse trace ID to score
        name: Score name (correctness, groundedness, etc.)
        value: Score value (0.0 – 1.0)
        comment: Optional explanation

    Returns True if scored successfully.

    Per-document §7: Eval workflows linked to traces.
    """
    client = get_client()
    if not client or not trace_id:
        return False
    try:
        client.score(
            trace_id=trace_id,
            name=name,
            value=value,
            comment=comment,
        )
        return True
    except Exception as e:
        logger.debug(f"Langfuse score failed ({name}={value}): {e}")
        return False


# ─── Convenience singleton ─────────────────────────────────────────────────────

class LangfuseBridge:
    """
    High-level Langfuse integration for FRIDAY.
    Matches document spec: tracing, prompts, evals, sessions, metadata.
    """

    @property
    def available(self) -> bool:
        return _langfuse_initialized

    @property
    def error(self) -> Optional[str]:
        return _langfuse_error

    def init(self, **kwargs) -> bool:
        return init(**kwargs)

    def get_handler(self):
        return get_handler()

    def get_client(self):
        return get_client()

    def get_prompt(self, name: str, **kwargs) -> Optional[Any]:
        return get_prompt(name, **kwargs)

    def list_prompts(self) -> List[str]:
        return list_prompts()

    def create_session_id(self, session_id: Optional[str] = None) -> str:
        return create_session_id(session_id)

    def build_config(self, **kwargs) -> Dict:
        return build_config(**kwargs)

    def build_metadata(self, **kwargs) -> Dict:
        return build_metadata(**kwargs)

    def score_trace(self, trace_id: str, name: str, value: float, comment: Optional[str] = None) -> bool:
        return score_trace(trace_id, name, value, comment)

    def get_status(self) -> str:
        if self.available:
            return "Langfuse: ACTIVE (tracing + prompt management + eval)"
        return f"Langfuse: DISABLED ({_langfuse_error or 'no keys'})"


langfuse_bridge = LangfuseBridge()
