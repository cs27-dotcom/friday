"""
FRIDAY — OpenTelemetry + Phoenix Tracer (Advanced Observability Layer)
======================================================================
3-in-1 observability bridge:
  1. LangSmith tracing (env-var driven, zero-code)
  2. OpenTelemetry + Phoenix (local/self-hosted OTLP collector)
  3. Custom span decorators for memory / tools / guardrails

Usage:
    from nexus.observability.tracer import friday_tracer, trace, init_observability
    init_observability()           # call once at boot
    with trace("my_operation") as span:
        ...
"""

import os
import time
import logging
from functools import wraps
from typing import Optional, Callable, Dict, Any
from contextlib import contextmanager

logger = logging.getLogger("FRIDAY.Observability.OTel")

# ─── Singleton state ───────────────────────────────────────────────────────────
_otel_initialized = False
_tracer = None
_tracer_provider = None

PHOENIX_COLLECTOR_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces")


def init_observability(
    service_name: str = "friday-ultimate",
    phoenix_endpoint: str = PHOENIX_COLLECTOR_ENDPOINT,
    enable_langsmith: bool = True,
    enable_phoenix: bool = True,
):
    """
    Initialize ALL observability layers:
      1. LangSmith (env-var driven)
      2. OpenTelemetry SDK + OTLP exporter → Phoenix
      3. LangChain/LangGraph auto-instrumentation
    Call ONCE at boot time.
    """
    global _otel_initialized, _tracer, _tracer_provider

    if _otel_initialized:
        logger.debug("OTel already initialized, skipping")
        return

    started = time.time()

    # ── Layer 1: LangSmith ─────────────────────────────────────────────────
    if enable_langsmith:
        _init_langsmith()

    # ── Layer 2: OpenTelemetry SDK → Phoenix ──────────────────────────────
    if enable_phoenix:
        _tracer_provider = _init_otel_sdk(service_name, phoenix_endpoint)

    # ── Layer 3: LangChain auto-instrumentation ───────────────────────────
    _init_langchain_instrumentation()

    # ── Layer 4: Langfuse ─────────────────────────────────────────────────
    _init_langfuse()

    _otel_initialized = True
    elapsed = (time.time() - started) * 1000
    logger.info(f"Observability initialized in {elapsed:.0f}ms — Phoenix={enable_phoenix} LangSmith={enable_langsmith}")


def _init_langsmith():
    """LangSmith is purely env-var driven; just log status."""
    tracing = os.getenv("LANGSMITH_TRACING", "")
    api_key = os.getenv("LANGSMITH_API_KEY", "")
    project = os.getenv("LANGSMITH_PROJECT", "")

    if tracing and api_key:
        logger.info(f"LangSmith tracing ENABLED → project={project or '(default)'}")
    else:
        logger.info(
            "LangSmith not configured (set LANGSMITH_TRACING=true + LANGSMITH_API_KEY)"
        )


def _init_otel_sdk(service_name: str, phoenix_endpoint: str):
    """Initialize OpenTelemetry SDK with OTLP exporter targeting Phoenix."""
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    provider = TracerProvider(
        resource=Resource.create({
            "service.name": service_name,
            "service.version": "2030.0",
            "telemetry.sdk.name": "opentelemetry",
            "telemetry.sdk.language": "python",
        }),
    )

    # OTLP HTTP exporter → Phoenix (BatchSpanProcessor for non-blocking export)
    otlp_exporter = OTLPSpanExporter(endpoint=phoenix_endpoint)
    batch_processor = BatchSpanProcessor(otlp_exporter)
    provider.add_span_processor(batch_processor)

    otel_trace.set_tracer_provider(provider)
    _tracer = provider.get_tracer("friday-ultimate", "2030.0")

    logger.info(f"OTel SDK initialized → Phoenix endpoint: {phoenix_endpoint}")
    return provider


def _init_langchain_instrumentation():
    """Auto-instrument LangChain/LangGraph so every LLM call gets traced."""
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor

        LangChainInstrumentor().instrument(
            skip_dep_check=True,
            tracer_provider=_tracer_provider,
        )
        logger.info("LangChain auto-instrumentation enabled (OpenInference)")
    except Exception as e:
        logger.warning(f"LangChain instrumentation skipped: {e}")


def _init_langfuse():
    """Initialize Langfuse if keys are available and host is reachable."""
    try:
        # Check DNS before initializing (avoids noisy OTel export errors when offline)
        host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        import socket
        hostname = host.replace("https://", "").replace("http://", "").split("/")[0]
        try:
            socket.getaddrinfo(hostname, 443)
        except socket.gaierror:
            logger.info(f"Langfuse skipped — {hostname} not reachable (offline)")
            return

        from nexus.observability.langfuse_bridge import langfuse_bridge
        langfuse_bridge.init()
        if langfuse_bridge.available:
            logger.info("Langfuse tracing ENABLED")
        else:
            logger.info(f"Langfuse not configured ({langfuse_bridge.error})")
    except Exception as e:
        logger.debug(f"Langfuse init skipped: {e}")


# ─── Custom Span Helpers ──────────────────────────────────────────────────────

def _noop_tracer():
    """Return a no-op context manager when OTel is unavailable."""
    @contextmanager
    def _noop_span(*args, **kwargs):
        yield None
    return _noop_span


def get_tracer():
    """Get the FRIDAY OTel tracer (lazy init fallback). Returns no-op if OTel unavailable."""
    global _tracer
    if _tracer is None:
        try:
            from opentelemetry import trace as otel_trace
            _tracer = otel_trace.get_tracer("friday-ultimate", "2030.0")
        except ImportError:
            _tracer = _noop_tracer()
    return _tracer


@contextmanager
def trace(
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
    span_type: Optional[str] = None,
):
    """
    Context manager for creating OTel spans.
    Graceful no-op fallback when opentelemetry is not installed.
    
    Usage:
        with trace("memory.store", {"layer": "episodic"}):
            store_episode(text)
    """
    tracer = get_tracer()
    try:
        attrs = dict(attributes or {})
        if span_type:
            attrs["span.type"] = span_type

        with tracer.start_as_current_span(name, attributes=attrs or None) as span:
            try:
                yield span
            except Exception as e:
                try:
                    span.set_status(otel_status("error"))
                    span.record_exception(e)
                except Exception:
                    pass
                raise
    except AttributeError:
        # No-op fallback when tracer is not a real OTel tracer
        yield None
    except Exception:
        yield None


def otel_status(status: str):
    """Map string status to OTel StatusCode. Returns None if OTel unavailable."""
    try:
        from opentelemetry import trace as otel_trace
        mapping = {
            "ok": otel_trace.StatusCode.OK,
            "error": otel_trace.StatusCode.ERROR,
            "unset": otel_trace.StatusCode.UNSET,
        }
        return otel_trace.Status(mapping.get(status, otel_trace.StatusCode.UNSET))
    except ImportError:
        return None


def trace_function(span_name: Optional[str] = None, attributes: Optional[Dict] = None):
    """
    Decorator to trace any function as an OTel span.
    Graceful no-op when opentelemetry is not installed.
    
    Usage:
        @trace_function("memory.store_episode")
        def store_episode(text): ...
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                name = span_name or func.__name__
                with trace(name, attributes=attributes):
                    return func(*args, **kwargs)
            except Exception:
                return func(*args, **kwargs)
        return wrapper
    return decorator


def trace_async_function(span_name: Optional[str] = None, attributes: Optional[Dict] = None):
    """Async version of trace_function decorator."""
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            name = span_name or func.__name__
            with trace(name, attributes=attributes):
                return await func(*args, **kwargs)
        return wrapper
    return decorator


# ─── Convenience singleton ────────────────────────────────────────────────────
friday_tracer = get_tracer
