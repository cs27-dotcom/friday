import os
import sys
import asyncio
import time
import warnings
import importlib
import logging

# Load .env BEFORE any imports so all env vars are available
from dotenv import load_dotenv
load_dotenv("system_internal/.env", override=True)

# Fix Windows UTF-8 encoding for emoji/Hindi output
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Suppress ALL progress bars, loading messages, and warnings BEFORE any imports
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CTRANSLATE2_VERBOSITY"] = "0"
os.environ["TQDM_DISABLE"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["OMP_NUM_THREADS"] = "4"

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

# Shared VoiceEngine instance — preload once, reuse in pipeline
_SHARED_VOICE_ENGINE = None

warnings.filterwarnings("ignore", message="I/O operation on closed pipe")
warnings.filterwarnings("ignore", message="unclosed transport")

_IMPORT_LOG: list[tuple[str, float]] = []


def _timed_import(mod_name: str, attr_name: str = ""):
    t0 = time.perf_counter()
    mod = importlib.import_module(mod_name)
    elapsed = time.perf_counter() - t0
    label = f"{mod_name}.{attr_name}" if attr_name else mod_name
    _IMPORT_LOG.append((label, round(elapsed, 4)))
    if elapsed > 0.1:
        logging.getLogger("FRIDAY.Boot").info("Import %s: %.3fs", label, elapsed)
    return getattr(mod, attr_name) if attr_name else mod


def _print_import_summary():
    slow = [(n, t) for n, t in _IMPORT_LOG if t > 0.1]
    if not slow:
        return
    slow.sort(key=lambda x: -x[1])
    print(f"  Slow imports ({len(slow)}):")
    for name, sec in slow[:10]:
        print(f"    {name}: {sec:.3f}s")

# Native Python 3.14 Optimization
try:
    if hasattr(sys, 'set_lazy_imports'):
        sys.set_lazy_imports(True)
except:
    pass

sys.path.append(os.getcwd())

_VOICE_MODE = not ("--text" in sys.argv or "-t" in sys.argv)

_LAZY_REGISTRY = None
_LAZY_MANIFEST = None


def _lazy_register_tools():
    global _LAZY_REGISTRY
    if _LAZY_REGISTRY is not None:
        return _LAZY_REGISTRY
    try:
        from action.registry.tool_registry import get_registry
        from action.registry.action_bridge import get_native_tools
        reg = get_registry()
        count = 0
        for t in get_native_tools():
            tname = getattr(t, 'name', None) or getattr(t, '__name__', None) or str(t).split()[0]
            tdesc = (getattr(t, 'description', None) or getattr(t, '__doc__', None) or '')[:200]
            reg.register(name=tname, func=t, description=tdesc)
            count += 1
        _LAZY_REGISTRY = count
    except Exception:
        _LAZY_REGISTRY = 0
    return _LAZY_REGISTRY


def _lazy_build_manifest():
    global _LAZY_MANIFEST
    if _LAZY_MANIFEST is not None:
        return _LAZY_MANIFEST
    try:
        from action.registry.manifest_loader import generate_manifest, save_manifest
        if _LAZY_REGISTRY is None:
            _lazy_register_tools()
        from action.registry.tool_registry import get_registry
        reg = get_registry()
        manifest = generate_manifest(reg)
        save_manifest(manifest)
        _LAZY_MANIFEST = manifest['total_tools']
    except Exception:
        _LAZY_MANIFEST = 0
    return _LAZY_MANIFEST


_PIPELINE_STREAMING = os.getenv("FRIDAY_STREAMING_PIPELINE", "false").lower() in ("true", "1", "yes")

async def _voice_pipeline(nexus_async, loop):
    """Sequential voice pipeline (listen → think → speak)."""
    if _PIPELINE_STREAMING:
        return await _voice_pipeline_streaming(nexus_async, loop)

    global _SHARED_VOICE_ENGINE
    from perception.feedback.voice_engine import VoiceEngine

    if _SHARED_VOICE_ENGINE is None:
        _SHARED_VOICE_ENGINE = VoiceEngine()
    ve = _SHARED_VOICE_ENGINE

    try:
        from perception.announce import register_announce
        register_announce(ve.speak, loop)
    except Exception as e:
        logging.getLogger("FRIDAY").debug(f"Announce wire skipped: {e}")

    try:
        from perception.polyglot import get_greeting
        boot_greeting = get_greeting()
    except Exception:
        boot_greeting = "Namaste Master Ayush. FRIDAY 2030 online. All systems nominal."
    try:
        await ve.speak(boot_greeting)
    except Exception as e:
        logging.getLogger("FRIDAY").error("Greeting TTS failed: %s", e)

    while True:
        text = await loop.run_in_executor(None, ve.listen)
        if not text:
            continue
        text_lower = text.strip().lower()
        if text_lower in ('exit', 'shutdown', 'bye', 'alvida'):
            try:
                from perception.polyglot import get_goodbye
                await ve.speak(get_goodbye())
            except Exception as e:
                logging.getLogger("FRIDAY").error("Exit TTS failed: %s", e)
            break

        collected = []
        def cb(resp):
            if resp.startswith("[Action]:") or resp.startswith("[FRIDAY") or resp.startswith("[WARN"):
                return
            collected.append(resp)
            print(f"\r  FRIDAY: {resp[:80]}", end="", flush=True)

        await nexus_async.process_user_intent(text, cb)
        full = " ".join(collected).strip()
        if full:
            try:
                await ve.speak(full)
            except Exception as e:
                logging.getLogger("FRIDAY").error("TTS failure (continuing): %s", e)


async def _voice_pipeline_streaming(nexus_async, loop):
    """Concurrent streaming voice pipeline using Pipecat-style architecture."""
    global _SHARED_VOICE_ENGINE
    from perception.feedback.voice_engine import VoiceEngine

    if _SHARED_VOICE_ENGINE is None:
        _SHARED_VOICE_ENGINE = VoiceEngine()
    ve = _SHARED_VOICE_ENGINE

    try:
        from perception.announce import register_announce
        register_announce(ve.speak, loop)
    except Exception:
        pass

    # Preload Piper (fast, ~3s) — VAD loads in background (14s torch import)
    ve._lazy_init_piper()

    from perception.pipecat_bridge import StreamingPipeline
    pipeline = StreamingPipeline(voice_engine=ve, nexus_async=nexus_async)

    def _on_response(text: str):
        print(f"\r  FRIDAY: {text[:80]}", end="", flush=True)

    # VAD loads lazily on first voice input (via _vad_stt stage)
    await pipeline.start(_on_response)
    print("\n  🎙️  STREAMING PIPELINE ACTIVE (say 'exit' to quit)\n", flush=True)

    # Speak greeting while VAD loads in background
    try:
        from perception.polyglot import get_greeting
        boot_msg = get_greeting()
    except Exception:
        boot_msg = "Namaste master. Main FRIDAY hoon. Kaise madad kar sakta hoon?"
    try:
        await ve.speak(boot_msg)
    except Exception:
        pass

    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass
    finally:
        await pipeline.stop()

    # Graceful shutdown of background services
    try:
        from action.scheduler.scheduler_service import get_scheduler
        get_scheduler().shutdown(wait=False)
    except Exception:
        pass


async def _text_pipeline(nexus_async, loop):
    while True:
        try:
            user_signal = await loop.run_in_executor(None, input, "\nAap: ")
            if user_signal.lower() in ['exit', 'shutdown']:
                break
            await nexus_async.process_user_intent(
                user_signal,
                lambda x: print(f"\n[Nexus]: {x}")
            )
        except (KeyboardInterrupt, EOFError):
            break

    # Graceful shutdown of background services
    try:
        from action.scheduler.scheduler_service import get_scheduler
        get_scheduler().shutdown(wait=False)
    except Exception:
        pass


def boot_():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    start = time.time()

    print("\n" + "="*20, flush=True)
    print("  FRIDAY 2030  POLYGLOT ENGINE READY", flush=True)
    print("="*20, flush=True)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    _timed_import("nexus.bus.bridge")
    from nexus.bus.bridge import nexus_async

    # Lazy init everything else in background (in executor so it doesn't block the loop)
    bg_future = loop.run_in_executor(None, _lazy_startup, loop)

    _print_import_summary()

    print(f"Neural Link established in {time.time() - start:.4f}s", flush=True)
    print("Master, the bridge is non-blocking.", flush=True)

    try:
        if _VOICE_MODE:
            print("\n  🎙️  VOICE MODE AUTO-ACTIVATED", flush=True)
            print("  Speak to FRIDAY. Say 'exit' to quit.\n", flush=True)
            loop.run_until_complete(_voice_pipeline(nexus_async, loop))
        else:
            loop.run_until_complete(_text_pipeline(nexus_async, loop))
    finally:
        # Let background init finish before shutting down services
        try:
            if not bg_future.done():
                bg_future.result(timeout=5)
        except Exception:
            pass
        try:
            from action.scheduler.scheduler_service import get_scheduler
            get_scheduler().shutdown(wait=True)
        except Exception:
            pass
        pending = asyncio.all_tasks(loop)
        for t in pending:
            t.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def _lazy_startup(loop=None):
    start = time.time()
    logger = logging.getLogger("FRIDAY.Boot")

    try:
        _timed_import("nexus.watchdog.validator")
        from nexus.watchdog.validator import watchdog
        watchdog.self_heal()
    except Exception as e:
        logger.debug("Watchdog lazy: %s", e)

    try:
        _timed_import("action.registry.mcp_bridge")
        from action.registry.mcp_bridge import mcp_manager
        import asyncio
        if loop is not None:
            def _schedule_mcp():
                asyncio.ensure_future(mcp_manager.initialize())
            loop.call_soon_threadsafe(_schedule_mcp)
    except Exception as e:
        logger.debug("MCP lazy: %s", e)

    try:
        _lazy_register_tools()
    except Exception as e:
        logger.debug("ToolRegistry lazy: %s", e)

    try:
        _lazy_build_manifest()
    except Exception as e:
        logger.debug("Manifest lazy: %s", e)

    try:
        from action.registry.code_index import get_index
        idx = get_index()
        if not idx.load():
            c = idx.build()
            idx.save()
    except Exception as e:
        logger.debug("CodeIndex lazy: %s", e)

    try:
        from action.selfrepair import boot_audit
        mode = os.environ.get("SELFREPAIR_MODE", "safe")
        boot_audit(mode=mode)
    except Exception as e:
        logger.debug("BootAudit lazy: %s", e)

    # ── Start scheduler for proactive announcements ──
    try:
        from action.scheduler.scheduler_service import get_scheduler, DB_PATH
        import sqlite3
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("DELETE FROM apscheduler_jobs")
            conn.commit()
            conn.close()
        except Exception:
            pass
        scheduler = get_scheduler()
        scheduler.start()
    except Exception as e:
        logger.debug("Scheduler lazy: %s", e)

    if _VOICE_MODE:
        try:
            global _SHARED_VOICE_ENGINE
            from perception.feedback.voice_engine import VoiceEngine
            _SHARED_VOICE_ENGINE = VoiceEngine()
            _SHARED_VOICE_ENGINE._lazy_init_vad_stt()
            _SHARED_VOICE_ENGINE._lazy_init_piper()
        except Exception as e:
            logger.debug("Voice preload: %s", e)

    elapsed = time.time() - start
    logger.info("Background init completed: %.3fs", elapsed)


if __name__ == "__main__":
    boot_()
