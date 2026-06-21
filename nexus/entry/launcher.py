import asyncio
import sys
import os
import time
import logging

# Native Python 3.14 Optimization
try:
    if hasattr(sys, 'set_lazy_imports'):
        sys.set_lazy_imports(True)
except:
    pass

sys.path.append(os.getcwd())

_VOICE_MODE = "--voice" in sys.argv or "-v" in sys.argv


async def _voice_pipeline(nexus_async, loop):
    """Run FRIDAY with mic input, STT, LLM, TTS in a continuous loop."""
    from perception.feedback.voice_engine import VoiceEngine
    ve = VoiceEngine()

    print("  Voice mode active — speak into your mic.")
    print("  Say 'exit' or 'shutdown' to quit.")

    while True:
        text = await loop.run_in_executor(None, ve.listen)
        if not text:
            continue
        text_lower = text.strip().lower()
        if text_lower in ('exit', 'shutdown', 'bye', 'alvida'):
            await ve.speak("Alvida master! Phir milte hain.")
            break

        collected = []
        def cb(resp):
            collected.append(resp)
            print(f"\r  FRIDAY: {resp[:80]}", end="", flush=True)

        await nexus_async.process_user_intent(text, cb)
        full = " ".join(collected)
        if full.strip():
            await ve.speak(full)


async def _text_pipeline(nexus_async, loop):
    """Run FRIDAY with keyboard input."""
    while True:
        try:
            user_signal = await loop.run_in_executor(None, input, "\nAap: ")
            if user_signal.lower() in ['exit', 'shutdown']:
                break
            await nexus_async.process_user_intent(
                user_signal,
                lambda x: print(f"\n[Nexus]: {x}")
            )
        except KeyboardInterrupt:
            break


def boot_():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    start = time.time()

    print("\n" + "="*20)
    print("  FRIDAY 2030  POLYGLOT ENGINE READY")
    print("="*20)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    from nexus.watchdog.validator import watchdog
    watchdog.self_heal()

    from nexus.bus.bridge import nexus_async

    from action.registry.mcp_bridge import mcp_manager
    loop.run_until_complete(mcp_manager.initialize())

    # Layer 1: Auto-register all tools in the tool registry
    try:
        from action.registry.tool_registry import get_registry
        from action.registry.action_bridge import get_native_tools
        reg = get_registry()
        for t in get_native_tools():
            tname = getattr(t, 'name', None) or getattr(t, '__name__', None) or str(t).split()[0]
            tdesc = (getattr(t, 'description', None) or getattr(t, '__doc__', None) or '')[:200]
            reg.register(name=tname, func=t, description=tdesc)
        print(f"  ToolRegistry: {reg.count()} registered")
    except Exception as _re:
        print(f"  ToolRegistry: skipped ({_re})")

    # Layer 2: Build & inject capability manifest
    try:
        from action.registry.manifest_loader import generate_manifest, save_manifest
        reg = get_registry()
        manifest = generate_manifest(reg)
        save_manifest(manifest)
        print(f"  Manifest: {manifest['total_tools']} tools, {manifest['total_modules']} modules")
    except Exception as _me:
        print(f"  Manifest: skipped ({_me})")

    # Layer 3: Prebuild code index (fast, in background)
    try:
        from action.registry.code_index import get_index
        idx = get_index()
        if not idx.load():
            count = idx.build()
            idx.save()
            print(f"  CodeIndex: {count} files indexed")
        else:
            print(f"  CodeIndex: loaded from cache")
    except Exception as _ce:
        print(f"  CodeIndex: skipped ({_ce})")

    print(f"Neural Link established in {time.time() - start:.4f}s")
    print("Master, the bridge is non-blocking.")

    if _VOICE_MODE:
        loop.run_until_complete(_voice_pipeline(nexus_async, loop))
    else:
        loop.run_until_complete(_text_pipeline(nexus_async, loop))

    loop.close()


if __name__ == "__main__":
    boot_()
