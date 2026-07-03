"""
FRIDAY Announce — Proactive TTS Announcements
================================================
Global announce callback that scheduler jobs (and any other service)
can call to make FRIDAY speak proactively.

Usage:
    from perception.announce import announce
    announce("Boss, aapka 3 baje ka meeting hai!")

The callback is wired to VoiceEngine.speak() during boot by launcher.py.
"""

import asyncio
import logging
from typing import Optional, Callable

logger = logging.getLogger("FRIDAY.Announce")

_announce_callback: Optional[Callable] = None
_announce_loop: Optional[asyncio.AbstractEventLoop] = None


def register_announce(callback: Callable, loop: asyncio.AbstractEventLoop):
    """
    Wire the announce system to VoiceEngine.speak() + event loop.
    Called once during boot in launcher.py.
    """
    global _announce_callback, _announce_loop
    _announce_callback = callback
    _announce_loop = loop
    logger.info("Announce callback registered")


def announce(text: str) -> bool:
    """
    Proactively speak a message via FRIDAY's TTS.
    Thread-safe: scheduler/background threads can call this anytime.

    Args:
        text: Message to speak (e.g. "Boss, 3 baje ka meeting hai")

    Returns:
        True if queued successfully, False if not configured
    """
    global _announce_callback, _announce_loop
    if _announce_callback is None or _announce_loop is None:
        logger.debug(f"Announce not wired (dropping): {text[:60]}")
        return False

    async def _do_announce():
        try:
            await _announce_callback(text)
        except Exception as e:
            logger.warning(f"Announce TTS failed: {e}")

    try:
        if _announce_loop.is_running():
            _announce_loop.call_soon_threadsafe(
                lambda: asyncio.ensure_future(_do_announce(), loop=_announce_loop)
            )
            logger.info(f"Announce queued: {text[:60]}")
            return True
        else:
            logger.warning("Event loop not running, announce skipped")
            return False
    except Exception as e:
        logger.warning(f"Announce queue failed: {e}")
        return False


def is_registered() -> bool:
    """Check if announce callback has been wired."""
    return _announce_callback is not None
