import logging
import time
from typing import Optional

from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.VoiceTool")

_voice_engine = None

def _get_ve():
    global _voice_engine
    if _voice_engine is None:
        from perception.feedback.voice_engine import VoiceEngine
        _voice_engine = VoiceEngine()
    return _voice_engine


@tool
def speak_text(text: str) -> str:
    """Speak the given text aloud using FRIDAY's TTS engine (pyttsx3 / ElevenLabs / Edge-TTS).
    Use this whenever you need to respond with spoken audio output.
    Example: speak_text('Namaste master, main FRIDAY hoon')"""
    try:
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_get_ve().speak(text))
        loop.close()
        return f"Spoken: {text[:80]}..."
    except Exception as e:
        logger.error(f"TTS error: {e}")
        return f"TTS failed: {e}"


@tool
def stt_listen(timeout_seconds: int = 12) -> str:
    """Listen to the user's voice via microphone and convert to text using STT.
    Uses VAD (Voice Activity Detection) to detect when user starts/stops speaking.
    Returns the transcribed text or empty string if nothing heard.
    Example: stt_listen() or stt_listen(timeout_seconds=8)"""
    try:
        result = _get_ve().listen()
        if result:
            return result
        return ""
    except Exception as e:
        logger.error(f"STT error: {e}")
        return ""
