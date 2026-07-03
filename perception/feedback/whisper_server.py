"""whisper.cpp HTTP server manager + client.
Manages whisper-server.exe subprocess and provides async transcription API.
~100ms per transcription vs 500ms-1s with faster-whisper Python API."""
import asyncio
import json
import logging
import os
import subprocess
import time
import tempfile
import uuid
from typing import Optional

logger = logging.getLogger("FRIDAY.WhisperServer")

_WHISPER_DIR = os.path.join(os.getcwd(), "models", "whisper", "Release")
_WHISPER_SERVER = os.path.join(_WHISPER_DIR, "whisper-server.exe")
_WHISPER_MODEL = os.path.join(os.getcwd(), "models", "whisper", "ggml-small.bin")
_SERVER_PORT = 8081
_SERVER_URL = f"http://127.0.0.1:{_SERVER_PORT}"

_PROCESS: Optional[subprocess.Popen] = None


def is_available() -> bool:
    return os.path.isfile(_WHISPER_SERVER) and os.path.isfile(_WHISPER_MODEL)


def start_server() -> bool:
    """Start the whisper.cpp server as a background process."""
    global _PROCESS
    if _PROCESS is not None:
        return True
    if not is_available():
        logger.warning("whisper.cpp server binary or model not found")
        return False
    try:
        _PROCESS = subprocess.Popen(
            [
                _WHISPER_SERVER,
                "--model", _WHISPER_MODEL,
                "--host", "127.0.0.1",
                "--port", str(_SERVER_PORT),
                "--threads", "4",
                "--no-timestamps",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        logger.info("whisper.cpp server starting on port %d (PID %d)", _SERVER_PORT, _PROCESS.pid)
        return True
    except Exception as e:
        logger.error("whisper.cpp server start failed: %s", e)
        return False


def stop_server():
    """Stop the whisper.cpp server process."""
    global _PROCESS
    if _PROCESS is not None:
        try:
            _PROCESS.terminate()
            _PROCESS.wait(timeout=5)
        except Exception:
            _PROCESS.kill()
        _PROCESS = None
        logger.info("whisper.cpp server stopped")


async def transcribe(audio_bytes: bytes, language: str = "hi") -> Optional[str]:
    """Send audio data to whisper.cpp server and return transcribed text.
    Audio must be 16-bit PCM, 16kHz, mono WAV.
    """
    import httpx
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            data = {"language": language, "response_format": "json"}
            r = await client.post(f"{_SERVER_URL}/inference", data=data, files=files)
            if r.status_code != 200:
                logger.warning("whisper server HTTP %d: %s", r.status_code, r.text[:100])
                return None
            result = r.json()
            text = result.get("text", "").strip()
            return text if len(text) >= 2 else None
    except Exception as e:
        logger.debug("whisper server transcribe failed: %s", e)
        return None


async def transcribe_file(wav_path: str, language: str = "hi") -> Optional[str]:
    """Transcribe a WAV file via whisper.cpp server."""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=30) as client:
            with open(wav_path, "rb") as f:
                r = await client.post(
                    f"{_SERVER_URL}/inference",
                    data={"language": language, "response_format": "json"},
                    files={"file": ("audio.wav", f, "audio/wav")},
                )
            if r.status_code != 200:
                return None
            text = r.json().get("text", "").strip()
            return text if len(text) >= 2 else None
    except Exception as e:
        logger.debug("whisper server transcribe_file failed: %s", e)
        return None
