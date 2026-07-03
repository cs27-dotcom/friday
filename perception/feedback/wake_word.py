"""Wake word detection using pvporcupine (offline, ~50ms detection).
Uses built-in 'jarvis' keyword — works as 'Hey FRIDAY'/Jarvis-style wake word."""
import logging
import os
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger("FRIDAY.WakeWord")

# Built-in keywords available in pvporcupine
_BUILTIN_KEYWORDS = [
    "alexa", "americano", "blueberry", "bumblebee", "computer",
    "grapefruit", "grasshopper", "hey google", "hey siri", "jarvis",
    "ok google", "picovoice", "porcupine", "terminator",
]

_WAKE_WORD = os.getenv("FRIDAY_WAKE_WORD_TEXT", "jarvis").lower().strip()
_ENABLED = os.getenv("FRIDAY_WAKE_WORD", "true").lower() in ("true", "1", "yes")


class WakeWordDetector:
    """Background thread that listens for wake word via pvporcupine."""

    def __init__(self, on_wake: Optional[Callable] = None):
        self._on_wake = on_wake
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._porcupine = None
        self._audio_stream = None

    def start(self):
        """Start wake word detection in a background thread."""
        if not _ENABLED:
            logger.info("Wake word disabled via FRIDAY_WAKE_WORD env")
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="wake-word")
        self._thread.start()
        logger.info("Wake word '%s' detector started", _WAKE_WORD)

    def stop(self):
        self._running = False
        if self._audio_stream is not None:
            try:
                self._audio_stream.close()
            except Exception:
                pass
        if self._porcupine is not None:
            try:
                self._porcupine.delete()
            except Exception:
                pass
        logger.info("Wake word detector stopped")

    def _run(self):
        import pvporcupine
        import sounddevice as sd
        import numpy as np

        try:
            if _WAKE_WORD in _BUILTIN_KEYWORDS:
                idx = _BUILTIN_KEYWORDS.index(_WAKE_WORD)
                self._porcupine = pvporcupine.create(keyword_paths=[idx])
                logger.info("Porcupine created with built-in keyword '%s'", _WAKE_WORD)
            else:
                logger.warning("Wake word '%s' not in built-in set, using jarvis", _WAKE_WORD)
                self._porcupine = pvporcupine.create(keyword_paths=[_BUILTIN_KEYWORDS.index("jarvis")])
        except Exception as e:
            logger.error("Porcupine init failed: %s", e)
            self._running = False
            return

        porcupine = self._porcupine
        sample_rate = porcupine.sample_rate
        frame_length = porcupine.frame_length

        try:
            self._audio_stream = sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
                blocksize=frame_length,
            )
            self._audio_stream.start()
        except Exception as e:
            logger.error("Wake word mic stream failed: %s", e)
            self._running = False
            return

        logger.info("Wake word detector listening (rate=%d, frame=%d)", sample_rate, frame_length)
        while self._running:
            try:
                data, _ = self._audio_stream.read(frame_length)
                pcm = data.flatten()
                result = porcupine.process(pcm)
                if result >= 0:
                    logger.info("Wake word '%s' detected!", _WAKE_WORD)
                    if self._on_wake:
                        self._on_wake()
            except Exception:
                time.sleep(0.01)
