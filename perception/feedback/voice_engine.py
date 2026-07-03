import os
import re
import shutil
import logging
import tempfile
import asyncio
import time
import threading
from typing import Optional
from perception.fuzzy_matcher import match_intent

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("CTRANSLATE2_VERBOSITY", "0")

logger = logging.getLogger("FRIDAY.Perception.Voice")

_QUIET = os.getenv("FRIDAY_QUIET", "1") == "1"

def _vprint(*args, **kwargs):
    if not _QUIET:
        print(*args, **kwargs)


def _run_async_safe(coro):
    """Run an async coroutine from a sync context, safely handling
    cases where an event loop is already running in this thread."""
    try:
        asyncio.get_running_loop()
        # Loop already running — run in a fresh thread to get a clean loop
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _pool:
            return _pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


_ELEVEN_KEY = os.getenv("ELEVENLABS_API_KEY", "")
_SARVAM_KEY = os.getenv("SARVAM_API_KEY", "")
_DEEPGRAM_KEY = os.getenv("DEEPGRAM_API_KEY", "")

# ── STT config ──
_HINGLISH_MODEL_ID = "Oriserve/Whisper-Hindi2Hinglish-Prime"
_STT_MODEL = os.getenv("FRIDAY_STT_MODEL", "small").lower().strip()
_STANDARD_SIZES = {"tiny", "base", "small", "medium", "large", "large-v3", "large-v2", "distil-large-v2"}
_IS_CUSTOM_MODEL = "/" in _STT_MODEL
if not _IS_CUSTOM_MODEL and _STT_MODEL not in _STANDARD_SIZES:
    _STT_MODEL = "base"
_CONVERTED_CACHE = os.path.join(tempfile.gettempdir(), "friday_stt_converted", _STT_MODEL.replace("/", "_"))

# ── Piper TTS (local, ultra-fast) ──
_PIPER_MODEL = os.path.join(os.getcwd(), "models", "piper", "hi_IN-priyamvada-medium.onnx")
_PIPER_AVAILABLE = os.path.isfile(_PIPER_MODEL)

# ── STT config end ──


class VoiceEngine:
    """
    Multi-tier TTS (ElevenLabs > Sarvam AI > Edge-TTS) with:
    - VAD-based streaming STT (Silero VAD + faster-whisper)
    - Sentence-chunked TTS streaming
    - Barge-in (interrupt speech via VAD)
    - Porcupine wake word detection
    Female Hindi voice preferred at every tier.
    """
    # Wake-word patterns: "hey friday", "aai friday", "are friday", or just "friday"
    _WAKE_WORDS = re.compile(
        r"\b(hey\s+friday|aai\s+friday|are\s+friday|friday|he\s+friday)\b",
        re.IGNORECASE,
    )
    _WAKE_WORD_ENABLED = os.getenv("FRIDAY_WAKE_WORD", "true").lower() in ("true", "1", "yes")

    def __init__(self):
        self._lock = asyncio.Lock()
        self._vad = None
        self._stt_model = None
        self._barge_in_event = threading.Event()
        self._is_speaking = False
        self._last_speak_time = 0.0
        self._mic_cache = None
        self._use_sounddevice = True

        self._eleven = None
        self._eleven_voice = "cgSgspJ2msm6clMCkdW9"
        self._sarvam = None
        self._sarvam_speaker = "manisha"
        self._sarvam_model = "bulbul:v2"
        self._deepgram = None
        self._piper = None
        self._whisper_server_started = False

        # Wake word: fast, non-blocking
        self._wake_word_detected = threading.Event()
        self._wake_word_regex = True
        self._start_porcupine_wake()

        logger.info("VoiceEngine init complete (all heavy deps lazy)")

    def _lazy_init_eleven(self):
        if self._eleven is None and _ELEVEN_KEY:
            try:
                from elevenlabs import ElevenLabs
                self._eleven = ElevenLabs(api_key=_ELEVEN_KEY)
                logger.info("ElevenLabs connected")
            except Exception as e:
                logger.debug(f"ElevenLabs lazy: {e}")

    def _lazy_init_sarvam(self):
        if self._sarvam is None and _SARVAM_KEY:
            try:
                from sarvamai import SarvamAI
                self._sarvam = SarvamAI(api_subscription_key=_SARVAM_KEY)
                logger.info("Sarvam AI connected")
            except Exception as e:
                logger.debug(f"Sarvam lazy: {e}")

    def _lazy_init_deepgram(self):
        if self._deepgram is None and _DEEPGRAM_KEY:
            try:
                from deepgram import DeepgramClient
                self._deepgram = DeepgramClient(api_key=_DEEPGRAM_KEY)
                logger.info("Deepgram connected")
            except Exception as e:
                logger.debug(f"Deepgram lazy: {e}")

    def _lazy_start_whisper_server(self):
        if not self._whisper_server_started:
            self._whisper_server_started = True
            self._start_whisper_server()

    def cancel_speech(self):
        """Signal barge-in — stops current TTS playback."""
        self._barge_in_event.set()
        logger.info("Barge-in signalled")

    @property
    def was_interrupted(self) -> bool:
        """Check if last speak() was interrupted by barge-in."""
        return self._barge_in_event.is_set()

    # ── Repetition Guard ──────────────────────────────

    @staticmethod
    def _is_repetition_loop(text: str) -> bool:
        """Detect if transcript is a garbage repetition loop (Whisper silence hallucination)."""
        words = text.strip().split()
        if len(words) < 6:
            return False
        # Check 3-gram repetition
        for n in (3, 4, 5):
            ngrams = {}
            for i in range(len(words) - n + 1):
                key = " ".join(words[i:i+n])
                ngrams[key] = ngrams.get(key, 0) + 1
            if any(c >= 3 for c in ngrams.values()):
                return True
        return False

    # ── Sarvam STT (Hinglish codemix) ──────────────────────────────────

    async def _transcribe_sarvam(self, wav_path: str, lang_code: str = "hi-IN") -> str | None:
        """Transcribe WAV file using Sarvam saaras:v3 codemix mode (multilingual)."""
        if not self._sarvam:
            return None
        try:
            import httpx
            with open(wav_path, "rb") as f:
                audio_bytes = f.read()
            r = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: httpx.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers={"api-subscription-key": _SARVAM_KEY},
                    data={
                        "model": "saaras:v3",
                        "mode": "codemix",
                        "language_code": lang_code,
                        "with_timestamps": "false",
                    },
                    files={"file": ("audio.wav", audio_bytes, "audio/wav")},
                    timeout=30,
                ),
            )
            if r.status_code != 200:
                logger.warning("Sarvam STT HTTP %d: %s", r.status_code, r.text[:200])
                return None
            data = r.json()
            text = data.get("transcript", "").strip()
            if len(text) < 2:
                return None
            return text
        except Exception as e:
            logger.warning(f"Sarvam STT failed: {e}")
            return None

    # ── Deepgram STT ──────────────────────────────────

    async def _transcribe_deepgram(self, wav_path: str, lang_code: str = "hi") -> str | None:
        """Transcribe WAV file using Deepgram REST API (nova-3, multilingual)."""
        with open(wav_path, "rb") as f:
            audio_bytes = f.read()
        try:
            response = self._deepgram.listen.v1.media.transcribe_file(
                request=audio_bytes,
                language=lang_code,
                model="nova-3",
                punctuate=True,
                smart_format=True,
            )
        except TypeError:
            import httpx
            r = httpx.post(
                "https://api.deepgram.com/v1/listen",
                headers={"Authorization": f"Token {self._deepgram.api_key}",
                         "Content-Type": "audio/wav"},
                params={
                    "model": "nova-3",
                    "language": lang_code,
                    "punctuate": "true",
                    "smart_format": "true",
                },
                content=audio_bytes,
                timeout=30,
            )
            if r.status_code != 200:
                logger.warning("Deepgram HTTP %d: %s", r.status_code, r.text[:200])
                return None
            data = r.json()
            try:
                return data["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
            except Exception:
                return None
        if not response or not response.results:
            return None
        channels = response.results.channels
        if not channels:
            return None
        alt = channels[0].alternatives
        if not alt:
            return None
        text = alt[0].transcript.strip()
        if len(text) < 2:
            return None
        return text

    # ── TTS (Sentence-chunked streaming) ───────────────

    @staticmethod
    def _split_sentences(text: str):
        """Split text into sentences for chunked TTS."""
        import re
        raw = re.split(r'(?<=[.?!।\n])\s+', text)
        chunks = []
        for part in raw:
            part = part.strip()
            if not part:
                continue
            # Keep sub-500 char chunks (ElevenLabs limit)
            while len(part) > 500:
                idx = part.rfind(' ', 0, 500)
                if idx < 1:
                    idx = 450
                chunks.append(part[:idx].strip())
                part = part[idx:].strip()
            if part:
                chunks.append(part)
        return chunks if chunks else [text]

    async def speak(self, text: str):
        if not text or not text.strip():
            return
        async with self._lock:
            self._barge_in_event.clear()
            self._is_speaking = True
            logger.info(f"Speaking: {text[:60]}...")

            # ── Polyglot: resolve TTS language + speaker from session ──
            tts_lang = "hi-IN"
            tts_speaker = self._sarvam_speaker
            tts_edge_voice = None
            try:
                from perception.polyglot import get_response_language, get_tts_speaker, get_edge_voice
                tts_lang = get_response_language()
                tts_speaker = get_tts_speaker()
                tts_edge_voice = get_edge_voice()
            except Exception as e:
                logger.debug(f"Polyglot TTS config skipped: {e}")

            sentences = self._split_sentences(text)
            start = time.time()
            logger.info(f"  TTS streaming: {len(sentences)} sentences (lang={tts_lang})")

            for idx, sentence in enumerate(sentences):
                if self._barge_in_event.is_set():
                    logger.info(f"  TTS interrupted at sentence {idx+1}")
                    break
                elapsed = time.time() - start
                logger.info(f"  TTS sentence {idx+1}/{len(sentences)} at {elapsed:.1f}s")
                ok = False

                # Tier 0: Piper TTS (local, <200ms, fastest)
                if not ok:
                    ok = await self._speak_piper(sentence)

                if not ok:
                    self._lazy_init_eleven()
                    if self._eleven:
                        try:
                            await self._speak_eleven(sentence)
                            ok = True
                        except Exception as e:
                            logger.warning(f"ElevenLabs chunk {idx} failed: {e}")

                if not ok:
                    self._lazy_init_sarvam()
                    if self._sarvam:
                        try:
                            await self._speak_sarvam(sentence, lang_code=tts_lang, speaker=tts_speaker)
                            ok = True
                        except Exception as e:
                            logger.warning(f"Sarvam chunk {idx} failed: {e}")

                if not ok:
                    try:
                        await self._speak_edge(sentence, voice=tts_edge_voice)
                    except Exception as e:
                        logger.error(f"All TTS backends failed for chunk {idx}: {e}")

            self._is_speaking = False
            self._last_speak_time = time.time()

    async def _speak_eleven(self, text: str):
        from elevenlabs import VoiceSettings
        import uuid
        import asyncio as _a
        def _generate():
            audio = self._eleven.text_to_speech.convert(
                text=text[:500],
                voice_id=self._eleven_voice,
                model_id="eleven_multilingual_v2",
                voice_settings=VoiceSettings(
                    stability=0.1,
                    similarity_boost=0.95,
                    style=0.6,
                    use_speaker_boost=True,
                ),
            )
            tag = uuid.uuid4().hex[:8]
            tmp = os.path.join(tempfile.gettempdir(), f"friday_eleven_{tag}.mp3")
            with open(tmp, "wb") as f:
                for chunk in audio:
                    f.write(chunk)
            return tmp
        tmp = await _a.get_event_loop().run_in_executor(None, _generate)
        await self._play_mp3(tmp)
        try: os.remove(tmp)
        except: pass

    async def _speak_sarvam(self, text: str, lang_code: str = "hi-IN", speaker: str = None):
        import base64
        import uuid
        import asyncio as _a
        if speaker is None:
            speaker = self._sarvam_speaker
        def _generate():
            response = self._sarvam.text_to_speech.convert(
                text=text[:500],
                target_language_code=lang_code,
                model=self._sarvam_model,
                speaker=speaker,
            )
            audio_bytes = base64.b64decode(response.audios[0])
            tag = uuid.uuid4().hex[:8]
            tmp = os.path.join(tempfile.gettempdir(), f"friday_sarvam_{tag}.wav")
            with open(tmp, "wb") as f:
                f.write(audio_bytes)
            return tmp
        tmp = await _a.get_event_loop().run_in_executor(None, _generate)
        await self._play_mp3(tmp)
        try: os.remove(tmp)
        except: pass

    def _lazy_init_piper(self):
        """Lazy-load Piper TTS voice model on first use."""
        if self._piper is None and _PIPER_AVAILABLE:
            try:
                from piper.voice import PiperVoice
                self._piper = PiperVoice.load(_PIPER_MODEL)
                logger.info("Piper TTS loaded (priyamvada, Hindi female)")
            except Exception as e:
                logger.warning(f"Piper TTS init failed: {e}")

    async def _speak_piper(self, text: str) -> bool:
        """Local Piper TTS — <200ms synthesis, no network, no file I/O.
        Returns True if played successfully."""
        import sounddevice as sd
        import numpy as np
        self._lazy_init_piper()
        if self._piper is None:
            return False
        try:
            chunks = list(self._piper.synthesize(text))
            if not chunks:
                return False
            raw = b"".join(c.audio_int16_bytes for c in chunks)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            sr = getattr(self._piper.config, 'sample_rate', 16000)
            OUTPUT_DEV = self._get_output_device()
            sd.play(audio, sr, device=OUTPUT_DEV)
            duration = len(audio) / sr
            deadline = time.time() + duration + 0.2
            while time.time() < deadline:
                if self._barge_in_event.is_set():
                    sd.stop()
                    return True
                await asyncio.sleep(0.05)
            sd.stop()
            return True
        except Exception as e:
            logger.debug(f"Piper TTS failed: {e}")
            return False

    async def _speak_edge(self, text: str, voice: str = None):
        import edge_tts
        import uuid
        if voice is None:
            try:
                from perception.polyglot import get_edge_voice
                voice = get_edge_voice()
            except Exception:
                voice = "hi-IN-SwaraNeural"
        tag = uuid.uuid4().hex[:8]
        tmp = os.path.join(tempfile.gettempdir(), f"friday_speak_{tag}.mp3")
        communicate = edge_tts.Communicate(text, voice=voice)
        await communicate.save(tmp)
        await self._play_mp3(tmp)
        try: os.remove(tmp)
        except: pass

    async def _speak_edge_stream(self, text: str, voice: str = None) -> bool:
        """Stream Edge-TTS audio directly to sounddevice (no file save).
        Returns True if played successfully, False on failure."""
        # Try local Piper first (fastest)
        if await self._speak_piper(text):
            return True
        import edge_tts
        import numpy as np
        import io
        import sounddevice as sd
        try:
            if voice is None:
                from perception.polyglot import get_edge_voice
                voice = get_edge_voice()
            communicate = edge_tts.Communicate(text, voice or "hi-IN-SwaraNeural")
            OUTPUT_DEV = self._get_output_device()
            audio_chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_chunks.append(chunk["data"])
            if not audio_chunks:
                return False
            import soundfile as sf
            raw = b"".join(audio_chunks)
            data, sr = sf.read(io.BytesIO(raw))
            if data.ndim > 1:
                data = data.mean(axis=1)
            sd.play(data, sr, device=OUTPUT_DEV)
            duration = len(data) / sr
            deadline = time.time() + duration + 0.2
            while time.time() < deadline:
                if self._barge_in_event.is_set():
                    sd.stop()
                    return True
                await asyncio.sleep(0.05)
            sd.stop()
            return True
        except Exception as e:
            logger.debug(f"Edge-TTS stream failed, falling back: {e}")
            return False

    async def _play_mp3(self, path: str):
        """Play audio with barge-in monitoring via sounddevice + VAD.
        Uses Realtek speaker (dev=4) instead of FxSound default to avoid mic lockup."""
        try:
            import sounddevice as sd
            import soundfile as sf
            import numpy as np

            OUTPUT_DEV = self._get_output_device()
            wav_path = path
            if not wav_path.lower().endswith('.wav'):
                wav_path = path.replace('.mp3', '.wav').replace('.MP3', '.wav')
                ffmpeg_bin = shutil.which("ffmpeg")
                if not ffmpeg_bin:
                    for p in [
                        os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "ffmpeg", "bin", "ffmpeg.exe"),
                        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe", "ffmpeg-8.1.2-full_build", "bin", "ffmpeg.exe"),
                    ]:
                        if os.path.isfile(p):
                            ffmpeg_bin = p
                            break
                if not ffmpeg_bin:
                    raise FileNotFoundError("ffmpeg not found on PATH or common locations")
                proc = await asyncio.create_subprocess_exec(
                    ffmpeg_bin, "-y", "-i", path, "-ar", "44100", "-ac", "2",
                    "-f", "wav", wav_path,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await proc.wait()
            data, sr = sf.read(wav_path)

            if data.ndim > 1:
                data = data.mean(axis=1)

            sd.play(data, sr, device=OUTPUT_DEV)
            duration = len(data) / sr if sr > 0 else 2.0
            logger.info("  Playback %.2fs @ %dHz (dev=%d)", duration, sr, OUTPUT_DEV)

            # Barge-in monitor (optional — failures don't break playback)
            def _barge_callback(indata, frames, time_info, status):
                if self._barge_in_event.is_set():
                    return
                if self._vad is not None:
                    try:
                        audio_mono = indata.mean(axis=1) if indata.ndim > 1 else indata
                        audio_tensor = torch.from_numpy(audio_mono.astype(np.float32))
                        prob = self._vad(audio_tensor, 16000).item()
                        if prob >= 0.5:
                            self._barge_in_event.set()
                            sd.stop()
                    except Exception:
                        pass

            barge_stream = None
            try:
                import torch  # noqa: F401  (used inside callback)
                barge_stream = sd.InputStream(
                    samplerate=16000, channels=1,
                    callback=_barge_callback, blocksize=512
                )
                barge_stream.start()
            except Exception:
                pass

            # Wait for playback to finish using elapsed time (reliable across APIs)
            deadline = time.time() + duration + 0.2
            while time.time() < deadline:
                if self._barge_in_event.is_set():
                    sd.stop()
                    break
                await asyncio.sleep(0.05)

            sd.stop()
            if barge_stream is not None:
                try:
                    barge_stream.stop()
                    barge_stream.close()
                except Exception:
                    pass

            try:
                if wav_path != path:
                    os.remove(wav_path)
            except Exception:
                pass

        except Exception as e:
            logger.error(f"Playback Error: {e}")
            try:
                import os as _os
                _os.startfile(path)
            except Exception:
                pass

    # ── Whisper.cpp server (faster than faster-whisper) ──
    def _start_whisper_server(self):
        """Start whisper.cpp HTTP server in background (if not already running)."""
        from perception.feedback.whisper_server import start_server, is_available
        if is_available():
            start_server()

    def _start_porcupine_wake(self):
        """Start Porcupine wake word detector in background thread."""
        try:
            import pvporcupine
            import sounddevice as sd
            import numpy as np
            import threading as _t

            wk = os.getenv("FRIDAY_WAKE_WORD_TEXT", "jarvis").lower().strip()
            builtins = ["alexa", "americano", "blueberry", "bumblebee", "computer",
                        "grapefruit", "grasshopper", "hey google", "hey siri", "jarvis",
                        "ok google", "picovoice", "porcupine", "terminator"]
            if wk not in builtins:
                wk = "jarvis"
            idx = builtins.index(wk)

            porcupine = pvporcupine.create(keyword_paths=[idx])

            def _listen():
                try:
                    stream = sd.InputStream(
                        samplerate=porcupine.sample_rate, channels=1,
                        dtype="int16", blocksize=porcupine.frame_length,
                    )
                    stream.start()
                    while True:
                        data, _ = stream.read(porcupine.frame_length)
                        if porcupine.process(data.flatten()) >= 0:
                            self._wake_word_detected.set()
                            logger.info("Wake word '%s' detected via Porcupine!", wk)
                except Exception:
                    pass

            t = _t.Thread(target=_listen, daemon=True, name="porcupine-wake")
            t.start()
            self._wake_word_regex = False
            logger.info("Porcupine wake word '%s' started (background)", wk)
        except Exception as e:
            logger.debug("Porcupine wake unavailable, using regex fallback: %s", e)
            self._wake_word_regex = True

    # ── VAD + STT (Silero VAD + whisper.cpp + faster-whisper) ─────────

    def _lazy_init_vad_stt(self):
        """Lazy init VAD and STT model (loaded once on first listen).
        Skips faster-whisper if whisper.cpp server is already available."""
        self._lazy_start_whisper_server()
        try:
            if self._vad is None:
                import silero_vad
                self._vad = silero_vad.load_silero_vad()
                logger.info("Silero VAD loaded")
        except Exception as e:
            logger.warning(f"Silero VAD init failed: {e}")
        # Skip faster-whisper if whisper.cpp server is already running (Tier 0)
        try:
            from perception.feedback.whisper_server import is_available
            if is_available():
                logger.info("whisper.cpp server available — skipping faster-whisper load")
                return
        except Exception:
            pass
        try:
            if self._stt_model is None:
                self._stt_model = self._load_stt_model()
        except Exception as e:
            logger.warning(f"STT init failed: {e}")

    def _load_stt_model(self):
        """Load STT model — configured model first, then Hinglish fine-tune, fallback to base."""
        from faster_whisper import WhisperModel
        model_source = _STT_MODEL
        if not _IS_CUSTOM_MODEL and model_source:
            try:
                model = WhisperModel(
                    model_source, device="cpu", compute_type="int8_float32",
                    cpu_threads=4, num_workers=2
                )
                logger.info("faster-whisper %s (int8_float32) loaded", model_source)
                return model
            except Exception as e:
                logger.warning("STT model %s load failed (%s), trying fallback", model_source, e)
        if _IS_CUSTOM_MODEL:
            # Try cached converted version first
            if os.path.isdir(_CONVERTED_CACHE):
                try:
                    model = WhisperModel(
                        _CONVERTED_CACHE, device="cpu", compute_type="int8_float32",
                        cpu_threads=4, num_workers=2
                    )
                    logger.info("faster-whisper loaded (cached): %s", _STT_MODEL)
                    return model
                except Exception as e:
                    logger.warning("Cached STT model failed: %s", e)
            # Method 1: Direct HF model load (faster-whisper supports this natively)
            try:
                os.environ["HF_HUB_OFFLINE"] = "0"
                logger.info("Loading %s directly from HuggingFace...", _STT_MODEL)
                model = WhisperModel(
                    model_source, device="cpu", compute_type="int8_float32",
                    cpu_threads=4, num_workers=2,
                    download_root=os.path.join(tempfile.gettempdir(), "friday_stt_downloads"),
                )
                logger.info("faster-whisper loaded (direct HF): %s", _STT_MODEL)
                return model
            except Exception as e:
                logger.warning("Direct HF load failed (%s), trying conversion", e)
            # Method 2: Convert from HuggingFace (if ctranslate2 converter available)
            try:
                from ctranslate2.converters import TransformersConverter
                logger.info("Converting %s to CTranslate2 format...", _STT_MODEL)
                os.makedirs(os.path.dirname(_CONVERTED_CACHE), exist_ok=True)
                conv = TransformersConverter(model_source)
                conv.convert(_CONVERTED_CACHE, quantization="int8")
                model = WhisperModel(
                    _CONVERTED_CACHE, device="cpu", compute_type="int8_float32",
                    cpu_threads=4, num_workers=2
                )
                logger.info("faster-whisper loaded (converted from HF): %s", _STT_MODEL)
                return model
            except Exception as e:
                logger.warning("HF conversion failed (%s), falling back to base", e)
                os.environ.pop("HF_HUB_OFFLINE", None)
        # Fallback to base
        model = WhisperModel(
            "base", device="cpu", compute_type="int8_float32",
            cpu_threads=4, num_workers=2
        )
        logger.info("faster-whisper base (int8_float32) loaded as fallback")
        return model

    # ── LIVE Mic Probing ──────────────────────────────

    @staticmethod
    def _probe_mic_signal(pa, idx: int, name: str, rate: int, ch: int,
                          seconds: float = 0.3) -> float:
        """Record `seconds` from device `idx`, return RMS. 0.0 = failed/silent."""
        try:
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=min(ch, 1),
                rate=rate,
                input=True,
                input_device_index=idx,
                frames_per_buffer=512,
            )
        except Exception:
            return 0.0
        try:
            n_frames = max(1, int(rate / 512 * seconds))
            frames = []
            for _ in range(n_frames):
                frames.append(stream.read(512, exception_on_overflow=False))
            stream.stop_stream()
            stream.close()
        except Exception:
            try:
                stream.close()
            except Exception:
                pass
            return 0.0
        import numpy as np
        audio = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio) == 0:
            return 0.0
        return float(np.sqrt(np.mean(audio ** 2)))

    @staticmethod
    def _get_output_device() -> int:
        """Find best output device: prefer Realtek, fall back to default."""
        import sounddevice as sd
        try:
            devices = sd.query_devices()
            for i, dev in enumerate(devices):
                if dev['max_output_channels'] > 0 and 'realtek' in dev['name'].lower():
                    logger.info("Output device: %d (%s)", i, dev['name'])
                    return i
        except Exception:
            pass
        default = sd.default.device[1]
        if default is None:
            default = 0
            for i, dev in enumerate(sd.query_devices()):
                if dev['max_output_channels'] > 0:
                    default = i
                    break
        logger.info("Output device (default): %d", default)
        return default

    def _select_mic(self) -> tuple[int, int, int] | None:
        """Pick input device — fast: use default or first MME mic. No probing."""
        import sounddevice as sd

        if self._mic_cache is not None:
            return self._mic_cache

        # Fast path: use default input device
        default = sd.default.device[0]
        if default is not None:
            for i, info in enumerate(sd.query_devices()):
                if i == default and info['max_input_channels'] > 0:
                    rate = int(info.get('default_samplerate', 16000))
                    ch = min(info['max_input_channels'], 1)
                    self._mic_cache = (default, rate, ch)
                    logger.info("Mic: default Dev %d (%s)", default, info['name'][:28])
                    return self._mic_cache

        # Fallback: first MME input (API 0) that's not a mapper/virtual
        for i, info in enumerate(sd.query_devices()):
            if info['max_input_channels'] <= 0:
                continue
            if info['hostapi'] != 0:  # Prefer MME for blocking reads
                continue
            name = info['name'].lower()
            if any(sk in name for sk in ('mapper', 'virtual', 'stereo mix', 'pc speaker')):
                continue
            rate = int(info.get('default_samplerate', 16000))
            ch = min(info['max_input_channels'], 1)
            self._mic_cache = (i, rate, ch)
            logger.info("Mic: Dev %d (%s) (MME fallback)", i, info['name'][:28])
            return self._mic_cache

        logger.error("No usable microphone found")
        return None

        logger.info("Mic selected: Dev %d (%dHz, ch=%d) — cached for session",
                    best[0], best[1], best[2])
        self._mic_cache = best
        return best

    def listen(self) -> Optional[str]:
        """
        VAD-based recording + faster-whisper transcription.
        Records only when user is speaking, stops on silence.
        ~30-100ms transcription latency (vs 2-4s with regular whisper).
        """
        # Post-TTS cooldown: avoid capturing TTS echo from speakers
        since_speak = time.time() - self._last_speak_time
        if since_speak < 0.5:
            time.sleep(0.5 - since_speak)

        if self._vad is None:
            self._lazy_init_vad_stt()
        if self._vad is None:
            logger.error("VAD not available, cannot listen")
            return None
        # STT model optional — whisper.cpp (Tier 0) handles transcription

        import numpy as np

        CHUNK = 512
        RATE = 16000
        CHANNELS = 1

        _vprint("\n🎤 Listening...")
        SILENCE_SECONDS = 0.4
        RMS_GATE = 0.0001
        AUDIO_GAIN = 30.0
        max_seconds = 8
        max_frames = int(RATE / CHUNK * max_seconds)

        speech_frames = []
        speech_detected = False
        silence_frames = 0
        noise_floor = None
        total_frames = 0

        # ── Use cached mic (probed once via _select_mic) ──
        mic = self._select_mic()
        if mic is None:
            logger.error("No usable microphone available")
            return None

        # ── Common VAD processing for a single audio chunk (float32, range -1 to 1) ──
        def _process_chunk(audio_float: np.ndarray, total_frames: int, noise_floor: float,
                           speech_detected: bool, silence_frames: float) -> tuple:
            """Process one chunk through RMS gate + VAD. Returns updated state vars."""
            nonlocal speech_frames
            rms = np.sqrt(np.mean(audio_float ** 2))
            if noise_floor is None or total_frames < 5:
                noise_floor = rms
            else:
                noise_floor = noise_floor * 0.95 + rms * 0.05

            gate = max(RMS_GATE, (noise_floor or 0) * 1.5)

            if rms < gate:
                return total_frames + 1, noise_floor, speech_detected, silence_frames, None

            import torch
            try:
                speech_prob = self._vad(torch.from_numpy(audio_float), RATE).item()
            except Exception as vad_err:
                logger.debug("VAD failed, using RMS fallback: %s", vad_err)
                speech_prob = min(1.0, rms * 10)

            if speech_prob >= 0.25:
                if not speech_detected:
                    speech_detected = True
                    _vprint("  (speech detected)")
                speech_frames.append((audio_float * 32767).astype(np.int16).tobytes())
                silence_frames = 0.0
            elif speech_detected:
                silence_frames += len(audio_float) / RATE
                if silence_frames >= SILENCE_SECONDS:
                    _vprint(f"  (silence {SILENCE_SECONDS}s)")
                    return total_frames + 1, noise_floor, speech_detected, silence_frames, True

            return total_frames + 1, noise_floor, speech_detected, silence_frames, None

        import numpy as np

        if self._use_sounddevice:
            # ── Sounddevice recording path ──
            import sounddevice as sd
            active_dev = mic[0]
            active_rate = mic[1] or 48000
            sd_stream = sd.InputStream(device=active_dev, samplerate=active_rate,
                                       channels=CHANNELS, blocksize=CHUNK, dtype='int16')
            sd_stream.start()
            try:
                while total_frames < max_frames:
                    raw_data, overflowed = sd_stream.read(CHUNK)
                    audio_raw = raw_data.flatten().astype(np.float32)
                    # Resample to 16 kHz if needed (for VAD which expects 16k)
                    if active_rate != RATE:
                        ratio = active_rate // RATE
                        if ratio > 0 and ratio * RATE == active_rate:
                            audio_raw = audio_raw[::ratio]
                        else:
                            try:
                                from scipy.signal import resample_poly
                                audio_raw = resample_poly(audio_raw, RATE, active_rate)
                            except ImportError:
                                audio_raw = audio_raw[::max(1, active_rate // RATE)]
                    audio_raw = (audio_raw * AUDIO_GAIN).clip(-32768, 32767).astype(np.int16)
                    audio_float = audio_raw.astype(np.float32) / 32768.0

                    total_frames, noise_floor, speech_detected, silence_frames, done = \
                        _process_chunk(audio_float, total_frames, noise_floor,
                                       speech_detected, silence_frames)
                    if done:
                        break
            except Exception as e:
                logger.error(f"Sounddevice recording error: {e}")
                return None
            finally:
                try:
                    sd_stream.stop()
                    sd_stream.close()
                except Exception:
                    pass
        else:
            # ── PyAudio recording path (existing) ──
            import pyaudio
            active_pa_dev, active_rate, active_ch = mic

            pa = pyaudio.PyAudio()
            try:
                pa_stream = pa.open(
                    format=pyaudio.paInt16,
                    channels=active_ch,
                    rate=active_rate,
                    input=True,
                    input_device_index=active_pa_dev,
                    frames_per_buffer=CHUNK,
                )
            except Exception as e:
                logger.error("PyAudio stream open failed (Dev %d): %s", active_pa_dev, e)
                self._mic_cache = None
                pa.terminate()
                return None

            try:
                while total_frames < max_frames:
                    try:
                        raw_data = pa_stream.read(CHUNK, exception_on_overflow=False)
                    except Exception:
                        break

                    if not raw_data:
                        total_frames += 1
                        continue

                    audio_raw = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
                    if active_ch > 1:
                        audio_raw = audio_raw[::active_ch]

                    if active_rate != RATE:
                        try:
                            from scipy.signal import resample_poly
                            audio_raw = resample_poly(audio_raw, RATE, active_rate)
                        except ImportError:
                            ratio = active_rate // RATE
                            if ratio > 1:
                                audio_raw = audio_raw[::ratio]

                    audio_raw = (audio_raw * AUDIO_GAIN).clip(-32768, 32767).astype(np.int16)
                    audio_float = audio_raw.astype(np.float32) / 32768.0

                    total_frames, noise_floor, speech_detected, silence_frames, done = \
                        _process_chunk(audio_float, total_frames, noise_floor,
                                       speech_detected, silence_frames)
                    if done:
                        break

                pa_stream.stop_stream()
                pa_stream.close()
                pa.terminate()
            except Exception as e:
                logger.error(f"PyAudio recording error: {e}")
                try:
                    pa_stream.stop_stream()
                    pa_stream.close()
                except Exception:
                    pass
                pa.terminate()
                return None

        if not speech_detected or len(speech_frames) < 5:
            _vprint("  (no speech detected)")
            return None

        _vprint("  Processing...")

        import uuid
        import wave
        tag = uuid.uuid4().hex[:8]
        tmp = os.path.join(tempfile.gettempdir(), f"friday_vad_{tag}.wav")
        with wave.open(tmp, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit = 2 bytes
            wf.setframerate(RATE)
            wf.writeframes(b"".join(speech_frames))

        import asyncio

        # ── Polyglot: resolve STT language from session ──
        stt_lang = "hi-IN"
        stt_lang_deepgram = "hi"
        try:
            from perception.polyglot import get_response_language
            stt_lang = get_response_language()      # e.g. "hi-IN", "ta-IN", "te-IN"
            stt_lang_deepgram = stt_lang.split("-")[0]  # e.g. "hi", "ta", "te"
        except Exception:
            pass

        text = None
        try:
            # Tier 0: whisper.cpp server (fastest local STT, ~100ms)
            if not text:
                try:
                    from perception.feedback.whisper_server import transcribe_file
                    import soundfile as sf
                    audio_in, sr_in = sf.read(tmp)
                    if len(audio_in) > 0:
                        ws_text = _run_async_safe(transcribe_file(tmp, language=stt_lang.split("-")[0]))
                        if ws_text and len(ws_text) >= 2:
                            text = ws_text
                            logger.info("whisper.cpp STT (%s): '%s'", stt_lang, text[:60])
                except Exception as e:
                    logger.debug(f"whisper.cpp STT failed, falling back: {e}")

            # Tier 1: Sarvam STT (codemix — native multilingual)
            if self._sarvam:
                try:
                    sv_text = _run_async_safe(self._transcribe_sarvam(tmp, lang_code=stt_lang))
                    if sv_text and len(sv_text) >= 2:
                        text = sv_text
                        logger.info("Sarvam STT (%s): '%s'", stt_lang, text[:60])
                except Exception as e:
                    logger.warning(f"Sarvam STT failed, falling back: {e}")

            # Tier 2: Deepgram STT (cloud, high accuracy)
            if not text:
                self._lazy_init_deepgram()
            if not text and self._deepgram:
                try:
                    dg_text = _run_async_safe(self._transcribe_deepgram(tmp, lang_code=stt_lang_deepgram))
                    if dg_text and len(dg_text) >= 2:
                        text = dg_text
                        logger.info("Deepgram STT (%s): '%s'", stt_lang_deepgram, text[:60])
                except Exception as e:
                    logger.warning(f"Deepgram STT failed, falling back: {e}")

            # Tier 3: faster-whisper Apex (local, free, Hinglish fine-tuned)
            if not text and self._stt_model is not None:
                try:
                    import soundfile as sf
                    audio_in, sr_in = sf.read(tmp)
                    if len(audio_in) == 0:
                        return None
                    audio_in = audio_in.astype(np.float32)
                    max_val = np.max(np.abs(audio_in))
                    if max_val > 0:
                        audio_in = audio_in / max_val * 0.95

                    seg_lang = stt_lang.split("-")[0]  # "hi-IN" -> "hi"
                    segments, info = self._stt_model.transcribe(
                        audio_in,
                        language=seg_lang,
                        beam_size=1,
                        best_of=5,
                        temperature=0,
                        condition_on_previous_text=False,
                        vad_filter=True,
                        word_timestamps=False,
                        initial_prompt=(
                            "Namaste FRIDAY chrome kholo whatsapp chalao notepad kholo "
                            "calculator chalu karo youtube par jao gana bajao volume badhao "
                            "screenshot lo kya samay hua hai aaj kaun sa din hai "
                            "mausam kaisa hai calendar dikhao message bhejo email karo "
                            "search karo google par dhoondo file kholo folder dikhao "
                            "band karo roko ruko haan nahi hello namaste namaskar "
                            "shukriya thankyou bye boss master ayush kya kar rahe ho "
                            "kaise ho theek hoon sab achha hai koi baat nahi "
                            "ek kaam karo wo kya hai mujhe batao main samajh gaya "
                        ),
                    )
                    texts = [seg.text.strip() for seg in segments]
                    fw_text = " ".join(texts).strip()
                    if len(fw_text) >= 2:
                        text = fw_text
                except Exception as e:
                    logger.error(f"faster-whisper STT error: {e}")

            if not text:
                _vprint("  (no transcription)")
                return None

            # ── Wake-word gate ──
            if self._WAKE_WORD_ENABLED:
                wake_ok = False
                if not self._wake_word_regex and self._wake_word_detected.is_set():
                    self._wake_word_detected.clear()
                    wake_ok = True
                if not wake_ok and self._WAKE_WORDS.search(text):
                    wake_ok = True
                    text = self._WAKE_WORDS.sub("", text).strip()
                if not wake_ok:
                    logger.info("Wake-word not detected, ignoring: '%s'", text[:60])
                    _vprint("  (wake-word not heard — say 'Hey FRIDAY')")
                    return None
                if not text:
                    _vprint("  (only wake-word heard, no command)")
                    return None

            # Repetition guard: reject garbage loops (Whisper silence hallucination)
            if self._is_repetition_loop(text):
                logger.warning(f"Repetition guard blocked: '{text[:60]}'")
                _vprint("  (garbage detected, please repeat)")
                return None

            # Constrained Intent Decoding: map noisy STT to clean canonical intent
            text = match_intent(text)
            _vprint(f"✅ Heard: {text}")
            return text
        finally:
            try: os.remove(tmp)
            except: pass