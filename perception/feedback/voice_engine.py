import os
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

_ELEVEN_KEY = os.getenv("ELEVENLABS_API_KEY", "")
_SARVAM_KEY = os.getenv("SARVAM_API_KEY", "")
_DEEPGRAM_KEY = os.getenv("DEEPGRAM_API_KEY", "")

# ── STT config ──
_HINGLISH_MODEL_ID = "Oriserve/Whisper-Hindi2Hinglish-Prime"
_STT_MODEL = os.getenv("FRIDAY_STT_MODEL", _HINGLISH_MODEL_ID).lower().strip()
_STANDARD_SIZES = {"tiny", "base", "small", "medium", "large", "large-v3", "large-v2", "distil-large-v2"}
_IS_CUSTOM_MODEL = "/" in _STT_MODEL
if not _IS_CUSTOM_MODEL and _STT_MODEL not in _STANDARD_SIZES:
    _STT_MODEL = "base"
_CONVERTED_CACHE = os.path.join(tempfile.gettempdir(), "friday_stt_converted", _STT_MODEL.replace("/", "_"))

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
    def __init__(self):
        self._lock = asyncio.Lock()
        self._vad = None
        self._stt_model = None
        self._barge_in_event = threading.Event()
        self._is_speaking = False
        self._last_speak_time = 0.0

        # ElevenLabs — Jessica
        self._eleven = None
        self._eleven_voice = "cgSgspJ2msm6clMCkdW9"
        if _ELEVEN_KEY:
            try:
                from elevenlabs import ElevenLabs
                self._eleven = ElevenLabs(api_key=_ELEVEN_KEY)
                logger.info("ElevenLabs connected (Jessica)")
            except Exception as e:
                logger.warning(f"ElevenLabs init failed: {e}")

        # Sarvam AI — Manisha
        self._sarvam = None
        self._sarvam_speaker = "manisha"
        self._sarvam_model = "bulbul:v2"
        if _SARVAM_KEY:
            try:
                from sarvamai import SarvamAI
                self._sarvam = SarvamAI(api_subscription_key=_SARVAM_KEY)
                logger.info("Sarvam AI connected")
            except Exception as e:
                logger.warning(f"Sarvam init failed: {e}")

        # Deepgram STT
        self._deepgram = None
        if _DEEPGRAM_KEY:
            try:
                from deepgram import DeepgramClient
                self._deepgram = DeepgramClient(api_key=_DEEPGRAM_KEY)
                logger.info("Deepgram STT connected")
            except Exception as e:
                logger.warning(f"Deepgram init failed: {e}")

        # VAD + STT are lazily loaded on first listen() call
        logger.info("VoiceEngine init complete (VAD/STT lazy)")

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

    async def _transcribe_sarvam(self, wav_path: str) -> str | None:
        """Transcribe WAV file using Sarvam saaras:v3 codemix mode (Hinglish native)."""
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
                        "language_code": "hi-IN",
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

    async def _transcribe_deepgram(self, wav_path: str) -> str | None:
        """Transcribe WAV file using Deepgram REST API (nova-3)."""
        with open(wav_path, "rb") as f:
            audio_bytes = f.read()
        try:
            response = self._deepgram.listen.v1.media.transcribe_file(
                request=audio_bytes,
                language="hi",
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
                    "language": "hi",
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
            sentences = self._split_sentences(text)
            start = time.time()
            logger.info(f"  TTS streaming: {len(sentences)} sentences")

            for idx, sentence in enumerate(sentences):
                if self._barge_in_event.is_set():
                    logger.info(f"  TTS interrupted at sentence {idx+1}")
                    break
                elapsed = time.time() - start
                logger.info(f"  TTS sentence {idx+1}/{len(sentences)} at {elapsed:.1f}s")
                ok = False

                if self._eleven:
                    try:
                        await self._speak_eleven(sentence)
                        ok = True
                    except Exception as e:
                        logger.warning(f"ElevenLabs chunk {idx} failed: {e}")

                if not ok and self._sarvam:
                    try:
                        await self._speak_sarvam(sentence)
                        ok = True
                    except Exception as e:
                        logger.warning(f"Sarvam chunk {idx} failed: {e}")

                if not ok:
                    try:
                        await self._speak_edge(sentence)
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

    async def _speak_sarvam(self, text: str):
        import base64
        import uuid
        import asyncio as _a
        def _generate():
            response = self._sarvam.text_to_speech.convert(
                text=text[:500],
                target_language_code="hi-IN",
                model=self._sarvam_model,
                speaker=self._sarvam_speaker,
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

    async def _speak_edge(self, text: str):
        import edge_tts
        import uuid
        tag = uuid.uuid4().hex[:8]
        tmp = os.path.join(tempfile.gettempdir(), f"friday_speak_{tag}.mp3")
        communicate = edge_tts.Communicate(text, voice="hi-IN-SwaraNeural")
        await communicate.save(tmp)
        await self._play_mp3(tmp)
        try: os.remove(tmp)
        except: pass

    async def _play_mp3(self, path: str):
        """Play audio with barge-in monitoring via sounddevice + VAD."""
        play_ok = False
        try:
            import sounddevice as sd
            import soundfile as sf
            import numpy as np
            import torch

            wav_path = path
            if not wav_path.lower().endswith('.wav'):
                wav_path = path.replace('.mp3', '.wav').replace('.MP3', '.wav')
                proc = await asyncio.create_subprocess_exec(
                    "ffmpeg", "-y", "-i", path, "-ar", "44100", "-ac", "2",
                    "-f", "wav", wav_path,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await proc.wait()
            data, sr = sf.read(wav_path)

            if data.ndim > 1:
                data = data.mean(axis=1)

            play_ok = True
            sd.play(data, sr)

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
                barge_stream = sd.InputStream(
                    samplerate=16000, channels=1,
                    callback=_barge_callback, blocksize=512
                )
                barge_stream.start()
            except Exception:
                pass

            try:
                stream = sd.get_stream()
                playing = stream is not None and stream.active
            except RuntimeError:
                playing = False
            while playing:
                if self._barge_in_event.is_set():
                    sd.stop()
                    break
                await asyncio.sleep(0.05)
                try:
                    stream = sd.get_stream()
                    playing = stream is not None and stream.active
                except RuntimeError:
                    break

            if barge_stream is not None:
                try:
                    barge_stream.stop()
                except Exception:
                    pass

            try:
                if wav_path != path:
                    os.remove(wav_path)
            except Exception:
                pass

        except Exception as e:
            logger.error(f"Playback Error: {e}")
            play_ok = False
            try:
                import os as _os
                _os.startfile(path)
            except Exception:
                pass

    # ── VAD + STT (Silero VAD + faster-whisper) ─────────

    def _lazy_init_vad_stt(self):
        """Lazy init VAD and STT model (loaded once on first listen).
        Tries Hinglish fine-tuned model first, falls back to base."""
        try:
            if self._vad is None:
                import silero_vad
                self._vad = silero_vad.load_silero_vad()
                logger.info("Silero VAD loaded")
        except Exception as e:
            logger.warning(f"Silero VAD init failed: {e}")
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

    def _select_mic(self) -> tuple[int, int] | None:
        """Select best microphone device — returns (device_index, hostapi_index).
        Uses callback mode so ALL host APIs work (including WDM-KS)."""
        import sounddevice as sd

        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        api_names = {i: h['name'] for i, h in enumerate(hostapis)}

        # Host API priority — DirectSound works best on Windows (tested)
        api_priority = {'Windows DirectSound': 0, 'MME': 1, 'Windows WASAPI': 2, 'Windows WDM-KS': 3}

        input_devices = [(i, d, d['hostapi'], api_names.get(d['hostapi'], '?'))
                         for i, d in enumerate(devices) if d['max_input_channels'] > 0]

        devices_logged = getattr(self, '_devices_logged', False)
        if not devices_logged:
            logger.info("=== Available Audio Input Devices ===")
            for i, d, api_idx, api_name in input_devices:
                logger.info("  Device %d: %s [%s] (ch=%d, rate=%.0f)",
                            i, d['name'], api_name, d['max_input_channels'], d['default_samplerate'])
            self._devices_logged = True

        if not input_devices:
            return None

        # Sort by API priority (DirectSound first — tested best on this machine)
        def sort_key(item):
            i, d, api_idx, api_name = item
            return (api_priority.get(api_name, 99),)

        sorted_devices = sorted(input_devices, key=sort_key)

        # Priority 1: Headset/USB mic (external mics work most reliably)
        priority_keywords = ['headset', 'headphone', 'usb mic', 'usb audio']
        for i, info, api_idx, api_name in sorted_devices:
            name = info['name'].lower()
            if any(pk in name for pk in priority_keywords):
                logger.info("Mic selected: Device %d (%s) [%s] — priority headset/usb", i, info['name'], api_name)
                return (i, api_idx)

        # Priority 2: AMD Microphone Array on DirectSound (tested working)
        for i, info, api_idx, api_name in sorted_devices:
            name = info['name'].lower()
            if 'amd' in name and 'mic' in name and 'directsound' in api_name.lower():
                logger.info("Mic selected: Device %d (%s) [%s] — AMD DirectSound (tested)", i, info['name'], api_name)
                return (i, api_idx)

        # Priority 3: Any microphone on DirectSound (skip virtual)
        mic_keywords = ['microphone', 'mic']
        skip_keywords = ['sound mapper', 'mapper', 'webcam', 'virtual',
                         'camera', 'mix', 'line in', 'aux', 'what u hear',
                         'stereo mix', 'pc speaker']
        for i, info, api_idx, api_name in sorted_devices:
            name = info['name'].lower()
            if any(sk in name for sk in skip_keywords):
                continue
            if any(mk in name for mk in mic_keywords):
                logger.info("Mic selected: Device %d (%s) [%s] — mic on good API", i, info['name'], api_name)
                return (i, api_idx)

        # Priority 4: Realtek mic (fallback — WDM-KS may not capture on all systems)
        for i, info, api_idx, api_name in sorted_devices:
            name = info['name'].lower()
            if 'realtek' in name and 'mic' in name:
                logger.info("Mic selected: Device %d (%s) [%s] — realtek fallback", i, info['name'], api_name)
                return (i, api_idx)

        # Priority 3: OS default
        try:
            default_idx = sd.default.device[0]
            if default_idx is not None:
                info = sd.query_devices(default_idx)
                if info['max_input_channels'] > 0:
                    logger.info("Mic selected: Device %d (%s) — OS default", default_idx, info['name'])
                    return (default_idx, info['hostapi'])
        except Exception:
            pass

        # Fallback: First non-virtual input device
        for i, info, api_idx, api_name in sorted_devices:
            name = info['name'].lower()
            if not any(sk in name for sk in ['mapper', 'virtual', 'stereo mix']):
                logger.info("Mic selected: Device %d (%s) [%s] — fallback", i, info['name'], api_name)
                return (i, api_idx)

        i, info, api_idx, api_name = input_devices[0]
        logger.info("Mic selected: Device %d (%s) [%s] — last resort", i, info['name'], api_name)
        return (i, api_idx)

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

        if self._vad is None or self._stt_model is None:
            self._lazy_init_vad_stt()
        if self._vad is None or self._stt_model is None:
            logger.error("VAD/STT not available, cannot listen")
            return None

        import numpy as np
        import sounddevice as sd

        CHUNK = 512
        RATE = 16000
        CHANNELS = 1

        _vprint("\n🎤 Listening...")
        SILENCE_SECONDS = 0.4
        RMS_GATE = 0.0005
        AUDIO_GAIN = 10.0
        max_seconds = 8

        speech_frames = []
        speech_detected = False
        silence_frames = 0
        noise_floor = None
        total_frames = 0
        max_frames = int(RATE / CHUNK * max_seconds)

        # ── PyAudio recording with LIVE RMS-based device selection ──
        import pyaudio

        pa = pyaudio.PyAudio()
        pa_devices = []
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if info['maxInputChannels'] <= 0:
                continue
            name = info['name'].lower()
            if any(sk in name for sk in ['mapper', 'virtual', 'stereo mix', 'pc speaker']):
                continue
            pa_devices.append((i, info['name'], int(info['defaultSampleRate']), int(info['maxInputChannels'])))

        # LIVE TEST: Record 0.5s from each device, pick loudest
        best_pa_dev = None
        best_rms = 0.0
        best_rate = None
        best_ch = None

        for pa_idx, pa_name, pa_rate, pa_ch in pa_devices:
            try:
                test_stream = pa.open(
                    format=pyaudio.paInt16,
                    channels=min(pa_ch, 1),
                    rate=pa_rate,
                    input=True,
                    input_device_index=pa_idx,
                    frames_per_buffer=512,
                )
                frames = []
                for _ in range(int(pa_rate / 512 * 0.5)):  # 0.5s test
                    data = test_stream.read(512, exception_on_overflow=False)
                    frames.append(data)
                test_stream.stop_stream()
                test_stream.close()
                
                test_audio = np.frombuffer(b''.join(frames), dtype=np.int16).astype(np.float32) / 32768.0
                test_rms = float(np.sqrt(np.mean(test_audio ** 2)))
                logger.info("Mic test Dev %d (%s): RMS=%.5f", pa_idx, pa_name[:25], test_rms)
                
                if test_rms > best_rms:
                    best_rms = test_rms
                    best_pa_dev = pa_idx
                    best_rate = pa_rate
                    best_ch = min(pa_ch, 1)
            except Exception:
                continue

        if best_pa_dev is None:
            logger.error("All PyAudio devices failed")
            pa.terminate()
            return None

        logger.info("BEST mic: Device %d (RMS=%.5f) — using this!", best_pa_dev, best_rms)
        active_pa_dev = best_pa_dev
        active_rate = best_rate
        active_ch = best_ch

        # Open main stream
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
            logger.error("PyAudio stream open failed: %s", e)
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
                    audio_raw = audio_raw[::active_ch]  # take 1 channel

                # Resample to 16kHz if needed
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

                rms = np.sqrt(np.mean(audio_float ** 2))
                if noise_floor is None or total_frames < 5:
                    noise_floor = rms
                else:
                    noise_floor = noise_floor * 0.95 + rms * 0.05

                gate = max(RMS_GATE, (noise_floor or 0) * 1.2)

                if rms < gate:
                    total_frames += 1
                    continue

                # VAD (with error handling — if VAD fails, use RMS as fallback)
                import torch
                try:
                    speech_prob = self._vad(torch.from_numpy(audio_float), RATE).item()
                except Exception as vad_err:
                    logger.debug("VAD failed, using RMS fallback: %s", vad_err)
                    speech_prob = min(1.0, rms * 10)  # RMS-based fallback

                if speech_prob >= 0.35:
                    if not speech_detected:
                        speech_detected = True
                        _vprint("  (speech detected)")
                    speech_frames.append(audio_raw.tobytes())
                    silence_frames = 0
                elif speech_detected:
                    silence_frames += (len(audio_raw) / RATE)
                    if silence_frames >= SILENCE_SECONDS:
                        _vprint(f"  (silence {SILENCE_SECONDS}s)")
                        break
                else:
                    total_frames += 1
                    continue

                total_frames += 1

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

        text = None
        try:
            # Tier 1: Sarvam STT (Hinglish codemix — native, best for Hindi+English mix)
            if self._sarvam:
                try:
                    sv_text = asyncio.run(self._transcribe_sarvam(tmp))
                    if sv_text and len(sv_text) >= 2:
                        text = sv_text
                        logger.info("Sarvam STT (codemix): '%s'", text[:60])
                except Exception as e:
                    logger.warning(f"Sarvam STT failed, falling back: {e}")

            # Tier 2: Deepgram STT (cloud, high accuracy, keyterm-boosted)
            if not text and self._deepgram:
                try:
                    dg_text = asyncio.run(self._transcribe_deepgram(tmp))
                    if dg_text and len(dg_text) >= 2:
                        text = dg_text
                        logger.info("Deepgram STT: '%s'", text[:60])
                except Exception as e:
                    logger.warning(f"Deepgram STT failed, falling back: {e}")

            # Tier 3: faster-whisper Apex (local, free, Hinglish fine-tuned)
            if not text:
                try:
                    import soundfile as sf
                    audio_in, sr_in = sf.read(tmp)
                    if len(audio_in) == 0:
                        return None
                    audio_in = audio_in.astype(np.float32)
                    max_val = np.max(np.abs(audio_in))
                    if max_val > 0:
                        audio_in = audio_in / max_val * 0.95

                    segments, info = self._stt_model.transcribe(
                        audio_in,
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