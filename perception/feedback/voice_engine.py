import os
import logging
import tempfile
import asyncio
import time
import threading
from typing import Optional
from nexus.constants import FEATURES
from perception.fuzzy_matcher import match_intent

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

logger = logging.getLogger("FRIDAY.Perception.Voice")

_ELEVEN_KEY = os.getenv("ELEVENLABS_API_KEY", "")
_SARVAM_KEY = os.getenv("SARVAM_API_KEY", "")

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
                    await self._speak_edge(sentence)

            self._is_speaking = False
            self._last_speak_time = time.time()

    async def _speak_eleven(self, text: str):
        from elevenlabs import VoiceSettings
        import uuid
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
        await self._play_mp3(tmp)
        try: os.remove(tmp)
        except: pass

    async def _speak_sarvam(self, text: str):
        import base64
        import uuid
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
                proc = await asyncio.create_subprocess_exec(
                    "powershell", "-c",
                    f"(New-Object Media.SoundPlayer '{path}').PlaySync()"
                )
                await proc.wait()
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
        """Load STT model — try Hinglish fine-tune with conversion, fallback to base."""
        from faster_whisper import WhisperModel
        model_source = _STT_MODEL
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
            # Download & convert from HuggingFace
            try:
                os.environ["HF_HUB_OFFLINE"] = "0"
                from ctranslate2.converters import WhisperToCTranslate2
                logger.info("Converting %s to CTranslate2 format...", _STT_MODEL)
                os.makedirs(os.path.dirname(_CONVERTED_CACHE), exist_ok=True)
                WhisperToCTranslate2(_STT_MODEL, output_dir=_CONVERTED_CACHE).convert()
                model = WhisperModel(
                    _CONVERTED_CACHE, device="cpu", compute_type="int8_float32",
                    cpu_threads=4, num_workers=2
                )
                logger.info("faster-whisper loaded (converted from HF): %s", _STT_MODEL)
                return model
            except Exception as e:
                logger.warning("Hinglish model load failed (%s), falling back to base", e)
                os.environ.pop("HF_HUB_OFFLINE", None)
        # Fallback to base
        model = WhisperModel(
            "base", device="cpu", compute_type="int8_float32",
            cpu_threads=4, num_workers=2
        )
        logger.info("faster-whisper base (int8_float32) loaded as fallback")
        return model

    def _select_mic(self) -> int | None:
        """Select best microphone device via sounddevice."""
        import sounddevice as sd

        devices = sd.query_devices()
        input_devices = [(i, d) for i, d in enumerate(devices) if d['max_input_channels'] > 0]

        devices_logged = getattr(self, '_devices_logged', False)
        if not devices_logged:
            logger.info("=== Available Audio Input Devices ===")
            for i, d in input_devices:
                logger.info("  Device %d: %s (ch=%d, rate=%.0f)",
                            i, d['name'], d['max_input_channels'], d['default_samplerate'])
            self._devices_logged = True

        if not input_devices:
            return None

        # Strategy 1: Try OS default input device
        try:
            default_idx = sd.default.device[0]
            if default_idx is not None:
                info = sd.query_devices(default_idx)
                if info['max_input_channels'] > 0:
                    logger.info("Mic selected: Device %d (%s) — OS default", default_idx, info['name'])
                    return default_idx
        except Exception:
            pass

        # Strategy 2: Scan for real microphone
        mic_keywords = ['microphone', 'mic', 'headset', 'headphone']
        skip_keywords = ['sound mapper', 'mapper', 'webcam', 'virtual',
                         'camera', 'mix', 'line in', 'aux', 'what u hear']
        for i, info in input_devices:
            name = info['name'].lower()
            if any(sk in name for sk in skip_keywords):
                continue
            if any(mk in name for mk in mic_keywords):
                logger.info("Mic selected: Device %d (%s) — first real mic", i, info['name'])
                return i

        # Strategy 3: First input device
        i, info = input_devices[0]
        logger.info("Mic selected: Device %d (%s) — fallback", i, info['name'])
        return i

    def listen(self) -> Optional[str]:
        """
        VAD-based recording + faster-whisper transcription.
        Records only when user is speaking, stops on silence.
        ~30-100ms transcription latency (vs 2-4s with regular whisper).
        """
        # Post-TTS cooldown: avoid capturing TTS echo from speakers
        since_speak = time.time() - self._last_speak_time
        if since_speak < 0.8:
            time.sleep(0.8 - since_speak)

        if self._vad is None or self._stt_model is None:
            self._lazy_init_vad_stt()
        if self._vad is None or self._stt_model is None:
            logger.error("VAD/STT not available, cannot listen")
            return None

        import numpy as np
        import time
        import sounddevice as sd

        CHUNK = 512
        RATE = 16000
        CHANNELS = 1

        dev_index = self._select_mic()
        if dev_index is None:
            logger.error("No working input device found")
            return None

        print("\n🎤 Listening... (VAD)")
        speech_frames = []
        speech_detected = False
        silence_frames = 0
        SILENCE_SECONDS = 0.6  # Reduced from 1.0s — semantic turn detection in streaming mode handles full speedup
        RMS_GATE = 0.003
        VAD_CHECK_INTERVAL = 3  # Run VAD every 3 chunks (~96ms at 512/16kHz)

        noise_floor = None
        max_seconds = 12
        max_frames = int(RATE / CHUNK * max_seconds)
        total_frames = 0

        try:
            stream = sd.InputStream(samplerate=RATE, channels=CHANNELS, device=dev_index,
                                    dtype='int16', blocksize=CHUNK)
            stream.start()
            while total_frames < max_frames:
                try:
                    data, overflowed = stream.read(CHUNK)
                except Exception:
                    break

                audio_float = data.flatten().astype(np.float32) / 32768.0

                rms = np.sqrt(np.mean(audio_float ** 2))
                if noise_floor is None:
                    noise_floor = rms
                elif total_frames < 30:
                    noise_floor = min(noise_floor, rms)

                gate = max(RMS_GATE, (noise_floor or 0) * 3.0)

                # RMS-based pre-filter: skip quiet chunks before VAD
                if not speech_detected:
                    if rms < gate:
                        total_frames += 1
                        continue
                    # Run VAD only every N chunks to reduce CPU
                    if total_frames % VAD_CHECK_INTERVAL != 0:
                        total_frames += 1
                        continue

                import torch
                speech_prob = self._vad(torch.from_numpy(audio_float), RATE).item()

                if speech_prob >= 0.5:
                    if not speech_detected:
                        speech_detected = True
                        print("  (speech detected)")
                    speech_frames.append(data.tobytes())
                    silence_frames = 0
                elif speech_detected:
                    speech_frames.append(data.tobytes())
                    silence_frames += (CHUNK / RATE)
                    if silence_frames >= SILENCE_SECONDS:
                        break
                else:
                    total_frames += 1
                    continue

                total_frames += 1
            stream.stop()
            stream.close()
        except Exception as e:
            logger.error(f"Mic stream failed: {e}")
            return None

        if not speech_detected or len(speech_frames) < 5:
            print("  (no speech detected)")
            return None

        print("  Processing...")

        import uuid
        import wave
        tag = uuid.uuid4().hex[:8]
        tmp = os.path.join(tempfile.gettempdir(), f"friday_vad_{tag}.wav")
        with wave.open(tmp, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit = 2 bytes
            wf.setframerate(RATE)
            wf.writeframes(b"".join(speech_frames))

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
                language="hi",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                initial_prompt=(
                    "नमस्ते FRIDAY क्रोम खोलो व्हाट्सएप चलाओ नोटपैड खोलो कैलकुलेटर चालू करो "
                    "यूट्यूब पर जाओ गाना बजाओ वॉल्यूम बढ़ाओ स्क्रीनशॉट लो क्या समय हुआ है "
                    "आज कौन सा दिन है मौसम कैसा है कैलेंडर दिखाओ मैसेज भेजो ईमेल करो "
                    "सर्च करो गूगल पर ढूंढो फाइल खोलो फोल्डर दिखाओ बंद करो रोको रुको "
                    "हाँ नहीं हेलो नमस्ते नमस्कार शुक्रिया थैंक्यू बाय बॉस मास्टर आयुष "
                    "क्या कर रहे हो कैसे हो ठीक हूँ सब अच्छा है कोई बात नहीं "
                    "एक काम करो वो क्या है मुझे बताओ मैं समझ गया आप क्या कहना चाहते हैं "
                ),
            )
            texts = [seg.text.strip() for seg in segments]
            text = " ".join(texts).strip()
            if len(text) < 2:
                print("  (too short)")
                return None
            # Constrained Intent Decoding: map noisy STT to clean canonical intent
            text = match_intent(text)
            print(f"✅ Heard: {text}")
            return text
        except Exception as e:
            logger.error(f"STT error: {e}")
            return None
        finally:
            try: os.remove(tmp)
            except: pass
