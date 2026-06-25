"""
Pipecat Bridge — FRIDAY 2030 Streaming Voice Pipeline
======================================================
Converts FRIDAY's sequential voice loop into a concurrent streaming pipeline
using Pipecat's frame architecture and asyncio queues.

Pipeline: [MicCapture] ─►─ [VAD+STT] ─►─ [IntentRouter] ─►─ [LLM] ─►─ [TTS]
          ^           queue        queue           queue         queue    ^
          │                                                                 │
          └────────── All run concurrently as independent tasks ────────────┘

Key improvement over sequential (listen→transcribe→process→speak):
  Sequential latency: VAD+STT + LLM + TTS  (additive, ~5-15s)
  Streaming latency:  max(VAD+STT, LLM, TTS) (concurrent, ~2-5s)

Pipecat's frame-based design ensures clean separation, built-in barge-in
via frame cancellation, and easy addition of new processor stages.

Frame Types used (Pipecat standard):
  - AudioRawFrame, TranscriptionFrame, TextFrame
  - UserStartedSpeakingFrame, UserStoppedSpeakingFrame
  - StartFrame, EndFrame, CancelFrame (for barge-in)
"""

import asyncio
import logging
import os
import tempfile
import time
import traceback
import uuid
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger("FRIDAY.StreamingPipeline")


class AudioFrame:
    """Raw 16-bit PCM audio chunk from microphone (Pipecat-compatible)."""
    def __init__(self, data: bytes, sample_rate: int = 16000):
        self.data = data
        self.sample_rate = sample_rate


class TranscriptionFrame:
    """STT transcription result (Pipecat-style)."""
    def __init__(self, text: str, confidence: float = 0.0, is_final: bool = True):
        self.text = text
        self.confidence = confidence
        self.is_final = is_final


class TextFrame:
    """Text output from LLM or intent router (Pipecat-style)."""
    def __init__(self, text: str, is_final: bool = False):
        self.text = text
        self.is_final = is_final


class ErrorFrame:
    """Error signal to pipeline."""
    def __init__(self, error: str):
        self.error = error


class StreamingPipeline:
    """
    Concurrent streaming voice pipeline.

    Stages (each runs as independent asyncio.Task):
      1. mic_capture  ──queue──►  2. vad_stt  ──queue──►  3. intent_router
         ──queue──►  4. llm_handler  ──callback──►  5. tts_handler

    Barge-in: CancelFrame propagates through the pipeline,
    clearing all queues and resetting state.
    """

    def __init__(self, voice_engine, nexus_async):
        self._ve = voice_engine
        self._nexus = nexus_async

        # Pipecat-style inter-stage queues with bounded capacity
        self._audio_q: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=200)
        self._transcript_q: asyncio.Queue[TranscriptionFrame] = asyncio.Queue(maxsize=20)
        self._llm_input_q: asyncio.Queue[str] = asyncio.Queue(maxsize=10)
        self._partial_q: asyncio.Queue[str] = asyncio.Queue(maxsize=5)  # Partial transcripts for speculation

        self._running = False
        self._tasks: list[asyncio.Task] = []
        self._on_response: Optional[Callable[[str], None]] = None

        # Barge-in: Event-based signaling so stages don't depend on timers.
        # Each stage uses asyncio.wait(queue.get(), barge_event.wait())
        # to wake up immediately on either condition.
        self._barge_in_counter = 0
        self._barge_event = asyncio.Event()

        # Speculative pre-generation cache (Precog-style)
        # Stores partial transcript + generated response for zero-latency hits
        self._spec_partial: Optional[str] = None      # Partial text used for speculation
        self._spec_response: Optional[str] = None     # Cached speculative response
        self._spec_lock = asyncio.Lock()
        self._llm_busy = asyncio.Lock()               # Guards speculative vs main LLM concurrency

        # Metrics
        self.metrics = {
            "stt_ms": 0, "llm_ms": 0, "tts_ms": 0, "rounds": 0,
            "spec_hits": 0, "spec_misses": 0,
            "sc_hits": 0, "sc_misses": 0,
            "timem_stored": 0, "timem_recalled": 0,
            "rsi_cycles": 0,
        }

        # TiMem temporal memory
        self._timem = None
        self._timem_enabled = True

    async def _init_timem(self):
        if not self._timem_enabled:
            return
        try:
            from memory.timem import get_timem
            self._timem = get_timem()
            self._timem.set_llm_callback(None)
            self._timem.start_session()
            logger.debug("TiMem session started")
        except Exception as e:
            logger.warning("TiMem init skipped: %s", e)
            self._timem_enabled = False

    async def start(self, on_response: Callable[[str], None], clear_semantic_cache: bool = False):
        """Launch all pipeline stages as concurrent tasks.

        Args:
            on_response: Callback for LLM output chunks
            clear_semantic_cache: If True, clears persistent semantic cache.
                                  Used in tests to prevent cross-test interference.
        """
        self._running = True
        self._on_response = on_response
        await self._init_timem()

        if clear_semantic_cache:
            try:
                from memory.semantic_cache import get_cache
                get_cache().clear()
                logger.debug("Semantic cache cleared for fresh pipeline state")
            except Exception:
                pass

        # Lazy-load VAD + STT
        self._ve._lazy_init_vad_stt()

        self._tasks = [
            asyncio.create_task(self._mic_capture(), name="pipe-mic"),
            asyncio.create_task(self._vad_stt(), name="pipe-stt"),
            asyncio.create_task(self._intent_router(), name="pipe-intent"),
            asyncio.create_task(self._speculative_stage(), name="pipe-spec"),
            asyncio.create_task(self._llm_handler(), name="pipe-llm"),
        ]

        # Yield control so all tasks have a chance to initialize
        # (Python 3.13 on Windows may not schedule newly created tasks
        #  promptly without an explicit yield point)
        await asyncio.sleep(0)

        logger.info("StreamingPipeline: 5 stages launched (speculative pre-gen active)")

    async def stop(self):
        """Graceful shutdown of all stages."""
        self._running = False
        self._barge_in_counter += 1
        self._barge_event.set()
        async with self._spec_lock:
            self._spec_partial = None
            self._spec_response = None
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._timem:
            try:
                self._timem.end_session()
                logger.debug("TiMem session ended")
            except Exception:
                pass
        logger.info("StreamingPipeline: stopped")

    def barge_in(self):
        """Signal barge-in — all stages reset, queues cleared."""
        self._barge_in_counter += 1
        self._barge_event.set()
        self._ve.cancel_speech()

    async def _wait_with_barge(self, queue, stage_name: str) -> tuple:
        """
        Wait for a queue item OR a barge-in signal.
        Uses asyncio.wait() with two tasks (no timers) so it works
        around Python 3.13's timer scheduling quirk on Windows.

        Returns (item, was_barge). On barge-in: clears _barge_event,
        returns (None, True). On queue item: returns (item, False).
        """
        _last = getattr(self, f"_barge_last_{stage_name}", 0)
        if self._barge_in_counter != _last:
            setattr(self, f"_barge_last_{stage_name}", self._barge_in_counter)
            self._barge_event.clear()
            return (None, True)

        get_task = asyncio.create_task(queue.get())
        wait_task = asyncio.create_task(self._barge_event.wait())
        done, pending = await asyncio.wait(
            [get_task, wait_task],
            return_when=asyncio.FIRST_COMPLETED
        )
        for t in pending:
            t.cancel()

        if wait_task in done:
            setattr(self, f"_barge_last_{stage_name}", self._barge_in_counter)
            self._barge_event.clear()
            return (None, True)

        try:
            item = get_task.result()
            return (item, False)
        except asyncio.CancelledError:
            return (None, True)

    # ── Stage 1: Mic Capture ──────────────────────────────────

    async def _mic_capture(self):
        """Push raw audio chunks from mic into _audio_q."""
        import sounddevice as sd

        CHUNK, RATE = 512, 16000
        dev = self._ve._select_mic()
        if dev is None:
            logger.error("MicCapture: no mic device")
            return

        stream = sd.InputStream(
            samplerate=RATE, channels=1, device=dev,
            dtype="int16", blocksize=CHUNK,
        )
        _last_barge = 0
        stream.start()
        try:
            while self._running:
                if self._barge_in_counter != _last_barge:
                    _last_barge = self._barge_in_counter
                    await self._drain_queue(self._audio_q)
                try:
                    data, _ = stream.read(CHUNK)
                except Exception:
                    await asyncio.sleep(0.01)
                    continue
                await self._audio_q.put(AudioFrame(data.tobytes(), RATE))
        finally:
            stream.stop()
            stream.close()

    # ── Stage 2: VAD + STT ────────────────────────────────────

    async def _vad_stt(self):
        """
        VAD + Semantic Turn Detection →
        At 0.3s silence: check if utterance is semantically complete.
        If yes → end turn (saves ~700ms).
        If no → continue up to 1.5s max silence.
        """
        import torch

        vad = self._ve._vad
        stt = self._ve._stt_model
        if vad is None or stt is None:
            logger.error("VAD/STT not available")
            return

        from perception.semantic_turn import is_semantically_complete

        CHUNK, RATE = 512, 16000
        SILENCE_EARLY = 0.3   # First semantic check after 0.3s silence
        SILENCE_MAX = 1.5     # Max silence before forced transcription

        buf: list[bytes] = []
        speaking = False
        silence_frames = 0.0
        frame_count = 0
        noise_floor: Optional[float] = None
        early_transcript: Optional[str] = None  # Cached at early check
        early_done = False

        while self._running:
            frame, was_barge = await self._wait_with_barge(self._audio_q, "vad")
            if was_barge:
                buf.clear(); speaking = False; silence_frames = 0; frame_count = 0
                early_transcript = None; early_done = False
                await self._drain_queue(self._audio_q)
                continue

            audio = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
            rms = np.sqrt(np.mean(audio ** 2))

            if noise_floor is None or frame_count < 30:
                noise_floor = rms if noise_floor is None else min(noise_floor, rms)
            gate = max(0.003, (noise_floor or 0) * 3.0)

            if not speaking:
                if rms < gate:
                    frame_count += 1
                    continue
                if frame_count % 3 != 0:
                    frame_count += 1
                    continue

            speech_prob = vad(torch.from_numpy(audio), RATE).item()

            if speech_prob >= 0.5:
                if not speaking:
                    speaking = True
                    logger.debug("pipe-vad: speech start")
                    early_transcript = None
                    early_done = False
                buf.append(frame.data)
                silence_frames = 0.0
            elif speaking:
                buf.append(frame.data)
                silence_frames += CHUNK / RATE

                # ── Hybrid semantic turn detection + Speculative trigger ──
                # Early check at 0.3s: transcribe + check completeness
                if not early_done and silence_frames >= SILENCE_EARLY:
                    early_done = True
                    stt_start = time.time()
                    early_transcript = await self._transcribe(buf, stt)
                    if early_transcript and is_semantically_complete(early_transcript):
                        stt_ms = int((time.time() - stt_start) * 1000)
                        logger.debug("pipe-vad: semantic complete at %.1fs → '%s'",
                                     silence_frames, early_transcript[:40])
                        self.metrics["stt_ms"] = stt_ms
                        await self._transcript_q.put(
                            TranscriptionFrame(text=early_transcript))
                        buf.clear(); speaking = False
                        silence_frames = 0.0; early_done = False
                        early_transcript = None
                        continue

                    # ── Speculative trigger on incomplete partial ──
                    # Push the partial transcript to the speculative pre-generation
                    # queue so the LLM can start generating while user continues.
                    if early_transcript and len(early_transcript) >= 3:
                        logger.debug("pipe-vad: spec trigger on '%s'", early_transcript[:30])
                        await self._partial_q.put(early_transcript)
                    logger.debug("pipe-vad: early check not complete, waiting more")

                # Max silence → force end turn
                if silence_frames >= SILENCE_MAX:
                    stt_start = time.time()
                    # Use cached early transcript if no new audio was added
                    text = early_transcript if early_transcript else await self._transcribe(buf, stt)
                    elapsed = (time.time() - stt_start) * 1000
                    self.metrics["stt_ms"] = int(elapsed)

                    if text:
                        logger.debug("pipe-stt: '%s' (%dms)", text[:40], int(elapsed))
                        await self._transcript_q.put(TranscriptionFrame(text=text))

                    buf.clear(); speaking = False
                    silence_frames = 0.0; early_done = False
                    early_transcript = None

            frame_count += 1

        # Flush any remaining audio
        if buf:
            text = early_transcript or await self._transcribe(buf, stt)
            if text:
                await self._transcript_q.put(TranscriptionFrame(text=text))

    async def _transcribe(self, buf: list[bytes], stt) -> Optional[str]:
        """Transcribe audio buffer with faster-whisper + intent decoding."""
        import wave
        import soundfile as sf

        if len(buf) < 2:
            return None

        tag = uuid.uuid4().hex[:8]
        tmp = os.path.join(tempfile.gettempdir(), f"friday_pipe_{tag}.wav")
        try:
            with wave.open(tmp, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"".join(buf))

            audio, _ = sf.read(tmp)
            if len(audio) == 0:
                return None
            audio = audio.astype(np.float32)
            mx = np.max(np.abs(audio))
            if mx > 0:
                audio = audio / mx * 0.95

            segments, _ = stt.transcribe(
                audio, language="hi",
                beam_size=1, best_of=1, temperature=0.0,
            )
            texts = [s.text.strip() for s in segments]
            text = " ".join(texts).strip()

            if len(text) < 2:
                return None

            # Constrained Intent Decoding (Step 2 from earlier)
            from perception.fuzzy_matcher import match_intent
            decoded = match_intent(text)
            if decoded != text:
                logger.debug("pipe-decode: '%s' -> '%s'", text[:30], decoded[:30])
            return decoded

        except Exception as e:
            logger.error("pipe-transcribe error: %s", e)
            return None
        finally:
            try:
                os.remove(tmp)
            except Exception:
                pass

    # ── Stage 3: Intent Router ────────────────────────────────

    async def _intent_router(self):
        """
        Route transcripts through fuzzy correction, intent classification,
        and action orchestration. Outputs (original_text, decorated_query)
        tuples to _llm_input_q or direct responses via _on_response callback.
        """
        while self._running:
            tf, was_barge = await self._wait_with_barge(self._transcript_q, "intent")
            if was_barge:
                await self._drain_queue(self._transcript_q)
                continue

            text = tf.text
            if len(text) < 2:
                continue

            # Fuzzy correction for STT errors
            try:
                from perception.fuzzy_matcher import match_command
                result = match_command(text)
                if result.get("target") and result.get("confidence", 0) > 0.75:
                    act = result.get("action", "open")
                    tgt = result["target"]
                    corrected = f"{act} {tgt}"
                    if len(corrected) > 3:
                        logger.debug("pipe-fuzzy: '%s' -> '%s'", text[:30], corrected)
                        text = corrected
            except Exception:
                pass

            # Intent classification
            from perception.voice_intent_router import classify_intent, VoiceIntent
            intent = classify_intent(text)

            # SIMPLE → direct response, no LLM
            if intent.category == VoiceIntent.SIMPLE and intent.response:
                logger.debug("pipe-intent: SIMPLE -> '%s'", intent.response[:50])
                if self._on_response:
                    self._on_response(intent.response)
                continue

            # Action orchestration (time/date bypass LLM)
            from perception.voice_action_orchestrator import plan_action
            plan = plan_action(text)

            if plan and plan.action == "get_time_date":
                logger.debug("pipe-intent: inline time/date")
                if self._on_response:
                    self._on_response(plan.response_text)
                continue

            # Build query for LLM
            query = text
            if plan:
                query = (
                    f"[ACTION:{plan.action}] {text}\n"
                    f"Execute this action using the appropriate tool."
                )
            if intent.category == VoiceIntent.COMPLEX:
                query = f"[DEEP_REASONING] {query}"

            await self._llm_input_q.put((text, query))

    # ── Stage 4: Speculative Pre-generation ────────────────────

    async def _speculative_stage(self):
        """
        Speculative pre-generation (Precog-style):
        Reads partial transcripts from _partial_q and speculatively generates
        LLM responses. Cached result is consumed by _llm_handler if the final
        transcript matches.

        Flow:
          [VAD detects partial at 0.3s silence, not complete]
            → _partial_q → _speculative_stage (runs intent + LLM concurrently)
            → _spec_response cached
          [Final transcript arrives at _llm_handler]
            → fuzzy compare with _spec_partial
            → HIT: play cached response instantly
            → MISS: discard cache, regenerate
        """
        while self._running:
            partial, was_barge = await self._wait_with_barge(self._partial_q, "spec")
            if was_barge:
                async with self._spec_lock:
                    self._spec_partial = None
                    self._spec_response = None
                await self._drain_queue(self._partial_q)
                continue

            if not partial or len(partial) < 3:
                continue

            # Same intent routing as _intent_router
            from perception.voice_intent_router import classify_intent, VoiceIntent
            intent = classify_intent(partial)

            if intent.category == VoiceIntent.SIMPLE and intent.response:
                async with self._spec_lock:
                    self._spec_partial = partial
                    self._spec_response = intent.response
                logger.debug("pipe-spec: cached SIMPLE response")
                continue

            from perception.voice_action_orchestrator import plan_action
            plan = plan_action(partial)

            if plan and plan.action == "get_time_date":
                async with self._spec_lock:
                    self._spec_partial = partial
                    self._spec_response = plan.response_text
                logger.debug("pipe-spec: cached time/date response")
                continue

            query = partial
            if plan:
                query = (
                    f"[ACTION:{plan.action}] {partial}\n"
                    f"Execute this action using the appropriate tool."
                )
            if intent.category == VoiceIntent.COMPLEX:
                query = f"[DEEP_REASONING] {query}"

            # Speculative LLM call — only if main LLM handler is not busy
            if self._llm_busy.locked():
                logger.debug("pipe-spec: main LLM busy, skipping speculation")
                continue

            collected = ""
            def _collect(text: str):
                nonlocal collected
                collected += text

            try:
                async with self._llm_busy:
                    await self._nexus.process_user_intent(query, _collect)
            except Exception as e:
                logger.error("pipe-spec: LLM error: %s", e)
                logger.debug("pipe-spec: trace:\n%s", traceback.format_exc())
                continue

            if collected.strip():
                async with self._spec_lock:
                    self._spec_partial = partial
                    self._spec_response = collected.strip()
                logger.debug("pipe-spec: cached response (len=%d) for '%s'",
                             len(collected), partial[:30])

    # ── Stage 5: LLM Handler ──────────────────────────────────

    async def _llm_handler(self):
        """
        Process queries through FRIDAY's nexus LangGraph.
        Cache layers (checked in order):
          1. Speculative cache (ephemeral, per-turn partial transcript match)
          2. Semantic cache (persistent, embedding-based similar query match)
        Results stream via _on_response callback.
        """
        try:
            from rapidfuzz import fuzz
        except ImportError:
            fuzz = None
        from memory.semantic_cache import get_cache
        sc = get_cache()

        while self._running:
            item, was_barge = await self._wait_with_barge(self._llm_input_q, "llm")
            if was_barge:
                async with self._spec_lock:
                    self._spec_partial = None
                    self._spec_response = None
                await self._drain_queue(self._llm_input_q)
                continue
            original, query = item

            if not query.strip():
                continue

            # ── Layer 1: Speculative cache check ──
            async with self._spec_lock:
                if self._spec_partial and self._spec_response:
                    score = fuzz.token_sort_ratio(original, self._spec_partial)
                    if score >= 70:
                        logger.debug("pipe-llm: SPEC HIT (score=%d) → instant play",
                                     score)
                        self.metrics["spec_hits"] += 1
                        if self._on_response:
                            self._on_response(self._spec_response)
                        self._spec_partial = None
                        self._spec_response = None
                        self.metrics["rounds"] += 1
                        continue
                    else:
                        logger.debug("pipe-llm: SPEC MISS (score=%d), checking semantic cache",
                                     score)
                        self.metrics["spec_misses"] += 1
                self._spec_partial = None
                self._spec_response = None

            # ── Layer 2: Semantic cache check ──
            intent_label = ""
            if query.startswith("[ACTION:"):
                end = query.find("]")
                if end > 0:
                    intent_label = query[8:end]
            elif query.startswith("[DEEP_REASONING]"):
                intent_label = "deep_reasoning"

            cached = None
            try:
                cached = sc.lookup(query, intent=intent_label)
            except Exception as sc_err:
                logger.warning("pipe-llm: semantic cache lookup error: %s", sc_err)
            if cached:
                logger.debug("pipe-llm: SEMANTIC HIT (intent=%s) → instant play",
                             intent_label or "any")
                self.metrics["sc_hits"] += 1
                if self._on_response:
                    self._on_response(cached)
                self.metrics["rounds"] += 1
                continue

            self.metrics["sc_misses"] += 1

            # ── Layer 3: TiMem context injection ──
            enriched_query = query
            if self._timem:
                try:
                    timem_ctx = self._timem.recall_formatted(original, k=3, max_tokens=600)
                    if timem_ctx.strip() and "No temporal memory found" not in timem_ctx:
                        enriched_query = query + "\n\n" + timem_ctx
                        self.metrics["timem_recalled"] += 1
                        logger.debug("pipe-llm: TiMem context injected (%d chars)", len(timem_ctx))
                except Exception as te:
                    logger.debug("pipe-llm: TiMem recall error: %s", te)

            llm_start = time.time()
            logger.debug("pipe-llm: processing '%s'", query[:50])

            collected_response = []
            def _stream_output(text: str):
                collected_response.append(text)
                if self._on_response:
                    self._on_response(text)

            try:
                async with self._llm_busy:
                    await self._nexus.process_user_intent(enriched_query, _stream_output)
            except Exception as e:
                logger.error("pipe-llm: error: %s", e)
                logger.debug("pipe-llm: trace:\n%s", traceback.format_exc())
                if self._on_response:
                    self._on_response(f"FRIDAY: Error — {e}")

            # Store LLM response in semantic cache for future hits
            full_response = "".join(collected_response).strip()
            if full_response and len(full_response) >= 5:
                try:
                    sc.store(query, intent_label, full_response)
                except Exception as sc_store_err:
                    logger.debug("pipe-llm: semantic cache store error: %s", sc_store_err)

            # Store turn in TiMem temporal memory
            if self._timem and original.strip():
                try:
                    self._timem.store_turn(
                        user_text=original.strip(),
                        assistant_text=full_response[:500],
                        intent=intent_label,
                    )
                    self.metrics["timem_stored"] += 1
                except Exception as te:
                    logger.debug("pipe-llm: TiMem store error: %s", te)

            elapsed = (time.time() - llm_start) * 1000
            self.metrics["llm_ms"] = int(elapsed)
            self.metrics["rounds"] += 1

            # Record telemetry for RSI self-improvement
            try:
                from memory.self_improve import get_rsi_engine
                rsi = get_rsi_engine()
                rsi.record_telemetry(
                    latency_ms=elapsed,
                    tool_name=intent_label or "llm",
                    success=bool(full_response and len(full_response) >= 5),
                    error="" if full_response else "empty_response",
                    intent=intent_label,
                )
            except Exception:
                pass

    # ── Helpers ────────────────────────────────────────────────

    async def _drain_queue(self, q: asyncio.Queue):
        """Empty a queue by removing all items (non-blocking)."""
        while not q.empty():
            try:
                q.get_nowait()
                q.task_done()
            except asyncio.QueueEmpty:
                break

    @property
    def avg_roundtrip_ms(self) -> int:
        """Average roundtrip time for completed rounds."""
        if self.metrics["rounds"] == 0:
            return 0
        return (self.metrics["stt_ms"] + self.metrics["llm_ms"]) // self.metrics["rounds"]

    def reset_metrics(self):
        """Reset pipeline performance counters."""
        self.metrics = {
            "stt_ms": 0, "llm_ms": 0, "tts_ms": 0, "rounds": 0,
            "spec_hits": 0, "spec_misses": 0,
            "sc_hits": 0, "sc_misses": 0,
        }
