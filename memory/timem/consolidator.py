"""
Memory Consolidator — semantic-guided consolidation across TMT levels.
Level-specific LLM prompts control abstraction granularity.
L1 (Segments) → L2 (Sessions): Summarize facts into session themes.
L2 (Sessions) → L3 (Profile): Extract stable user traits from sessions.
"""
import json
import time
import logging
import threading
import asyncio
from typing import Optional, List, Dict
from .tmt import TemporalMemoryTree, TMTNode, MemoryLevel

logger = logging.getLogger("FRIDAY.Memory.TiMem.Consolidator")

L1_TO_L2_PROMPT = (
    "You are a memory consolidation assistant. Below are raw conversation segments "
    "(facts, commands, observations) from a single interaction session.\n"
    "Create a concise session summary (2-3 sentences) that captures:\n"
    "1. What the user wanted / asked for\n"
    "2. Key facts learned about the user\n"
    "3. Any preferences or patterns observed\n"
    "Write in third person. Be factual. Skip greetings/pleasantries.\n"
    "---\n"
    "{segments}\n"
    "---\n"
    "Session summary:"
)

L2_TO_L3_PROMPT = (
    "You are a long-term profile builder. Below are summaries of multiple "
    "interaction sessions with a user.\n"
    "Extract and update the user's stable profile (2-3 sentences) covering:\n"
    "1. Consistent preferences and habits\n"
    "2. Personality traits (formal/casual, patient/impatient, etc.)\n"
    "3. Topics they frequently ask about\n"
    "4. Communication style preferences\n"
    "Focus on patterns that appear across multiple sessions.\n"
    "Ignore one-time requests. Write in third person.\n"
    "---\n"
    "Existing profile: {existing_profile}\n"
    "---\n"
    "New sessions:\n"
    "{sessions}\n"
    "---\n"
    "Updated profile:"
)


class MemoryConsolidator:
    def __init__(self, tmt: TemporalMemoryTree, llm_callback=None):
        self._tmt = tmt
        self._llm_callback = llm_callback
        self._lock = threading.Lock()

    def set_llm_callback(self, callback):
        self._llm_callback = callback

    async def _call_llm(self, prompt: str) -> Optional[str]:
        if not self._llm_callback:
            logger.debug("No LLM callback; skipping consolidation")
            return None
        try:
            if asyncio.iscoroutinefunction(self._llm_callback):
                result = await self._llm_callback(prompt)
            else:
                result = self._llm_callback(prompt)
            if result and isinstance(result, str) and len(result.strip()) > 10:
                return result.strip()
            return None
        except Exception as e:
            logger.warning("LLM consolidation call failed: %s", e)
            return None

    async def consolidate_session(self, session_id: str) -> Optional[TMTNode]:
        session = self._tmt.get_node(session_id)
        if not session or session.level != MemoryLevel.SESSION:
            logger.warning("consolidate_session: invalid session node")
            return None

        segments = self._tmt.get_children(session_id)
        if not segments:
            logger.debug("No segments to consolidate for session %s", session_id)
            return None

        segments_text = "\n".join(
            f"- [{s.start_time:.0f}] {s.content[:200]}"
            for s in segments
        )

        prompt = L1_TO_L2_PROMPT.format(segments=segments_text)
        summary = await self._call_llm(prompt)

        if summary:
            session.metadata["consolidated"] = True
            session.metadata["segment_count"] = len(segments)
            self._tmt.update_content(
                session_id,
                content=summary,
                metadata={"consolidated": True, "segment_count": len(segments)},
            )
            logger.info("TMT: consolidated session %s (%d segments)", session_id, len(segments))
        else:
            self._fallback_consolidate_session(session, segments)

        return self._tmt.get_node(session_id)

    def _fallback_consolidate_session(self, session: TMTNode, segments: List[TMTNode]):
        content = "; ".join(s.content[:100] for s in segments[:5])
        if len(segments) > 5:
            content += f" (+{len(segments)-5} more)"
        session.metadata["consolidated"] = True
        session.metadata["segment_count"] = len(segments)
        self._tmt.update_content(
            session.node_id,
            content=content,
            metadata=session.metadata,
        )
        logger.debug("TMT: fallback consolidation for session %s", session.node_id)

    async def consolidate_to_profile(self, profile_id: str, session_ids: List[str]) -> Optional[TMTNode]:
        profile = self._tmt.get_node(profile_id)
        if not profile or profile.level != MemoryLevel.PROFILE:
            logger.warning("consolidate_to_profile: invalid profile node")
            return None

        sessions = [s for s in (self._tmt.get_node(sid) for sid in session_ids) if s]

        if not sessions:
            logger.debug("No sessions to consolidate into profile")
            return None

        existing = profile.content if profile.content != "User profile" else "No existing profile"
        sessions_text = "\n".join(
            f"- [{s.start_time:.0f}] {s.content[:300]}"
            for s in sessions
        )

        prompt = L2_TO_L3_PROMPT.format(
            existing_profile=existing,
            sessions=sessions_text,
        )
        summary = await self._call_llm(prompt)

        if summary:
            profile.metadata["consolidated"] = True
            profile.metadata["session_count"] = len(sessions)
            self._tmt.update_content(
                profile_id,
                content=summary,
                metadata={"consolidated": True, "session_count": len(sessions)},
            )
            logger.info("TMT: consolidated profile from %d sessions", len(sessions))
        else:
            profile.metadata["consolidated"] = True
            profile.metadata["session_count"] = len(sessions)
            combined = "; ".join(s.content[:150] for s in sessions[:3])
            self._tmt.update_content(
                profile_id,
                content=combined,
                metadata=profile.metadata,
            )

        return self._tmt.get_node(profile_id)

    async def auto_consolidate(self, session_id: Optional[str] = None):
        if session_id:
            await self.consolidate_session(session_id)
        else:
            session_nodes = self._tmt.get_level_nodes(MemoryLevel.SESSION)
            unconsolidated = [s for s in session_nodes if not s.metadata.get("consolidated")]
            for s in unconsolidated[-5:]:
                await self.consolidate_session(s.node_id)

        profile_nodes = self._tmt.get_level_nodes(MemoryLevel.PROFILE)
        if profile_nodes:
            profile = profile_nodes[0]
            session_nodes = self._tmt.get_level_nodes(MemoryLevel.SESSION)
            consol_sessions = [s for s in session_nodes if s.metadata.get("consolidated")]
            if consol_sessions:
                last_profile_update = profile.metadata.get("last_update", 0)
                new_sessions = [s for s in consol_sessions if s.created_at > last_profile_update]
                if new_sessions:
                    await self.consolidate_to_profile(profile.node_id, [s.node_id for s in new_sessions[-10:]])
                    profile.metadata["last_update"] = time.time()
                    self._tmt.update_content(profile.node_id, profile.content, profile.metadata)
