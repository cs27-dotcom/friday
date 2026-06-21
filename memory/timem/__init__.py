"""
TiMem — Temporal-Hierarchical Memory Consolidation for FRIDAY.

Three components:
  1. TemporalMemoryTree (tmt.py) — 3-level temporal hierarchy
  2. MemoryConsolidator (consolidator.py) — LLM-guided abstraction
  3. ComplexityAwareRecall (recall.py) — adaptive retrieval

Usage:
  from memory.timem import get_timem
  engine = get_timem()
  engine.store_turn("user asked to open chrome")
  results = engine.recall("what apps does user like")
"""
import os
import json
import time
import logging
import threading
import asyncio
from typing import Optional, List, Tuple, Dict
from langchain_core.tools import tool

from .tmt import TemporalMemoryTree, TMTNode, MemoryLevel
from .consolidator import MemoryConsolidator
from .recall import ComplexityAwareRecall

logger = logging.getLogger("FRIDAY.Memory.TiMem")


class TiMemEngine:
    def __init__(self, db_path: str = None):
        self._tmt = TemporalMemoryTree(db_path=db_path)
        self._consolidator = MemoryConsolidator(self._tmt)
        self._recall = ComplexityAwareRecall(self._tmt)
        self._lock = threading.RLock()
        self._current_session_id: Optional[str] = None
        self._current_session_start: float = 0.0
        self._profile_id: Optional[str] = None
        self._ensure_profile()

    def set_llm_callback(self, callback):
        self._consolidator.set_llm_callback(callback)
        self._recall.set_llm_callback(callback)

    def _ensure_profile(self):
        profiles = self._tmt.get_level_nodes(MemoryLevel.PROFILE)
        if profiles:
            self._profile_id = profiles[0].node_id
        else:
            profile = self._tmt.add_node(
                content="User profile",
                level=MemoryLevel.PROFILE,
                metadata={"type": "user_profile", "last_update": 0},
                importance=1.0,
            )
            self._profile_id = profile.node_id

    def start_session(self) -> str:
        now = time.time()
        session = self._tmt.add_node(
            content=f"Session {time.strftime('%Y-%m-%d %H:%M')}",
            level=MemoryLevel.SESSION,
            start_time=now,
            end_time=now,
            metadata={"status": "active", "turn_count": 0},
            importance=0.8,
        )
        with self._lock:
            self._current_session_id = session.node_id
            self._current_session_start = now
        logger.info("TiMem: started session %s", session.node_id)
        return session.node_id

    def end_session(self):
        with self._lock:
            sid = self._current_session_id
            if not sid:
                return
            session = self._tmt.get_node(sid)
            if session:
                session.end_time = time.time()
                session.metadata["status"] = "completed"
                self._tmt.update_content(sid, session.content, session.metadata)
            self._current_session_id = None
        if sid:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self._consolidator.consolidate_session(sid))
            except Exception:
                pass
            logger.info("TiMem: ended session %s", sid)

    def store_turn(
        self,
        user_text: str,
        assistant_text: str = "",
        intent: str = "",
        metadata: Optional[Dict] = None,
    ) -> str:
        with self._lock:
            if not self._current_session_id:
                self.start_session()
            sid = self._current_session_id

        now = time.time()
        content = f"User: {user_text}"
        if assistant_text:
            content += f" | Assistant: {assistant_text}"
        if intent:
            content += f" [intent: {intent}]"

        meta = {
            "intent": intent,
            "session_id": sid,
            "turn_time": now,
        }
        if metadata:
            meta.update(metadata)

        node = self._tmt.add_node(
            content=content,
            level=MemoryLevel.SEGMENT,
            start_time=now,
            end_time=now,
            parent_id=sid,
            metadata=meta,
            importance=0.6 if intent else 0.3,
        )

        session = self._tmt.get_node(sid)
        if session:
            session.end_time = now
            session.metadata["turn_count"] = session.metadata.get("turn_count", 0) + 1
            self._tmt.update_content(sid, session.content, session.metadata)

        logger.debug("TiMem: stored turn %s in session %s", node.node_id, sid)
        return node.node_id

    def recall(
        self,
        query: str,
        k: int = 5,
        with_ancestors: bool = True,
    ) -> List[Tuple[TMTNode, float, str]]:
        if with_ancestors:
            return self._recall.recall_with_ancestors(query, k=k)
        return self._recall.recall(query, k=k)

    def recall_formatted(self, query: str, k: int = 5, max_tokens: int = 2000) -> str:
        results = self.recall(query, k=k)
        return self._recall.format_for_context(results, max_tokens=max_tokens)

    async def consolidate(self, session_id: Optional[str] = None):
        await self._consolidator.auto_consolidate(session_id)

    def get_stats(self) -> Dict:
        tmt_stats = self._tmt.stats()
        with self._lock:
            tmt_stats["active_session"] = self._current_session_id is not None
        return tmt_stats

    def clear(self):
        self._tmt.clear()
        self._ensure_profile()
        with self._lock:
            self._current_session_id = None
        logger.info("TiMem: cleared all memory")

    def get_recent(self, limit: int = 10, level: Optional[str] = None) -> List[Dict]:
        lvl_map = {"segment": MemoryLevel.SEGMENT, "session": MemoryLevel.SESSION, "profile": MemoryLevel.PROFILE}
        ml = lvl_map.get(level.lower()) if level else None
        nodes = self._tmt.get_recent_nodes(limit=limit, level=ml)
        return [
            {
                "id": n.node_id,
                "level": LEVEL_NAMES.get(n.level.value, f"L{n.level.value}"),
                "content": n.content[:200],
                "time": n.created_at,
                "importance": n.importance,
            }
            for n in nodes
        ]

    def get_current_session_id(self) -> Optional[str]:
        with self._lock:
            return self._current_session_id


_engine_instance = None
_engine_lock = threading.Lock()
LEVEL_NAMES = {1: "Segment", 2: "Session", 3: "Profile"}


def get_timem(db_path: str = None) -> TiMemEngine:
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                _engine_instance = TiMemEngine(db_path=db_path)
    return _engine_instance


def reset_timem():
    global _engine_instance
    with _engine_lock:
        _engine_instance = None
