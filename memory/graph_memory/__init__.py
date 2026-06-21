"""
GraphMemoryEngine — FRIDAY's hybrid temporal graph memory system.
Facade that ties together all submodules: graph store, note store, extractor,
retrieval, evolution, forgetting, and reflection.

Usage:
    from memory.graph_memory import get_graph_memory
    engine = get_graph_memory()
    context = await engine.retrieve_context("what did we talk about last?")
    await engine.remember("user text", "agent text", session_id="s1")
"""
import asyncio
import logging
import time
import threading
from typing import List, Optional, Dict, Any
from .schema import MemoryNote, GraphNode, NodeType, EdgeType, TemporalEdge
from .graph_store import get_graph_store
from .note_store import get_note_store
from .extractor import extract_from_turn, extraction_to_graph
from .retrieval import hybrid_retrieve, classify_query
from .evolution import evolve
from .forgetting import run_forgetting_cycle
from .reflection import run_reflection_cycle

logger = logging.getLogger("FRIDAY.GraphMemory.Engine")


class GraphMemoryEngine:
    def __init__(self, db_path: str = None):
        from .graph_store import get_graph_store
        from .note_store import get_note_store
        self.graph = get_graph_store()
        self.notes = get_note_store()
        self._turn_buffer = []
        self._buffer_size = 5

    async def retrieve_context(
        self, query: str, max_notes: int = 5, max_hops: int = 2
    ) -> str:
        query_type = classify_query(query)
        notes, graph_nodes, context = hybrid_retrieve(
            query, k_anchor=max_notes, max_hops=max_hops, top_k=10
        )
        return context

    async def remember(
        self, user_text: str, agent_text: str = "",
        session_id: str = "", turn_id: str = "",
    ) -> Optional[str]:
        try:
            extraction = await extract_from_turn(user_text, agent_text)
            nodes, edges = extraction_to_graph(extraction, session_id, time.time())

            note_content = ""
            if extraction.get("key_facts"):
                note_content = "; ".join(extraction["key_facts"])
            elif extraction.get("entities"):
                note_content = f"User mentioned: {', '.join(e['name'] for e in extraction['entities'][:3])}"
            if extraction.get("task_state"):
                note_content = f"Task {extraction['task_state']}: {note_content}"

            if note_content:
                keywords = list(set(
                    e["name"] for e in extraction.get("entities", [])
                ))
                tags = list(set(
                    p["topic"] for p in extraction.get("preferences", [])
                )) if extraction.get("preferences") else []

                note = self.notes.add_note(
                    content=note_content,
                    keywords=keywords,
                    tags=tags + [f"emotion:{extraction.get('emotion', 'neutral')}"],
                    importance=0.6 if extraction.get("task_state") == "completed" else 0.4,
                    source_turn_id=turn_id,
                    session_id=session_id,
                )

                for n in nodes:
                    self.graph.upsert_node(
                        n.node_id, n.node_type, n.label,
                        description=n.description, importance=n.importance,
                        metadata=n.metadata,
                    )
                for e in edges:
                    self.graph.add_edge(e)

                try:
                    await evolve(note)
                except Exception:
                    pass

                return note.note_id

        except Exception as e:
            logger.warning(f"GraphMemory.remember failed: {e}")
        return None

    async def batch_remember(
        self, turns: List[Dict[str, str]], session_id: str = ""
    ) -> int:
        count = 0
        for turn in turns:
            nid = await self.remember(
                turn.get("user", ""),
                turn.get("agent", ""),
                session_id=session_id,
                turn_id=turn.get("turn_id", ""),
            )
            if nid:
                count += 1
        return count

    async def run_maintenance(self):
        await run_forgetting_cycle()
        await run_reflection_cycle()
        logger.info("GraphMemory: maintenance cycle complete")

    async def reindex(self):
        self.graph = get_graph_store()
        self.notes = get_note_store()
        logger.info("GraphMemory: reindexed")

    def get_user_model(self) -> Dict[str, Any]:
        prefs = self.graph.search_nodes_by_label("", node_type=NodeType.PREFERENCE)
        reflections = self.graph.search_nodes_by_label("", node_type=NodeType.REFLECTION)
        return {
            "preferences": [
                {"label": n.label, "description": n.description, "importance": n.importance}
                for n in prefs[:20]
            ],
            "reflections": [
                {"label": n.label, "content": n.description, "confidence": n.importance}
                for n in reflections[:10]
            ],
            "total_notes": self.notes.get_count(),
            "total_nodes": self.graph.get_node_count(),
        }

    def build_context_block(self, query: str = "") -> str:
        try:
            notes, graph_nodes, context = hybrid_retrieve(query, k_anchor=3, max_hops=1, top_k=5)
            if not notes and not graph_nodes:
                return ""
            lines = ["### GRAPH MEMORY ###"]
            for note in notes[:3]:
                lines.append(f"  • {note.content[:200]}")
            prefs = self.graph.search_nodes_by_label("", node_type=NodeType.PREFERENCE)
            if prefs:
                lines.append("  Known preferences:")
                for p in prefs[:3]:
                    lines.append(f"    - {p.label}: {p.description[:60]}")
            return "\n".join(lines)
        except Exception:
            return ""

    def get_stats(self) -> dict:
        return {
            "notes": self.notes.get_count(),
            "nodes": self.graph.get_node_count(),
            "edges": self.graph.get_edge_count(),
        }


_engine_instance = None
_engine_lock = threading.Lock()


def get_graph_memory(db_path: str = None) -> GraphMemoryEngine:
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                _engine_instance = GraphMemoryEngine(db_path=db_path)
    return _engine_instance
