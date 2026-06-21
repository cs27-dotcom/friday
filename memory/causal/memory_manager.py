"""
FRIDAY — Smart Memory Manager v2 (Phase 5 Upgrade)
====================================================
Episodic + Semantic memory with:
- Score-based ranking (relevance × recency decay)
- Deduplication + semantic merge
- Top-K injection for context_engine
- Importance weighting (explicit + implicit)
- SQLite persistence for memory stats
"""
import time, math, logging, sqlite3, os, json
from typing import List, Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger("FRIDAY.Memory.Manager")

DB_PATH = "data/sql_memory/memory_manager.db"
os.makedirs("data/sql_memory", exist_ok=True)


class MemoryManager:
    """
    Smart Memory Manager — Score, Decay, Merge, Rank.
    Used by context_engine.py to inject only the best memories.
    """

    def __init__(
        self,
        decay_rate: float = 0.08,          # slower decay = memories last longer
        relevance_weight: float = 1.2,
        recency_weight: float = 0.6,
        importance_weight: float = 0.8,
    ):
        self.decay_rate       = decay_rate
        self.relevance_weight = relevance_weight
        self.recency_weight   = recency_weight
        self.importance_weight = importance_weight
        self._init_db()

    # ── DB ─────────────────────────────────────────────────────────
    def _init_db(self):
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_stats (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp  REAL,
                    query      TEXT,
                    retrieved  INTEGER,
                    injected   INTEGER,
                    avg_score  REAL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_store (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    content     TEXT UNIQUE,
                    mem_type    TEXT DEFAULT 'episodic',
                    importance  REAL DEFAULT 0.5,
                    access_count INTEGER DEFAULT 1,
                    created_at  REAL,
                    last_accessed REAL,
                    tags        TEXT DEFAULT '[]'
                )
            """)
            conn.commit()

    # ── Scoring ────────────────────────────────────────────────────
    def _recency_score(self, ingested_at: float) -> float:
        """Exponential decay: newer = higher score."""
        days_old = (time.time() - ingested_at) / 86400
        return math.exp(-self.decay_rate * days_old)

    def _importance_score(self, mem: Dict) -> float:
        """Explicit importance tag (0-1), default 0.5."""
        return float(mem.get("metadata", {}).get("importance", 0.5))

    def score_memory(self, mem: Dict) -> float:
        """Combined score = relevance + recency + importance."""
        meta         = mem.get("metadata", {})
        ingested_at  = meta.get("ingested_at", time.time())
        base_score   = float(mem.get("score", 0.5))     # from vector DB cosine sim

        recency      = self._recency_score(ingested_at)
        importance   = self._importance_score(mem)
        access_boost = min(meta.get("access_count", 1) * 0.02, 0.2)  # frequent = boost

        final = (
            base_score  * self.relevance_weight  +
            recency     * self.recency_weight     +
            importance  * self.importance_weight  +
            access_boost
        )
        mem["final_score"] = round(final, 4)
        return final

    # ── Ranking & Filtering ────────────────────────────────────────
    def rank_and_filter_memories(
        self, memories: List[Dict[str, Any]], limit: int = 5, min_score: float = 0.3
    ) -> List[Dict[str, Any]]:
        """
        Rank memories by combined score, filter below min_score, return top-K.
        Also logs stats to DB.
        """
        if not memories:
            return []

        scored = []
        for mem in memories:
            s = self.score_memory(mem)
            if s >= min_score:
                scored.append(mem)

        scored.sort(key=lambda x: x.get("final_score", 0), reverse=True)
        result = scored[:limit]

        # Log stats
        avg = sum(m.get("final_score", 0) for m in result) / max(len(result), 1)
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    "INSERT INTO memory_stats (timestamp, retrieved, injected, avg_score) VALUES (?,?,?,?)",
                    (time.time(), len(memories), len(result), avg)
                )
        except Exception:
            pass

        logger.info(f"🧠 Memory: {len(memories)} retrieved → {len(result)} injected (avg score {avg:.3f})")
        return result

    # ── Deduplication & Merge ──────────────────────────────────────
    def deduplicate_and_merge(self, memories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Removes exact duplicates. For near-duplicates, keeps highest-scored.
        In production: would use LLM semantic merge.
        """
        seen: Dict[str, Dict] = {}
        for mem in memories:
            content = (mem.get("memory") or mem.get("text") or mem.get("content", "")).strip()
            # Simple prefix dedup (first 80 chars)
            key = content[:80].lower()
            if key not in seen:
                seen[key] = mem
            else:
                if mem.get("final_score", 0) > seen[key].get("final_score", 0):
                    seen[key] = mem
        return list(seen.values())

    # ── Persistence helpers ────────────────────────────────────────
    def store_memory(self, content: str, mem_type: str = "episodic",
                     importance: float = 0.5, tags: List[str] = None):
        """Persist a memory to SQLite store."""
        tags_json = json.dumps(tags or [])
        now = time.time()
        try:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    INSERT INTO memory_store (content, mem_type, importance, created_at, last_accessed, tags)
                    VALUES (?,?,?,?,?,?)
                    ON CONFLICT(content) DO UPDATE SET
                        access_count = access_count + 1,
                        last_accessed = ?,
                        importance = MAX(importance, ?)
                """, (content, mem_type, importance, now, now, tags_json, now, importance))
        except Exception as e:
            logger.warning(f"Memory store error: {e}")

    def get_stats(self) -> str:
        """Return memory manager statistics."""
        try:
            with sqlite3.connect(DB_PATH) as conn:
                total = conn.execute("SELECT COUNT(*) FROM memory_store").fetchone()[0]
                recent = conn.execute(
                    "SELECT AVG(injected), AVG(avg_score) FROM memory_stats WHERE timestamp > ?",
                    (time.time() - 86400,)
                ).fetchone()
                inj  = round(recent[0] or 0, 1)
                score= round(recent[1] or 0, 3)
            return (
                f"🧠 Memory Manager Stats\n"
                f"   Stored memories : {total}\n"
                f"   Avg injected/req: {inj}\n"
                f"   Avg quality score: {score}\n"
                f"   Decay rate      : {self.decay_rate}/day"
            )
        except Exception as e:
            return f"Stats unavailable: {e}"

    def build_context_block(self, memories: List[Dict], query: str = "") -> str:
        """
        Build a formatted context block for injection into system prompt.
        Only top memories, formatted cleanly.
        """
        ranked = self.rank_and_filter_memories(memories, limit=5)
        ranked = self.deduplicate_and_merge(ranked)

        if not ranked:
            return ""

        lines = ["📚 Relevant Memory Context:"]
        for i, m in enumerate(ranked, 1):
            content = m.get("memory") or m.get("text") or m.get("content", "")
            score   = m.get("final_score", 0)
            m_type  = m.get("metadata", {}).get("type", "memory")
            lines.append(f"  [{i}] ({m_type}, score={score:.2f}) {content[:200]}")

        return "\n".join(lines)


# Global singleton
memory_manager = MemoryManager()
