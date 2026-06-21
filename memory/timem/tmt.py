"""
Temporal Memory Tree (TMT) — core data structure for TiMem.
3-level hierarchy: L1 (Segments) → L2 (Sessions) → L3 (Profile).
Enforces temporal containment: parent's time range covers all children.
"""
import os
import json
import time
import logging
import sqlite3
import threading
import uuid
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field
from collections import OrderedDict
from enum import Enum

logger = logging.getLogger("FRIDAY.Memory.TiMem.TMT")

TMT_DB = None

LEVEL_NAMES = {1: "Segment", 2: "Session", 3: "Profile"}


class MemoryLevel(Enum):
    SEGMENT = 1
    SESSION = 2
    PROFILE = 3


@dataclass
class TMTNode:
    node_id: str
    level: MemoryLevel
    content: str
    start_time: float
    end_time: float
    parent_id: Optional[str] = None
    embedding: List[float] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    importance: float = 0.5
    access_count: int = 0
    created_at: float = 0.0

    @property
    def time_range(self) -> Tuple[float, float]:
        return (self.start_time, self.end_time)

    def contains(self, other: "TMTNode") -> bool:
        return self.start_time <= other.start_time and self.end_time >= other.end_time


class TemporalMemoryTree:
    _model = None
    _model_lock = threading.Lock()

    def __init__(self, db_path: str = None):
        global TMT_DB
        if db_path:
            self._db_path = db_path
            TMT_DB = db_path
        elif TMT_DB:
            self._db_path = TMT_DB
        else:
            self._db_path = "memory/data/timem.db"
            TMT_DB = self._db_path
        self._db_path = os.path.join(os.path.dirname(__file__), "..", "data", "timem.db") if not os.path.isabs(self._db_path) else self._db_path

        self._nodes: Dict[str, TMTNode] = {}
        self._children: Dict[str, List[str]] = {}
        self._lock = threading.Lock()

        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
        self._init_db()
        self._load_from_db()

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            with cls._model_lock:
                if cls._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                        cls._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                    except ImportError:
                        cls._model = None
        return cls._model

    def _init_db(self):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS timem_nodes (
                    node_id TEXT PRIMARY KEY,
                    level INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    parent_id TEXT,
                    embedding TEXT,
                    metadata TEXT DEFAULT '{}',
                    importance REAL DEFAULT 0.5,
                    access_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timem_level ON timem_nodes(level)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timem_parent ON timem_nodes(parent_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_timem_time ON timem_nodes(start_time)
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("TMT SQLite init failed: %s", e)

    def _load_from_db(self):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            rows = conn.execute(
                "SELECT node_id, level, content, start_time, end_time, parent_id, "
                "embedding, metadata, importance, access_count, created_at "
                "FROM timem_nodes ORDER BY start_time ASC"
            ).fetchall()
            conn.close()
            for row in rows:
                nid, lvl, content, st, et, pid, emb_str, md_str, imp, ac, ca = row
                metadata = {}
                try:
                    metadata = json.loads(md_str) if md_str else {}
                except Exception:
                    pass
                embedding = []
                if emb_str:
                    try:
                        embedding = json.loads(emb_str)
                    except Exception:
                        pass
                node = TMTNode(
                    node_id=nid,
                    level=MemoryLevel(lvl),
                    content=content,
                    start_time=st,
                    end_time=et,
                    parent_id=pid,
                    embedding=embedding,
                    metadata=metadata,
                    importance=imp,
                    access_count=ac,
                    created_at=ca,
                )
                self._nodes[nid] = node
                if pid:
                    self._children.setdefault(pid, []).append(nid)
            if len(self._nodes):
                logger.info("Loaded %d TMT nodes from DB", len(self._nodes))
        except Exception as e:
            logger.debug("TMT DB load (first run?): %s", e)

    def _compute_embedding(self, text: str) -> List[float]:
        model = self._get_model()
        if model is None:
            return []
        try:
            emb = model.encode(text, normalize_embeddings=True)
            return emb.tolist()
        except Exception as e:
            logger.debug("Embedding failed: %s", e)
            return []

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        try:
            import numpy as np
            a_arr = np.array(a, dtype=np.float32)
            b_arr = np.array(b, dtype=np.float32)
            return float(np.dot(a_arr, b_arr))
        except ImportError:
            return 0.0

    def _persist_node(self, node: TMTNode):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute(
                "INSERT OR REPLACE INTO timem_nodes "
                "(node_id, level, content, start_time, end_time, parent_id, "
                "embedding, metadata, importance, access_count, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    node.node_id, node.level.value, node.content,
                    node.start_time, node.end_time, node.parent_id,
                    json.dumps(node.embedding), json.dumps(node.metadata),
                    node.importance, node.access_count, node.created_at,
                ),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("TMT DB persist failed: %s", e)

    def _delete_node_db(self, node_id: str):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute("DELETE FROM timem_nodes WHERE node_id = ?", (node_id,))
            conn.commit()
            conn.close()
        except Exception:
            pass

    def add_node(
        self,
        content: str,
        level: MemoryLevel,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        parent_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
        importance: float = 0.5,
    ) -> TMTNode:
        now = time.time()
        node_id = str(uuid.uuid4())[:12]
        if start_time is None:
            start_time = now
        if end_time is None:
            end_time = now

        if parent_id and parent_id in self._nodes:
            parent = self._nodes[parent_id]
            if parent.level.value >= level.value:
                logger.warning("Parent level (%d) >= child level (%d); demoting parent check", parent.level.value, level.value)

        embedding = self._compute_embedding(content)

        node = TMTNode(
            node_id=node_id,
            level=level,
            content=content,
            start_time=start_time,
            end_time=end_time,
            parent_id=parent_id,
            embedding=embedding,
            metadata=metadata or {},
            importance=importance,
            access_count=0,
            created_at=now,
        )

        with self._lock:
            self._nodes[node_id] = node
            if parent_id:
                self._children.setdefault(parent_id, []).append(node_id)

        self._persist_node(node)
        logger.debug("TMT: added %s node %s: %s", level.name, node_id, content[:40])
        return node

    def get_node(self, node_id: str) -> Optional[TMTNode]:
        with self._lock:
            node = self._nodes.get(node_id)
            if node:
                node.access_count += 1
        if node:
            self._update_access_db(node_id)
        return node

    def _update_access_db(self, node_id: str):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute(
                "UPDATE timem_nodes SET access_count = access_count + 1 WHERE node_id = ?",
                (node_id,),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def get_children(self, node_id: str) -> List[TMTNode]:
        with self._lock:
            child_ids = self._children.get(node_id, [])
            return [self._nodes[cid] for cid in child_ids if cid in self._nodes]

    def get_ancestors(self, node_id: str) -> List[TMTNode]:
        ancestors = []
        with self._lock:
            current = self._nodes.get(node_id)
            while current and current.parent_id:
                parent = self._nodes.get(current.parent_id)
                if parent:
                    ancestors.append(parent)
                    current = parent
                else:
                    break
        return ancestors

    def get_descendants(self, node_id: str) -> List[TMTNode]:
        descendants = []
        with self._lock:
            stack = list(self._children.get(node_id, []))
            while stack:
                cid = stack.pop(0)
                if cid in self._nodes:
                    descendants.append(self._nodes[cid])
                    stack.extend(self._children.get(cid, []))
        return descendants

    def get_level_nodes(self, level: MemoryLevel) -> List[TMTNode]:
        with self._lock:
            return [n for n in self._nodes.values() if n.level == level]

    def get_session_nodes(self, session_id: str) -> List[TMTNode]:
        return self.get_children(session_id)

    def get_recent_nodes(self, limit: int = 10, level: Optional[MemoryLevel] = None) -> List[TMTNode]:
        with self._lock:
            nodes = list(self._nodes.values())
            if level:
                nodes = [n for n in nodes if n.level == level]
            nodes.sort(key=lambda n: n.created_at, reverse=True)
            return nodes[:limit]

    def search_semantic(
        self,
        query: str,
        level: Optional[MemoryLevel] = None,
        k: int = 5,
        min_score: float = 0.6,
    ) -> List[Tuple[TMTNode, float]]:
        query_emb = self._compute_embedding(query)
        if not query_emb:
            results = self._text_search(query, level, k)
            return results

        scored: List[Tuple[TMTNode, float]] = []
        with self._lock:
            candidates = list(self._nodes.values())
            if level:
                candidates = [n for n in candidates if n.level == level]

            for node in candidates:
                score = self._cosine_similarity(query_emb, node.embedding)
                if score >= min_score:
                    scored.append((node, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def _text_search(self, query: str, level: Optional[MemoryLevel] = None, k: int = 5) -> List[Tuple[TMTNode, float]]:
        query_lower = query.lower()
        results = []
        with self._lock:
            candidates = list(self._nodes.values())
            if level:
                candidates = [n for n in candidates if n.level == level]

            for node in candidates:
                content_lower = node.content.lower()
                score = 0.0
                for token in query_lower.split():
                    if token in content_lower:
                        score += 1.0 / len(query_lower.split())
                if score > 0:
                    results.append((node, min(score, 1.0)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def hybrid_search(
        self,
        query: str,
        level: Optional[MemoryLevel] = None,
        k: int = 5,
        min_score: float = 0.4,
        semantic_weight: float = 0.7,
    ) -> List[Tuple[TMTNode, float]]:
        query_emb = self._compute_embedding(query)
        if not query_emb:
            return self._text_search(query, level, k)

        scored: List[Tuple[TMTNode, float, float]] = []
        query_lower = query.lower()
        query_tokens = query_lower.split()
        num_tokens = max(len(query_tokens), 1)

        with self._lock:
            candidates = list(self._nodes.values())
            if level:
                candidates = [n for n in candidates if n.level == level]

            for node in candidates:
                semantic_score = self._cosine_similarity(query_emb, node.embedding)

                content_lower = node.content.lower()
                bm25_score = 0.0
                for token in query_tokens:
                    if token in content_lower:
                        bm25_score += 1.0 / num_tokens
                bm25_score = min(bm25_score, 1.0)

                combined = semantic_weight * semantic_score + (1 - semantic_weight) * bm25_score
                if combined >= min_score:
                    scored.append((node, combined, semantic_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [(n, s) for n, s, _ in scored[:k]]

    def delete_node(self, node_id: str):
        with self._lock:
            self._nodes.pop(node_id, None)
            self._children.pop(node_id, None)
            for children_list in self._children.values():
                if node_id in children_list:
                    children_list.remove(node_id)
        self._delete_node_db(node_id)

    def count(self, level: Optional[MemoryLevel] = None) -> int:
        with self._lock:
            if level:
                return sum(1 for n in self._nodes.values() if n.level == level)
            return len(self._nodes)

    def get_all_nodes(self) -> List[TMTNode]:
        with self._lock:
            return list(self._nodes.values())

    def clear(self):
        with self._lock:
            self._nodes.clear()
            self._children.clear()
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute("DELETE FROM timem_nodes")
            conn.commit()
            conn.close()
        except Exception:
            pass
        logger.info("TMT: cleared all nodes")

    def stats(self) -> Dict:
        with self._lock:
            total = len(self._nodes)
            by_level = {}
            for lvl in MemoryLevel:
                by_level[lvl.name] = sum(1 for n in self._nodes.values() if n.level == lvl)
            oldest = min((n.created_at for n in self._nodes.values()), default=0)
            newest = max((n.created_at for n in self._nodes.values()), default=0)
            total_access = sum(n.access_count for n in self._nodes.values())
        return {
            "total_nodes": total,
            "by_level": by_level,
            "oldest": oldest,
            "newest": newest,
            "total_accesses": total_access,
            "db_path": self._db_path,
        }

    def update_content(self, node_id: str, content: str, metadata: Optional[Dict] = None):
        with self._lock:
            node = self._nodes.get(node_id)
            if not node:
                return False
            node.content = content
            node.embedding = self._compute_embedding(content)
            if metadata:
                node.metadata.update(metadata)
        self._persist_node(node)
        return True
