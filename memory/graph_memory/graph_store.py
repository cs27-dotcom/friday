"""
GraphStore — SQLite-backed temporal graph for FRIDAY graph memory.
Stores nodes, temporal edges, and supports fast traversal queries.
"""
import json
import logging
import sqlite3
import time
import threading
from typing import Optional, List, Tuple, Dict, Any

from .schema import GraphNode, TemporalEdge, NodeType, EdgeType

logger = logging.getLogger("FRIDAY.GraphMemory.GraphStore")

DB_PATH = "data/sql_memory/graph_memory.db"


class GraphStore:
    def __init__(self, db_path: str = DB_PATH):
        self._db_path = db_path
        self._local = threading.local()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
        return self._local.conn

    def _init_db(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                label TEXT NOT NULL,
                description TEXT DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                access_count INTEGER DEFAULT 0,
                importance REAL DEFAULT 0.5,
                metadata TEXT DEFAULT '{}',
                embedding BLOB
            );
            CREATE TABLE IF NOT EXISTS edges (
                edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                created_at REAL NOT NULL,
                valid_from REAL NOT NULL,
                valid_to REAL,
                last_accessed REAL DEFAULT 0.0,
                confidence REAL DEFAULT 1.0,
                salience REAL DEFAULT 0.5,
                source_type TEXT DEFAULT 'extraction',
                metadata TEXT DEFAULT '{}',
                FOREIGN KEY(source_id) REFERENCES nodes(node_id),
                FOREIGN KEY(target_id) REFERENCES nodes(node_id)
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);
            CREATE INDEX IF NOT EXISTS idx_nodes_label ON nodes(label);
            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
            CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(edge_type);
            CREATE INDEX IF NOT EXISTS idx_edges_valid ON edges(valid_from, valid_to);
            CREATE TABLE IF NOT EXISTS memory_worth (
                node_id TEXT PRIMARY KEY,
                success_count INTEGER DEFAULT 0,
                failure_count INTEGER DEFAULT 0,
                last_outcome REAL,
                FOREIGN KEY(node_id) REFERENCES nodes(node_id)
            );
        """)
        conn.commit()

    def upsert_node(self, node_id: str, node_type, label: str,
                    description: str = "", importance: float = 0.5,
                    metadata: Dict = None, embedding: List[float] = None,
                    created_at: float = 0.0, access_count: int = 0) -> bool:
        conn = self._get_conn()
        meta_json = json.dumps(metadata or {})
        emb_bytes = json.dumps(embedding) if embedding else None
        now = time.time()
        node_type_val = node_type.value if hasattr(node_type, 'value') else str(node_type)
        try:
            conn.execute("""
                INSERT INTO nodes (node_id, node_type, label, description, created_at, updated_at,
                                   access_count, importance, metadata, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    label=excluded.label,
                    description=excluded.description,
                    updated_at=?,
                    access_count=access_count+1,
                    importance=excluded.importance,
                    metadata=excluded.metadata
            """, (node_id, node_type_val, label, description,
                  created_at or now, now,
                  access_count, importance, meta_json, emb_bytes,
                  now))
            conn.commit()
            return True
        except Exception as e:
            logger.warning(f"GraphStore.upsert_node failed: {e}")
            return False

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        if not row:
            return None
        return self._row_to_node(row)

    def _row_to_node(self, row) -> GraphNode:
        return GraphNode(
            node_id=row["node_id"],
            node_type=NodeType(row["node_type"]),
            label=row["label"],
            description=row["description"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            access_count=row["access_count"],
            importance=row["importance"],
            metadata=json.loads(row["metadata"] or "{}"),
            embedding=json.loads(row["embedding"]) if row["embedding"] else None,
        )

    def add_edge(self, edge: TemporalEdge) -> bool:
        conn = self._get_conn()
        meta_json = json.dumps(edge.metadata)
        try:
            conn.execute("""
                INSERT INTO edges (source_id, target_id, edge_type, created_at, valid_from, valid_to,
                                   last_accessed, confidence, salience, source_type, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (edge.source_id, edge.target_id, edge.edge_type.value,
                  edge.created_at, edge.valid_from, edge.valid_to,
                  edge.last_accessed, edge.confidence, edge.salience,
                  edge.source_type, meta_json))
            conn.commit()
            return True
        except Exception as e:
            logger.warning(f"GraphStore.add_edge failed: {e}")
            return False

    def traverse(self, node_id: str, edge_types: Optional[List[str]] = None,
                 max_hops: int = 2, direction: str = "both",
                 valid_at: Optional[float] = None) -> List[Tuple[GraphNode, str, float]]:
        conn = self._get_conn()
        t = valid_at or time.time()
        results = []
        visited = {node_id}
        queue = [(node_id, 0)]

        while queue:
            current, hop = queue.pop(0)
            if hop >= max_hops:
                continue

            type_filter = ""
            params: List[Any] = [current, t, t]
            if edge_types:
                placeholders = ",".join("?" for _ in edge_types)
                type_filter = f"AND e.edge_type IN ({placeholders})"
                params = [current, t, t] + edge_types

            if direction in ("out", "both"):
                rows = conn.execute(f"""
                    SELECT DISTINCT n.*, e.edge_type as _etype, e.salience as _salience
                    FROM edges e JOIN nodes n ON e.target_id = n.node_id
                    WHERE e.source_id = ? AND (e.valid_to IS NULL OR e.valid_to > ?)
                    AND e.valid_from <= ? {type_filter}
                """, params).fetchall()
                for r in rows:
                    if r["node_id"] not in visited:
                        visited.add(r["node_id"])
                        results.append((self._row_to_node(r), r["_etype"], r["_salience"]))
                        queue.append((r["node_id"], hop + 1))

            if direction in ("in", "both"):
                params_in = [current, t, t]
                if edge_types:
                    params_in = [current, t, t] + edge_types
                rows = conn.execute(f"""
                    SELECT DISTINCT n.*, e.edge_type as _etype, e.salience as _salience
                    FROM edges e JOIN nodes n ON e.source_id = n.node_id
                    WHERE e.target_id = ? AND (e.valid_to IS NULL OR e.valid_to > ?)
                    AND e.valid_from <= ? {type_filter}
                """, params_in).fetchall()
                for r in rows:
                    if r["node_id"] not in visited:
                        visited.add(r["node_id"])
                        results.append((self._row_to_node(r), r["_etype"], r["_salience"]))
                        queue.append((r["node_id"], hop + 1))

        return results

    def get_edges_for_node(self, node_id: str, valid_at: Optional[float] = None) -> List[TemporalEdge]:
        conn = self._get_conn()
        t = valid_at or time.time()
        rows = conn.execute("""
            SELECT * FROM edges
            WHERE (source_id = ? OR target_id = ?)
            AND (valid_to IS NULL OR valid_to > ?)
            AND valid_from <= ?
            ORDER BY created_at DESC
        """, (node_id, node_id, t, t)).fetchall()
        return [self._row_to_edge(r) for r in rows]

    def _row_to_edge(self, row) -> TemporalEdge:
        return TemporalEdge(
            source_id=row["source_id"],
            target_id=row["target_id"],
            edge_type=EdgeType(row["edge_type"]),
            created_at=row["created_at"],
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            last_accessed=row["last_accessed"],
            confidence=row["confidence"],
            salience=row["salience"],
            source_type=row["source_type"],
            metadata=json.loads(row["metadata"] or "{}"),
        )

    def expire_edge(self, source_id: str, target_id: str, edge_type: str, valid_to: float) -> bool:
        conn = self._get_conn()
        cur = conn.execute("""
            UPDATE edges SET valid_to = ?
            WHERE source_id = ? AND target_id = ? AND edge_type = ? AND valid_to IS NULL
        """, (valid_to, source_id, target_id, edge_type))
        conn.commit()
        return cur.rowcount > 0

    def update_memory_worth(self, node_id: str, success: bool) -> bool:
        conn = self._get_conn()
        col = "success_count" if success else "failure_count"
        conn.execute(f"""
            INSERT INTO memory_worth (node_id, success_count, failure_count, last_outcome)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(node_id) DO UPDATE SET
                {col} = {col} + 1,
                last_outcome = excluded.last_outcome
        """, (node_id, 1 if success else 0, 0 if success else 1, time.time()))
        conn.commit()
        return True

    def get_memory_worth(self, node_id: str) -> Dict[str, Any]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM memory_worth WHERE node_id=?", (node_id,)).fetchone()
        if row:
            return {
                "success_count": row["success_count"],
                "failure_count": row["failure_count"],
                "total": row["success_count"] + row["failure_count"],
                "ratio": row["success_count"] / max(1, row["success_count"] + row["failure_count"]),
            }
        return {"success_count": 0, "failure_count": 0, "total": 0, "ratio": 0.5}

    def search_nodes_by_label(self, query: str, limit: int = 20, node_type: Optional[NodeType] = None) -> List[GraphNode]:
        conn = self._get_conn()
        if node_type:
            rows = conn.execute("""
                SELECT * FROM nodes WHERE label LIKE ? AND node_type = ? ORDER BY importance DESC LIMIT ?
            """, (f"%{query}%", node_type.value, limit)).fetchall()
        else:
            rows = conn.execute("""
                SELECT * FROM nodes WHERE label LIKE ? ORDER BY importance DESC LIMIT ?
            """, (f"%{query}%", limit)).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_all_nodes_of_type(self, node_type: NodeType, limit: int = 100) -> List[GraphNode]:
        conn = self._get_conn()
        rows = conn.execute("""
            SELECT * FROM nodes WHERE node_type = ? ORDER BY created_at DESC LIMIT ?
        """, (node_type.value, limit)).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_node_count(self) -> int:
        conn = self._get_conn()
        return conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]

    def get_edge_count(self) -> int:
        conn = self._get_conn()
        return conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

    def get_stats(self) -> dict:
        return {
            "nodes": self.get_node_count(),
            "edges": self.get_edge_count(),
        }


_graph_store_instance = None
_graph_store_lock = threading.Lock()


def get_graph_store(db_path: str = DB_PATH) -> GraphStore:
    global _graph_store_instance
    if _graph_store_instance is None:
        with _graph_store_lock:
            if _graph_store_instance is None:
                _graph_store_instance = GraphStore(db_path=db_path)
    return _graph_store_instance
