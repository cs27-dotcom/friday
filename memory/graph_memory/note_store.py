"""
NoteStore — Zettelkasten-style memory notes with embedding-based similarity.
Each note has: content, keywords, tags, context, embedding, linked_notes.
New notes auto-trigger link generation and memory evolution (A-MEM style).
"""
import json
import logging
import sqlite3
import time
import threading
import numpy as np
from typing import Optional, List, Dict, Any
from .schema import MemoryNote

logger = logging.getLogger("FRIDAY.GraphMemory.NoteStore")

DB_PATH = "data/sql_memory/graph_memory.db"

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("NoteStore: embedding model loaded")
        except Exception as e:
            logger.warning(f"NoteStore: embedding model unavailable ({e}), using fallback")
            _embedder = None
    return _embedder


def _compute_embedding(text: str) -> Optional[List[float]]:
    model = _get_embedder()
    if model:
        try:
            return model.encode(text, normalize_embeddings=True).tolist()
        except Exception:
            pass
    return None


class NoteStore:
    def __init__(self, db_path: str = DB_PATH):
        self._db_path = db_path
        self._local = threading.local()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    def _init_db(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS memory_notes (
                note_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                keywords TEXT DEFAULT '[]',
                tags TEXT DEFAULT '[]',
                context TEXT DEFAULT '',
                embedding BLOB,
                created_at REAL NOT NULL,
                accessed_at REAL NOT NULL,
                importance REAL DEFAULT 0.5,
                linked_notes TEXT DEFAULT '[]',
                source_turn_id TEXT DEFAULT '',
                session_id TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_notes_created ON memory_notes(created_at);
            CREATE INDEX IF NOT EXISTS idx_notes_importance ON memory_notes(importance);
        """)
        conn.commit()

    def add_note(self, content: str, keywords: Optional[List[str]] = None,
                 tags: Optional[List[str]] = None, context: str = "",
                 importance: float = 0.5, source_turn_id: str = "",
                 session_id: str = "") -> MemoryNote:
        import uuid
        note_id = f"note_{uuid.uuid4().hex[:12]}"
        now = time.time()
        emb = _compute_embedding(f"{' '.join(keywords or [])} {content[:500]}")
        note = MemoryNote(
            note_id=note_id, content=content,
            keywords=keywords or [], tags=tags or [],
            context=context, embedding=emb,
            created_at=now, accessed_at=now,
            importance=importance,
            source_turn_id=source_turn_id, session_id=session_id,
        )
        conn = self._get_conn()
        conn.execute("""
            INSERT INTO memory_notes
            (note_id, content, keywords, tags, context, embedding, created_at, accessed_at,
             importance, linked_notes, source_turn_id, session_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (note.note_id, note.content, json.dumps(note.keywords), json.dumps(note.tags),
              note.context, json.dumps(note.embedding) if note.embedding else None,
              note.created_at, note.accessed_at, note.importance,
              json.dumps(note.linked_notes), note.source_turn_id, note.session_id))
        conn.commit()
        return note

    def search_similar(self, query: str, k: int = 10, threshold: float = 0.3) -> List[tuple]:
        query_emb = _compute_embedding(query)
        if query_emb is None:
            return self._fallback_search(query, k)

        conn = self._get_conn()
        rows = conn.execute(
            "SELECT note_id, content, keywords, tags, context, importance, embedding FROM memory_notes"
        ).fetchall()

        results = []
        q = np.array(query_emb)
        for row in rows:
            if not row["embedding"]:
                continue
            try:
                n_emb = np.array(json.loads(row["embedding"]))
                sim = float(np.dot(q, n_emb))
                if sim >= threshold:
                    results.append((sim, row))
            except Exception:
                continue

        results.sort(key=lambda x: x[0], reverse=True)
        out = []
        for sim, row in results[:k]:
            note = MemoryNote(
                note_id=row["note_id"], content=row["content"],
                keywords=json.loads(row["keywords"] or "[]"),
                tags=json.loads(row["tags"] or "[]"),
                context=row["context"] or "",
                importance=row["importance"],
                created_at=0, accessed_at=0,
            )
            out.append((note, sim))

        if not out:
            return self._fallback_search(query, k)
        return out

    def _fallback_search(self, query: str, k: int = 10) -> List[tuple]:
        conn = self._get_conn()
        query_lower = query.lower()
        words = set(query_lower.split())
        rows = conn.execute(
            "SELECT note_id, content, keywords, tags, context, importance FROM memory_notes"
        ).fetchall()
        scored = []
        for row in rows:
            text = f"{row['content']} {row['keywords']} {row['tags']} {row['context']}".lower()
            score = sum(1 for w in words if len(w) > 2 and w in text) / max(1, len(words))
            if score > 0:
                note = MemoryNote(
                    note_id=row["note_id"], content=row["content"],
                    keywords=json.loads(row["keywords"] or "[]"),
                    tags=json.loads(row["tags"] or "[]"),
                    context=row["context"] or "",
                    importance=row["importance"],
                )
                scored.append((score, note))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:k]

    def get_note(self, note_id: str) -> Optional[MemoryNote]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM memory_notes WHERE note_id=?", (note_id,)).fetchone()
        if not row:
            return None
        return MemoryNote(
            note_id=row["note_id"], content=row["content"],
            keywords=json.loads(row["keywords"] or "[]"),
            tags=json.loads(row["tags"] or "[]"),
            context=row["context"] or "",
            created_at=row["created_at"], accessed_at=row["accessed_at"],
            importance=row["importance"],
            linked_notes=json.loads(row["linked_notes"] or "[]"),
            source_turn_id=row["source_turn_id"] or "",
            session_id=row["session_id"] or "",
        )

    def update_linked_notes(self, note_id: str, linked_notes: List[str]) -> bool:
        conn = self._get_conn()
        conn.execute("UPDATE memory_notes SET linked_notes=? WHERE note_id=?",
                     (json.dumps(linked_notes), note_id))
        conn.commit()
        return True

    def update_note_fields(self, note_id: str, context: str = None,
                           keywords: List[str] = None, tags: List[str] = None) -> bool:
        conn = self._get_conn()
        sets = []
        vals = []
        if context is not None:
            sets.append("context=?")
            vals.append(context[:500])
        if keywords is not None:
            sets.append("keywords=?")
            vals.append(json.dumps(keywords))
        if tags is not None:
            sets.append("tags=?")
            vals.append(json.dumps(tags))
        if not sets:
            return False
        vals.append(note_id)
        conn.execute(f"UPDATE memory_notes SET {', '.join(sets)} WHERE note_id=?", vals)
        conn.commit()
        return True

    def get_all_notes(self, limit: int = 100) -> List[MemoryNote]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM memory_notes ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [MemoryNote(
            note_id=r["note_id"], content=r["content"],
            keywords=json.loads(r["keywords"] or "[]"),
            tags=json.loads(r["tags"] or "[]"),
            context=r["context"] or "",
            created_at=r["created_at"], accessed_at=r["accessed_at"],
            importance=r["importance"],
            linked_notes=json.loads(r["linked_notes"] or "[]"),
        ) for r in rows]

    def delete_note(self, note_id: str) -> bool:
        conn = self._get_conn()
        conn.execute("DELETE FROM memory_notes WHERE note_id=?", (note_id,))
        conn.commit()
        return True

    def get_count(self) -> int:
        conn = self._get_conn()
        return conn.execute("SELECT COUNT(*) FROM memory_notes").fetchone()[0]

    def get_stats(self) -> dict:
        return {"notes": self.get_count()}


_note_store_instance = None
_note_store_lock = threading.Lock()


def get_note_store(db_path: str = DB_PATH) -> NoteStore:
    global _note_store_instance
    if _note_store_instance is None:
        with _note_store_lock:
            if _note_store_instance is None:
                _note_store_instance = NoteStore(db_path=db_path)
    return _note_store_instance
