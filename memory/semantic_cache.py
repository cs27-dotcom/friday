import os
import json
import time
import logging
import sqlite3
import threading
from typing import Optional, Dict, List
from dataclasses import dataclass, field
from collections import OrderedDict

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    HAS_SENTENCE = True
except ImportError:
    SentenceTransformer = None
    np = None
    HAS_SENTENCE = False

logger = logging.getLogger("FRIDAY.Memory.SemanticCache")

CACHE_DB = os.path.join(os.path.dirname(__file__), "data", "semantic_cache.db")
DEFAULT_THRESHOLD = 0.85
DEFAULT_MAX_ENTRIES = 500
DEFAULT_TTL = 86400

@dataclass
class CacheEntry:
    query: str
    intent: str
    response: str
    embedding: List[float] = field(default_factory=list)
    timestamp: float = 0.0
    hit_count: int = 0
    access_count: int = 0

    def is_expired(self, ttl: int = DEFAULT_TTL) -> bool:
        return (time.time() - self.timestamp) > ttl


class SemanticCache:
    _model = None
    _model_lock = threading.Lock()

    def __init__(
        self,
        db_path: str = CACHE_DB,
        threshold: float = DEFAULT_THRESHOLD,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        ttl: int = DEFAULT_TTL,
    ):
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl = ttl
        self._db_path = db_path
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()

        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()
        self._load_from_db()

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            with cls._model_lock:
                if cls._model is None:
                    if not HAS_SENTENCE:
                        raise RuntimeError("sentence-transformers not available")
                    model = SentenceTransformer(
                        "sentence-transformers/all-MiniLM-L6-v2"
                    )
                    cls._model = model
        return cls._model

    def _init_db(self):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    intent TEXT NOT NULL DEFAULT '',
                    response TEXT NOT NULL,
                    embedding BLOB,
                    timestamp REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0,
                    access_count INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now'))
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_sc_query ON semantic_cache(query)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_sc_timestamp ON semantic_cache(timestamp)
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("SQLite init failed, using in-memory only: %s", e)

    def _load_from_db(self):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            rows = conn.execute(
                "SELECT query, intent, response, embedding, timestamp, hit_count, access_count "
                "FROM semantic_cache ORDER BY timestamp DESC LIMIT ?",
                (self.max_entries,),
            ).fetchall()
            conn.close()
            count = 0
            for row in rows:
                query, intent, response, emb_blob, ts, hits, access = row
                embedding = []
                if emb_blob and isinstance(emb_blob, str):
                    try:
                        embedding = json.loads(emb_blob)
                    except Exception:
                        embedding = []
                entry = CacheEntry(
                    query=query,
                    intent=intent or "",
                    response=response,
                    embedding=embedding,
                    timestamp=ts,
                    hit_count=hits,
                    access_count=access,
                )
                self._cache[query] = entry
                count += 1
            if count:
                logger.info("Loaded %d entries from persistent cache", count)
        except Exception as e:
            logger.debug("Could not load from DB (first run?): %s", e)

    def _compute_embedding(self, text: str) -> List[float]:
        model = self._get_model()
        emb = model.encode(text, normalize_embeddings=True)
        return emb.tolist()

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        if np is None:
            return 0.0
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)
        dot = float(np.dot(a_arr, b_arr))
        return dot

    def lookup(self, query: str, intent: str = "") -> Optional[str]:
        if not query or len(query.strip()) < 3:
            return None
        if not HAS_SENTENCE:
            return self._lookup_exact(query)

        query_emb = self._compute_embedding(query)
        best_score = 0.0
        best_response = None
        best_key = None

        with self._lock:
            expired_keys = []
            for key, entry in list(self._cache.items()):
                if entry.is_expired(self.ttl):
                    expired_keys.append(key)
                    continue
                if intent and entry.intent and entry.intent != intent:
                    continue
                score = self._cosine_similarity(query_emb, entry.embedding)
                if score >= self.threshold and score > best_score:
                    best_score = score
                    best_response = entry.response
                    best_key = key

            for key in expired_keys:
                del self._cache[key]

            if best_key:
                entry = self._cache[best_key]
                entry.hit_count += 1
                entry.access_count += 1
                self._cache.move_to_end(best_key)

        if best_response is not None:
            logger.info(
                "Semantic cache HIT (score=%.4f, threshold=%.2f)",
                best_score, self.threshold,
            )
            self._update_hit_in_db(best_key)
            return best_response

        return None

    def _lookup_exact(self, query: str) -> Optional[str]:
        normalized = query.lower().strip()
        with self._lock:
            for key, entry in self._cache.items():
                if key.lower().strip() == normalized:
                    if entry.is_expired(self.ttl):
                        continue
                    entry.hit_count += 1
                    entry.access_count += 1
                    self._cache.move_to_end(key)
                    logger.info("Exact cache hit for: %s", query[:40])
                    return entry.response
        return None

    def store(self, query: str, intent: str, response: str):
        if not query or not response or len(response.strip()) < 5:
            return
        if not HAS_SENTENCE:
            self._store_fallback(query, intent, response)
            return

        embedding = self._compute_embedding(query)
        now = time.time()

        entry = CacheEntry(
            query=query,
            intent=intent,
            response=response,
            embedding=embedding,
            timestamp=now,
            hit_count=0,
            access_count=1,
        )

        with self._lock:
            if query in self._cache:
                old = self._cache[query]
                entry.hit_count = old.hit_count
                entry.access_count = old.access_count + 1

            self._cache[query] = entry
            self._cache.move_to_end(query)

            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)

        self._persist_to_db(query, intent, response, embedding, now)
        logger.debug("Cached: %s... (len=%d)", query[:40], len(self._cache))

    def _store_fallback(self, query: str, intent: str, response: str):
        now = time.time()
        entry = CacheEntry(
            query=query,
            intent=intent,
            response=response,
            timestamp=now,
            access_count=1,
        )
        with self._lock:
            if query in self._cache:
                old = self._cache[query]
                entry.hit_count = old.hit_count
                entry.access_count = old.access_count + 1
            self._cache[query] = entry
            self._cache.move_to_end(query)
            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)
        self._persist_to_db(query, intent, response, [], now)

    def _persist_to_db(
        self,
        query: str,
        intent: str,
        response: str,
        embedding: List[float],
        timestamp: float,
    ):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute(
                "INSERT OR REPLACE INTO semantic_cache "
                "(query, intent, response, embedding, timestamp) "
                "VALUES (?, ?, ?, ?, ?)",
                (query, intent, response, json.dumps(embedding), timestamp),
            )
            old = conn.execute(
                "SELECT COUNT(*) FROM semantic_cache"
            ).fetchone()[0]
            if old > self.max_entries * 2:
                conn.execute(
                    "DELETE FROM semantic_cache WHERE id IN ("
                    "SELECT id FROM semantic_cache ORDER BY timestamp ASC LIMIT ?"
                    ")",
                    (old - self.max_entries,),
                )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("DB persist failed: %s", e)

    def _update_hit_in_db(self, query: str):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute(
                "UPDATE semantic_cache SET hit_count = hit_count + 1, "
                "access_count = access_count + 1 WHERE query = ?",
                (query,),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def invalidate(self, query: Optional[str] = None):
        if query:
            with self._lock:
                self._cache.pop(query, None)
            try:
                conn = sqlite3.connect(self._db_path, timeout=5)
                conn.execute("DELETE FROM semantic_cache WHERE query = ?", (query,))
                conn.commit()
                conn.close()
            except Exception:
                pass
            logger.info("Invalidated cache entry for: %s", query[:40])
        else:
            with self._lock:
                self._cache.clear()
            try:
                conn = sqlite3.connect(self._db_path, timeout=5)
                conn.execute("DELETE FROM semantic_cache")
                conn.commit()
                conn.close()
            except Exception:
                pass
            logger.info("Invalidated entire semantic cache")

    def stats(self) -> Dict:
        with self._lock:
            total = len(self._cache)
            hits = sum(e.hit_count for e in self._cache.values())
            access = sum(e.access_count for e in self._cache.values())
            expired = sum(1 for e in self._cache.values() if e.is_expired(self.ttl))
            top = sorted(
                self._cache.values(),
                key=lambda e: e.hit_count,
                reverse=True,
            )[:5]
            top_queries = [
                {
                    "query": e.query[:60],
                    "hits": e.hit_count,
                    "access": e.access_count,
                    "age_hours": round((time.time() - e.timestamp) / 3600, 1),
                }
                for e in top
            ]
        return {
            "total_entries": total,
            "total_hits": hits,
            "total_accesses": access,
            "hit_rate": round(hits / max(access, 1), 3),
            "expired_entries": expired,
            "max_entries": self.max_entries,
            "threshold": self.threshold,
            "ttl_seconds": self.ttl,
            "top_entries": top_queries,
            "embedding_available": HAS_SENTENCE,
        }

    def clear(self):
        self.invalidate()


_cache_instance = None
_cache_instance_lock = threading.Lock()


def get_cache(
    db_path: str = CACHE_DB,
    threshold: float = DEFAULT_THRESHOLD,
    max_entries: int = DEFAULT_MAX_ENTRIES,
    ttl: int = DEFAULT_TTL,
) -> SemanticCache:
    global _cache_instance
    if _cache_instance is None:
        with _cache_instance_lock:
            if _cache_instance is None:
                _cache_instance = SemanticCache(
                    db_path=db_path,
                    threshold=threshold,
                    max_entries=max_entries,
                    ttl=ttl,
                )
    return _cache_instance
