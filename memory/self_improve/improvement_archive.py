"""
ImprovementArchive — DGM-style versioning + branching.
Stores each improvement cycle: suggestion, patch, evaluation, outcome.
Tracks which improvements succeeded/failed for future reference.
"""
import os
import json
import time
import sqlite3
import logging
import threading
from typing import Dict, List, Optional

logger = logging.getLogger("FRIDAY.RSI.Archive")


class ImprovementArchive:
    def __init__(self, db_path: str):
        self._db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS rsi_archive (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    cycle INTEGER DEFAULT 0,
                    suggestion TEXT NOT NULL,
                    patch_id TEXT DEFAULT '',
                    patch_result TEXT DEFAULT '{}',
                    eval_result TEXT DEFAULT '{}',
                    promoted INTEGER DEFAULT 1,
                    summary TEXT DEFAULT ''
                )
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("RSI Archive DB init: %s", e)

    def store(self, suggestion: Dict, patch_result: Dict, eval_result: Dict) -> int:
        entry_id = 0
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path, timeout=5)
                conn.execute(
                    "INSERT INTO rsi_archive (timestamp, suggestion, patch_id, patch_result, eval_result, promoted, summary) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        time.time(),
                        json.dumps(suggestion),
                        patch_result.get("patch_id", ""),
                        json.dumps(patch_result),
                        json.dumps(eval_result),
                        1 if eval_result.get("passed") else 0,
                        suggestion.get("summary", "")[:200],
                    ),
                )
                conn.commit()
                entry_id = conn.lastrowid
                conn.close()
            except Exception as e:
                logger.warning("RSI Archive store: %s", e)
        return entry_id

    def list_recent(self, limit: int = 10) -> List[Dict]:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path, timeout=5)
                rows = conn.execute(
                    "SELECT id, timestamp, cycle, patch_id, promoted, summary "
                    "FROM rsi_archive ORDER BY timestamp DESC LIMIT ?", (limit,)
                ).fetchall()
                conn.close()
                return [
                    {
                        "id": r[0],
                        "timestamp": r[1],
                        "cycle": r[2],
                        "patch_id": r[3],
                        "promoted": bool(r[4]),
                        "summary": r[5],
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def count(self) -> int:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path, timeout=5)
                count = conn.execute("SELECT COUNT(*) FROM rsi_archive").fetchone()[0]
                conn.close()
                return count
            except Exception:
                return 0

    def get_success_rate(self) -> float:
        with self._lock:
            try:
                conn = sqlite3.connect(self._db_path, timeout=5)
                total = conn.execute("SELECT COUNT(*) FROM rsi_archive").fetchone()[0]
                promoted = conn.execute("SELECT COUNT(*) FROM rsi_archive WHERE promoted = 1").fetchone()[0]
                conn.close()
                return promoted / max(total, 1)
            except Exception:
                return 0.0
