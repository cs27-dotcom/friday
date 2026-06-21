"""
FRIDAY Lesson Store — Extract, persist, inject lessons from failures
=====================================================================
Closes the self-correction loop: failure → reflection → lesson → future injection
"""

import logging, os, json, sqlite3, time
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any

logger = logging.getLogger("FRIDAY.SelfImprove.Lesson")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
DB_PATH = os.path.join(DATA_DIR, "friday_lessons.db")

_INIT_SQL = """
CREATE TABLE IF NOT EXISTS lessons (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    lesson_text   TEXT    NOT NULL,
    context       TEXT    DEFAULT '',
    source_type   TEXT    DEFAULT 'tool_failure',
    source_action TEXT    DEFAULT '',
    error_summary TEXT    DEFAULT '',
    created_at    REAL,
    applied_count INTEGER DEFAULT 0,
    last_applied  REAL,
    is_active     INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS reflections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    lesson_id     INTEGER REFERENCES lessons(id),
    reflection    TEXT,
    created_at    REAL
);
CREATE INDEX IF NOT EXISTS idx_lessons_active ON lessons(is_active);
CREATE INDEX IF NOT EXISTS idx_lessons_source ON lessons(source_type);
"""


class LessonStore:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(DB_PATH)
        conn.executescript(_INIT_SQL)
        conn.commit()
        conn.close()

    def extract_and_store(self, error: str, action: str = "", context: str = "") -> Optional[int]:
        lesson = _generate_lesson(error, action, context)
        if not lesson:
            return None
        return self.store_lesson(lesson, context, "tool_failure", action, error)

    def store_lesson(self, lesson_text: str, context: str = "",
                     source_type: str = "manual", source_action: str = "",
                     error_summary: str = "") -> int:
        conn = sqlite3.connect(DB_PATH)
        now = time.time()
        conn.execute(
            "INSERT INTO lessons (lesson_text, context, source_type, source_action, error_summary, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (lesson_text, context[:500], source_type, source_action, error_summary[:500], now),
        )
        lid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()
        conn.close()
        logger.info(f"Lesson stored: #{lid} — {lesson_text[:80]}...")
        return lid

    def recall(self, query: str = "", k: int = 3) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(DB_PATH)
        if query:
            q = f"%{query}%"
            rows = conn.execute(
                "SELECT id, lesson_text, context, source_type, source_action, error_summary, "
                "created_at, applied_count, last_applied "
                "FROM lessons WHERE is_active=1 AND (lesson_text LIKE ? OR context LIKE ?) "
                "ORDER BY applied_count ASC, created_at DESC LIMIT ?",
                (q, q, k),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, lesson_text, context, source_type, source_action, error_summary, "
                "created_at, applied_count, last_applied "
                "FROM lessons WHERE is_active=1 ORDER BY applied_count ASC, created_at DESC LIMIT ?",
                (k,),
            ).fetchall()
        conn.close()
        return [
            {"id": r[0], "lesson": r[1], "context": r[2], "source_type": r[3],
             "source_action": r[4], "error": r[5], "created_at": r[6],
             "applied_count": r[7], "last_applied": r[8]}
            for r in rows
        ]

    def apply(self, lesson_id: int) -> bool:
        conn = sqlite3.connect(DB_PATH)
        now = time.time()
        conn.execute(
            "UPDATE lessons SET applied_count = applied_count + 1, last_applied = ? WHERE id = ?",
            (now, lesson_id),
        )
        affected = conn.total_changes
        conn.commit()
        conn.close()
        return affected > 0

    def deactivate(self, lesson_id: int) -> bool:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("UPDATE lessons SET is_active = 0 WHERE id = ?", (lesson_id,))
        affected = conn.total_changes
        conn.commit()
        conn.close()
        return affected > 0

    def list_lessons(self, limit: int = 20, include_inactive: bool = False) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(DB_PATH)
        where = "" if include_inactive else "WHERE is_active=1"
        rows = conn.execute(
            f"SELECT id, lesson_text, context, source_type, source_action, error_summary, "
            f"created_at, applied_count, last_applied, is_active "
            f"FROM lessons {where} ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        return [
            {"id": r[0], "lesson": r[1], "context": r[2], "source_type": r[3],
             "source_action": r[4], "error": r[5], "created_at": r[6],
             "applied_count": r[7], "last_applied": r[8], "active": bool(r[9])}
            for r in rows
        ]

    def build_context_block(self, task_context: str = "") -> str:
        lessons = self.recall(task_context, k=3)
        if not lessons:
            return ""
        lines = ["### LESSONS FROM PAST FAILURES ###"]
        for lsn in lessons:
            app = f"(applied {lsn['applied_count']}x)" if lsn['applied_count'] > 0 else "(not yet applied)"
            lines.append(f"- {lsn['lesson']} {app}")
        return "\n".join(lines)

    def count(self) -> int:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute("SELECT COUNT(*) FROM lessons WHERE is_active=1").fetchone()
        conn.close()
        return row[0] if row else 0


def _generate_lesson(error: str, action: str, context: str) -> Optional[str]:
    if not error:
        return None
    error_lower = error.lower()
    if "timeout" in error_lower or "timed out" in error_lower:
        return f"Action '{action or 'unknown'}' timed out. Add longer timeout or retry with exponential backoff."
    if "not found" in error_lower or "no such" in error_lower:
        return f"Check if '{action or 'resource'}' exists before attempting. Use verification first."
    if "permission" in error_lower or "denied" in error_lower or "unauthorized" in error_lower:
        return f"Missing permissions for '{action or 'operation'}'. Check credentials and access rights."
    if "connection" in error_lower or "refused" in error_lower:
        return f"Service unavailable for '{action}'. Check if the service is running and network is connected."
    if "syntax" in error_lower or "parse" in error_lower:
        return f"Invalid input format for '{action}'. Validate inputs before sending."
    return f"When performing '{action or 'operation'}': {error[:200]}. Add pre-validation to avoid this."


lesson_store: Optional[LessonStore] = None


def get_lesson_store() -> LessonStore:
    global lesson_store
    if lesson_store is None:
        lesson_store = LessonStore()
    return lesson_store