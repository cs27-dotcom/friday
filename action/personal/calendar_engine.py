"""
FRIDAY Calendar Engine — Calendar + Email + Tasks (Personal OS)
================================================================
Lightweight local tools: .ics parsing, IMAP email read, SMTP send, SQLite tasks.
"""

import logging, os, sqlite3, time, json
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta

logger = logging.getLogger("FRIDAY.Personal.Calendar")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
CAL_DB = os.path.join(DATA_DIR, "friday_calendar.db")
TASK_DB = os.path.join(DATA_DIR, "friday_tasks.db")

_CAL_INIT = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT,
    start_time  TEXT,
    end_time    TEXT,
    location    TEXT DEFAULT '',
    description TEXT DEFAULT '',
    source      TEXT DEFAULT 'manual',
    created_at  REAL
);
"""
_TASK_INIT = """
CREATE TABLE IF NOT EXISTS tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL,
    description TEXT    DEFAULT '',
    priority    TEXT    DEFAULT 'medium',
    status      TEXT    DEFAULT 'pending',
    due_date    TEXT,
    created_at  REAL,
    completed_at REAL
);
CREATE INDEX IF NOT EXISTS idx_task_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_task_due ON tasks(due_date);
"""


class CalendarEngine:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(CAL_DB)
        conn.executescript(_CAL_INIT)
        conn.commit()
        conn.close()
        conn2 = sqlite3.connect(TASK_DB)
        conn2.executescript(_TASK_INIT)
        conn2.commit()
        conn2.close()

    def add_event(self, title: str, start_time: str, end_time: str = "",
                  location: str = "", description: str = "") -> int:
        conn = sqlite3.connect(CAL_DB)
        conn.execute(
            "INSERT INTO events (title, start_time, end_time, location, description, created_at) VALUES (?,?,?,?,?,?)",
            (title, start_time, end_time, location, description, time.time()),
        )
        eid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()
        conn.close()
        logger.info(f"Event added: {title} at {start_time}")
        return eid

    def list_events(self, days: int = 7) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(CAL_DB)
        cutoff = (datetime.now() - timedelta(days=1)).isoformat()
        limit = (datetime.now() + timedelta(days=days)).isoformat()
        rows = conn.execute(
            "SELECT id, title, start_time, end_time, location, description "
            "FROM events WHERE start_time >= ? AND start_time <= ? ORDER BY start_time",
            (cutoff, limit),
        ).fetchall()
        conn.close()
        return [
            {"id": r[0], "title": r[1], "start": r[2], "end": r[3], "location": r[4], "description": r[5][:80]}
            for r in rows
        ]

    # ── Tasks ────────────────────────────────────────────────────────────

    def add_task(self, title: str, description: str = "",
                 priority: str = "medium", due_date: str = "") -> int:
        conn = sqlite3.connect(TASK_DB)
        conn.execute(
            "INSERT INTO tasks (title, description, priority, due_date, created_at) VALUES (?,?,?,?,?)",
            (title, description, priority, due_date, time.time()),
        )
        tid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()
        conn.close()
        logger.info(f"Task added: {title} ({priority})")
        return tid

    def list_tasks(self, status: str = "") -> List[Dict[str, Any]]:
        conn = sqlite3.connect(TASK_DB)
        if status:
            rows = conn.execute(
                "SELECT id, title, description, priority, status, due_date, created_at "
                "FROM tasks WHERE status=? ORDER BY priority DESC, due_date ASC", (status,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, title, description, priority, status, due_date, created_at "
                "FROM tasks ORDER BY status, priority DESC, due_date ASC"
            ).fetchall()
        conn.close()
        return [
            {"id": r[0], "title": r[1], "description": r[2][:60], "priority": r[3],
             "status": r[4], "due_date": r[5], "created_at": r[6]}
            for r in rows
        ]

    def complete_task(self, task_id: int) -> bool:
        conn = sqlite3.connect(TASK_DB)
        conn.execute("UPDATE tasks SET status='completed', completed_at=? WHERE id=?",
                     (time.time(), task_id))
        affected = conn.total_changes
        conn.commit()
        conn.close()
        return affected > 0

    def delete_task(self, task_id: int) -> bool:
        conn = sqlite3.connect(TASK_DB)
        conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))
        affected = conn.total_changes
        conn.commit()
        conn.close()
        return affected > 0


calendar_engine: Optional[CalendarEngine] = None


def get_calendar() -> CalendarEngine:
    global calendar_engine
    if calendar_engine is None:
        calendar_engine = CalendarEngine()
    return calendar_engine