"""
FRIDAY Workflow Store — Save, list, load, and replay reusable workflows
=========================================================================
FRIDAY remembers multi-step procedures and can replay them on demand.
"""

import logging, os, json, sqlite3, time
from typing import Optional, List, Dict, Any
from datetime import datetime

logger = logging.getLogger("FRIDAY.Workflow.Store")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
DB_PATH = os.path.join(DATA_DIR, "friday_workflows.db")

_INIT_SQL = """
CREATE TABLE IF NOT EXISTS workflows (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    UNIQUE NOT NULL,
    description TEXT    DEFAULT '',
    steps_json  TEXT    NOT NULL,
    created_at  REAL,
    updated_at  REAL,
    run_count   INTEGER DEFAULT 0,
    last_run    REAL,
    is_active   INTEGER DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_wf_name ON workflows(name);
"""


class WorkflowStore:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(DB_PATH)
        conn.executescript(_INIT_SQL)
        conn.commit()
        conn.close()

    def save(self, name: str, steps: List[Dict[str, Any]], description: str = "") -> bool:
        conn = sqlite3.connect(DB_PATH)
        now = time.time()
        try:
            existing = conn.execute("SELECT id FROM workflows WHERE name=?", (name,)).fetchone()
            if existing:
                conn.execute(
                    "UPDATE workflows SET description=?, steps_json=?, is_active=1, updated_at=? WHERE name=?",
                    (description, json.dumps(steps), now, name),
                )
                logger.info(f"Workflow updated: {name}")
            else:
                conn.execute(
                    "INSERT INTO workflows (name, description, steps_json, created_at, updated_at) VALUES (?,?,?,?,?)",
                    (name, description, json.dumps(steps), now, now),
                )
                logger.info(f"Workflow saved: {name}")
            conn.commit()
            return True
        except Exception as e:
            logger.warning(f"Workflow save failed: {e}")
            return False
        finally:
            conn.close()

    def load(self, name: str) -> Optional[Dict[str, Any]]:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            "SELECT id, name, description, steps_json, created_at, updated_at, run_count, last_run "
            "FROM workflows WHERE name=? AND is_active=1", (name,)
        ).fetchone()
        conn.close()
        if not row:
            return None
        return {
            "id": row[0], "name": row[1], "description": row[2],
            "steps": json.loads(row[3]), "created_at": row[4],
            "updated_at": row[5], "run_count": row[6], "last_run": row[7],
        }

    def list_workflows(self) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT id, name, description, created_at, updated_at, run_count, last_run "
            "FROM workflows WHERE is_active=1 ORDER BY updated_at DESC"
        ).fetchall()
        conn.close()
        return [
            {"id": r[0], "name": r[1], "description": r[2][:80],
             "created_at": r[3], "updated_at": r[4], "run_count": r[5], "last_run": r[6]}
            for r in rows
        ]

    def delete(self, name: str) -> bool:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("UPDATE workflows SET is_active=0 WHERE name=?", (name,))
        affected = conn.total_changes
        conn.commit()
        conn.close()
        if affected:
            logger.info(f"Workflow deleted: {name}")
        return affected > 0

    def record_run(self, name: str):
        conn = sqlite3.connect(DB_PATH)
        now = time.time()
        conn.execute("UPDATE workflows SET run_count = run_count + 1, last_run = ? WHERE name=?", (now, name))
        conn.commit()
        conn.close()

    def replay_steps(self, name: str) -> List[Dict[str, Any]]:
        wf = self.load(name)
        if not wf:
            raise ValueError(f"Workflow '{name}' not found")
        self.record_run(name)
        return wf["steps"]


workflow_store: Optional[WorkflowStore] = None


def get_workflow_store() -> WorkflowStore:
    global workflow_store
    if workflow_store is None:
        workflow_store = WorkflowStore()
    return workflow_store