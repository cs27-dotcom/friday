"""
FRIDAY Explain + Confidence Engine
====================================
Explain why FRIDAY is taking an action, and compute confidence score.
Closes the "human-in-the-loop" gap: explain, confidence, approval.
"""

import logging, os, sqlite3, time, json
from typing import Optional, Tuple, Dict, Any, List

logger = logging.getLogger("FRIDAY.Control.Explain")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
DB_PATH = os.path.join(DATA_DIR, "friday_confidence.db")

_INIT_SQL = """
CREATE TABLE IF NOT EXISTS decisions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    action_type   TEXT,
    target        TEXT,
    explanation   TEXT,
    confidence    REAL,
    required_approval INTEGER DEFAULT 0,
    approved      INTEGER DEFAULT 0,
    created_at    REAL
);
"""

_LOW_CONFIDENCE_THRESHOLD = 0.5
_HIGH_RISK_TOOLS = {
    "execute_system_command", "execute_safe_code", "install_new_skill",
    "docker_execute", "docker_pull", "dev_deploy", "scheduler_remove",
    "file_delete", "phone_send_sms", "phone_make_call",
}

_DEFAULT_EXPLANATIONS = {
    "execute_system_command": "Run a system command on your machine",
    "execute_safe_code": "Execute Python code to accomplish the task",
    "install_new_skill": "Install a new skill/capability into FRIDAY",
    "dev_deploy": "Deploy the project to the cloud",
    "phone_send_sms": "Send an SMS message",
    "phone_make_call": "Make a phone call",
    "file_delete": "Permanently delete a file",
    "scheduler_remove": "Remove a scheduled job",
    "web_navigate": "Open a webpage in the browser",
    "web_fill": "Type text into a form field",
    "web_click": "Click on a page element",
}


class ExplainEngine:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(DB_PATH)
        conn.executescript(_INIT_SQL)
        conn.commit()
        conn.close()

    def explain(self, action_type: str, target: str = "",
                context: str = "", confidence: Optional[float] = None) -> Tuple[str, float, bool]:
        explanation = self._generate(action_type, target, context)

        if confidence is None:
            confidence = self._compute_confidence(action_type, target, context)

        needs_approval = confidence < _LOW_CONFIDENCE_THRESHOLD or action_type in _HIGH_RISK_TOOLS

        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO decisions (action_type, target, explanation, confidence, required_approval, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (action_type, target[:100], explanation[:300], confidence, 1 if needs_approval else 0, time.time()),
        )
        conn.commit()
        conn.close()

        return explanation, confidence, needs_approval

    def _generate(self, action_type: str, target: str, context: str) -> str:
        base = _DEFAULT_EXPLANATIONS.get(action_type, f"Perform action: {action_type}")
        if target:
            return f"{base} on '{target}'"
        return base

    def _compute_confidence(self, action_type: str, target: str, context: str) -> float:
        score = 0.7

        if action_type in ("execute_system_command", "execute_safe_code"):
            score -= 0.2
        if not target:
            score -= 0.1
        if len(context) > 50:
            score += 0.1
        if action_type in ("web_click", "web_fill", "desktop_click", "desktop_type_text"):
            score += 0.1

        return max(0.1, min(1.0, round(score, 2)))

    def get_stats(self) -> Dict[str, Any]:
        conn = sqlite3.connect(DB_PATH)
        total = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] or 0
        pending = conn.execute("SELECT COUNT(*) FROM decisions WHERE required_approval=1 AND approved=0").fetchone()[0] or 0
        conn.close()
        return {"total_decisions": total, "pending_approvals": pending}

    def get_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT id, action_type, target, explanation, confidence, required_approval, approved, created_at "
            "FROM decisions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        return [
            {"id": r[0], "action": r[1], "target": r[2], "explanation": r[3],
             "confidence": r[4], "needs_approval": bool(r[5]), "approved": bool(r[6]),
             "timestamp": r[7]}
            for r in rows
        ]


explain_engine: Optional[ExplainEngine] = None


def get_explain_engine() -> ExplainEngine:
    global explain_engine
    if explain_engine is None:
        explain_engine = ExplainEngine()
    return explain_engine