"""
Audit Log — Immutable append-only decision lineage.
Each entry stores: timestamp, intent, proposed action, score, verdict, explanation.
Uses append-only JSONL file. FRIDAY has no write access to historical entries.
"""
import json
import logging
import os
import threading
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict

logger = logging.getLogger("FRIDAY.Alignment.AuditLog")

AUDIT_LOG_PATH = "data/alignment_audit.jsonl"
_MAX_LOG_ENTRIES = 10000


@dataclass
class AuditEntry:
    timestamp: float
    entry_type: str  # "action", "score", "block", "override", "verify"
    intent_goal: str = ""
    action_description: str = ""
    north_star_score: float = 0.0
    veto: bool = False
    blocked: bool = False
    passed: bool = False
    constraint_verdicts: List[Dict] = field(default_factory=list)
    explanation: str = ""
    user_feedback: str = ""
    session_id: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v != "" and v != [] and v != 0.0 and v is not False}


class AuditLog:
    def __init__(self, path: str = AUDIT_LOG_PATH):
        self._path = path
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self):
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        if not os.path.exists(self._path):
            with open(self._path, "w", encoding="utf-8") as f:
                f.write("")

    def append(self, entry: AuditEntry):
        with self._lock:
            try:
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry.to_dict()) + "\n")
                self._trim_if_needed()
            except Exception as e:
                logger.warning("Audit log append failed: %s", e)

    def _trim_if_needed(self):
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            if len(lines) > _MAX_LOG_ENTRIES:
                with open(self._path, "w", encoding="utf-8") as f:
                    f.writelines(lines[-_MAX_LOG_ENTRIES:])
        except Exception:
            pass

    def read_recent(self, limit: int = 20) -> List[Dict]:
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            entries = []
            for line in lines[-limit:]:
                try:
                    entries.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue
            return entries
        except Exception as e:
            logger.warning("Audit log read failed: %s", e)
            return []

    def get_stats(self) -> dict:
        entries = self.read_recent(limit=10000)
        total = len(entries)
        blocked = sum(1 for e in entries if e.get("blocked"))
        overrides = sum(1 for e in entries if e.get("entry_type") == "override")
        return {
            "total_entries": total,
            "blocked_actions": blocked,
            "user_overrides": overrides,
            "log_path": self._path,
        }


_audit_instance = None
_audit_lock = threading.Lock()


def get_audit_log(path: str = AUDIT_LOG_PATH) -> AuditLog:
    global _audit_instance
    if _audit_instance is None:
        with _audit_lock:
            if _audit_instance is None:
                _audit_instance = AuditLog(path=path)
    return _audit_instance
