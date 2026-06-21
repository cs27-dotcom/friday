"""
PerformanceMonitor — Telemetry collection + threshold-based triggers.
Records latency, error rates, tool success rates per time window.
Triggers RSI cycle when thresholds are breached.
"""
import os
import json
import time
import sqlite3
import logging
import threading
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, deque

logger = logging.getLogger("FRIDAY.RSI.Monitor")

DEFAULT_THRESHOLDS = {
    "max_avg_latency_ms": 5000,
    "max_error_rate": 0.3,
    "max_tool_failure_rate": 0.4,
    "min_requests_per_window": 3,
}

WINDOW_SECONDS = 300


class PerformanceMonitor:
    def __init__(self, db_path: str, thresholds: Dict = None):
        self._db_path = db_path
        self._thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self._lock = threading.Lock()
        self._recent: deque = deque(maxlen=200)

        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS rsi_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    latency_ms REAL DEFAULT 0,
                    tool_name TEXT DEFAULT '',
                    success INTEGER DEFAULT 1,
                    error TEXT DEFAULT '',
                    intent TEXT DEFAULT ''
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_rsi_ts ON rsi_telemetry(timestamp)
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("RSI Monitor DB init: %s", e)

    def record(self, latency_ms: float = 0, tool_name: str = "", success: bool = True, error: str = "", intent: str = ""):
        now = time.time()
        entry = {
            "timestamp": now,
            "latency_ms": latency_ms,
            "tool_name": tool_name,
            "success": 1 if success else 0,
            "error": error[:200],
            "intent": intent[:100],
        }
        with self._lock:
            self._recent.append(entry)
        try:
            conn = sqlite3.connect(self._db_path, timeout=5)
            conn.execute(
                "INSERT INTO rsi_telemetry (timestamp, latency_ms, tool_name, success, error, intent) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (entry["timestamp"], entry["latency_ms"], entry["tool_name"],
                 entry["success"], entry["error"], entry["intent"]),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def check_thresholds(self) -> Dict:
        now = time.time()
        cutoff = now - WINDOW_SECONDS
        with self._lock:
            window = [e for e in list(self._recent) if e["timestamp"] >= cutoff]

        if len(window) < self._thresholds["min_requests_per_window"]:
            return {}

        total = len(window)
        latencies = [e["latency_ms"] for e in window if e["latency_ms"] > 0]
        errors = [e for e in window if not e["success"]]
        tool_fails = [e for e in window if not e["success"] and e["tool_name"]]

        avg_lat = sum(latencies) / max(len(latencies), 1)
        error_rate = len(errors) / max(total, 1)
        tool_fail_rate = len(tool_fails) / max(total, 1)

        breaches = {}
        if avg_lat > self._thresholds["max_avg_latency_ms"]:
            breaches["high_latency"] = {"value": round(avg_lat, 1), "threshold": self._thresholds["max_avg_latency_ms"], "unit": "ms"}
        if error_rate > self._thresholds["max_error_rate"]:
            breaches["high_error_rate"] = {"value": round(error_rate, 3), "threshold": self._thresholds["max_error_rate"]}
        if tool_fail_rate > self._thresholds["max_tool_failure_rate"]:
            breaches["high_tool_failure"] = {"value": round(tool_fail_rate, 3), "threshold": self._thresholds["max_tool_failure_rate"]}

        if breaches:
            breaches["_window"] = {"total": total, "errors": len(errors), "tool_fails": len(tool_fails), "seconds": WINDOW_SECONDS}

        return breaches

    def get_summary(self) -> Dict:
        with self._lock:
            recent = list(self._recent)
        total = len(recent)
        if not total:
            return {"status": "no_data"}
        latencies = [e["latency_ms"] for e in recent if e["latency_ms"] > 0]
        return {
            "total_records": total,
            "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
            "error_rate": round(sum(1 for e in recent if not e["success"]) / total, 3),
            "tool_fail_rate": round(sum(1 for e in recent if not e["success"] and e["tool_name"]) / total, 3),
            "thresholds": self._thresholds,
            "window_seconds": WINDOW_SECONDS,
        }

    def clear_history(self):
        with self._lock:
            self._recent.clear()
        logger.debug("RSI Monitor: history cleared after improvement cycle")

    def get_failure_patterns(self) -> List[Dict]:
        with self._lock:
            recent = list(self._recent)
        errors = [e for e in recent if not e["success"]]
        if not errors:
            return []
        by_tool = defaultdict(list)
        for e in errors:
            key = e["tool_name"] or "unknown"
            by_tool[key].append(e)
        patterns = []
        for tool, entries in sorted(by_tool.items(), key=lambda x: len(x[1]), reverse=True):
            tool_errors = [e["error"] for e in entries if e["error"]]
            common_error = max(set(tool_errors), key=tool_errors.count) if tool_errors else ""
            patterns.append({
                "tool": tool,
                "fail_count": len(entries),
                "rate": round(len(entries) / max(len(recent), 1), 3),
                "common_error": common_error[:100],
            })
        return patterns
