"""
FRIDAY Scheduler Service — APScheduler v3 + SQLite + Retry/DLQ
===============================================================
Architecture:
  - BackgroundScheduler (in-process thread pool)
  - SQLAlchemyJobStore (SQLite) for persistence across restarts
  - Retry wrapper: exponential backoff (1min → 2min → 4min), max 3 attempts
  - DLQ (SQLite) for permanent failures
  - Job execution logging
  - Predefined recurring jobs
"""

import logging, os, time, json, threading, sqlite3
from datetime import datetime, timezone
from typing import Callable, Optional, Dict, Any, List

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.triggers.date import DateTrigger

logger = logging.getLogger("FRIDAY.Scheduler")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
DB_PATH = os.path.join(DATA_DIR, "friday_scheduler.db")
DLQ_DB_PATH = os.path.join(DATA_DIR, "friday_dlq.db")

_DLQ_INIT = """
CREATE TABLE IF NOT EXISTS dlq (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    func_name TEXT,
    args TEXT,
    kwargs TEXT,
    error TEXT,
    failed_at TEXT,
    attempt INTEGER,
    replay_count INTEGER DEFAULT 0,
    replayed_at TEXT
);
"""
_JOB_LOG_INIT = """
CREATE TABLE IF NOT EXISTS job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    func_name TEXT,
    scheduled_time TEXT,
    start_time TEXT,
    end_time TEXT,
    success INTEGER,
    duration_ms REAL,
    error TEXT,
    attempt INTEGER
);
"""


def _init_dlq_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DLQ_DB_PATH)
    conn.execute(_DLQ_INIT)
    conn.execute(_JOB_LOG_INIT)
    conn.commit()
    conn.close()


def _move_to_dlq(job_id: str, func_name: str, args: tuple, kwargs: dict, error: str, attempt: int):
    conn = sqlite3.connect(DLQ_DB_PATH)
    conn.execute(
        "INSERT INTO dlq (job_id, func_name, args, kwargs, error, failed_at, attempt) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (job_id, func_name, json.dumps(list(args)), json.dumps(kwargs, default=str), error,
         datetime.now(timezone.utc).isoformat(), attempt),
    )
    conn.commit()
    conn.close()
    logger.warning(f"Job {job_id} ({func_name}) moved to DLQ after {attempt} attempts: {error}")


def _log_job_execution(job_id: str, func_name: str, scheduled_time: str, start_time: str,
                       end_time: str, success: bool, duration_ms: float, error: str = "", attempt: int = 1):
    try:
        conn = sqlite3.connect(DLQ_DB_PATH)
        conn.execute(
            "INSERT INTO job_logs (job_id, func_name, scheduled_time, start_time, end_time, success, duration_ms, error, attempt) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (job_id, func_name, scheduled_time, start_time, end_time, 1 if success else 0, duration_ms, error, attempt),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def _make_retryable(func, job_id, max_attempts=3, base_delay=60):
    """Closure-based retry wrapper — avoids pickling issues with APScheduler.
    Uses a module-level wrapper name for proper APScheduler serialization.
    """
    def wrapper(*args, **kwargs):
        attempt = 0
        scheduled_time = datetime.now(timezone.utc).isoformat()
        while attempt < max_attempts:
            attempt += 1
            start = time.time()
            try:
                result = func(*args, **kwargs)
                duration_ms = (time.time() - start) * 1000
                end_time = datetime.now(timezone.utc).isoformat()
                _log_job_execution(job_id, func.__name__, scheduled_time,
                                   datetime.fromtimestamp(start, timezone.utc).isoformat(),
                                   end_time,
                                   duration_ms=duration_ms, success=True, attempt=attempt)
                return result
            except Exception as e:
                duration_ms = (time.time() - start) * 1000
                end_time = datetime.now(timezone.utc).isoformat()
                _log_job_execution(job_id, func.__name__, scheduled_time,
                                   datetime.fromtimestamp(start, timezone.utc).isoformat(),
                                   end_time,
                                   duration_ms=duration_ms, success=False, error=str(e), attempt=attempt)
                if attempt >= max_attempts:
                    _move_to_dlq(job_id, func.__name__, args, kwargs, str(e), attempt)
                    raise
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(f"Job {job_id} ({func.__name__}) failed attempt {attempt}/{max_attempts}, "
                               f"retrying in {delay}s: {str(e)[:100]}")
                time.sleep(delay)
    wrapper.__name__ = func.__name__
    wrapper.__qualname__ = func.__name__
    wrapper.__module__ = func.__module__
    return wrapper


# ── Predefined Job Functions ──────────────────────────────────────────────────

def _memory_sync():
    logger.info("Scheduled: Memory sync — placeholder")


def _context_cleanup():
    logger.info("Scheduled: Context cleanup — placeholder")


def _log_rotation():
    logger.info("Scheduled: Log rotation — placeholder")


_PREDEFINED_JOBS = {
    "memory_sync": {
        "func": _memory_sync,
        "trigger": IntervalTrigger(minutes=10),
        "description": "Memory sync every 10 min",
    },
    "context_cleanup": {
        "func": _context_cleanup,
        "trigger": CronTrigger(hour=2, minute=0),
        "description": "Context cleanup daily at 2 AM IST",
    },
    "log_rotation": {
        "func": _log_rotation,
        "trigger": CronTrigger(hour=3, minute=0),
        "description": "Log rotation daily at 3 AM IST",
    },
}


class FridayScheduler:
    def __init__(self):
        _init_dlq_db()
        self._scheduler = BackgroundScheduler(
            jobstores={"default": SQLAlchemyJobStore(url=f"sqlite:///{DB_PATH}")},
            executors={"default": ThreadPoolExecutor(4)},
            job_defaults={
                "coalesce": True,
                "max_instances": 1,
                "misfire_grace_time": 300,
            },
            timezone="Asia/Kolkata",
        )
        self._running = False
        self._lock = threading.Lock()

    def start(self):
        if self._running:
            return
        with self._lock:
            self._scheduler.start()
            self._running = True
            logger.info("FRIDAY Scheduler started (APScheduler v3.11, SQLite)")

    def shutdown(self, wait: bool = True):
        if not self._running:
            return
        with self._lock:
            self._scheduler.shutdown(wait=wait)
            self._running = False
            logger.info("FRIDAY Scheduler shut down")

    def add_cron_job(self, func: Callable, job_id: str, cron_expr: str = "",
                     args: tuple = (), kwargs: dict = None, **trigger_kw) -> str:
        if cron_expr:
            parts = cron_expr.strip().split()
            if len(parts) == 5:
                trigger = CronTrigger(
                    minute=parts[0], hour=parts[1], day=parts[2],
                    month=parts[3], day_of_week=parts[4]
                )
            else:
                trigger = CronTrigger(**trigger_kw)
        else:
            trigger = CronTrigger(**trigger_kw)
        wrapped = _make_retryable(func, job_id)
        self._scheduler.add_job(
            wrapped, trigger, id=job_id, args=args,
            kwargs=kwargs or {},
            replace_existing=True,
        )
        logger.info(f"Cron job added: {job_id}")
        return job_id

    def add_interval_job(self, func: Callable, job_id: str, **interval_kw) -> str:
        trigger = IntervalTrigger(**interval_kw)
        wrapped = _make_retryable(func, job_id)
        self._scheduler.add_job(
            wrapped, trigger, id=job_id,
            replace_existing=True,
        )
        logger.info(f"Interval job added: {job_id}")
        return job_id

    def add_date_job(self, func: Callable, job_id: str, run_date, **extra_kw):
        trigger = DateTrigger(run_date=run_date)
        wrapped = _make_retryable(func, job_id)
        self._scheduler.add_job(
            wrapped, trigger, id=job_id, kwargs=extra_kw,
            replace_existing=True,
        )
        logger.info(f"Date job added: {job_id}")
        return job_id

    def remove_job(self, job_id: str) -> bool:
        try:
            self._scheduler.remove_job(job_id)
            logger.info(f"Job removed: {job_id}")
            return True
        except Exception as e:
            logger.warning(f"Remove job failed: {job_id}: {e}")
            return False

    def pause_job(self, job_id: str) -> bool:
        try:
            self._scheduler.pause_job(job_id)
            return True
        except Exception:
            return False

    def resume_job(self, job_id: str) -> bool:
        try:
            self._scheduler.resume_job(job_id)
            return True
        except Exception:
            return False

    def list_jobs(self) -> List[Dict[str, Any]]:
        try:
            jobs = self._scheduler.get_jobs()
        except Exception as e:
            logger.warning(f"Failed to get jobs: {e}")
            return []
        result = []
        for j in jobs:
            try:
                nrt = j.next_run_time.isoformat() if j.next_run_time else None
            except Exception:
                nrt = None
            result.append({
                "id": j.id,
                "next_run": nrt,
                "trigger": str(j.trigger),
                "paused": nrt is None,
            })
        return result

    def get_job_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(DLQ_DB_PATH)
        rows = conn.execute(
            "SELECT id, job_id, func_name, scheduled_time, start_time, end_time, success, duration_ms, error, attempt "
            "FROM job_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        return [
            {"id": r[0], "job_id": r[1], "func_name": r[2], "scheduled_time": r[3],
             "start_time": r[4], "end_time": r[5], "success": bool(r[6]),
             "duration_ms": r[7], "error": r[8], "attempt": r[9]}
            for r in rows
        ]

    def get_dlq(self) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(DLQ_DB_PATH)
        rows = conn.execute(
            "SELECT id, job_id, func_name, args, kwargs, error, failed_at, attempt, replay_count "
            "FROM dlq ORDER BY id DESC"
        ).fetchall()
        conn.close()
        return [
            {"id": r[0], "job_id": r[1], "func_name": r[2],
             "args": r[3], "kwargs": r[4], "error": r[5],
             "failed_at": r[6], "attempt": r[7], "replay_count": r[8]}
            for r in rows
        ]

    def replay_dlq(self, dlq_id: int) -> bool:
        conn = sqlite3.connect(DLQ_DB_PATH)
        row = conn.execute("SELECT func_name FROM dlq WHERE id = ?", (dlq_id,)).fetchone()
        if not row:
            conn.close()
            return False
        conn.execute("UPDATE dlq SET replay_count = replay_count + 1, replayed_at = ? WHERE id = ?",
                     (datetime.now(timezone.utc).isoformat(), dlq_id))
        conn.commit()
        conn.close()
        logger.info(f"DLQ replay marked for {row[0]} (dlq_id={dlq_id})")
        return True

    def register_predefined_jobs(self):
        for job_id, cfg in _PREDEFINED_JOBS.items():
            wrapped = _make_retryable(cfg["func"], job_id)
            self._scheduler.add_job(
                wrapped, cfg["trigger"], id=job_id,
                replace_existing=True,
            )
            logger.info(f"Predefined job registered: {job_id} — {cfg['description']}")

    def clear_jobs(self):
        """Remove all jobs from the store, clearing any stale persisted jobs."""
        try:
            self._scheduler.remove_all_jobs()
            logger.info("All jobs cleared from scheduler store")
        except Exception as e:
            logger.debug(f"Failed to clear jobs: {e}")


# ── Singleton ─────────────────────────────────────────────────────────────────

_scheduler_instance: Optional[FridayScheduler] = None


def get_scheduler() -> FridayScheduler:
    global _scheduler_instance
    if _scheduler_instance is None:
        _scheduler_instance = FridayScheduler()
    return _scheduler_instance
