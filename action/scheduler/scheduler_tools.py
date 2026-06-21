"""
FRIDAY Scheduler Tools — Schedule recurring/one-shot jobs
=========================================================
Commands: add cron/interval/date, list, remove, pause, resume, logs, DLQ
"""

import logging
from typing import Optional
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Scheduler.Tools")

_SCHEDULER = None


def _get_sched():
    global _SCHEDULER
    if _SCHEDULER is None:
        from action.scheduler.scheduler_service import get_scheduler
        _SCHEDULER = get_scheduler()
    return _SCHEDULER


_SAMPLE_CRONS = {
    "daily_2am": "0 2 * * *",
    "daily_3am": "0 3 * * *",
    "every_10min": "*/10 * * * *",
    "every_hour": "0 * * * *",
    "every_monday_8am": "0 8 * * 1",
    "weekdays_9am": "0 9 * * 1-5",
}


@tool
def scheduler_add_cron(job_id: str, cron_expr: str, description: str = "") -> str:
    """Schedule a recurring job using a cron expression.

    Parameters:
    - job_id: Unique name for this job (e.g. "memory_sync", "daily_report")
    - cron_expr: 5-field cron expression (e.g. "*/10 * * * *" = every 10 min)
    - description: What this job does (optional, for display)

    Common cron patterns:
      */10 * * * *  = every 10 minutes
      0 * * * *     = every hour
      0 2 * * *     = daily at 2 AM
      0 9 * * 1-5   = weekdays at 9 AM
      0 8 * * 1     = every Monday 8 AM

    Returns: Confirmation message with job_id and next run time.
    """
    parts = cron_expr.strip().split()
    if len(parts) != 5:
        return f"Invalid cron expression '{cron_expr}'. Use 5 fields: minute hour day month day_of_week"

    sched = _get_sched()

    def _dummy():
        logger.info(f"Executing scheduled job: {job_id} — {description}")

    sched.add_cron_job(_dummy, job_id, cron_expr=cron_expr)
    jobs = sched.list_jobs()
    match = next((j for j in jobs if j["id"] == job_id), None)
    next_run = match["next_run"] if match else "unknown"
    return f"✅ Cron job '{job_id}' added. Next run: {next_run}"


@tool
def scheduler_add_interval(job_id: str, description: str = "",
                           minutes: int = 0, seconds: int = 0, hours: int = 0) -> str:
    """Schedule a job that runs at fixed intervals.

    Parameters:
    - job_id: Unique name for this job
    - description: What this job does (optional)
    - minutes: Interval in minutes (e.g. 10 = every 10 min)
    - seconds: Interval in seconds
    - hours: Interval in hours

    Example: scheduler_add_interval(job_id="health_check", minutes=5)
    """
    sched = _get_sched()

    def _dummy():
        logger.info(f"Executing scheduled job: {job_id} — {description}")

    kw = {}
    if hours:
        kw["hours"] = hours
    if minutes:
        kw["minutes"] = minutes
    if seconds:
        kw["seconds"] = seconds
    if not kw:
        return "Specify at least one of: hours, minutes, seconds"

    sched.add_interval_job(_dummy, job_id, **kw)
    jobs = sched.list_jobs()
    match = next((j for j in jobs if j["id"] == job_id), None)
    next_run = match["next_run"] if match else "unknown"
    interval_str = ", ".join(f"{v} {k}" for k, v in [("hours", hours), ("minutes", minutes), ("seconds", seconds)] if v)
    return f"✅ Interval job '{job_id}' added (every {interval_str}). Next run: {next_run}"


@tool
def scheduler_list() -> str:
    """List all scheduled jobs with their next run time and trigger info."""
    sched = _get_sched()
    jobs = sched.list_jobs()
    if not jobs:
        return "No scheduled jobs."
    lines = ["📋 **Scheduled Jobs:**", "─" * 50]
    for j in jobs:
        status = "⏸ PAUSED" if j["paused"] else "▶ ACTIVE"
        lines.append(f"  {j['id']}: {status}")
        lines.append(f"    Trigger: {j['trigger']}")
        lines.append(f"    Next: {j['next_run'] or 'N/A'}")
    return "\n".join(lines)


@tool
def scheduler_remove(job_id: str) -> str:
    """Remove a scheduled job by its ID."""
    sched = _get_sched()
    if sched.remove_job(job_id):
        return f"✅ Job '{job_id}' removed."
    return f"❌ Job '{job_id}' not found or could not be removed."


@tool
def scheduler_pause(job_id: str) -> str:
    """Pause a scheduled job (keep its definition, stop execution)."""
    sched = _get_sched()
    if sched.pause_job(job_id):
        return f"⏸ Job '{job_id}' paused."
    return f"❌ Job '{job_id}' not found."


@tool
def scheduler_resume(job_id: str) -> str:
    """Resume a paused job."""
    sched = _get_sched()
    if sched.resume_job(job_id):
        return f"▶ Job '{job_id}' resumed."
    return f"❌ Job '{job_id}' not found."


@tool
def scheduler_logs(limit: int = 20) -> str:
    """View recent job execution history (success/failure)."""
    sched = _get_sched()
    logs = sched.get_job_logs(limit=limit)
    if not logs:
        return "No job execution logs yet."
    lines = ["📜 **Job Execution Logs:**", "─" * 70]
    for log in logs:
        status = "✅" if log["success"] else "❌"
        err = f" — {log['error'][:60]}" if log["error"] else ""
        lines.append(
            f"  {status} {log['func_name']}"
            f" | attempt {log['attempt']}"
            f" | {log['duration_ms']:.0f}ms"
            f"{err}"
        )
    return "\n".join(lines)


@tool
def scheduler_dlq_list() -> str:
    """List jobs that permanently failed and moved to Dead Letter Queue."""
    sched = _get_sched()
    items = sched.get_dlq()
    if not items:
        return "✅ DLQ is empty — no permanently failed jobs."
    lines = ["🗑 **Dead Letter Queue:**", "─" * 60]
    for item in items:
        lines.append(
            f"  #{item['id']}: {item['func_name']}"
            f" | attempts: {item['attempt']}"
            f" | error: {item['error'][:80]}"
            f" | failed: {item['failed_at']}"
        )
    lines.append(f"\nTotal: {len(items)} failed jobs in DLQ.")
    return "\n".join(lines)


@tool
def scheduler_dlq_replay(dlq_id: int) -> str:
    """Replay a failed job from the Dead Letter Queue."""
    sched = _get_sched()
    if sched.replay_dlq(dlq_id):
        return f"🔄 DLQ entry #{dlq_id} marked for replay."
    return f"❌ DLQ entry #{dlq_id} not found."


SCHEDULER_TOOLS = [
    scheduler_add_cron,
    scheduler_add_interval,
    scheduler_list,
    scheduler_remove,
    scheduler_pause,
    scheduler_resume,
    scheduler_logs,
    scheduler_dlq_list,
    scheduler_dlq_replay,
]
