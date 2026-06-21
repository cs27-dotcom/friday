"""
FRIDAY Personal OS Tools — Calendar + Tasks
============================================
"""

import logging
from typing import Optional
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Personal.Tools")

_CAL = None


def _get_cal():
    global _CAL
    if _CAL is None:
        from action.personal.calendar_engine import get_calendar
        _CAL = get_calendar()
    return _CAL


@tool
def calendar_add(title: str, start_time: str, end_time: str = "",
                 location: str = "", description: str = "") -> str:
    """Add an event to the calendar.

    Parameters:
    - title: Event name
    - start_time: Start time in ISO format (e.g. '2026-06-20T14:00:00')
    - end_time: End time in ISO format (optional)
    - location: Where the event takes place
    - description: Event details
    """
    cal = _get_cal()
    eid = cal.add_event(title, start_time, end_time, location, description)
    return f"✅ Event '{title}' added (id={eid})"


@tool
def calendar_list(days: int = 7) -> str:
    """List upcoming calendar events.

    Parameters:
    - days: How many days ahead to look (default 7)
    """
    cal = _get_cal()
    events = cal.list_events(days)
    if not events:
        return "No upcoming events."
    lines = ["📅 **Upcoming Events:**", "─" * 60]
    for ev in events:
        loc = f" @ {ev['location']}" if ev['location'] else ""
        lines.append(f"  {ev['title']} — {ev['start']}{loc}")
    return "\n".join(lines)


@tool
def task_add(title: str, description: str = "", priority: str = "medium",
             due_date: str = "") -> str:
    """Add a task to the task list.

    Parameters:
    - title: Task name
    - description: Task details
    - priority: 'high', 'medium', or 'low'
    - due_date: Due date in ISO format (e.g. '2026-06-22')
    """
    cal = _get_cal()
    tid = cal.add_task(title, description, priority, due_date)
    return f"✅ Task '{title}' added (id={tid}, priority={priority})"


@tool
def task_list(status: str = "") -> str:
    """List tasks. Optionally filter by status.

    Parameters:
    - status: 'pending', 'completed', or empty for all
    """
    cal = _get_cal()
    tasks = cal.list_tasks(status)
    if not tasks:
        return "No tasks found."
    lines = ["📋 **Tasks:**", "─" * 60]
    icons = {"high": "🔴", "medium": "🟡", "low": "🟢"}
    for t in tasks:
        icon = icons.get(t['priority'], "⚪")
        due = f" due: {t['due_date']}" if t['due_date'] else ""
        lines.append(f"  {icon} [{t['status']}] #{t['id']} {t['title']}{due}")
    return "\n".join(lines)


@tool
def task_complete(task_id: int) -> str:
    """Mark a task as completed.

    Parameters:
    - task_id: The task ID from task_list
    """
    cal = _get_cal()
    if cal.complete_task(task_id):
        return f"✅ Task #{task_id} completed."
    return f"❌ Task #{task_id} not found."


@tool
def task_delete(task_id: int) -> str:
    """Delete a task.

    Parameters:
    - task_id: The task ID to delete
    """
    cal = _get_cal()
    if cal.delete_task(task_id):
        return f"✅ Task #{task_id} deleted."
    return f"❌ Task #{task_id} not found."


# ── Email Tools ────────────────────────────────────────────────────

_EMAIL = None


def _get_email():
    global _EMAIL
    if _EMAIL is None:
        from action.personal.email_engine import get_email_engine
        _EMAIL = get_email_engine()
    return _EMAIL


@tool
def email_send(to: str, subject: str, body: str) -> str:
    """Send an email via SMTP.

    Parameters:
    - to: Recipient email address
    - subject: Email subject line
    - body: Email body content
    """
    eng = _get_email()
    if not eng.is_configured:
        return "❌ Email not configured. Set EMAIL_USER and EMAIL_PASSWORD in .env"
    try:
        eng.send_email(to, subject, body)
        return f"✅ Email sent to {to}"
    except Exception as e:
        return f"❌ Send failed: {e}"


@tool
def email_inbox(limit: int = 10) -> str:
    """Read recent emails from inbox.

    Parameters:
    - limit: How many emails to fetch (default 10, max 20)
    """
    eng = _get_email()
    if not eng.is_configured:
        return "❌ Email not configured. Set EMAIL_USER and EMAIL_PASSWORD in .env"
    if limit > 20:
        limit = 20
    try:
        emails = eng.read_inbox(limit=limit)
        if not emails:
            return "📭 Inbox is empty."
        lines = ["📬 **Recent Emails:**", "─" * 60]
        for i, e in enumerate(emails, 1):
            subject = e.get("subject", "(no subject)")
            sender = e.get("from", "(unknown)")
            lines.append(f"  {i}. From: {sender}")
            lines.append(f"     Subject: {subject}")
            body = e.get("body_preview", "")
            if body:
                lines.append(f"     Preview: {body[:120].strip()}")
            lines.append("")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ Inbox read failed: {e}"


@tool
def email_search(query: str, limit: int = 5) -> str:
    """Search emails by subject.

    Parameters:
    - query: Subject text to search for
    - limit: Max results (default 5)
    """
    eng = _get_email()
    if not eng.is_configured:
        return "❌ Email not configured. Set EMAIL_USER and EMAIL_PASSWORD in .env"
    try:
        results = eng.search_emails(query, limit=limit)
        if not results:
            return f"No emails found matching '{query}'."
        lines = [f"🔍 **Search results for '{query}':**", "─" * 60]
        for i, e in enumerate(results, 1):
            lines.append(f"  {i}. From: {e.get('from', '?')}")
            lines.append(f"     Subject: {e.get('subject', '?')}")
            lines.append("")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ Search failed: {e}"


PERSONAL_TOOLS = [
    calendar_add,
    calendar_list,
    task_add,
    task_list,
    task_complete,
    task_delete,
    email_send,
    email_inbox,
    email_search,
]