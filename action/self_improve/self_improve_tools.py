"""
FRIDAY Self-Improvement Tools — Lessons + Quality + Eval
==========================================================
Provides tools for lesson extraction, quality scoring, and regression checks.
"""

import logging
from typing import Optional
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.SelfImprove.Tools")

_LESSON_STORE = None
_QUALITY = None
_EVAL = None


def _get_lessons():
    global _LESSON_STORE
    if _LESSON_STORE is None:
        from action.self_improve.lesson_store import get_lesson_store
        _LESSON_STORE = get_lesson_store()
    return _LESSON_STORE


def _get_quality():
    global _QUALITY
    if _QUALITY is None:
        from action.self_improve.quality_scorer import get_quality_scorer
        _QUALITY = get_quality_scorer()
    return _QUALITY


def _get_eval():
    global _EVAL
    if _EVAL is None:
        from action.self_improve.eval_regression import get_eval_guard
        _EVAL = get_eval_guard()
    return _EVAL


@tool
def lesson_store(error: str, action: str = "", context: str = "") -> str:
    """Extract a lesson from a failure and store it for future reference.

    Parameters:
    - error: What went wrong (error message)
    - action: What action was being performed
    - context: Additional context about the situation

    FRIDAY learns from mistakes — call this after a tool fails.
    """
    ls = _get_lessons()
    lid = ls.extract_and_store(error, action, context)
    if lid:
        return f"✅ Lesson #{lid} stored. FRIDAY will apply this in future."
    return "No lesson extracted (empty error)."


@tool
def lesson_recall(query: str = "", k: int = 3) -> str:
    """Recall past lessons that are relevant to the current task.

    Parameters:
    - query: What you're about to do (e.g. "deploy", "scrape", "code")
    - k: Number of lessons to recall
    """
    ls = _get_lessons()
    lessons = ls.recall(query, k)
    if not lessons:
        return "No relevant past lessons found."
    lines = ["📚 **Relevant Lessons:**", "─" * 50]
    for lsn in lessons:
        app = f"(applied {lsn['applied_count']}x)" if lsn['applied_count'] else "(unapplied)"
        lines.append(f"  #{lsn['id']}: {lsn['lesson'][:120]} {app}")
    return "\n".join(lines)


@tool
def lesson_list(limit: int = 20) -> str:
    """List all stored lessons."""
    ls = _get_lessons()
    lessons = ls.list_lessons(limit)
    if not lessons:
        return "No lessons stored yet."
    lines = ["📚 **All Lessons:**", "─" * 60]
    for lsn in lessons:
        status = "✅" if lsn['active'] else "⏹"
        lines.append(f"  {status} #{lsn['id']}: {lsn['lesson'][:80]} — applied {lsn['applied_count']}x")
    return "\n".join(lines)


@tool
def lesson_apply(lesson_id: int) -> str:
    """Mark a lesson as applied (increments applied counter).

    Call this after successfully avoiding a past mistake.
    """
    ls = _get_lessons()
    if ls.apply(lesson_id):
        return f"✅ Lesson #{lesson_id} marked as applied."
    return f"❌ Lesson #{lesson_id} not found."


@tool
def quality_score(query: str, response: str) -> str:
    """Score the quality of a response and check if fallback needed.

    Parameters:
    - query: The original user query
    - response: FRIDAY's response to evaluate
    """
    qs = _get_quality()
    score, reasoning, needs_fallback = qs.score(query, response)
    if needs_fallback:
        return f"⚠️ Quality score: {score:.2f} (below threshold). {reasoning}. Consider retrying."
    return f"✅ Quality score: {score:.2f}. {reasoning}"


@tool
def quality_stats(hours: int = 24) -> str:
    """View quality scoring statistics for recent responses."""
    qs = _get_quality()
    stats = qs.get_stats(hours)
    return (
        f"📊 **Quality Stats (last {hours}h):**\n"
        f"  Responses scored: {stats['total']}\n"
        f"  Average score: {stats['avg_score']}\n"
        f"  Fallbacks triggered: {stats['fallbacks']}"
    )


@tool
def eval_regression_check() -> str:
    """Run a quick regression check to verify all systems are healthy."""
    eg = _get_eval()
    return eg.get_status_report()


SELF_IMPROVE_TOOLS = [
    lesson_store,
    lesson_recall,
    lesson_list,
    lesson_apply,
    quality_score,
    quality_stats,
    eval_regression_check,
]