"""
FRIDAY Control Tools — Explain + Confidence + Human-in-Loop
============================================================
"""

import logging
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Control.Tools")

_EXPLAIN = None


def _get_explain():
    global _EXPLAIN
    if _EXPLAIN is None:
        from action.control.explain_engine import get_explain_engine
        _EXPLAIN = get_explain_engine()
    return _EXPLAIN


@tool
def explain_action(action_type: str, target: str = "", context: str = "") -> str:
    """Explain why FRIDAY is taking an action, with confidence score and approval requirement.

    Parameters:
    - action_type: What action (e.g. "web_click", "execute_safe_code", "dev_deploy")
    - target: What target (e.g. element name, file path, URL)
    - context: Why FRIDAY is doing this

    Returns: Explanation, confidence (0-1), and whether human approval is needed.
    """
    ee = _get_explain()
    explanation, confidence, needs_approval = ee.explain(action_type, target, context)
    conf_str = f"{confidence:.0%}"
    if needs_approval:
        return f"⚠️ {explanation} (confidence: {conf_str}) — **APPROVAL NEEDED**"
    return f"✅ {explanation} (confidence: {conf_str})"


@tool
def explain_history(limit: int = 10) -> str:
    """View recent action explanations and their approval status."""
    ee = _get_explain()
    history = ee.get_history(limit)
    if not history:
        return "No action history yet."
    lines = ["📋 **Recent Action Explanations:**", "─" * 60]
    for h in history:
        status = "✅ Approved" if h['approved'] else ("⏳ Pending" if h['needs_approval'] else "✅ Auto")
        lines.append(f"  {h['action']} on {h['target'][:30] or 'N/A'} | conf: {h['confidence']:.0%} | {status}")
    return "\n".join(lines)


CONTROL_TOOLS = [
    explain_action,
    explain_history,
]