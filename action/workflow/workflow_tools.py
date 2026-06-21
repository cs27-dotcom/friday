"""
FRIDAY Workflow Tools — Save, list, load, replay reusable workflows
====================================================================
"""

import logging, json
from typing import Optional, List, Dict, Any
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Workflow.Tools")

_WF = None


def _get_wf():
    global _WF
    if _WF is None:
        from action.workflow.workflow_store import get_workflow_store
        _WF = get_workflow_store()
    return _WF


@tool
def workflow_save(name: str, steps_json: str, description: str = "") -> str:
    """Save a sequence of steps as a reusable workflow.

    Parameters:
    - name: Unique name for the workflow (e.g. "deploy_website", "daily_report")
    - steps_json: JSON array of step objects, each with "action", "params", "description"
    - description: What this workflow does

    Example steps_json:
    [{"action": "plan_project", "params": {"project": "todo-app"}, "description": "Plan the app"},
     {"action": "scaffold_project", "params": {}, "description": "Scaffold files"}]
    """
    try:
        steps = json.loads(steps_json)
    except json.JSONDecodeError:
        return "❌ Invalid JSON in steps_json"
    if not isinstance(steps, list):
        return "❌ steps_json must be a JSON array"

    ws = _get_wf()
    if ws.save(name, steps, description):
        return f"✅ Workflow '{name}' saved ({len(steps)} steps)."
    return f"❌ Failed to save workflow '{name}'."


@tool
def workflow_load(name: str) -> str:
    """Load and display a saved workflow's steps.

    Parameters:
    - name: Workflow name to load
    """
    ws = _get_wf()
    wf = ws.load(name)
    if not wf:
        return f"❌ Workflow '{name}' not found."
    lines = [f"📋 **Workflow: {wf['name']}**", f"  {wf['description']}", f"  Run count: {wf['run_count']}", "─" * 50]
    for i, step in enumerate(wf['steps'], 1):
        lines.append(f"  Step {i}: {step.get('action', '?')} — {step.get('description', step.get('params', {}))}")
    return "\n".join(lines)


@tool
def workflow_list() -> str:
    """List all saved reusable workflows."""
    ws = _get_wf()
    wfs = ws.list_workflows()
    if not wfs:
        return "No saved workflows yet."
    lines = ["📋 **Saved Workflows:**", "─" * 60]
    for wf in wfs:
        lines.append(f"  {wf['name']} — ({wf['run_count']} runs) {wf['description'][:50]}")
    return "\n".join(lines)


@tool
def workflow_delete(name: str) -> str:
    """Delete a saved workflow."""
    ws = _get_wf()
    if ws.delete(name):
        return f"✅ Workflow '{name}' deleted."
    return f"❌ Workflow '{name}' not found."


WORKFLOW_TOOLS = [
    workflow_save,
    workflow_load,
    workflow_list,
    workflow_delete,
]