import os, json, logging
from typing import Optional, List, Dict, Any
from datetime import datetime
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger("FRIDAY.Coding.Pipeline")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))


@tool
def plan_project(goal: str, project: str = "", context: str = "") -> str:
    """Create a detailed implementation plan for a coding project.
    Returns a structured plan with numbered steps."""
    from cognition.models.llm_engine import brain
    prompt = f"""You are a Senior Software Architect. Create a detailed implementation plan.

GOAL: {goal}
PROJECT: {project or '(new project)'}
{f'CONTEXT: {context}' if context else ''}

Return a JSON plan with:
1. project_name: short name
2. framework: react/flask/python-cli/game-pygame
3. architecture: 2-3 sentence description
4. files: list of {{path, purpose, key_classes_or_components}}
5. steps: numbered list of {{order, action, file, description}}
6. test_strategy: how to verify it works

JSON ONLY, no markdown."""
    try:
        resp = await_brain(prompt)
        plan = json.loads(resp)
        if project:
            path = os.path.join(PROJECTS_DIR, project, "PLAN.json")
        else:
            os.makedirs(os.path.join(PROJECTS_DIR, plan.get("project_name", "untitled")), exist_ok=True)
            path = os.path.join(PROJECTS_DIR, plan.get("project_name", "untitled"), "PLAN.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(plan, f, indent=2)
        steps_str = "\n".join(f"  {s['order']}. {s['description']} ({s['file']})" for s in plan.get("steps", []))
        return f"Plan saved: {path}\nFiles: {len(plan.get('files',[]))}\nSteps:\n{steps_str}"
    except Exception as e:
        return f"ERROR: Plan failed: {e}"


@tool
def coding_loop(project: str, step: int = 1, instruction: str = "") -> str:
    """Show what needs to be done for this step. FRIDAY then calls write_file directly."""
    plan_path = os.path.join(PROJECTS_DIR, project, "PLAN.json")
    if not os.path.exists(plan_path):
        return f"ERROR: No PLAN.json found for project '{project}'."

    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)

    steps = plan.get("steps", [])
    step_info = next((s for s in steps if s["order"] == step), None)
    if not step_info:
        available = [s["order"] for s in steps]
        return f"Step {step} not found. Available: {available}"

    files_info = plan.get("files", [])
    files_str = "\n".join(f"  - {f['path']}: {f['purpose']}" for f in files_info)

    return (
        f"STEP {step}: {step_info['description']}\n"
        f"Target file: {step_info['file']}\n"
        f"Project files:\n{files_str}\n\n"
        f"Generate the code and use write_file to save it."
    )


@tool
def run_pipeline(goal: str, framework: str = "react") -> str:
    """Plan + Scaffold in one shot. Returns steps for you to execute via coding_loop.
    Call this first, then call coding_loop for each step."""
    results = []

    r1 = plan_project.func(goal=goal, project="")
    results.append(f"[PLAN] {r1}")
    if r1.startswith("ERROR"):
        return "\n".join(results)

    name = ""
    for line in r1.splitlines():
        if "Plan saved:" in line:
            parts = line.split("Plan saved:")[1].strip().replace("\\", "/")
            name = parts.split("/")[-2]
            break
    if not name:
        return f"ERROR: Could not extract project name\n" + "\n".join(results)

    from action.coding.scaffolder import scaffold_project
    r2 = scaffold_project.func(name=name, framework=framework, description=goal)
    results.append(f"[SCAFFOLD] {r2}")

    plan_path = os.path.join(PROJECTS_DIR, name, "PLAN.json")
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)

    steps = plan.get("steps", [])
    steps_str = "\n".join(
        f"  coding_loop(project='{name}', step={s['order']}, instruction=\"{s['description']}\")"
        for s in steps
    )
    results.append(f"\nProject '{name}' ready with {len(steps)} steps.\n"
                   f"Call coding_loop for each step:\n{steps_str}")
    return "\n".join(results)


def _list_project_files(project: str) -> str:
    import action.coding.repo_tools as rt
    return rt.list_files.func(project=project)


def await_brain(prompt: str, tools_hint: bool = False) -> str:
    import asyncio
    from cognition.models.llm_engine import brain
    msgs = [SystemMessage("You are FRIDAY's coding agent. Respond with exact code/file content. JSON only when asked."),
            HumanMessage(prompt)]
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        resp = loop.run_until_complete(brain.invoke(msgs, tools=[], mode="dev", max_time_budget=120.0))
        loop.close()
        return resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        return f"Coding agent error: {e}"


PIPELINE_TOOLS = [plan_project, coding_loop, run_pipeline]
