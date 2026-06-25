"""
FRIDAY Autonomous Coding Pipeline v2 — Advanced Multi-Agent System
==================================================================
Architecture: Planner → Orchestrator → One-Agent-One-Tool Executors → Meta-Tools

Planner:      HTN decomposition (goal → task graph with dependencies)
Orchestrator: State machine (sequential/parallel/branch) with persistence
Executors:    6 specialized agents (spec/design/frontend/backend/test/debug)
Meta-Tools:   Composite actions (create_crud, add_auth, add_dark_mode, etc.)
"""

import os, json, time, asyncio, logging, threading, re, traceback
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Callable
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger("FRIDAY.Coding.Agent")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))
os.makedirs(PROJECTS_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# INTERNAL: await_brain — Call LLM from inside a tool
# ═══════════════════════════════════════════════════════════════════════════

def _await_brain(prompt: str, system: str = "", timeout: float = 120.0) -> str:
    """Call the LLM brain for planning/generation tasks."""
    from cognition.models.llm_engine import brain
    msgs = []
    if system:
        msgs.append(SystemMessage(system))
    msgs.append(HumanMessage(prompt))
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        resp = loop.run_until_complete(brain.invoke(msgs, tools=[], mode="dev", max_time_budget=timeout))
        loop.close()
        return resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        logger.error(f"_await_brain failed: {e}")
        return f"ERROR: {e}"

# ═══════════════════════════════════════════════════════════════════════════
# INTERNAL: File helpers
# ═══════════════════════════════════════════════════════════════════════════

def _write_file(project: str, path: str, content: str) -> str:
    p = Path(PROJECTS_DIR) / project / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return str(p)

def _read_file(project: str, path: str) -> str:
    p = Path(PROJECTS_DIR) / project / path
    if p.exists():
        return p.read_text(encoding="utf-8")
    return ""

def _save_state(project: str, state: dict):
    path = Path(PROJECTS_DIR) / project / "STATUS.json"
    state["updated_at"] = datetime.now().isoformat()
    path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")

def _load_state(project: str) -> dict:
    path = Path(PROJECTS_DIR) / project / "STATUS.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

def _save_plan(project: str, plan: dict):
    path = Path(PROJECTS_DIR) / project / "PLAN.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, default=str), encoding="utf-8")

def _load_plan(project: str) -> dict:
    path = Path(PROJECTS_DIR) / project / "PLAN.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

# ═══════════════════════════════════════════════════════════════════════════
# TIER 1: PLANNER AGENT (HTN Decomposition)
# ═══════════════════════════════════════════════════════════════════════════

PLANNER_SYSTEM = """You are FRIDAY's Senior Software Architect. Decompose app ideas into implementation plans.

Output RULES:
1. Return ONLY valid JSON (no markdown, no code fences)
2. Each step must have: id, type (spec/design/frontend/backend/test/debug/deploy), description, files, depends_on (list of step ids)
3. First steps should be spec/design, then frontend/backend in parallel, then test/debug
4. Keep total steps between 5-15
5. Assign priority tiers: "must" (core), "should" (important), "could" (polish)
6. Framework options: react, flask, fullstack, game, cli
7. For fullstack: frontend=react, backend=fastapi+sqlite"""

def _planner_agent(goal: str, framework: str = "react") -> dict:
    """Plan a project via HTN decomposition using LLM."""
    logger.info(f"PLANNER: Decomposing goal: {goal[:80]}...")

    prompt = f"""GOAL: {goal}
FRAMEWORK: {framework}
SUPPORTED FRAMEWORKS: react, flask, fullstack (react+fastapi+sqlite), game (pygame), cli

Decompose this goal into a structured implementation plan.

Return JSON:
{{
  "project_name": "short-kebab-name",
  "framework": "{framework}",
  "description": "2-3 sentence summary",
  "tiers": {{
    "must": ["step_id1", "step_id2", ...],
    "should": ["..."],
    "could": ["..."]
  }},
  "steps": [
    {{
      "id": "step_1",
      "type": "spec|design|frontend|backend|test|debug|deploy",
      "description": "clear description",
      "files": ["relative/path/to/file1", "..."],
      "depends_on": [],
      "tier": "must"
    }},
    ...
  ]
}}"""

    resp = _await_brain(prompt, system=PLANNER_SYSTEM, timeout=60.0)

    resp_clean = resp.strip()
    if resp_clean.startswith("```"):
        resp_clean = resp_clean.split("\n", 1)[1] if "\n" in resp_clean else resp_clean[3:]
    if resp_clean.endswith("```"):
        resp_clean = resp_clean.rsplit("```", 1)[0]

    try:
        plan = json.loads(resp_clean)
    except json.JSONDecodeError:
        logger.error(f"PLANNER: JSON parse failed. Raw: {resp[:500]}")
        plan = {
            "project_name": "app",
            "framework": framework,
            "description": goal,
            "tiers": {"must": [], "should": [], "could": []},
            "steps": [
                {"id": "step_1", "type": "design", "description": f"Design {framework} app structure",
                 "files": [], "depends_on": [], "tier": "must"},
                {"id": "step_2", "type": "frontend", "description": "Build frontend components",
                 "files": [], "depends_on": ["step_1"], "tier": "must"},
                {"id": "step_3", "type": "backend", "description": "Build backend API",
                 "files": [], "depends_on": ["step_1"], "tier": "must"},
                {"id": "step_4", "type": "test", "description": "Write and run tests",
                 "files": [], "depends_on": ["step_2", "step_3"], "tier": "must"},
            ]
        }

    # Ensure project_name
    if not plan.get("project_name") or plan["project_name"] == "app":
        import re as _re
        safe = _re.sub(r'[^a-z0-9-]', '', goal.lower().replace(' ', '-'))[:30] or "friday-app"
        plan["project_name"] = safe

    _save_plan(plan["project_name"], plan)
    logger.info(f"PLANNER: Plan ready — {len(plan.get('steps', []))} steps for {plan['project_name']}")
    return plan

# ═══════════════════════════════════════════════════════════════════════════
# TIER 2: EXECUTOR AGENTS (One Agent, One Tool)
# ═══════════════════════════════════════════════════════════════════════════

EXECUTOR_SYSTEM = """You are an expert software engineer. Write ONLY the requested file.
Rules:
- Complete, production-quality code
- Use proper error handling
- Follow the framework's best practices
- Return ONLY the file content (no explanation)
- Use consistent naming conventions
- Include comments for complex logic only"""

CODING_SYSTEM = """You are a senior software engineer. Generate complete, working code files.
Rules:
- Return ONLY the file content, NO markdown fences, NO explanations
- Production-quality code with error handling
- Match the specified framework conventions
- Use modern best practices"""

def _spec_executor(project: str, step: dict) -> str:
    """Spec/Requirements agent — one tool: clarify requirements."""
    prompt = f"""Project: {project}
Step: {step.get('description', 'Clarify requirements')}
Files to create: {step.get('files', [])}

Create a brief PRD (1-2 paragraphs) explaining what this project does.
Write it to the first file in the list."""
    content = _await_brain(prompt, system=CODING_SYSTEM, timeout=30.0)
    content = _clean_code_output(content)
    files = step.get("files", [f"docs/PRD.md"])
    for f in files:
        path = _write_file(project, f, content)
        logger.info(f"SPEC: Wrote {path}")
    return f"spec: {len(files)} files written"

def _design_executor(project: str, step: dict, plan: dict) -> str:
    """Design agent — one tool: folder structure + data models."""
    framework = plan.get("framework", "react")
    struct_prompt = f"""Project: {project}
Framework: {framework}
Step: {step.get('description', 'Design data models and architecture')}

Create the following files with proper project structure:

1. A main entry point file
2. Any data models/schemas needed
3. Configuration files

Return ONLY the file content for the first file listed."""
    content = _await_brain(struct_prompt, system=CODING_SYSTEM, timeout=30.0)
    content = _clean_code_output(content)
    files = step.get("files", [])
    if files:
        _write_file(project, files[0], content)
    # Also scaffold project structure
    _scaffold_project(project, framework)
    return f"design: {len(files)} files, {framework} scaffolded"

def _scaffold_project(name: str, framework: str):
    """Internal scaffold — creates boilerplate files."""
    from action.coding.scaffolder import FRAMEWORKS
    cfg = FRAMEWORKS.get(framework)
    if not cfg:
        return
    base = Path(PROJECTS_DIR) / name
    for d in cfg.get("dirs", []):
        (base / d).mkdir(parents=True, exist_ok=True)
    for file, content in cfg.get("files", {}).items():
        fp = base / file
        if not fp.exists():
            fp.write_text(content, encoding="utf-8")
    # Run post_create
    post = cfg.get("post_create")
    if post:
        try:
            import subprocess
            subprocess.run(post.split(), cwd=str(base), capture_output=True, text=True, timeout=120)
        except Exception:
            pass

def _frontend_executor(project: str, step: dict, plan: dict) -> str:
    """Frontend agent — one tool: write UI files."""
    framework = plan.get("framework", "react")
    is_fullstack = framework == "fullstack"
    fe_framework = "react" if is_fullstack else framework

    files = step.get("files", [])
    written = []

    for file_path in files:
        fe_prompt = f"""Project: {project}
File: {file_path}
Framework: {fe_framework}
Context: {step.get('description', 'Build UI component')}

Generate complete, working code for this file.
Use modern {fe_framework} patterns with proper error handling and styling.
Return ONLY the file content."""
        content = _await_brain(fe_prompt, system=CODING_SYSTEM, timeout=45.0)
        content = _clean_code_output(content)
        _write_file(project, file_path, content)
        written.append(file_path)
        logger.info(f"FE: Wrote {file_path}")

    return f"frontend: {len(written)} files written"

def _backend_executor(project: str, step: dict, plan: dict) -> str:
    """Backend agent — one tool: write API/server files."""
    framework = plan.get("framework", "flask")
    is_fullstack = framework == "fullstack"
    be_framework = "fastapi" if is_fullstack else ("flask" if framework == "flask" else framework)

    files = step.get("files", [])
    written = []

    for file_path in files:
        be_prompt = f"""Project: {project}
File: {file_path}
Framework: {be_framework}
Context: {step.get('description', 'Build API/business logic')}

Generate complete, working code for this file.
Use proper error handling, validation, and {be_framework} best practices.
If using FastAPI, include type hints and Pydantic models.
If using Flask, include proper route decorators.
Include database/models if applicable.
Return ONLY the file content."""
        content = _await_brain(be_prompt, system=CODING_SYSTEM, timeout=45.0)
        content = _clean_code_output(content)
        _write_file(project, file_path, content)
        written.append(file_path)
        logger.info(f"BE: Wrote {file_path}")

    return f"backend: {len(written)} files written"

def _test_executor(project: str, step: dict) -> str:
    """Test agent — one tool: run tests and report."""
    from action.coding.repo_tools import run_tests

    # Try to guess test command
    base = Path(PROJECTS_DIR) / project
    commands = []
    if (base / "package.json").exists():
        commands.extend(["npm test", "npx vitest run", "npx jest", "npx mocha"])
    if (base / "requirements.txt").exists() or list(base.glob("*.py")):
        commands.extend(["pytest", "python -m pytest", "python manage.py test"])

    for cmd in commands:
        result = run_tests.func(project=project, command=cmd, timeout=60)
        if "ERROR" not in result[:10]:
            return f"test ({cmd}):\n{result[:3000]}"
        if "Exit code: 0" in result:
            return f"test ({cmd}): ALL PASSED\n{result[:2000]}"

    return f"test: No test command worked for {project}"

def _debug_executor(project: str, step: dict, error_output: str = "") -> str:
    """Debug agent — one tool: fix errors in code."""
    files = step.get("files", [])
    if not files:
        # Find the most recently modified file
        base = Path(PROJECTS_DIR) / project
        py_files = sorted(base.rglob("*.py"), key=lambda p: p.stat().st_mtime, reverse=True)
        js_files = []
        for ext in ("*.jsx", "*.tsx", "*.js", "*.ts"):
            js_files.extend(sorted(base.rglob(ext), key=lambda p: p.stat().st_mtime, reverse=True))
        js_files = sorted(js_files, key=lambda p: p.stat().st_mtime, reverse=True)
        files = [str(p.relative_to(base)) for p in (py_files + js_files)[:3]]

    fixed = []
    for file_path in files[:3]:
        current = _read_file(project, file_path)
        if not current:
            continue

        debug_prompt = f"""Project: {project}
File: {file_path}
Error: {error_output[:2000] if error_output else 'Fix any bugs in this file'}

Current code:
```python
{current[:4000]}
```

Fix the bugs. Return the COMPLETE fixed file content. ONLY the code, no explanation."""
        fixed_content = _await_brain(debug_prompt, system=CODING_SYSTEM, timeout=30.0)
        fixed_content = _clean_code_output(fixed_content)
        _write_file(project, file_path, fixed_content)
        fixed.append(file_path)
        logger.info(f"DEBUG: Fixed {file_path}")

    return f"debug: {len(fixed)} files fixed"

def _deploy_executor(project: str, step: dict) -> str:
    """Deploy agent — one tool: prepare deployment config."""
    files = step.get("files", [])
    created = []
    for f in files:
        if "Dockerfile" in f:
            content = f"FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\nRUN pip install -r requirements.txt 2>/dev/null || true\nCMD python main.py || npm run dev\n"
            _write_file(project, f, content)
            created.append(f)
        elif ".dockerignore" in f:
            _write_file(project, f, "__pycache__/\nnode_modules/\n.env\n*.pyc\n")
            created.append(f)
        elif "vercel" in f.lower() or "now.json" in f.lower():
            _write_file(project, f, json.dumps({"version": 2, "builds": [{"src": "package.json", "use": "@vercel/static-build"}]}))
            created.append(f)
    return f"deploy: {len(created)} config files created"

# ═══════════════════════════════════════════════════════════════════════════
# TIER 3: ORCHESTRATOR (State Machine)
# ═══════════════════════════════════════════════════════════════════════════

EXECUTOR_MAP = {
    "spec":     _spec_executor,
    "design":   _design_executor,
    "frontend": _frontend_executor,
    "backend":  _backend_executor,
    "test":     _test_executor,
    "debug":    _debug_executor,
    "deploy":   _deploy_executor,
}

def _orchestrator(project: str, plan: dict, mode: str = "auto") -> dict:
    """Execute the plan as a state machine."""
    steps = plan.get("steps", [])
    total = len(steps)

    state = _load_state(project)
    if not state:
        state = {
            "project": project,
            "status": "running",
            "current_step": "",
            "completed": [],
            "failed": [],
            "errors": {},
            "started_at": datetime.now().isoformat(),
            "tier": "must",
        }
    _save_state(project, state)

    completed_ids = set(state.get("completed", []))
    failed_ids = set(state.get("failed", []))
    max_retries = 3

    for iteration in range(50):
        next_step = None
        for step in steps:
            sid = step["id"]
            if sid in completed_ids:
                continue
            deps = set(step.get("depends_on", []))
            if deps.issubset(completed_ids):
                next_step = step
                break

        if next_step is None:
            if len(completed_ids) == total:
                state["status"] = "completed"
            else:
                state["status"] = "blocked"
                state["total_steps"] = total
                state["completed_count"] = len(completed_ids)
                state["remaining"] = [s["id"] for s in steps if s["id"] not in completed_ids]
            break

        sid = next_step["id"]
        stype = next_step["type"]
        desc = next_step.get("description", "")
        fail_count = next_step.get("_fail_count", 0)

        state["current_step"] = sid
        state["current_step_name"] = f"[{stype.upper()}] {desc[:60]}"
        _save_state(project, state)

        tier = next_step.get("tier", "must")
        if mode == "quick" and tier in ("should", "could"):
            logger.info(f"ORCH: Skipping {sid} ({tier} in quick mode)")
            completed_ids.add(sid)
            continue

        logger.info(f"ORCH: [{stype.upper()}] {desc} ({sid}) [tier={tier}, attempt={fail_count+1}]")

        executor = EXECUTOR_MAP.get(stype)
        if executor is None:
            completed_ids.add(sid)
            continue

        try:
            if stype == "design":
                result = executor(project, next_step, plan)
            elif stype in ("frontend", "backend"):
                result = executor(project, next_step, plan)
            elif stype == "debug":
                err = state.get("errors", {}).get("test", "")
                result = executor(project, next_step, error_output=err)
            else:
                result = executor(project, next_step)

            if stype == "test":
                if "ALL PASSED" in result or "Exit code: 0" in result:
                    logger.info(f"ORCH: {sid} TESTS PASSED")
                    completed_ids.add(sid)
                else:
                    fail_count += 1
                    next_step["_fail_count"] = fail_count
                    state["errors"]["test"] = result
                    if fail_count >= max_retries:
                        logger.warning(f"ORCH: {sid} failed after {max_retries} attempts")
                        state["failed"].append(sid)
                        completed_ids.add(sid)
                    else:
                        logger.info(f"ORCH: {sid} FAILED, running debug + retry ({fail_count}/{max_retries})")
                        _debug_executor(project, next_step, error_output=result)
                    _save_state(project, state)
            else:
                completed_ids.add(sid)
                _save_state(project, state)

        except Exception as e:
            logger.error(f"ORCH: {sid} error: {e}")
            fail_count += 1
            next_step["_fail_count"] = fail_count
            state["errors"][sid] = str(e)
            if fail_count >= max_retries:
                state["failed"].append(sid)
                completed_ids.add(sid)
            _save_state(project, state)

    state["completed"] = list(completed_ids)
    state["failed"] = list(failed_ids)
    state["finished_at"] = datetime.now().isoformat()
    _save_state(project, state)

    return state

# ═══════════════════════════════════════════════════════════════════════════
# TIER 4: BACKGROUND PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

_active_pipelines: Dict[str, dict] = {}

def _run_pipeline_background(goal: str, framework: str, mode: str, precomputed_plan=None):
    thread_id = threading.current_thread().name
    logger.info(f"PIPELINE: Background thread for: {goal[:60]}...")

    try:
        plan = precomputed_plan or _planner_agent(goal, framework)
        project = plan["project_name"]

        _active_pipelines[project] = {"status": "running", "plan": plan, "state": {}}

        # Wait briefly for the plan to be fully written
        time.sleep(0.5)

        final_state = _orchestrator(project, plan, mode)

        _active_pipelines[project] = {
            "status": final_state.get("status", "completed"),
            "plan": plan,
            "state": final_state,
        }
        logger.info(f"PIPELINE: {project} — {final_state.get('status', 'done')}")
    except Exception as e:
        logger.error(f"PIPELINE: Background thread crashed: {e}", exc_info=True)
        project_key = precomputed_plan.get("project_name", thread_id) if precomputed_plan else thread_id
        _active_pipelines[project_key] = {"status": "error", "error": str(e), "traceback": traceback.format_exc()}

# ═══════════════════════════════════════════════════════════════════════════
# TIER 5: META-TOOLS (Composite Actions)
# ═══════════════════════════════════════════════════════════════════════════

META_TOOL_DEFS = {
    "create_crud": {
        "description": "Crea un modulo CRUD completo per un modello: model + API routes + frontend list/form + test",
        "expand": [
            {"type": "backend", "description": "Create data model and migrations", "files": ["models/{name}.py"]},
            {"type": "backend", "description": "Create CRUD API endpoints", "files": ["routes/{name}.py"]},
            {"type": "frontend", "description": "Create list view component", "files": ["src/components/{name}List.jsx"]},
            {"type": "frontend", "description": "Create form component", "files": ["src/components/{name}Form.jsx"]},
            {"type": "test", "description": "Write CRUD tests", "files": ["tests/test_{name}.py"]},
        ]
    },
    "add_auth": {
        "description": "Add authentication system: login/signup/logout, JWT, protected routes, middleware",
        "expand": [
            {"type": "backend", "description": "Auth models and JWT utilities", "files": ["models/auth.py", "utils/jwt.py"]},
            {"type": "backend", "description": "Auth API endpoints (login/signup/logout)", "files": ["routes/auth.py"]},
            {"type": "backend", "description": "Auth middleware for protected routes", "files": ["middleware/auth.py"]},
            {"type": "frontend", "description": "Login and Signup pages", "files": ["src/pages/Login.jsx", "src/pages/Signup.jsx"]},
            {"type": "frontend", "description": "Auth context/provider and protected route wrapper", "files": ["src/context/AuthContext.jsx", "src/components/ProtectedRoute.jsx"]},
        ]
    },
    "add_dark_mode": {
        "description": "Add dark/light theme toggle with persistence",
        "expand": [
            {"type": "frontend", "description": "CSS custom properties for theming", "files": ["src/styles/theme.css"]},
            {"type": "frontend", "description": "Theme context with toggle and localStorage", "files": ["src/context/ThemeContext.jsx"]},
            {"type": "frontend", "description": "Theme toggle button component", "files": ["src/components/ThemeToggle.jsx"]},
        ]
    },
    "add_database": {
        "description": "Add database setup: schema, connection, migrations",
        "expand": [
            {"type": "backend", "description": "Database connection and config", "files": ["utils/database.py"]},
            {"type": "backend", "description": "Base model and schema definitions", "files": ["models/base.py"]},
            {"type": "design", "description": "Database migration scripts", "files": ["migrations/001_initial.py"]},
        ]
    },
    "add_api_endpoint": {
        "description": "Add a single API endpoint: route + handler + validation + test",
        "expand": [
            {"type": "backend", "description": "API route handler", "files": ["routes/{name}.py"]},
            {"type": "backend", "description": "Request/response schemas", "files": ["schemas/{name}.py"]},
            {"type": "test", "description": "Endpoint test", "files": ["tests/test_{name}_api.py"]},
        ]
    }
}

def _clean_code_output(content: str) -> str:
    """Remove markdown code fences from LLM output."""
    content = content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines)
    return content

# ═══════════════════════════════════════════════════════════════════════════
# TOOL: coding_agent — Single Entry Point
# ═══════════════════════════════════════════════════════════════════════════

@tool
def coding_agent(goal: str, framework: str = "react", mode: str = "auto") -> str:
    """
    Ultimate coding agent — ek command mein poora app bana deta hai.
    
    Internal architecture:
      Planner  → goal ko task graph mein todta hai (HTN decomposition)
      Executors → 6 specialized agents (spec/design/frontend/backend/test/debug)
      Meta-tools → Composite actions (create_crud, add_auth, add_dark_mode, etc.)
    
    Parameters:
    - goal: Natural language description of what to build
    - framework: "react", "flask", "fullstack" (react+fastapi+sqlite), "game", "cli"
    - mode: "auto" (fully automatic), "quick" (MVP only, no should/could), "debug" (interactive)
    
    Examples:
      coding_agent("Ek todo app banao with drag-drop and dark mode")
      coding_agent("Blog platform with auth, admin panel, comments", framework="fullstack")
      coding_agent("Snake game with score tracking", framework="game", mode="quick")
    """
    if not goal or not goal.strip():
        return "ERROR: Goal is required."

    # Check for meta-tool triggers
    meta_name = None
    for mname, mdef in META_TOOL_DEFS.items():
        if mname in goal.lower().replace(" ", "_"):
            meta_name = mname
            break

    if meta_name:
        logger.info(f"AGENT: Meta-tool detected: {meta_name}")
        goal += f"\n\nAlso apply meta-tool: {meta_name}"

    # Generate initial plan synchronously for display
    plan = _planner_agent(goal, framework)
    project = plan["project_name"]

    # Run in background thread with pre-computed plan
    thread = threading.Thread(
        target=_run_pipeline_background,
        args=(goal, framework, mode, plan),
        daemon=True,
        name=f"coding-agent-{int(time.time())}",
    )
    thread.start()

    steps_summary = []
    for s in plan.get("steps", []):
        tier = s.get("tier", "must")
        icon = {"must": "[CORE]", "should": "[OPT]", "could": "[NICE]"}.get(tier, "")
        steps_summary.append(f"  {icon} {s['id']}: {s['description']} ({s['type']})")

    return (
        f"Pipeline started for: {project}\n"
        f"Framework: {framework} | Mode: {mode}\n"
        f"Total steps: {len(plan.get('steps', []))}\n"
        "Plan:\n" + "\n".join(steps_summary) + "\n\n"
        f"Status: check_pipeline(project='{project}') se dekhte raho."
    )

@tool
def check_pipeline(project: str) -> str:
    """Check the status of a running/complete pipeline. Returns current step, completed count, failures."""
    # Check active pipelines first
    if project in _active_pipelines:
        info = _active_pipelines[project]
        status = info.get("status", "unknown")
        state = info.get("state", {})
        plan = info.get("plan", {})

        if status == "running" and state:
            step = state.get("current_step_name", "N/A")
            done = len(state.get("completed", []))
            total = len(plan.get("steps", []))
            return f"[RUNNING] Step: {step} | {done}/{total} completed"
        elif status == "completed":
            state = info.get("state", {})
            done = len(state.get("completed", []))
            failed = state.get("failed", [])
            total = len(plan.get("steps", []))
            msg = f"[COMPLETED] {done}/{total} steps, {len(failed)} failed"
            if failed:
                msg += f"\n   Failed: {', '.join(failed)}"
            return msg
        elif status == "error":
            return f"[ERROR] Pipeline error: {info.get('error', 'Unknown')}"
        return f"Status: {status}"

    # Check persisted state
    state = _load_state(project)
    if not state:
        return f"No pipeline found for '{project}'. Use coding_agent to start one."

    status = state.get("status", "unknown")
    done = len(state.get("completed", []))
    plan = _load_plan(project)
    total = len(plan.get("steps", []))
    current = state.get("current_step_name", "N/A")
    failed = state.get("failed", [])

    msg = f"Status: {status} | Current: {current} | {done}/{total} steps"
    if failed:
        msg += f"\nFailed: {', '.join(failed)}"
    return msg

@tool
def list_pipelines() -> str:
    """List all pipeline runs (active and completed)."""
    active = list(_active_pipelines.keys())
    # Scan projects directory
    completed = []
    for d in Path(PROJECTS_DIR).iterdir():
        if d.is_dir():
            state = _load_state(d.name)
            if state:
                completed.append(f"  {d.name}: {state.get('status', '?')} ({len(state.get('completed', []))} steps)")

    msg = f"Active pipelines ({len(active)}):\n"
    for a in active:
        info = _active_pipelines.get(a, {})
        msg += f"  {a}: {info.get('status', '?')}\n"
    msg += f"\nCompleted/Stored pipelines ({len(completed)}):\n"
    msg += "\n".join(completed) if completed else "  (none)"
    return msg

# Export the new tools
CODING_AGENT_TOOLS = [coding_agent, check_pipeline, list_pipelines]

# For backward compatibility, also export old tools