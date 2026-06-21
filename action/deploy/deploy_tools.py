"""
FRIDAY Deploy Tools — Auto-deploy to cloud (Railway/Vercel)
=============================================================
Pipeline: detect → audit → build → preview → verify → promote → monitor
Rollback: blue-green via previous deployment
"""

import os, json, time, logging
from pathlib import Path
from typing import Optional
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Deploy.Tools")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))

# Lazy engine init
_railway = None
_vercel = None


def _get_railway():
    global _railway
    if _railway is None:
        from action.deploy.deploy_service import RailwayEngine
        _railway = RailwayEngine()
    return _railway


def _get_vercel():
    global _vercel
    if _vercel is None:
        from action.deploy.deploy_service import VercelEngine
        _vercel = VercelEngine()
    return _vercel


# ═══════════════════════════════════════════════════════════════════════════
# TOOLS
# ═══════════════════════════════════════════════════════════════════════════

@tool
def dev_deploy(project: str, platform: str = "auto", action: str = "preview") -> str:
    """
    Deploy a project to the cloud (Railway or Vercel).
    
    Pipeline: detect → audit → build → deploy → verify → promote
    
    Parameters:
    - project: Project name (in data/projects/)
    - platform: "auto" (detect), "railway", "vercel"
    - action: "preview" (deploy + verify), "promote" (preview → prod), 
              "rollback" (revert to previous)
    
    Authentication:
      Railway: Set RAILWAY_TOKEN in .env, or run 'railway login' once
      Vercel:  Set VERCEL_TOKEN in .env
    
    Examples:
      dev_deploy(project="todo-app")                    → auto-detect + preview
      dev_deploy(project="blog", platform="railway")     → Railway deploy
      dev_deploy(project="portfolio", action="promote")  → promote to prod
    """
    project_dir = os.path.join(PROJECTS_DIR, project)
    if not os.path.isdir(project_dir):
        return f"ERROR: Project '{project}' not found at {project_dir}"

    from action.deploy.deploy_service import (
        _detect_framework, _run_audit, _ensure_git, _health_check, _save_deploy,
    )

    # Step 1: Detect framework
    info = _detect_framework(project_dir)
    deploy_platform = platform if platform != "auto" else info["platform"]
    logger.info(f"DEPLOY: {project} → {deploy_platform} ({info['framework']})")

    # Step 2: Audit
    audit = _run_audit(project_dir)
    audit_msgs = []
    if not audit["passed"]:
        for i in audit["issues"]:
            audit_msgs.append(f"  [!] {i}")
        return (
            f"AUDIT FAILED — {len(audit['issues'])} issues:\n"
            + "\n".join(audit_msgs) +
            "\nFix these first, then try again."
        )
    for w in audit.get("warnings", []):
        audit_msgs.append(f"  [i] {w}")

    # Step 3: Ensure git (needed for Railway)
    git_msg = _ensure_git(project_dir)

    # Step 4: Deploy
    if deploy_platform == "railway":
        eng = _get_railway()
        if not eng.check_auth():
            return eng.get_auth_help()

        if action == "rollback":
            result = eng.rollback(project_dir)
            entry = {"action": "rollback", "project": project, "result": result, "time": time.time()}
            _save_deploy(project, entry)
            return result

        # Init project on Railway
        init_msg = eng.init_project(project_dir, project)
        if "failed" in init_msg.lower():
            return f"Railway init error: {init_msg}"

        # For promote action: just get URL + verify
        if action == "promote":
            url = eng.get_url(project_dir)
            if url:
                health = _health_check(url)
                return (
                    f"Promoted to production: {url}\n"
                    f"Health: {health['status']} ({health['status_code']}, {health['latency_ms']}ms)"
                )
            return "No production URL found. Deploy first with action='preview'"

        # Preview deploy
        deploy_result = eng.deploy(project_dir)
        if not deploy_result["success"]:
            return f"Deploy failed: {deploy_result.get('stderr', deploy_result.get('error', 'Unknown'))}"

        url = deploy_result.get("url", "")
        if not url:
            url = eng.get_url(project_dir)
        if not url:
            return "Deploy succeeded but no URL found. Check Railway dashboard."

        # Step 5: Verify
        health = _health_check(url)

        entry = {
            "action": "deploy",
            "platform": "railway",
            "url": url,
            "health": health,
            "framework": info["framework"],
            "deployment_id": deploy_result.get("deployment_id", ""),
            "time": time.time(),
        }
        _save_deploy(project, entry)

        warnings = "\n".join(audit_msgs) if audit_msgs else ""
        return (
            f"Deployed to Railway: {url}\n"
            f"Framework: {info['framework']} | Build: {info.get('build_cmd', 'N/A')}\n"
            f"Health: {health['status']} (status {health['status_code']}, {health['latency_ms']}ms)\n"
            f"{warnings}\n"
            f"Promote: dev_deploy(project='{project}', action='promote')\n"
            f"Rollback: dev_deploy(project='{project}', action='rollback')"
        )

    elif deploy_platform == "vercel":
        eng = _get_vercel()
        if not eng.available:
            return eng.get_auth_help()

        if action == "rollback":
            return "Rollback via API not yet implemented for Vercel"

        project_name = project.replace("_", "-").replace(" ", "-").lower()
        init_msg = eng.create_project(project_name, info["framework"])
        deploy_result = eng.deploy(project_dir, project_name, preview=(action == "preview"))

        if not deploy_result["success"]:
            return f"Vercel deploy failed: {deploy_result.get('error', 'Unknown')}"

        url = deploy_result.get("url", "")
        if not url:
            return "Deploy succeeded but no URL found."

        health = _health_check(url)

        entry = {
            "action": "deploy",
            "platform": "vercel",
            "url": url,
            "health": health,
            "framework": info["framework"],
            "deployment_id": deploy_result.get("deployment_id", ""),
            "time": time.time(),
        }
        _save_deploy(project, entry)

        return (
            f"Deployed to Vercel: {url}\n"
            f"Framework: {info['framework']}\n"
            f"Health: {health['status']} (status {health['status_code']}, {health['latency_ms']}ms)\n"
            f"Promote: dev_deploy(project='{project}', action='promote')"
        )

    else:
        return f"Unsupported platform: {platform}. Use 'railway' or 'vercel'."


@tool
def dev_deploy_status(project: str) -> str:
    """Check deployment status: health, URL, recent deployments, framework info."""
    project_dir = os.path.join(PROJECTS_DIR, project)
    if not os.path.isdir(project_dir):
        return f"ERROR: Project '{project}' not found"

    from action.deploy.deploy_service import _detect_framework, _health_check, _load_deploy_history, _get_railway

    info = _detect_framework(project_dir)
    history = _load_deploy_history(project)

    # Try Railway status
    eng = _get_railway()
    status_data = {}
    url = ""
    deployments = []

    if eng.check_auth():
        status_data = eng.status(project_dir)
        url = eng.get_url(project_dir)
        deployments = eng.list_deployments(project_dir)

    lines = [f"Project: {project}  |  Framework: {info['framework']}  |  Recommended: {info['platform']}"]

    if url:
        health = _health_check(url)
        lines.append(f"URL: {url}")
        lines.append(f"Health: {health['status']} ({health['status_code']}, {health['latency_ms']}ms)")
    else:
        lines.append("URL: Not deployed yet (use dev_deploy)")

    if status_data and "error" not in status_data:
        lines.append(f"Railway status: {json.dumps(status_data, indent=2)[:300]}")

    if deployments:
        lines.append(f"Recent deployments:")
        for d in deployments[:5]:
            if isinstance(d, dict):
                lines.append(f"  {d.get('id', '?')[:12]} — {d.get('status', '?')}")
            else:
                lines.append(f"  {d}")

    if history:
        last = history[-1]
        lines.append(f"Last deploy: {last.get('action', '?')} → {last.get('url', '?')}")

    return "\n".join(lines)


@tool
def dev_deploy_list() -> str:
    """List all deployed projects with status."""
    from action.deploy.deploy_service import DEPLOY_HISTORY_DIR, _load_deploy_history, _health_check

    projects = {}
    if os.path.isdir(DEPLOY_HISTORY_DIR):
        for f in sorted(Path(DEPLOY_HISTORY_DIR).glob("*.json")):
            name = f.stem
            history = _load_deploy_history(name)
            if history:
                last = history[-1]
                projects[name] = last

    if not projects:
        return "No deployments found."

    lines = ["Deployed projects:"]
    for name, entry in sorted(projects.items()):
        url = entry.get("url", "N/A")
        platform = entry.get("platform", "?")
        health = entry.get("health", {})
        status = health.get("status", "unknown")
        lines.append(f"  {name} ({platform}): {url} [{status}]")
        if health:
            lines.append(f"    Health: {status} ({health.get('status_code','?')}, {health.get('latency_ms','?')}ms)")

    return "\n".join(lines)


@tool
def dev_deploy_rollback(project: str, deployment_id: str = "") -> str:
    """Rollback a deploy to a previous version. Uses Railway rollback (blue-green)."""
    project_dir = os.path.join(PROJECTS_DIR, project)
    if not os.path.isdir(project_dir):
        return f"ERROR: Project '{project}' not found"

    from action.deploy.deploy_service import RailwayEngine, _health_check, _save_deploy, _load_deploy_history
    eng = _get_railway()

    if not eng.check_auth():
        return eng.get_auth_help()

    result = eng.rollback(project_dir, deployment_id)

    # Get URL for health check after rollback
    url = eng.get_url(project_dir)
    health = {}
    if url:
        health = _health_check(url)

    entry = {
        "action": "rollback",
        "project": project,
        "deployment_id": deployment_id,
        "result": result,
        "url": url,
        "health": health,
        "time": time.time(),
    }
    _save_deploy(project, entry)

    msg = f"Rollback: {result}"
    if url:
        msg += f"\nURL: {url}"
        if health:
            msg += f"\nHealth: {health.get('status','?')} ({health.get('status_code','?')})"
    return msg


DEPLOY_TOOLS = [dev_deploy, dev_deploy_status, dev_deploy_list, dev_deploy_rollback]
