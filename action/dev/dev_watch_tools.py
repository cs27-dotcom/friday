"""
FRIDAY Dev Watch — Meta-tool: single command for watch + serve + auto-reload + verify
=====================================================================================
Ties together:
  WatcherService (watchdog → debounce → classify)
  DevServerSupervisor (process lifecycle → health checks → recovery)
  EventBus (SSE + IPC notifications)

Usage:
  dev_watch(project="todo-app")                          # Auto-detect + watch + serve
  dev_watch(project="blog", cmd="npm run dev", port=3000) # Explicit
  dev_watch_status(project="todo-app")                    # Check dev status
  dev_watch_stop(project="todo-app")                      # Stop watching
"""

import os, json, time, threading, logging
from pathlib import Path
from typing import Optional, Dict, Any
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Dev.Watch")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))

# Active dev sessions
_active_sessions: Dict[str, dict] = {}

# Lazy init for the watcher + supervisor + bus
_watcher_cache = {}
_supervisor_cache = {}
_bus_cache = {}


def _get_project_type(project: str) -> str:
    """Auto-detect project type from existing files."""
    base = Path(PROJECTS_DIR) / project
    if not base.exists():
        return "react"
    has_py = (base / "app.py").exists() or (base / "main.py").exists() or (base / "manage.py").exists() or bool(list(base.rglob("*.py")))
    has_pkg = (base / "package.json").exists()
    if has_py and has_pkg:
        return "fullstack"
    if has_pkg:
        return "react"
    if has_py:
        return "flask"
    return "react"


@tool
def dev_watch(project: str, cmd: str = "", port: int = 0,
              framework: str = "") -> str:
    """
    Start watching a project + running dev server with auto-reload.
    
    Internal architecture:
      watchdog observer → debounce/coalesce → classifier → action → process restart
      6 layers: observe → normalize → debounce → classify → act → verify
    
    Parameters:
    - project: Project name (directory in data/projects/)
    - cmd: Dev command (auto-detected if empty)
    - port: Dev server port (auto if empty)
    - framework: react/flask/fullstack/python-cli/game-pygame
    
    Examples:
      dev_watch(project="todo-app")
      dev_watch(project="blog", cmd="npm run dev", port=3000)
    """
    if not project:
        return "ERROR: project name required"

    project_dir = os.path.join(PROJECTS_DIR, project)
    if not os.path.isdir(project_dir):
        return f"ERROR: Project '{project}' not found in {PROJECTS_DIR}"

    if project in _active_sessions:
        return f"OK: Already watching {project}. Use dev_watch_stop(project='{project}') to stop."

    project_type = framework or _get_project_type(project)

    # Initialize services
    from action.dev.watcher_service import WatcherService, ActionType
    from action.dev.dev_server_service import DevServerSupervisor
    from action.dev.notifier_service import default_bus, NotificationLevel, notify

    # 1. Start dev server supervisor
    supervisor = DevServerSupervisor(project=project, workdir=project_dir)
    svc = supervisor.add_service(name=project, cmd=cmd, port=port)

    # 2. Start file watcher
    def on_file_change(action):
        """Callback from watcher → trigger action on supervisor."""
        action_type = action.action.value
        notify(NotificationLevel.BUILD, f"[{action_type}] {action.reason[:60]}",
               service=project, data={"action": action_type, "reason": action.reason})

        if action_type in ("full_restart", "dep_install", "hot_reload", "full_build"):
            result = supervisor.handle_change(action_type)
            status = "OK" if "healthy" in str(result) else "WARN"
            notify(NotificationLevel.RELOAD if status == "OK" else NotificationLevel.WARN,
                   f"[{action_type}] {status}: {str(action.reason[:50])}",
                   service=project, data=result)

    watcher = WatcherService(
        root_dir=project_dir,
        project_type=project_type,
        debounce_ms=300,
        burst_window_ms=2000,
        callback=on_file_change,
    )

    # 3. Start dev server
    start_result = supervisor.start(project)
    notify(NotificationLevel.INFO, f"Dev server: {start_result}", service=project)
    if start_result.startswith("ERROR"):
        return f"ERROR: Dev server failed: {start_result}"

    # 4. Start watcher
    watcher.start()

    # 5. Store session
    session = {
        "project": project,
        "project_type": project_type,
        "watcher": watcher,
        "supervisor": supervisor,
        "started_at": time.time(),
        "health": supervisor.health_all(),
    }
    _active_sessions[project] = session
    _watcher_cache[project] = watcher
    _supervisor_cache[project] = supervisor

    health_str = "\n".join(f"  {k}: {v.get('status','?')} (port {v.get('port','?')})"
                          for k, v in supervisor.health_all().items())

    return (
        f"Dev watch started for '{project}' ({project_type})\n"
        f"Watcher: {project_dir}\n"
        f"Server: {svc.cmd} (port {svc.port})\n"
        f"{health_str}\n\n"
        "Commands:\n"
        f"  dev_watch_status(project='{project}')    → check health\n"
        f"  dev_watch_log(project='{project}')       → see server logs\n"
        f"  dev_watch_stop(project='{project}')      → stop everything\n"
    )


@tool
def dev_watch_status(project: str) -> str:
    """Check status of a dev watch session: watcher active, server health, recent events."""
    session = _active_sessions.get(project)
    if not session:
        return f"No active dev session for '{project}'."

    watcher = session.get("watcher")
    supervisor = session.get("supervisor")
    from action.dev.notifier_service import default_bus

    watcher_status = "active" if watcher and watcher.is_active else "stopped"
    health = supervisor.health_all() if supervisor else {}
    history = default_bus.history(last_n=5)

    health_str = "\n".join(f"  {k}: {v.get('status','?')} (pid={v.get('pid','?')}, port={v.get('port','?')})"
                          for k, v in health.items())
    events_str = "\n".join(f"  [{h['level']}] {h['title']}" for h in history)

    return (
        f"Project: {project}\n"
        f"Watcher: {watcher_status}\n"
        f"Uptime: {int(time.time() - session.get('started_at', time.time()))}s\n"
        f"Services:\n{health_str}\n"
        f"Recent events:\n{events_str or '  (none)'}"
    )


@tool
def dev_watch_log(project: str, lines: int = 30) -> str:
    """Show recent server logs for a watched project."""
    session = _active_sessions.get(project)
    if not session:
        return f"No active dev session for '{project}'."

    supervisor = session.get("supervisor")
    if not supervisor:
        return "No supervisor found."

    return supervisor.log(project, lines=lines)


@tool
def dev_watch_stop(project: str) -> str:
    """Stop watching a project — stops watcher + dev server."""
    session = _active_sessions.pop(project, None)
    if not session:
        return f"No active dev session for '{project}'."

    watcher = session.get("watcher")
    supervisor = session.get("supervisor")

    if watcher:
        watcher.stop()
    if supervisor:
        supervisor.cleanup()

    _watcher_cache.pop(project, None)
    _supervisor_cache.pop(project, None)

    from action.dev.notifier_service import default_bus
    default_bus.clear()

    return f"Dev watch stopped for '{project}'. Watcher + server terminated."


@tool
def dev_watch_list() -> str:
    """List all active dev watch sessions."""
    if not _active_sessions:
        return "No active dev sessions."

    lines = []
    for project, session in _active_sessions.items():
        uptime = int(time.time() - session.get("started_at", time.time()))
        lines.append(f"  {project} ({session.get('project_type','?')}) — uptime {uptime}s")
    return "Active dev sessions:\n" + "\n".join(lines)


DEV_WATCH_TOOLS = [dev_watch, dev_watch_status, dev_watch_log, dev_watch_stop, dev_watch_list]