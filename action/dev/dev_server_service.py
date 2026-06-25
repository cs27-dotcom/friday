"""
FRIDAY Dev Server Service — Layer 4+6 of the hot-reload pipeline
================================================================
Process supervisor with:
  - Multi-service lifecycle (start/stop/restart)
  - Health checks (port, HTTP, crash detection)
  - Recovery (max 3 retries with exponential backoff)
  - Auto port reassignment on conflict
  - Post-reload verification
"""

import os, time, json, socket, subprocess, signal, logging, threading
from pathlib import Path
from typing import Optional, Dict, List, Callable
from dataclasses import dataclass, field

logger = logging.getLogger("FRIDAY.Dev.Server")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))


@dataclass
class ServiceDef:
    name: str
    cmd: str
    port: int = 0
    health_url: str = ""
    health_timeout: float = 10.0
    file_patterns: List[str] = field(default_factory=list)
    restart_on_change: bool = True
    restart_delay: float = 0.5


@dataclass
class ServiceState:
    service: ServiceDef
    pid: int = 0
    process: Optional[subprocess.Popen] = None
    status: str = "stopped"  # stopped / running / crashed / healthy
    crash_count: int = 0
    start_time: float = 0.0
    last_health_check: float = 0.0
    last_healthy: float = 0.0
    error_log: List[str] = field(default_factory=list)
    port_assigned: int = 0


def _guess_dev_command(base: Path) -> Optional[str]:
    if (base / "package.json").exists():
        return "npm run dev"
    if (base / "requirements.txt").exists() or list(base.glob("manage.py")):
        return "python manage.py runserver"
    if (base / "main.py").exists():
        return "python main.py"
    if (base / "app.py").exists():
        return "python app.py"
    return None


def _find_free_port(start: int = 8080, max_tries: int = 50) -> int:
    for port in range(start, start + max_tries):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", port))
            sock.close()
            return port
        except OSError:
            sock.close()
    return 0


def _check_port(port: int, timeout: float = 1.0) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        result = sock.connect_ex(("127.0.0.1", port))
        sock.close()
        return result == 0
    except Exception:
        sock.close()
        return False


def _check_http_health(url: str, timeout: float = 3.0) -> bool:
    try:
        import urllib.request
        r = urllib.request.urlopen(url, timeout=timeout)
        return r.status < 500
    except Exception:
        return False


def _kill_process_tree(pid: int):
    """Kill a process and all its children."""
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       capture_output=True, timeout=5)
    except Exception:
        try:
            subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                           capture_output=True, timeout=5)
        except Exception:
            pass


class DevServerSupervisor:
    """Process supervisor for dev servers with health checks and crash recovery."""

    def __init__(self, project: str = "", workdir: str = ""):
        self.project = project
        self.workdir = workdir or (os.path.join(PROJECTS_DIR, project) if project else os.getcwd())
        self._services: Dict[str, ServiceState] = {}
        self._lock = threading.Lock()
        self._on_change: Optional[Callable] = None

    def add_service(self, name: str, cmd: str = "", port: int = 0,
                    health_url: str = "", restart_on_change: bool = True) -> ServiceDef:
        """Register a service to manage."""
        base = Path(self.workdir)
        if not cmd:
            guessed = _guess_dev_command(base)
            if not guessed:
                guessed = "python app.py"
            cmd = guessed

        if port == 0:
            port = _find_free_port()
            if port == 0:
                port = 8080

        sd = ServiceDef(
            name=name, cmd=cmd, port=port,
            health_url=health_url or f"http://127.0.0.1:{port}",
            restart_on_change=restart_on_change,
        )
        with self._lock:
            self._services[name] = ServiceState(service=sd)
        logger.info(f"Service registered: {name} → {cmd} (port {port})")
        return sd

    def start(self, name: str) -> str:
        """Start a specific service."""
        with self._lock:
            ss = self._services.get(name)
            if not ss:
                return f"ERROR: Service '{name}' not found"

            if ss.process and ss.process.poll() is None:
                return f"OK: {name} already running (PID {ss.pid})"

            try:
                os.makedirs(self.workdir, exist_ok=True)
                proc = subprocess.Popen(
                    ss.service.cmd.split(),
                    cwd=self.workdir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                ss.process = proc
                ss.pid = proc.pid
                ss.status = "running"
                ss.start_time = time.time()
                ss.crash_count = 0
                logger.info(f"Started {name} (PID {proc.pid}): {ss.service.cmd}")
            except Exception as e:
                ss.status = "crashed"
                ss.error_log.append(f"Start failed: {e}")
                return f"ERROR: Failed to start {name}: {e}"

        # Wait for health
        result = self._wait_healthy(name)
        return result

    def start_all(self) -> List[str]:
        """Start all registered services."""
        results = []
        with self._lock:
            names = list(self._services.keys())
        for name in names:
            r = self.start(name)
            results.append(r)
        return results

    def stop(self, name: str, kill: bool = True) -> str:
        """Stop a specific service."""
        with self._lock:
            ss = self._services.get(name)
            if not ss or not ss.process:
                return f"OK: {name} not running"

            try:
                if kill:
                    _kill_process_tree(ss.pid)
                else:
                    ss.process.terminate()
                    ss.process.wait(timeout=5)
                ss.status = "stopped"
                ss.process = None
                logger.info(f"Stopped {name} (PID {ss.pid})")
            except Exception as e:
                ss.status = "crashed"
                return f"WARN: {name} stop had error: {e}"

        return f"OK: {name} stopped"

    def stop_all(self):
        """Stop all services."""
        with self._lock:
            names = list(self._services.keys())
        for name in names:
            self.stop(name)

    def restart(self, name: str) -> str:
        """Restart a service and verify health."""
        self.stop(name)
        time.sleep(0.3)
        return self.start(name)

    def health(self, name: str) -> dict:
        """Check health of a specific service."""
        with self._lock:
            ss = self._services.get(name)
            if not ss:
                return {"status": "unknown", "error": f"No service '{name}'"}

            # Check process
            if not ss.process or ss.process.poll() is not None:
                ss.status = "crashed"
                if ss.process:
                    exit_code = ss.process.poll()
                    ss.error_log.append(f"PID {ss.pid} exited with code {exit_code}")
                    ss.process = None
                return {"status": "crashed", "pid": ss.pid, "error": ss.error_log[-1] if ss.error_log else "process died"}

            # Check port
            port = ss.service.port
            port_ok = _check_port(port)
            http_ok = True
            if port_ok and ss.service.health_url:
                http_ok = _check_http_health(ss.service.health_url)

            if port_ok and http_ok:
                ss.status = "healthy"
                ss.last_healthy = time.time()
                return {"status": "healthy", "pid": ss.pid, "port": port}
            elif port_ok:
                ss.status = "running"
                return {"status": "running", "pid": ss.pid, "port": port, "warning": "HTTP health check failed"}
            else:
                ss.status = "starting"
                return {"status": "starting", "pid": ss.pid, "warning": "Port not ready"}

    def health_all(self) -> dict:
        """Health check for all services."""
        with self._lock:
            names = list(self._services.keys())
        result = {}
        for name in names:
            result[name] = self.health(name)
        return result

    def handle_change(self, action_type: str) -> dict:
        """Handle a file change notification. Returns action result."""
        results = {}
        with self._lock:
            services = dict(self._services)

        for name, ss in services.items():
            if not ss.service.restart_on_change:
                continue

            if action_type in ("full_restart", "full_build", "dep_install"):
                # Full restart
                r = self.restart(name)
                results[name] = r
            elif action_type == "hot_reload":
                # Restart only backend services
                if any(ext in ss.service.cmd for ext in ["python", "uvicorn", "gunicorn", "flask"]):
                    r = self.restart(name)
                    results[name] = r
                else:
                    results[name] = "SKIP (no restart needed)"
            elif action_type == "hmr":
                # HMR-capable servers don't need restart
                results[name] = f"HMR: Dev server handles it (port {ss.service.port})"

        # Post-reload verification
        time.sleep(1)
        health_results = self.health_all()
        results["_health"] = health_results
        return results

    def _wait_healthy(self, name: str, max_wait: float = 15.0) -> str:
        """Wait for a service to become healthy. With recovery."""
        start = time.time()
        attempts = 0
        max_attempts = 3

        while time.time() - start < max_wait:
            h = self.health(name)
            if h["status"] == "healthy":
                return f"OK: {name} healthy on port {h.get('port', '?')} (PID {h.get('pid', '?')})"
            if h["status"] == "crashed":
                attempts += 1
                if attempts >= max_attempts:
                    return f"ERROR: {name} crashed after {max_attempts} attempts: {h.get('error', 'unknown')}"
                backoff = min(2 ** attempts, 8)
                logger.info(f"{name} crashed, retry {attempts}/{max_attempts} in {backoff}s...")
                time.sleep(backoff)
                self.start(name)
                continue
            time.sleep(0.5)

        return f"WARN: {name} not healthy after {max_wait}s (status: {self.health(name).get('status', '?')})"

    def log(self, name: str, lines: int = 20) -> str:
        """Show recent stderr/stdout for a service."""
        with self._lock:
            ss = self._services.get(name)
            if not ss or not ss.process:
                return f"No log for '{name}'"
            try:
                out = ss.process.stdout.read1(4096).decode("utf-8", errors="replace") if ss.process.stdout else ""
                err = ss.process.stderr.read1(4096).decode("utf-8", errors="replace") if ss.process.stderr else ""
            except Exception:
                out = err = ""
        combined = (out + "\n" + err)[-2000:]
        return f"=== {name} log (last {len(combined)} chars) ===\n{combined}"

    def cleanup(self):
        """Stop all services and clean up."""
        self.stop_all()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.cleanup()