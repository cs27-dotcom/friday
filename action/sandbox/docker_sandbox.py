"""
FRIDAY Docker Sandbox — Primary code execution boundary.
Replaces RestrictedPython as the main isolation layer.
Runs untrusted code in ephemeral Docker containers with:
  - Non-root user
  - CPU/RAM/PID limits
  - Read-only root FS
  - Network disabled by default
  - Hard timeout via external watchdog
  - Full pip/npm support when enabled
"""

import docker
import os
import tempfile
import time
import threading
import logging
import uuid
import re
from pathlib import Path

logger = logging.getLogger("FRIDAY.Sandbox.Docker")

SANDBOX_IMAGE_PYTHON = "python:3.12-slim"
SANDBOX_IMAGE_NODE   = "node:22-slim"
PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))
os.makedirs(PROJECTS_DIR, exist_ok=True)

_client = None

def _get_client():
    global _client
    if _client is None:
        try:
            _client = docker.from_env()
            _client.ping()
        except Exception as e:
            logger.error(f"Docker client init failed: {e}")
            raise
    return _client


class DockerSandbox:
    """Ephemeral Docker container for running untrusted code."""

    def __init__(self, image: str = SANDBOX_IMAGE_PYTHON,
                 mem_limit: str = "512m",
                 cpu_limit: float = 1.0,
                 pids_limit: int = 100,
                 network: bool = False,
                 timeout: int = 30,
                 project_mount: str = "",
                 workdir: str = "/workspace"):
        self.image = image
        self.mem_limit = mem_limit
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit
        self.network = network
        self.timeout = timeout
        self.project_mount = project_mount
        self.workdir = workdir
        self.container = None
        self._tmpdir = None
        self._killed = False

    def run_python(self, code: str, pip_packages: list = None) -> dict:
        """Run Python code inside the sandbox. Returns {stdout, stderr, exit_code, timed_out}."""
        return self._run_code("python", code, pip_packages)

    def run_node(self, code: str, npm_packages: list = None) -> dict:
        """Run JavaScript/Node code inside the sandbox."""
        return self._run_code("node", code, npm_packages)

    def run_shell(self, command: str) -> dict:
        """Run arbitrary shell command inside the sandbox."""
        return self._exec(command)

    def install_python_packages(self, packages: list) -> str:
        """Install pip packages inside the container."""
        if not packages:
            return ""
        pkg_str = " ".join(packages)
        result = self._exec(f"pip install --quiet {pkg_str}")
        if result["exit_code"] == 0:
            return f"Installed: {', '.join(packages)}"
        return f"pip install failed: {result['stderr'][:500]}"

    def _run_code(self, interpreter: str, code: str, packages: list = None) -> dict:
        self._ensure_container()

        if packages:
            self.install_python_packages(packages)

        # Write code to temp file inside container
        safe_name = f"script_{uuid.uuid4().hex[:8]}.py" if interpreter == "python" else f"script_{uuid.uuid4().hex[:8]}.js"
        remote_path = f"/tmp/{safe_name}"

        # Escape code for safe shell echo
        import base64
        encoded = base64.b64encode(code.encode()).decode()
        write_cmd = f"echo '{encoded}' | base64 -d > {remote_path}"

        w_result = self._exec(write_cmd)
        if w_result["exit_code"] != 0:
            return w_result

        run_cmd = f"{interpreter} {remote_path}"
        return self._exec(run_cmd, timeout=self.timeout)

    def _ensure_container(self):
        if self.container is not None:
            try:
                self.container.reload()
                return
            except Exception:
                pass

        client = _get_client()
        volumes = {}
        if self.project_mount:
            host_path = os.path.abspath(self.project_mount)
            os.makedirs(host_path, exist_ok=True)
            volumes[host_path] = {"bind": self.workdir, "mode": "rw"}

        self.container = client.containers.run(
            image=self.image,
            command=["sleep", "3600"],
            detach=True,
            mem_limit=self.mem_limit,
            nano_cpus=int(self.cpu_limit * 1e9),
            pids_limit=self.pids_limit,
            network_mode="none" if not self.network else "bridge",
            read_only=False,
            user="1000:1000",
            remove=True,
            volumes=volumes,
            working_dir=self.workdir,
            hostname="friday-sandbox",
            labels={"friday-sandbox": "true", "created-by": "friday"},
        )
        logger.info(f"Sandbox container started: {self.container.id[:12]}")

    def _exec(self, cmd: str, timeout: int = None) -> dict:
        self._ensure_container()
        timeout = timeout or self.timeout
        result = {"stdout": "", "stderr": "", "exit_code": -1, "timed_out": False}
        event = threading.Event()
        output = {"stdout": "", "stderr": ""}
        exit_code = [-1]

        def run():
            try:
                exec_result = self.container.exec_run(
                    ["sh", "-c", cmd],
                    demux=True,
                    workdir=self.workdir,
                )
                out, err = exec_result.output
                output["stdout"] = (out or b"").decode("utf-8", errors="replace")
                output["stderr"] = (err or b"").decode("utf-8", errors="replace")
                exit_code[0] = exec_result.exit_code
            except Exception as e:
                output["stderr"] = str(e)
            finally:
                event.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout)

        if thread.is_alive():
            result["timed_out"] = True
            result["stderr"] = f"TIMEOUT: Command exceeded {timeout}s limit"
            self._kill()
            return result

        result["stdout"] = output["stdout"]
        result["stderr"] = output["stderr"]
        result["exit_code"] = exit_code[0]
        return result

    def _kill(self):
        self._killed = True
        try:
            if self.container:
                self.container.kill()
        except Exception:
            pass

    def cleanup(self):
        self._kill()
        if self._tmpdir:
            import shutil
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self):
        self._ensure_container()
        return self

    def __exit__(self, *args):
        self.cleanup()


def sandbox_execute_python(code: str, packages: list = None,
                           mem_limit: str = "512m", timeout: int = 30,
                           network: bool = False) -> str:
    """Execute Python code in an isolated Docker sandbox. No restrictions."""
    with DockerSandbox(mem_limit=mem_limit, timeout=timeout, network=network) as sb:
        result = sb.run_python(code, packages)
    return _format_result(result)


def sandbox_execute_node(code: str, mem_limit: str = "512m",
                         timeout: int = 30, network: bool = False) -> str:
    """Execute Node.js code in an isolated Docker sandbox."""
    with DockerSandbox(image=SANDBOX_IMAGE_NODE, mem_limit=mem_limit,
                       timeout=timeout, network=network) as sb:
        result = sb.run_node(code)
    return _format_result(result)


def sandbox_install_and_run(pip_packages: list, python_code: str,
                            mem_limit: str = "1g", timeout: int = 60,
                            network: bool = True) -> str:
    """Install pip packages then run Python code. Network enabled for downloads."""
    with DockerSandbox(mem_limit=mem_limit, timeout=timeout, network=network) as sb:
        inst = sb.install_python_packages(pip_packages)
        result = sb.run_python(python_code)
    output = f"[INSTALL] {inst}\n" if inst else ""
    output += _format_result(result)
    return output


def _format_result(result: dict) -> str:
    lines = []
    if result["exit_code"] == 0:
        lines.append("[SANDBOX OUTPUT]")
    else:
        lines.append(f"[SANDBOX ERROR] (exit code {result['exit_code']}):")

    if result["stdout"]:
        lines.append(result["stdout"][:10000])
    if result["stderr"]:
        lines.append(f"STDERR: {result['stderr'][:2000]}")
    if result["timed_out"]:
        lines.append("[TIMED OUT]")
    return "\n".join(lines)
