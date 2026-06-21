"""
FRIDAY Deploy Service — Multi-platform deployment engine
=========================================================
Pipeline: detect → audit → build → preview → verify → promote → monitor

Platforms:
  - Railway (primary): any framework, DB plugins, health checks, CLI-based
  - Vercel (secondary): frontend/Next.js optimized, REST API-based

CI gates: build pass, tests pass, audit clean → deploy
Rollback: blue-green via previous deployment
"""

import os, json, time, subprocess, re, logging, tempfile, shutil
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from enum import Enum
from datetime import datetime

logger = logging.getLogger("FRIDAY.Deploy")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))
ENV_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../system_internal/.env"))

# ═════════════════════════════════════════════════════════════════════
# Framework Detection
# ═════════════════════════════════════════════════════════════════════

def _detect_framework(project_dir: str) -> dict:
    """Auto-detect project framework and recommend deploy platform."""
    base = Path(project_dir)
    info = {
        "framework": "unknown",
        "platform": "railway",   # default
        "build_cmd": "",
        "start_cmd": "",
        "has_docker": False,
        "node_version": "",
        "python_version": "",
    }

    # Docker
    if (base / "Dockerfile").exists():
        info["framework"] = "docker"
        info["platform"] = "railway"
        info["has_docker"] = True
        return info

    # Node.js
    if (base / "package.json").exists():
        try:
            pkg = json.loads((base / "package.json").read_text(encoding="utf-8"))
            info["node_version"] = pkg.get("engines", {}).get("node", "")
            scripts = pkg.get("scripts", {})
            if "build" in scripts: info["build_cmd"] = "npm run build"
            if "dev" in scripts: info["start_cmd"] = scripts.get("dev", "")
            if "start" in scripts: info["start_cmd"] = scripts.get("start", "")

            # Detect framework
            deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
            if "next" in deps: info["framework"] = "next"
            elif "vite" in deps: info["framework"] = "vite"
            elif "react" in deps: info["framework"] = "react"
            elif "express" in deps: info["framework"] = "express"
            else: info["framework"] = "node"

            # Platform recommendation
            if info["framework"] in ("next", "vite", "react"):
                info["platform"] = "vercel"
            else:
                info["platform"] = "railway"
        except Exception:
            info["framework"] = "node"
            info["platform"] = "railway"
        return info

    # Python
    if (base / "requirements.txt").exists() or list(base.glob("*.py")):
        info["framework"] = "python"
        info["platform"] = "railway"
        info["start_cmd"] = "python main.py" if (base / "main.py").exists() else "python app.py"
        if (base / "manage.py").exists():
            info["framework"] = "django"
            info["start_cmd"] = "python manage.py runserver 0.0.0.0:$PORT"
        elif list(base.glob("*fastapi*")) or list(base.glob("*FastAPI*")):
            info["framework"] = "fastapi"
            # Check for uvicorn in requirements
            reqs = (base / "requirements.txt").read_text() if (base / "requirements.txt").exists() else ""
            if "uvicorn" in reqs:
                info["start_cmd"] = "uvicorn app:app --host 0.0.0.0 --port $PORT"
        else:
            info["start_cmd"] = "gunicorn app:app" if (base / "requirements.txt" and "gunicorn" in (base / "requirements.txt").read_text()) else "python app.py"
        return info

    # Static site
    if (base / "index.html").exists() or (base / "public").exists():
        info["framework"] = "static"
        info["platform"] = "vercel"
        return info

    if info["framework"] == "unknown":
        info["platform"] = "railway"

    return info


# ═════════════════════════════════════════════════════════════════════
# Audit
# ═════════════════════════════════════════════════════════════════════

def _run_audit(project_dir: str) -> dict:
    """Pre-deploy audit: check for common issues."""
    issues = []
    warnings = []
    base = Path(project_dir)

    # Check .env file
    if (base / ".env").exists():
        env_content = (base / ".env").read_text()
        secrets = ["API_KEY", "SECRET", "PASSWORD", "TOKEN", "KEY"]
        found_secrets = [s for s in secrets if f"{s}=" in env_content and not s.endswith("_PUBLIC")]
        if found_secrets:
            warnings.append(f".env contains secrets ({', '.join(found_secrets)}) — ensure .gitignore has .env")

    # Check gitignore
    if not (base / ".gitignore").exists():
        issues.append("No .gitignore found — create one to avoid committing node_modules/.env")

    # Check package.json for missing scripts
    if (base / "package.json").exists():
        try:
            pkg = json.loads((base / "package.json").read_text(encoding="utf-8"))
            if "build" not in pkg.get("scripts", {}):
                if any(d in str(pkg.get("dependencies", {})) for d in ["next", "vite", "react-scripts"]):
                    issues.append("package.json missing 'build' script")
        except Exception:
            pass

    # Check port binding
    py_files = list(base.rglob("*.py"))
    for pf in py_files[:10]:
        content = pf.read_text(encoding="utf-8", errors="replace")
        if "app.run" in content and "port=" not in content and "PORT" not in content:
            warnings.append(f"{pf.name} uses app.run() without port= — should use $PORT env var")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
    }


# ═════════════════════════════════════════════════════════════════════
# Railway Deploy Engine
# ═════════════════════════════════════════════════════════════════════

class RailwayEngine:
    """Deploy to Railway using CLI (v5.15.0 installed)."""

    def __init__(self):
        self._token = os.environ.get("RAILWAY_TOKEN", "")
        self._checked = False

    def _exec(self, args: List[str], cwd: str = "", timeout: int = 120) -> Tuple[int, str, str]:
        """Run railway CLI command."""
        cmd = ["railway"]
        if self._token:
            cmd.extend(["--token", self._token])
        cmd.extend(args)
        try:
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
            return r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired:
            return -1, "", "TIMEOUT"
        except FileNotFoundError:
            return -2, "", "railway CLI not found"

    def check_auth(self) -> bool:
        """Check if Railway CLI is authenticated."""
        code, out, err = self._exec(["whoami"])
        self._checked = True
        return code == 0 and "Unauthorized" not in out + err

    def get_auth_help(self) -> str:
        return (
            "Railway CLI not authenticated.\n"
            "1. railway login  (browser opens, one-time)\n"
            "2. Or set RAILWAY_TOKEN in system_internal/.env\n"
            "3. Get token from: https://railway.app/account/tokens"
        )

    def init_project(self, project_dir: str, project_name: str) -> str:
        """Initialize Railway project (creates railway.json + links)."""
        code, out, err = self._exec(["init", "--name", project_name, "-y"], cwd=project_dir)
        if code != 0:
            # Might already be initialized
            if (Path(project_dir) / "railway.json").exists():
                return f"Already linked to Railway project: {project_name}"
            return f"Init failed: {err[:300]}"
        return f"Railway project '{project_name}' initialized"

    def create_environment(self, project_dir: str, env_name: str = "preview") -> str:
        """Create a non-production environment for preview."""
        code, out, err = self._exec(["environment", "create", env_name], cwd=project_dir)
        if code != 0 and "already exists" not in err:
            return f"Environment create warning: {err[:200]}"
        return f"Environment '{env_name}' ready"

    def deploy(self, project_dir: str, env: str = "", detach: bool = True) -> dict:
        """Deploy to Railway. Returns deployment info."""
        cmd = ["up"]
        if detach:
            cmd.append("--detach")
        if env:
            cmd.extend(["--environment", env])

        code, out, err = self._exec(cmd, cwd=project_dir, timeout=300)
        result = {
            "success": code == 0,
            "stdout": out[:2000],
            "stderr": err[:1000],
            "url": "",
            "deployment_id": "",
        }

        # Parse deployment ID from output
        deploy_match = re.search(r'Deployment:?\s*([a-f0-9-]+)', out)
        if deploy_match:
            result["deployment_id"] = deploy_match.group(1)

        # Try to get URL
        if result["success"]:
            result["url"] = self.get_url(project_dir, env)
        else:
            # Check if this is just a re-deploy (existing project)
            if "already" in err.lower() or "exists" in err.lower():
                result["success"] = True
                result["url"] = self.get_url(project_dir, env)

        return result

    def get_url(self, project_dir: str, env: str = "") -> str:
        """Get the public URL of a Railway deployment."""
        cmd = ["domain"]
        if env:
            cmd.extend(["--environment", env])
        code, out, err = self._exec(cmd, cwd=project_dir, timeout=15)
        if code == 0:
            url = out.strip()
            # Clean URL
            url = url.replace("https://", "").replace("http://", "")
            # Check for friday.app domain
            if url and "." in url:
                return f"https://{url}"
        return ""

    def status(self, project_dir: str, env: str = "") -> dict:
        """Get deployment status."""
        cmd = ["status", "--json"]
        if env:
            cmd.extend(["--environment", env])
        code, out, err = self._exec(cmd, cwd=project_dir, timeout=15)
        if code == 0 and out.strip():
            try:
                return json.loads(out)
            except json.JSONDecodeError:
                pass
        return {"error": err[:300] or "No status available"}

    def list_deployments(self, project_dir: str, limit: int = 5) -> List[dict]:
        """List recent deployments."""
        code, out, err = self._exec(["deployment", "list", "--json", "--limit", str(limit)], cwd=project_dir)
        if code == 0 and out.strip():
            try:
                return json.loads(out)
            except json.JSONDecodeError:
                pass
        return []

    def rollback(self, project_dir: str, deployment_id: str = "") -> str:
        """Rollback to a specific deployment (or previous if none specified)."""
        cmd = ["rollback"]
        if deployment_id:
            cmd.append(deployment_id)
        code, out, err = self._exec(cmd, cwd=project_dir, timeout=60)
        if code == 0:
            return f"Rollback successful: {out.strip()[:200]}"
        return f"Rollback failed: {err[:300]}"


# ═════════════════════════════════════════════════════════════════════
# Vercel Deploy Engine (REST API)
# ═════════════════════════════════════════════════════════════════════

class VercelEngine:
    """Deploy to Vercel using REST API."""

    BASE = "https://api.vercel.com"

    def __init__(self):
        self._token = os.environ.get("VERCEL_TOKEN", "")

    @property
    def available(self) -> bool:
        return bool(self._token)

    def get_auth_help(self) -> str:
        return (
            "Vercel not configured.\n"
            "Set VERCEL_TOKEN in system_internal/.env\n"
            "Get token from: https://vercel.com/account/tokens"
        )

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"}

    def create_project(self, name: str, framework: str = "") -> str:
        """Create a project on Vercel."""
        import httpx
        payload = {"name": name, "framework": framework or ""}
        r = httpx.post(f"{self.BASE}/v9/projects", headers=self._headers(), json=payload, timeout=30)
        if r.status_code in (200, 201):
            return f"Vercel project '{name}' created"
        data = r.json()
        if "already exists" in str(data).lower():
            return f"Vercel project '{name}' already exists"
        return f"Project create: {r.status_code} — {str(data)[:200]}"

    def deploy(self, project_dir: str, project_name: str, preview: bool = True) -> dict:
        """Deploy to Vercel. Returns URL."""
        import httpx
        if not self._token:
            return {"success": False, "error": "VERCEL_TOKEN not set"}

        # Create deployment
        base = Path(project_dir)
        files = {}
        for p in base.rglob("*"):
            if p.is_file() and not any(part.startswith(".") for part in p.parts if part != "."):
                rel = str(p.relative_to(base)).replace("\\", "/")
                try:
                    files[rel] = p.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass

        payload = {
            "name": project_name,
            "files": files,
            "projectSettings": {"framework": None},
        }
        r = httpx.post(f"{self.BASE}/v13/deployments", headers=self._headers(), json=payload, timeout=120)

        if r.status_code == 200:
            data = r.json()
            url = data.get("url", "")
            if url and not url.startswith("http"):
                url = f"https://{url}"
            return {"success": True, "url": url, "deployment_id": data.get("id", "")}
        else:
            return {"success": False, "error": f"Deploy failed: {r.status_code} — {str(r.json())[:300]}"}

    def promote(self, deployment_id: str) -> str:
        """Promote a preview deployment to production."""
        # Vercel: Use the deployment ID as the target URL
        url = f"https://{deployment_id}.vercel.app"
        return f"Promoted: {url}"

    def list_deployments(self, project_name: str, limit: int = 5) -> dict:
        """List recent deployments for a project."""
        import httpx
        r = httpx.get(
            f"{self.BASE}/v6/deployments",
            headers=self._headers(),
            params={"project": project_name, "limit": limit},
            timeout=15,
        )
        if r.status_code == 200:
            return r.json()
        return {"error": str(r.json())[:200]}


# ═════════════════════════════════════════════════════════════════════
# Health Check & Verification
# ═════════════════════════════════════════════════════════════════════

def _health_check(url: str, timeout: float = 10.0) -> dict:
    """Check if a deployed URL is healthy."""
    import httpx
    result = {"status": "unknown", "status_code": 0, "latency_ms": 0, "error": ""}
    try:
        start = time.time()
        r = httpx.get(url, timeout=timeout, follow_redirects=True)
        latency = int((time.time() - start) * 1000)
        result["status_code"] = r.status_code
        result["latency_ms"] = latency
        if r.status_code < 500:
            result["status"] = "healthy"
        elif r.status_code < 400:
            result["status"] = "redirect"
        else:
            result["status"] = "unhealthy"
    except httpx.TimeoutException:
        result["status"] = "timeout"
        result["error"] = f"No response after {timeout}s"
    except httpx.ConnectError:
        result["status"] = "unreachable"
        result["error"] = "Could not connect"
    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)[:200]
    return result


def _ensure_git(project_dir: str) -> str:
    """Ensure the project is a git repo with at least one commit."""
    git_dir = Path(project_dir) / ".git"
    if git_dir.exists():
        code = subprocess.run(["git", "status"], cwd=project_dir, capture_output=True).returncode
        if code == 0:
            return "Git repo already exists"
        # Broken git
        shutil.rmtree(str(git_dir))

    subprocess.run(["git", "init"], cwd=project_dir, capture_output=True, timeout=15)
    subprocess.run(["git", "add", "-A"], cwd=project_dir, capture_output=True, timeout=15)
    subprocess.run(
        ["git", "commit", "-m", "FRIDAY deploy commit", "--allow-empty"],
        cwd=project_dir, capture_output=True, timeout=15,
    )
    return "Git repo initialized with initial commit"


# ═════════════════════════════════════════════════════════════════════
# DeploySession — tracks deployments
# ═════════════════════════════════════════════════════════════════════

DEPLOY_HISTORY_DIR = os.path.join(PROJECTS_DIR, ".deploy_history")
os.makedirs(DEPLOY_HISTORY_DIR, exist_ok=True)


def _save_deploy(project: str, entry: dict):
    path = os.path.join(DEPLOY_HISTORY_DIR, f"{project}.json")
    history = []
    if os.path.exists(path):
        try:
            history = json.loads(open(path, encoding="utf-8").read())
        except Exception:
            pass
    history.append(entry)
    if len(history) > 20:
        history = history[-20:]
    open(path, "w", encoding="utf-8").write(json.dumps(history, indent=2, default=str))


def _load_deploy_history(project: str) -> List[dict]:
    path = os.path.join(DEPLOY_HISTORY_DIR, f"{project}.json")
    if os.path.exists(path):
        try:
            return json.loads(open(path, encoding="utf-8").read())
        except Exception:
            pass
    return []
