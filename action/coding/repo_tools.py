import os, re, subprocess, time, json, logging
from pathlib import Path
from typing import Optional, List
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Coding.RepoTools")

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/projects"))
os.makedirs(PROJECTS_DIR, exist_ok=True)

@tool
def read_file(file_path: str, project: str = "") -> str:
    """Read a file from the project directory. Returns content or error."""
    path = _resolve(path=file_path, project=project)
    if not path.exists():
        return f"ERROR: File not found: {path}"
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()
        numbered = "\n".join(f"{i+1:4d} | {l}" for i, l in enumerate(lines))
        return f"File: {path} ({len(lines)} lines, {len(content)} chars)\n{numbered}"
    except Exception as e:
        return f"ERROR: {e}"

@tool
def write_file(file_path: str, content: str, project: str = "") -> str:
    """Write content to a file inside project directory. Creates parent dirs."""
    path = _resolve(path=file_path, project=project)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        size = path.stat().st_size
        return f"OK: {path} ({len(content)} chars, {size} bytes)"
    except Exception as e:
        return f"ERROR: {e}"

@tool
def list_files(project: str = "", subdir: str = "") -> str:
    """List all files in the project directory recursively."""
    base = Path(PROJECTS_DIR) if not project else Path(PROJECTS_DIR) / project
    if subdir:
        base = base / subdir
    if not base.exists():
        return f"ERROR: Directory not found: {base}"
    lines = []
    for p in sorted(base.rglob("*")):
        if p.is_file():
            rel = p.relative_to(Path(PROJECTS_DIR) if not project else Path(PROJECTS_DIR) / project)
            lines.append(f"  {rel} ({p.stat().st_size} bytes)")
    return f"Files in {base}:\n" + "\n".join(lines) if lines else f"Empty directory: {base}"

@tool
def search_code(pattern: str, project: str = "", file_pattern: str = "") -> str:
    """Search for a regex pattern across files in the project. Returns file:line matches."""
    base = Path(PROJECTS_DIR) if not project else Path(PROJECTS_DIR) / project
    if not base.exists():
        return f"ERROR: Project not found: {base}"
    results = []
    for p in base.rglob("*"):
        if p.is_file() and p.suffix in {".py",".js",".ts",".jsx",".tsx",".html",".css",".json",".md",".txt",".yaml",".yml",".toml",".cfg",".ini",".env"}:
            if file_pattern and file_pattern not in p.name:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
                for i, line in enumerate(text.splitlines(), 1):
                    if re.search(pattern, line, re.IGNORECASE):
                        rel = p.relative_to(base)
                        results.append(f"{rel}:{i} {line.strip()[:120]}")
            except Exception:
                pass
        if len(results) > 200:
            results.append("... (truncated at 200 matches)")
            break
    if not results:
        return f"No matches for '{pattern}' in {base}"
    return f"Matches for '{pattern}' ({len(results)}):\n" + "\n".join(results[:200])

@tool
def run_tests(project: str = "", command: str = "pytest", timeout: int = 60) -> str:
    """Run tests in the project directory. Returns stdout+stderr."""
    base = Path(PROJECTS_DIR) / project if project else Path(PROJECTS_DIR)
    if not base.exists():
        return f"ERROR: Project not found: {base}"
    try:
        result = subprocess.run(
            command.split(),
            cwd=str(base),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = result.stdout[:5000] if result.stdout else ""
        err = result.stderr[:2000] if result.stderr else ""
        code = result.returncode
        return f"Exit code: {code}\n=== STDOUT ===\n{out}\n=== STDERR ===\n{err}"
    except subprocess.TimeoutExpired:
        return f"ERROR: Test command timed out after {timeout}s"
    except FileNotFoundError:
        return f"ERROR: Command not found: {command}"
    except Exception as e:
        return f"ERROR: {e}"

@tool
def start_dev_server(project: str = "", command: str = "", port: int = 8080, timeout: int = 15) -> str:
    """Start a dev server in the background and verify it's up on the given port."""
    base = Path(PROJECTS_DIR) / project if project else Path(PROJECTS_DIR)
    if not base.exists():
        return f"ERROR: Project not found: {base}"
    if not command:
        guessed = _guess_dev_command(base)
        if not guessed:
            return "ERROR: No dev command given and couldn't guess one"
        command = guessed
    try:
        proc = subprocess.Popen(
            command.split(),
            cwd=str(base),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        import socket
        for _ in range(timeout):
            time.sleep(1)
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            result = sock.connect_ex(("127.0.0.1", port))
            sock.close()
            if result == 0:
                return f"OK: Server running on http://127.0.0.1:{port} (PID {proc.pid})"
        proc.terminate()
        return f"ERROR: Server didn't start on port {port} within {timeout}s"
    except Exception as e:
        return f"ERROR: {e}"

def _resolve(path: str, project: str = "") -> Path:
    if project:
        return Path(PROJECTS_DIR) / project / path
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(PROJECTS_DIR) / path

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


REPO_TOOLS = [
    read_file, write_file, list_files, search_code,
    run_tests, start_dev_server,
]
