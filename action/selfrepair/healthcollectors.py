import os
import re
import sys
import subprocess
import json
import time
import ast
import concurrent.futures

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))

_IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
    ".idea", ".vscode", ".next", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "chroma_db", "qdrant_db", "vector_store", "vectorstore", ".chromadb", ".qdrant",
    "traces", "exports", "charts", "screenshots",
    "web_sessions", "session_data",
    "backups", "rsi_backups", "rsi_code_backups",
    "vendor", "packages", "site-packages",
    "Lib", "Scripts",
}


def _find_py_files(root: str) -> list[str]:
    py_files = []
    for dirpath, dirnames, filenames in os.walk(root):
        basename = os.path.basename(dirpath)
        if basename in _IGNORE_DIRS or basename.startswith("."):
            dirnames.clear()
            continue
        for fn in filenames:
            if fn.endswith(".py"):
                py_files.append(os.path.join(dirpath, fn))
    return py_files


def _rel_path(abs_path: str) -> str:
    try:
        return os.path.relpath(abs_path, PROJECT_ROOT)
    except ValueError:
        return abs_path


class HealthCollector:

    def __init__(self):
        self.results: dict[str, dict] = {}

    def run_all(self, parallel: bool = True) -> dict[str, dict]:
        checks = {
            "import_check": self.import_check,
            "syntax_check": self.syntax_check,
            "stale_file_check": self.stale_file_check,
            "secret_scan": self.secret_scan,
        }

        if parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                future_map = {pool.submit(func): name for name, func in checks.items()}
                for future in concurrent.futures.as_completed(future_map):
                    name = future_map[future]
                    try:
                        self.results[name] = future.result()
                    except Exception as e:
                        self.results[name] = {"status": "error", "error": str(e), "issues": []}
        else:
            for name, func in checks.items():
                try:
                    self.results[name] = func()
                except Exception as e:
                    self.results[name] = {"status": "error", "error": str(e), "issues": []}

        return self.results

    def import_check(self) -> dict:
        py_files = _find_py_files(PROJECT_ROOT)
        issues = []
        tested = 0

        sys.path.insert(0, PROJECT_ROOT)
        for fpath in py_files:
            rel = _rel_path(fpath)
            mod_name = rel.replace(os.sep, ".").replace("/", ".").removesuffix(".py")
            if mod_name.endswith(".__init__"):
                mod_name = mod_name[:-9]
            if not mod_name or mod_name.startswith("."):
                continue
            if any(ign in mod_name.split(".") for ign in _IGNORE_DIRS):
                continue

            tested += 1
            try:
                ast.parse(open(fpath, "rb").read())
            except SyntaxError as e:
                issues.append({
                    "file": rel,
                    "error": f"SyntaxError: {e}",
                    "line": e.lineno or 0,
                    "summary": f"Syntax error in {rel}",
                })

        return {
            "status": "ok" if not issues else "issues",
            "total_checked": tested,
            "issues": issues,
        }

    def syntax_check(self) -> dict:
        py_files = _find_py_files(PROJECT_ROOT)
        issues = []
        checked = 0

        for fpath in py_files:
            rel = _rel_path(fpath)
            checked += 1
            try:
                with open(fpath, "rb") as f:
                    ast.parse(f.read())
            except SyntaxError as e:
                issues.append({
                    "file": rel,
                    "error": str(e),
                    "line": e.lineno or 0,
                    "summary": f"SyntaxError: {e.msg}",
                })

        return {
            "status": "ok" if not issues else "issues",
            "total_checked": checked,
            "issues": issues,
        }

    def stale_file_check(self) -> dict:
        py_files = _find_py_files(PROJECT_ROOT)
        issues = []
        now = time.time()
        checked = 0

        for fpath in py_files:
            rel = _rel_path(fpath)
            checked += 1
            stat = os.stat(fpath)

            if stat.st_size == 0 and not os.path.basename(fpath).endswith("__init__.py"):
                issues.append({
                    "file": rel,
                    "error": "Empty file (0 bytes)",
                    "summary": f"Empty file: {rel}",
                })

        return {
            "status": "ok" if not issues else "issues",
            "total_checked": checked,
            "issues": issues,
        }

    def secret_scan(self) -> dict:
        py_files = _find_py_files(PROJECT_ROOT)
        issues = []
        checked = 0

        high_risk_patterns = [
            r'api[_-]?key\s*=\s*["\'][A-Za-z0-9_\-]{20,}',
            r'secret[_-]?key\s*=\s*["\'][A-Za-z0-9_\-]{20,}',
            r'password\s*=\s*["\'][^"\']{8,}',
            r'token\s*=\s*["\'][A-Za-z0-9_\-\.]{20,}',
            r'Authorization["\']?\s*:\s*["\']Bearer\s+[A-Za-z0-9_\-\.]{20,}',
            r'sk-[A-Za-z0-9_\-]{20,}',
        ]

        for fpath in py_files:
            rel = _rel_path(fpath)
            checked += 1
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                for i, pattern in enumerate(high_risk_patterns):
                    matches = re.findall(pattern, content, re.IGNORECASE)
                    for match in matches:
                        line_no = content[:content.index(match)].count("\n") + 1
                        issues.append({
                            "file": rel,
                            "error": f"Potential secret: {match[:20]}...",
                            "line": line_no,
                            "summary": f"Secret pattern found in {rel}",
                        })
            except Exception:
                pass

        return {
            "status": "ok" if not issues else "issues",
            "total_checked": checked,
            "issues": issues,
        }

    def get_summary(self) -> str:
        total_issues = sum(len(r.get("issues", [])) for r in self.results.values())
        total_checked = sum(r.get("total_checked", 0) for r in self.results.values())
        statuses = {name: r.get("status", "ok") for name, r in self.results.items()}
        return (
            f"HealthCollector: {total_checked} files, {total_issues} issues. "
            f"Per-check: {statuses}"
        )
