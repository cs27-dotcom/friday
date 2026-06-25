"""
FRIDAY Phase 6 — Self-Healing Code Engine (Reflexion Pattern)
Write → Test → Reflect → Fix → Commit

Features:
- Writes code to file
- Runs pytest automatically
- Parses errors with AST
- Reflects in natural language (Reflexion framework)
- Up to 5 self-fix iterations
- Commits successful code with git
"""

import ast
import os
import re
import subprocess
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("FRIDAY.SelfHeal")

# ─── Verbal Memory (Reflexion) ────────────────────────────────────────────────

@dataclass
class ReflexionMemory:
    """Stores verbal reflections across fix iterations."""
    reflections: list[str] = field(default_factory=list)
    max_size: int = 5

    def add(self, reflection: str):
        self.reflections.append(reflection)
        if len(self.reflections) > self.max_size:
            self.reflections.pop(0)

    def context_prompt(self) -> str:
        if not self.reflections:
            return ""
        memories = "\n".join([f"  - {r}" for r in self.reflections])
        return f"\nPrevious fix attempts (learn from these mistakes):\n{memories}\n"


# ─── AST Safety Check ─────────────────────────────────────────────────────────

BLOCKED_PATTERNS = [
    "import os", "import subprocess", "import sys", "__import__",
    "exec(", "eval(", "shutil.rm", "os.remove", "os.unlink",
    "open('/etc", "open('C:\\Windows",
]

def ast_safety_check(code: str) -> tuple[bool, str]:
    """
    Parse code with AST and check for dangerous patterns.
    Returns (is_safe, reason).
    """
    # Syntax check
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"

    # Pattern check
    for pattern in BLOCKED_PATTERNS:
        if pattern in code:
            return False, f"Blocked pattern found: '{pattern}'"

    return True, "OK"


# ─── Test Runner ──────────────────────────────────────────────────────────────

@dataclass
class TestResult:
    passed: bool
    total: int
    pass_count: int
    fail_count: int
    output: str
    failures: list[str]
    duration: float = 0.0


def run_tests(test_command: str, cwd: str = ".", timeout: int = 60) -> TestResult:
    """Run pytest and return structured results."""
    start = time.time()
    try:
        result = subprocess.run(
            test_command.split(),
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env={**os.environ, "PYTHONUTF8": "1"}
        )
        output = result.stdout + result.stderr
        duration = time.time() - start

        # Parse counts from pytest output
        total, passed, failed = 0, 0, 0
        m = re.search(r"(\d+) passed", output)
        if m: passed = int(m.group(1))
        m = re.search(r"(\d+) failed", output)
        if m: failed = int(m.group(1))
        total = passed + failed

        # Extract specific failure messages
        failures = _parse_failures(output)

        return TestResult(
            passed=result.returncode == 0,
            total=total, pass_count=passed, fail_count=failed,
            output=output[:3000], failures=failures,
            duration=duration
        )

    except subprocess.TimeoutExpired:
        return TestResult(False, 0, 0, 0, "TIMEOUT", ["Tests timed out"], time.time() - start)
    except Exception as e:
        return TestResult(False, 0, 0, 0, str(e), [str(e)], time.time() - start)


def _parse_failures(output: str) -> list[str]:
    """Extract top failure messages from pytest output."""
    failures = []
    lines = output.splitlines()
    capture = False

    for i, line in enumerate(lines):
        if "FAILED" in line or "AssertionError" in line or "Error" in line:
            # Grab surrounding context
            start = max(0, i - 1)
            end   = min(len(lines), i + 6)
            block = "\n".join(lines[start:end])
            if block not in failures:
                failures.append(block)
        if len(failures) >= 5:
            break

    return failures


# ─── Code Generator via Ollama ────────────────────────────────────────────────

def _ollama_generate(prompt: str, model: str = "llama3.1:8b") -> str:
    """Call Ollama API directly."""
    import httpx
    try:
        r = httpx.post(
            "http://localhost:11434/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False
            },
            timeout=120
        )
        return r.json()["message"]["content"].strip()
    except Exception as e:
        logger.error(f"Ollama call failed: {e}")
        return ""


def _extract_code(text: str, language: str = "python") -> str:
    """Extract code from LLM response markdown blocks."""
    # Try ```python ... ```
    m = re.search(rf"```{language}\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Try ``` ... ```
    m = re.search(r"```\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


# ─── Self-Healing Engine ──────────────────────────────────────────────────────

@dataclass
class HealResult:
    success: bool
    iterations: int
    final_code: str
    test_result: Optional[TestResult]
    reflections: list[str]
    committed: bool = False
    commit_sha: str = ""


def self_healing_code_loop(
    task: str,
    target_file: str,
    test_file: Optional[str] = None,
    repo_root: str = ".",
    max_iterations: int = 5,
    model: str = None,
    auto_commit: bool = False,
) -> HealResult:
    """
    Main self-healing loop:
    1. Generate initial code for task
    2. Run tests
    3. If fail → Reflect → Fix → Repeat
    4. If success → Optionally commit

    Args:
        task:          What to implement (natural language)
        target_file:   Where to write the code (e.g., "mymodule.py")
        test_file:     Test file path (auto-detected if None)
        repo_root:     Root directory of the project
        max_iterations: Max fix attempts
        model:         Ollama model name (auto-detected if None)
        auto_commit:   Git commit on success

    Returns:
        HealResult with final code and stats
    """
    # Auto-detect model
    if not model:
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=2)
            installed = [m["name"] for m in r.json().get("models", [])]
            for c in ["llama3.1:8b", "qwen3:latest", "qwen3.5:2b"]:
                if c in installed:
                    model = c
                    break
        except Exception:
            pass
        model = model or "qwen3.5:2b"

    logger.info(f"SelfHeal START | model={model} | task={task[:60]}")
    memory   = ReflexionMemory()
    repo_path = Path(repo_root)
    target   = repo_path / target_file

    # Auto-detect test command
    if test_file:
        test_cmd = f"python -m pytest {test_file} -x --tb=short -q"
    else:
        # Try to find tests directory
        test_dirs = ["tests", "test", "."]
        test_cmd  = f"python -m pytest {repo_root} -x --tb=short -q"

    code = ""
    test_result = None

    for iteration in range(1, max_iterations + 1):
        logger.info(f"SelfHeal Iteration {iteration}/{max_iterations}")

        # ── Step 1: Generate / Fix Code ───────────────────────────────────────
        if iteration == 1:
            prompt = f"""You are an expert Python developer.
Write clean, production-ready Python code for this task:

TASK: {task}
OUTPUT FILE: {target_file}

Rules:
- Complete working implementation only
- Include proper imports
- Handle edge cases and errors
- Write clear docstrings

{memory.context_prompt()}
Return ONLY the Python code in a ```python ... ``` block:"""
        else:
            prompt = f"""You are fixing Python code that failed tests.

TASK: {task}
FILE: {target_file}

CURRENT CODE:
```python
{code}
```

TEST FAILURES:
```
{chr(10).join(test_result.failures[:5])}
```

FULL TEST OUTPUT (last 50 lines):
```
{test_result.output[-2000:]}
```

{memory.context_prompt()}
Analyze the failures carefully. Fix the code.
Return ONLY the corrected Python code in a ```python ... ``` block:"""

        raw_response = _ollama_generate(prompt, model)
        new_code     = _extract_code(raw_response)

        if not new_code:
            logger.warning(f"Empty code generated on iteration {iteration}")
            memory.add(f"Iteration {iteration}: LLM returned empty response")
            continue

        # ── Step 2: Safety Check ──────────────────────────────────────────────
        is_safe, reason = ast_safety_check(new_code)
        if not is_safe:
            logger.warning(f"Safety check failed: {reason}")
            memory.add(f"Iteration {iteration}: Code blocked by safety check — {reason}")
            continue

        # ── Step 3: Write to File ─────────────────────────────────────────────
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new_code, encoding="utf-8")
        code = new_code
        logger.info(f"Code written: {target_file} ({len(new_code)} chars)")

        # ── Step 4: Run Tests ─────────────────────────────────────────────────
        test_result = run_tests(test_cmd, cwd=repo_root)
        logger.info(
            f"Tests: {test_result.pass_count} passed, "
            f"{test_result.fail_count} failed | {test_result.duration:.1f}s"
        )

        if test_result.passed:
            logger.info(f"✅ SelfHeal SUCCESS on iteration {iteration}")

            # ── Step 5: Git Commit (optional) ─────────────────────────────────
            committed = False
            commit_sha = ""
            if auto_commit:
                committed, commit_sha = _git_commit(
                    repo_root,
                    target_file,
                    f"feat: {task[:60]} [FRIDAY self-healed, {iteration} iter]"
                )

            return HealResult(
                success=True,
                iterations=iteration,
                final_code=code,
                test_result=test_result,
                reflections=memory.reflections,
                committed=committed,
                commit_sha=commit_sha
            )

        # ── Step 6: Reflexion — Verbal Self-Reflection ────────────────────────
        reflect_prompt = f"""You are debugging code. Reflect on what went wrong.

Task: {task}
Iteration: {iteration}
Test result: {test_result.pass_count} passed, {test_result.fail_count} failed

Key failures:
{chr(10).join(test_result.failures[:3])}

Write 2-3 specific, actionable insights about:
- WHY did the tests fail?
- WHAT specific change will fix it?
Be concrete. 2 sentences max."""

        reflection = _ollama_generate(reflect_prompt, model)
        if reflection:
            memory.add(f"Iter {iteration}: {reflection[:200]}")
            logger.info(f"Reflexion: {reflection[:100]}")

    # Max iterations reached without success
    logger.warning(f"SelfHeal FAILED after {max_iterations} iterations")
    return HealResult(
        success=False,
        iterations=max_iterations,
        final_code=code,
        test_result=test_result,
        reflections=memory.reflections,
    )


def _git_commit(repo_root: str, file_path: str, message: str) -> tuple[bool, str]:
    """Git add + commit a specific file."""
    try:
        subprocess.run(["git", "add", file_path], cwd=repo_root, check=True, capture_output=True)
        result = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=repo_root, capture_output=True, text=True
        )
        if result.returncode == 0:
            sha = result.stdout.strip().split("]")[0].split("[")[-1].split()[-1] if result.stdout.strip() else ""
            if not sha:
                try:
                    sha_result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True)
                    sha = sha_result.stdout.strip()
                except Exception:
                    sha = ""
            logger.info(f"Git committed: {sha}")
            return True, sha
    except Exception as e:
        logger.error(f"Git commit failed: {e}")
    return False, ""


# ─── Repo Map (Aider-style AST skeleton) ─────────────────────────────────────

def build_repo_map(repo_root: str, max_tokens: int = 2000) -> str:
    """
    Build Aider-style repo map: compact skeleton of entire Python codebase.
    Uses Python's stdlib ast module — no extra dependencies.
    
    Returns a token-efficient summary of all classes and functions.
    """
    root = Path(repo_root)
    sections = []
    total_chars = 0
    char_budget = max_tokens * 4  # rough: 4 chars per token

    for py_file in sorted(root.rglob("*.py")):
        # Skip common noise directories
        parts = py_file.parts
        if any(p in parts for p in ["venv", ".venv", "__pycache__", ".git", "node_modules"]):
            continue

        try:
            source = py_file.read_text(encoding="utf-8", errors="ignore")
            tree   = ast.parse(source)
        except Exception:
            continue

        lines    = source.splitlines()
        rel_path = py_file.relative_to(root)
        symbols  = []
        class_stack = []

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                symbols.append(f"  class {node.name}:")
                class_stack.append(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Get args (simplified)
                args = [a.arg for a in node.args.args[:4]]
                args_str = ", ".join(args)
                prefix = "  " if class_stack else "  "
                async_prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
                symbols.append(f"{prefix}{async_prefix}def {node.name}({args_str})")

        if symbols:
            section = f"\n{rel_path}:\n" + "\n".join(symbols[:15])
            total_chars += len(section)
            if total_chars > char_budget:
                sections.append(f"\n{rel_path}: [... large file ...]")
            else:
                sections.append(section)

    header = f"# FRIDAY Repo Map — {len(sections)} files\n"
    return header + "".join(sections)


# ─── Convenience Tool Function ────────────────────────────────────────────────

def friday_code_task(
    task: str,
    output_file: str = "friday_output.py",
    repo_root: str = ".",
    test_command: Optional[str] = None,
    max_attempts: int = 3,
) -> str:
    """
    High-level interface for FRIDAY to write + self-heal code.
    Called by the autonomous_code tool in action_bridge.
    
    Returns a summary string for the user.
    """
    result = self_healing_code_loop(
        task=task,
        target_file=output_file,
        test_file=None,
        repo_root=repo_root,
        max_iterations=max_attempts,
        auto_commit=False,
    )

    status_icon = "✅" if result.success else "⚠️"
    lines = [
        f"{status_icon} Code Task: {task[:60]}",
        f"   Iterations: {result.iterations}/{max_attempts}",
        f"   File: {output_file}",
    ]

    if result.test_result:
        tr = result.test_result
        lines.append(f"   Tests: {tr.pass_count} passed, {tr.fail_count} failed ({tr.duration:.1f}s)")

    if result.success:
        lines.append(f"   Code written successfully!")
        lines.append(f"\n```python\n{result.final_code[:500]}...\n```" if len(result.final_code) > 500
                     else f"\n```python\n{result.final_code}\n```")
    else:
        lines.append("   Could not fix all tests. Showing best attempt:")
        if result.reflections:
            lines.append(f"   Last reflection: {result.reflections[-1][:150]}")

    return "\n".join(lines)
