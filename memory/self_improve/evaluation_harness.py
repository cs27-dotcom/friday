"""
EvaluationHarness — Regression test + benchmark runner.
Validates patches before promotion.
"""
import os
import sys
import json
import time
import logging
import subprocess
import threading
from typing import Dict, List, Optional

logger = logging.getLogger("FRIDAY.RSI.Evaluator")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEST_PATHS = [
    "memory/tests/test_semantic_cache.py",
    "memory/tests/test_timem.py",
    "perception/tests/test_speculative.py",
    "perception/tests/test_screen_analyzer.py",
]


class EvaluationHarness:
    def __init__(self):
        self._lock = threading.Lock()

    def evaluate(self, suggestion: Dict) -> Dict:
        result = {
            "passed": True,
            "tests_run": 0,
            "tests_passed": 0,
            "tests_failed": 0,
            "details": [],
            "timestamp": time.time(),
        }

        for test_path in TEST_PATHS:
            if not os.path.exists(os.path.join(PROJECT_ROOT, test_path)):
                continue
            test_result = self._run_test(test_path)
            result["tests_run"] += 1
            if test_result["success"]:
                result["tests_passed"] += 1
            else:
                result["tests_failed"] += 1

            result["details"].append({
                "test": test_path,
                "passed": test_result["success"],
                "output": test_result["output"][:300],
            })

        if result["tests_failed"] > result["tests_run"] * 0.3:
            result["passed"] = False
            logger.warning("EvaluationHarness: patch FAILED (%d/%d tests)", result["tests_passed"], result["tests_run"])
        else:
            logger.info("EvaluationHarness: patch PASSED (%d/%d tests)", result["tests_passed"], result["tests_run"])

        return result

    def _run_test(self, test_path: str) -> Dict:
        venv_python = os.path.join(PROJECT_ROOT, "venv", "Scripts", "python.exe")
        if not os.path.exists(venv_python):
            venv_python = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
        if not os.path.exists(venv_python):
            venv_python = "python"

        try:
            proc = subprocess.run(
                [venv_python, "-m", "unittest", test_path.replace("/", ".").replace(".py", "")],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            success = proc.returncode == 0
            return {"success": success, "output": proc.stdout[-500:] if not success else "OK"}
        except subprocess.TimeoutExpired:
            return {"success": False, "output": "TIMEOUT"}
        except Exception as e:
            return {"success": False, "output": str(e)}

    def run_quick_health(self) -> Dict:
        checks = []
        critical_paths = [
            "memory/semantic_cache.py",
            "action/registry/action_bridge.py",
            "nexus/constants.py",
        ]
        for p in critical_paths:
            full = os.path.join(PROJECT_ROOT, p)
            checks.append({
                "path": p,
                "exists": os.path.exists(full),
                "size": os.path.getsize(full) if os.path.exists(full) else 0,
            })
        return {"checks": checks, "all_ok": all(c["exists"] for c in checks)}
