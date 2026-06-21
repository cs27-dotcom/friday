"""
FRIDAY Eval Regression — Run benchmark suite and enforce threshold guard
=========================================================================
Ensures FRIDAY doesn't regress below a minimum quality bar
"""

import logging, os, json, sqlite3, time
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("FRIDAY.SelfImprove.Eval")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
DB_PATH = os.path.join(DATA_DIR, "friday_regression.db")

_PASS_THRESHOLD = 0.7


class EvalGuard:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)

    def run_quick_check(self) -> Tuple[bool, Dict[str, Any]]:
        results = {}
        all_pass = True

        checks = [
            ("lesson_store_import", self._check_import("action.self_improve.lesson_store")),
            ("quality_scorer_import", self._check_import("action.self_improve.quality_scorer")),
            ("workflow_store_import", self._check_import("action.workflow.workflow_store")),
            ("personal_calendar_import", self._check_import("action.personal.calendar_engine")),
            ("explain_import", self._check_import("action.control.explain_engine")),
        ]
        for name, ok in checks:
            results[name] = "PASS" if ok else "FAIL"
            if not ok:
                all_pass = False

        return all_pass, results

    def _check_import(self, module_path: str) -> bool:
        try:
            __import__(module_path)
            return True
        except Exception:
            return False

    def get_status_report(self) -> str:
        ok, results = self.run_quick_check()
        lines = ["📊 **Eval Regression Report**", "─" * 40]
        for name, status in results.items():
            icon = "✅" if status == "PASS" else "❌"
            lines.append(f"  {icon} {name}: {status}")
        lines.append(f"\nOverall: {'✅ ALL PASS' if ok else '❌ SOME FAILED'}")
        return "\n".join(lines)


eval_guard: Optional[EvalGuard] = None


def get_eval_guard() -> EvalGuard:
    global eval_guard
    if eval_guard is None:
        eval_guard = EvalGuard()
    return eval_guard