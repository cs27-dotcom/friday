"""
Self-Improvement Engine — Recursive Self-Improvement + Meta-Cognition for FRIDAY.

Combines Method 2 (Observe → Diagnose → Mutate → Evaluate → Promote)
and Method 3 (Telemetry → Critic → Sandbox Patch → Config Swap).

Components:
  - PerformanceMonitor  — telemetry collection, threshold triggers
  - CriticAgent         — log analysis, root cause → improvement suggestions  
  - ConfigMutator       — Method 3: config-level safe mutations
  - CodeMutator         — Method 2: AST-level code mutations (guarded)
  - EvaluationHarness   — regression test + benchmark runner
  - ImprovementArchive  — DGM-style versioning + branching
  - SafetyIntegrity     — sealed modules, backup, rollback

Usage:
  from memory.self_improve import get_rsi_engine
  engine = get_rsi_engine()
  engine.auto_improve()  # Full Observe→Diagnose→Mutate→Evaluate→Promote cycle
"""
import os
import json
import logging
import threading
import time
from typing import Optional, Dict, List, Tuple

logger = logging.getLogger("FRIDAY.RSI")

class SelfImprovementEngine:
    def __init__(self, db_path: str = None):
        from .performance_monitor import PerformanceMonitor
        from .critic_agent import CriticAgent
        from .config_mutator import ConfigMutator
        from .code_mutator import CodeMutator
        from .evaluation_harness import EvaluationHarness
        from .improvement_archive import ImprovementArchive
        from .safety_integrity import SafetyIntegrity

        base = db_path or os.path.join(os.path.dirname(__file__), "..", "data")
        os.makedirs(base, exist_ok=True)

        self.monitor = PerformanceMonitor(db_path=os.path.join(base, "rsi_monitor.db"))
        self.critic = CriticAgent()
        self.config_mutator = ConfigMutator()
        self.code_mutator = CodeMutator()
        self.evaluator = EvaluationHarness()
        self.archive = ImprovementArchive(db_path=os.path.join(base, "rsi_archive.db"))
        self.safety = SafetyIntegrity()

        self._lock = threading.RLock()
        self._cycle_count = 0
        self._auto_enabled = True
        self._config_mutations_only = True

    def set_llm_callback(self, callback):
        self.critic.set_llm_callback(callback)
        self.config_mutator.set_llm_callback(callback)
        self.code_mutator.set_llm_callback(callback)

    @property
    def config_mutations_only(self) -> bool:
        return self._config_mutations_only

    @config_mutations_only.setter
    def config_mutations_only(self, value: bool):
        self._config_mutations_only = value
        logger.info("RSI: config_mutations_only = %s", value)

    def record_telemetry(
        self,
        latency_ms: float = 0,
        tool_name: str = "",
        success: bool = True,
        error: str = "",
        intent: str = "",
    ):
        self.monitor.record(latency_ms, tool_name, success, error, intent)

    def auto_improve(self) -> Dict:
        if not self._auto_enabled:
            return {"status": "disabled"}

        with self._lock:
            self._cycle_count += 1
            cycle = self._cycle_count

        thresholds_breached = self.monitor.check_thresholds()
        if not thresholds_breached:
            return {"status": "no_action", "cycle": cycle}

        logger.info("RSI cycle %d: thresholds breached: %s", cycle, thresholds_breached)

        diagnosis = self.critic.diagnose(thresholds_breached)
        if not diagnosis.get("root_cause"):
            return {"status": "no_diagnosis", "cycle": cycle}

        suggestions = self.critic.suggest_improvements(diagnosis)

        applied = []
        for suggestion in suggestions[:2]:
            if suggestion["type"] == "config" or self._config_mutations_only:
                result = self.config_mutator.apply(suggestion)
            else:
                result = self.code_mutator.apply(suggestion)
            if result.get("success"):
                eval_result = self.evaluator.evaluate(suggestion)
                if eval_result.get("passed", False):
                    self.archive.store(suggestion, result, eval_result)
                    applied.append({**suggestion, "patch_id": result.get("patch_id")})
                    logger.info("RSI: promoted improvement: %s", suggestion.get("summary", ""))
                else:
                    self._rollback(result.get("patch_id", ""))
                    logger.info("RSI: rolled back: %s", suggestion.get("summary", ""))
            else:
                logger.debug("RSI: suggestion apply failed: %s", result.get("error", ""))

        self.monitor.clear_history()

        return {
            "status": "completed",
            "cycle": cycle,
            "thresholds": thresholds_breached,
            "diagnosis": diagnosis.get("root_cause", ""),
            "applied": len(applied),
            "patches": applied,
        }

    def _rollback(self, patch_id: str):
        self.config_mutator.rollback(patch_id)
        self.code_mutator.rollback(patch_id)

    def get_status(self) -> Dict:
        return {
            "enabled": self._auto_enabled,
            "cycle": self._cycle_count,
            "thresholds": self.monitor.get_summary(),
            "archive_count": self.archive.count(),
            "config_mutations_only": self._config_mutations_only,
            "sealed_modules": list(self.safety._sealed),
        }

    def get_improvement_history(self, limit: int = 10) -> List[Dict]:
        return self.archive.list_recent(limit)

    def get_config_patches(self) -> List[Dict]:
        return self.config_mutator.list_patches()

    def force_analysis(self) -> Dict:
        return self.critic.full_analysis()

    def enable(self):
        self._auto_enabled = True

    def disable(self):
        self._auto_enabled = False


_engine_instance = None
_engine_lock = threading.Lock()


def get_rsi_engine(db_path: str = None) -> SelfImprovementEngine:
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                _engine_instance = SelfImprovementEngine(db_path=db_path)
    return _engine_instance


def reset_rsi_engine():
    global _engine_instance
    with _engine_lock:
        _engine_instance = None
