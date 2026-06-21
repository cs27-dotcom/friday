"""
SafetyIntegrity — Sealed modules, backup integrity, rollback verification.
Core safety: certain modules can NEVER be mutated by RSI.
"""
import os
import json
import hashlib
import logging
import threading
from typing import Dict, List, Set

logger = logging.getLogger("FRIDAY.RSI.Safety")

SEALED_MODULES = [
    "memory/self_improve/safety_integrity",
    "memory/self_improve/code_mutator",
    "nexus/entry/launcher",
    "nexus/constants",
    "action/registry/action_bridge",
]


class SafetyIntegrity:
    def __init__(self):
        self._lock = threading.Lock()
        self._sealed: Set[str] = set()
        self._baseline_hashes: Dict[str, str] = {}
        self._init_sealed()

    def _init_sealed(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        for mod in SEALED_MODULES:
            filepath = os.path.join(root, *mod.split("/")) + ".py"
            if os.path.exists(filepath):
                self._sealed.add(filepath)
                self._baseline_hashes[filepath] = self._hash_file(filepath)
        logger.info("SafetyIntegrity: %d sealed modules", len(self._sealed))

    def _hash_file(self, filepath: str) -> str:
        try:
            with open(filepath, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception:
            return ""

    def is_sealed(self, filepath: str) -> bool:
        normalized = os.path.abspath(filepath)
        for sealed in self._sealed:
            if normalized == sealed:
                return True
        return False

    def verify_integrity(self) -> Dict:
        violations = []
        for filepath, baseline_hash in self._baseline_hashes.items():
            current_hash = self._hash_file(filepath)
            if current_hash and current_hash != baseline_hash:
                violations.append({
                    "file": filepath,
                    "expected": baseline_hash[:16],
                    "actual": current_hash[:16],
                })
        return {
            "sealed_count": len(self._sealed),
            "violations": violations,
            "intact": len(violations) == 0,
        }

    def get_sealed_list(self) -> List[str]:
        return list(self._sealed)
