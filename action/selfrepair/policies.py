import os
import json

SELFREPAIR_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "nexus", "dynamic_config.json")

REPAIR_MODES = {
    "safe": "scan + report only, no auto-fix",
    "repair": "auto-fix low-risk issues (T0), reviewable patch",
    "advanced": "multi-file repair (T0-T2) with test gates and rollback",
    "unsealed_lab": "code mutation allowed except sealed/core modules",
}

ISSUE_TIERS = {
    "syntax_error": 0,
    "import_error": 0,
    "config_error": 0,
    "missing_dependency": 0,
    "failing_test": 1,
    "timeout_error": 1,
    "dead_code": 1,
    "type_error": 1,
    "lint_error": 1,
    "hallucinated_tool_call": 2,
    "window_matcher_failure": 2,
    "sandbox_policy_violation": 3,
    "alignment_drift": 3,
    "guardrail_bypass": 3,
    "core_corruption": 3,
}

_CORE_MODULES = {
    "nexus/alignment",
    "nexus/safety/guardrails",
    "nexus/entry/launcher",
    "nexus/constants",
    "action/registry/action_bridge",
    "action/registry/tool_registry",
    "memory/self_improve/safety_integrity",
    "memory/self_improve/code_mutator",
    "action/selfrepair",
}

_SEALED_PATTERNS = ["safety", "guardrail", "alignment", "credentials", "secret", "auth", "encryption", "boot", "launcher"]


class RepairPolicy:

    def __init__(self, mode: str = "safe"):
        self.mode = mode
        self._load_config()

    def _load_config(self):
        try:
            if os.path.isfile(SELFREPAIR_CONFIG_PATH):
                with open(SELFREPAIR_CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                overrides = cfg.get("overrides", {})
                override_mode = overrides.get("selfrepair_mode", None)
                if override_mode and override_mode in REPAIR_MODES:
                    self.mode = override_mode
        except Exception:
            pass

    def set_mode(self, mode: str):
        if mode in REPAIR_MODES:
            self.mode = mode
            return True
        return False

    def is_mode(self, *modes):
        return self.mode in modes

    def policy_allows(self, issue_type: str, target_file: str = "") -> bool:
        tier = ISSUE_TIERS.get(issue_type, 3)

        if self.mode == "safe":
            return False

        if self.mode == "repair":
            if tier >= 1:
                return False
            if target_file and self._is_core(target_file):
                return False
            return True

        if self.mode == "advanced":
            if tier >= 3:
                return False
            if target_file and self._is_core(target_file):
                return False
            return True

        if self.mode == "unsealed_lab":
            if target_file and self._is_sealed(target_file):
                return False
            return True

        return False

    def _is_core(self, filepath: str):
        rel = filepath.replace("\\", "/")
        for core in _CORE_MODULES:
            if core in rel:
                return True
        return False

    def _is_sealed(self, filepath: str):
        rel = filepath.replace("\\", "/")
        for pat in _SEALED_PATTERNS:
            if pat in rel:
                return True
        return False

    def get_max_tier(self):
        mode_tier_map = {
            "safe": -1,
            "repair": 0,
            "advanced": 2,
            "unsealed_lab": 3,
        }
        return mode_tier_map.get(self.mode, -1)

    def describe(self) -> str:
        return REPAIR_MODES.get(self.mode, "unknown")

    def requires_approval(self, issue_type: str) -> bool:
        tier = ISSUE_TIERS.get(issue_type, 3)
        return tier >= 1
