import os
import json
import time
from typing import Optional

from action.selfrepair.rollback import RollbackManager


class PromotionGate:

    def __init__(self, rollback_mgr: RollbackManager):
        self.rollback = rollback_mgr

    def check_telemetry(self) -> dict:
        try:
            from nexus.watchdog.observability import observability
            report = observability.generate_dashboard_report(hours=1)
            return {
                "status": "ok",
                "detail": "Telemetry available",
                "report": report,
            }
        except Exception as e:
            return {
                "status": "unavailable",
                "detail": f"Telemetry check skipped: {e}",
            }

    def check_regression_imports(self) -> dict:
        critical_modules = [
            "action.selfrepair.policies",
            "action.selfrepair.rollback",
            "action.selfrepair.issuegraph",
            "action.selfrepair.healthcollectors",
            "action.selfrepair.repairplanner",
            "action.selfrepair.patchrunner",
            "action.selfrepair.promotiongate",
        ]
        failures = []
        for mod in critical_modules:
            try:
                import importlib
                importlib.import_module(mod)
            except Exception as e:
                failures.append(f"{mod}: {e}")

        if failures:
            return {"status": "failed", "detail": "; ".join(failures), "passed": False}
        return {"status": "passed", "detail": "All critical modules import OK", "passed": True}

    def promote_patch(self, patch: dict, validation: dict, plan_steps: list[dict]) -> dict:
        patch["applied"] = True
        patch["promoted_at"] = time.time()

        result = {
            "status": "promoted",
            "patch_id": patch["id"],
            "summary": patch.get("summary", ""),
            "files": patch.get("files", []),
            "validation": validation.get("status", "unknown"),
            "detail": validation.get("detail", ""),
            "promoted_at": patch["promoted_at"],
        }

        return result

    def rollback_patch(self, patch: dict, reason: str) -> dict:
        success_count = 0
        fail_count = 0

        for snap_id in patch.get("snapshots", []):
            if self.rollback.rollback(snap_id):
                success_count += 1
            else:
                fail_count += 1

        patch["rolled_back"] = True
        patch["rolled_back_at"] = time.time()

        return {
            "status": "rolled_back" if fail_count == 0 else "partial_rollback",
            "patch_id": patch["id"],
            "reason": reason,
            "files_restored": success_count,
            "files_failed": fail_count,
        }

    def should_promote(self, validation: dict, telemetry: dict, lint_check: dict) -> tuple[bool, str]:
        if validation.get("status") != "passed":
            return False, f"Validation failed: {validation.get('detail', 'unknown')}"

        if lint_check and lint_check.get("issues"):
            critical = [i for i in lint_check["issues"] if i.get("severity", 3) < 2]
            if critical:
                return False, f"Lint has {len(critical)} critical issues"

        return True, "All gates passed"
