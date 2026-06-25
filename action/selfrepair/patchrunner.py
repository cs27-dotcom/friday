import os
import ast
import json
import time
import hashlib
import subprocess
import tempfile
from typing import Optional

from action.selfrepair.repairplanner import RepairPlan
from action.selfrepair.rollback import RollbackManager


class PatchRunner:

    def __init__(self, rollback_mgr: RollbackManager):
        self.rollback = rollback_mgr

    def generate_patch(self, plan: RepairPlan, issue: dict) -> dict:
        patch_id = f"patch_{int(time.time())}_{hashlib.md5(plan.plan_id.encode()).hexdigest()[:8]}"
        snapshots = []

        for fpath in plan.target_files:
            if os.path.isfile(fpath):
                snap_id = self.rollback.snapshot_before(fpath, issue.get("issue_id", ""))
                if snap_id:
                    snapshots.append(snap_id)

        return {
            "id": patch_id,
            "plan_id": plan.plan_id,
            "issue_type": plan.issue_type,
            "summary": plan.summary,
            "files": plan.target_files,
            "snapshots": snapshots,
            "steps": [s["action"] for s in plan.steps],
            "created_at": time.time(),
            "applied": False,
            "rolled_back": False,
        }

    def validate_patch(self, patch: dict, issue: dict) -> dict:
        failures = []

        for fpath in patch.get("files", []):
            if not os.path.isfile(fpath):
                failures.append(f"File not found: {fpath}")
                continue
            try:
                with open(fpath, "rb") as f:
                    ast.parse(f.read())
            except SyntaxError as e:
                failures.append(f"Syntax error after patch: {e}")
            except Exception as e:
                failures.append(f"Parse error: {e}")

        if failures:
            return {
                "status": "failed",
                "detail": "; ".join(failures),
                "passed": False,
            }

        return {
            "status": "passed",
            "detail": f"All {len(patch.get('files', []))} files parse OK",
            "passed": True,
        }

    def run_patch_steps(self, patch: dict, plan: RepairPlan) -> dict:
        results = []
        all_ok = True

        for step in plan.steps:
            action = step["action"]
            try:
                if action == "verify_parse":
                    result = self._verify_parse(step.get("file", ""))
                elif action == "verify_import":
                    result = self._verify_import(step.get("file", ""))
                else:
                    result = {"status": "skipped", "detail": f"Action '{action}' requires LLM"}

                if result.get("status") == "failed":
                    all_ok = False
                results.append({"step": action, "result": result})
            except Exception as e:
                all_ok = False
                results.append({"step": action, "result": {"status": "error", "detail": str(e)}})

        return {
            "status": "passed" if all_ok else "failed",
            "steps": results,
            "all_ok": all_ok,
        }

    def _verify_parse(self, filepath: str) -> dict:
        if not filepath or not os.path.isfile(filepath):
            return {"status": "skipped", "detail": "No file specified"}
        try:
            with open(filepath, "rb") as f:
                ast.parse(f.read())
            return {"status": "passed", "detail": f"AST parse OK: {filepath}"}
        except SyntaxError as e:
            return {"status": "failed", "detail": f"SyntaxError: {e}"}

    def _verify_import(self, filepath: str) -> dict:
        if not filepath or not os.path.isfile(filepath):
            return {"status": "skipped", "detail": "No file specified"}
        rel = filepath.replace("\\", "/")
        mod_name = rel.replace("/", ".").removesuffix(".py").removesuffix(".__init__")
        mod_name = mod_name.split("FRIDAY_ULTIMATE.")[-1] if "FRIDAY_ULTIMATE." in mod_name else mod_name
        try:
            import importlib
            importlib.import_module(mod_name)
            return {"status": "passed", "detail": f"Import OK: {mod_name}"}
        except Exception as e:
            return {"status": "failed", "detail": f"Import failed: {e}"}
