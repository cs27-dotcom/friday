import os
import sys
import json
import time
import traceback

from action.selfrepair.policies import RepairPolicy
from action.selfrepair.rollback import RollbackManager
from action.selfrepair.issuegraph import IssueGraph, Issue
from action.selfrepair.healthcollectors import HealthCollector
from action.selfrepair.repairplanner import RepairPlanner
from action.selfrepair.patchrunner import PatchRunner
from action.selfrepair.promotiongate import PromotionGate

REPORT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "reports", "bootaudit")
DEFAULT_MODE = os.environ.get("SELFREPAIR_MODE", "safe")


class BootAuditOrchestrator:

    def __init__(self, mode: str = DEFAULT_MODE):
        self.policy = RepairPolicy(mode=mode)
        self.rollback = RollbackManager()
        self.issue_graph = IssueGraph()
        self.collector = HealthCollector()
        self.planner = RepairPlanner(self.policy)
        self.patch_runner = PatchRunner(self.rollback)
        self.promotion_gate = PromotionGate(self.rollback)
        self.report: dict = {}
        self.start_time: float = 0.0
        self._audit_log: list[str] = []

    def log(self, msg: str):
        self._audit_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        print(f"  [BootAudit] {msg}")

    def build_repo_manifest(self) -> dict:
        manifest = {
            "version": "1.0",
            "generated_at": time.time(),
            "mode": self.policy.mode,
            "mode_description": self.policy.describe(),
            "file_count": 0,
            "module_count": 0,
            "tool_count": 0,
            "entry_points": [],
            "test_targets": [],
            "issues": [],
        }

        try:
            from action.registry.manifest_loader import load_manifest
            saved = load_manifest()
            if saved:
                manifest["tool_count"] = saved.get("total_tools", 0)
                manifest["module_count"] = saved.get("total_modules", 0)
                manifest["features"] = saved.get("feature_flags", {})
        except Exception:
            pass

        try:
            from action.registry.code_index import get_index
            idx = get_index()
            manifest["code_index_stats"] = idx.stats()
        except Exception:
            pass

        try:
            from action.registry.tool_registry import get_registry
            reg = get_registry()
            manifest["tool_count"] = reg.count()
            categories = reg.list_categories()
            manifest["categories"] = categories
        except Exception:
            pass

        py_files = []
        root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
        _IGNORE = {
            ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
            ".idea", ".vscode", ".next", "dist", "build",
            ".mypy_cache", ".pytest_cache", ".ruff_cache",
            "chroma_db", "qdrant_db", "vector_store", "vectorstore", ".chromadb", ".qdrant",
            "traces", "exports", "charts", "screenshots",
            "web_sessions", "session_data",
            "backups", "rsi_backups", "rsi_code_backups",
            "vendor", "packages", "site-packages",
        }
        for dirpath, dirnames, filenames in os.walk(root):
            base = os.path.basename(dirpath)
            if base in _IGNORE or base.startswith("."):
                dirnames.clear()
                continue
            for fn in filenames:
                if fn.endswith(".py"):
                    py_files.append(os.path.join(dirpath, fn))

        manifest["file_count"] = len(py_files)
        manifest["module_count"] = len([f for f in py_files if not f.endswith("__init__.py")])

        test_files = [f for f in py_files if "test" in os.path.basename(f).lower()]
        manifest["test_targets"] = [os.path.relpath(f, root) for f in test_files]

        entry_files = ["nexus/entry/launcher.py"]
        manifest["entry_points"] = entry_files

        return manifest

    def collect_health_signals(self, manifest: dict) -> dict:
        self.log(f"Running health checks in {self.policy.mode} mode...")

        health = self.collector.run_all(parallel=True)
        self.log(self.collector.get_summary())

        return health

    def process_issues(self, health: dict):
        for check_name, result in health.items():
            issues_list = result.get("issues", [])
            if issues_list:
                self.issue_graph.add_from_health(check_name, issues_list)
                self.log(f"  {check_name}: {len(issues_list)} issues found")

        ranked = self.issue_graph.prioritize()
        summary = self.issue_graph.summary()
        self.log(f"Total issues: {summary['total']}. "
                 f"By type: {summary['by_type']}. "
                 f"By tier: {summary['by_tier']}")

        return ranked

    def run_repair_cycle(self, ranked_issues: list):
        if self.policy.mode == "safe":
            self.log("Safe mode — no auto-fix. Report only.")
            return []

        max_tier = self.policy.get_max_tier()
        fixable = [i for i in ranked_issues if i.suggested_tier <= max_tier]
        self.log(f"Repair mode — {len(fixable)}/{len(ranked_issues)} issues eligible (max tier {max_tier})")

        results = []
        for issue in fixable:
            if not self.policy.policy_allows(issue.type, issue.filepath):
                self.log(f"  Skipped (policy): {issue.type} in {issue.filepath}")
                continue

            plan = self.planner.build_repair_plan(issue)
            if not plan:
                self.log(f"  No repair plan for: {issue.type}")
                continue

            patch = self.patch_runner.generate_patch(plan, {
                "issue_id": issue.issue_id,
                "type": issue.type,
            })
            validation = self.patch_runner.validate_patch(patch, {
                "issue_id": issue.issue_id,
            })

            if validation["passed"]:
                step_results = self.patch_runner.run_patch_steps(patch, plan)
                promote, reason = self.promotion_gate.should_promote(
                    validation, {}, {}
                )
                if promote:
                    result = self.promotion_gate.promote_patch(patch, validation, plan.steps)
                    self.rollback.store_outcome(
                        {"type": issue.type, "summary": issue.summary},
                        patch,
                        result,
                    )
                    self.log(f"  PROMOTED: {issue.type} — {issue.summary}")
                    results.append(result)
                else:
                    rb = self.promotion_gate.rollback_patch(patch, reason)
                    self.rollback.store_outcome(
                        {"type": issue.type, "summary": issue.summary},
                        patch,
                        rb,
                    )
                    self.log(f"  ROLLED BACK: {issue.type} — {reason}")
                    results.append(rb)
            else:
                rb = self.promotion_gate.rollback_patch(patch, validation.get("detail", "validation failed"))
                self.rollback.store_outcome(
                    {"type": issue.type, "summary": issue.summary},
                    patch,
                    rb,
                )
                self.log(f"  FAILED+ROLLBACK: {issue.type} — {validation.get('detail', '')}")
                results.append(rb)

        return results

    def run(self) -> dict:
        self.start_time = time.time()
        self.log(f"BootAudit starting — mode: {self.policy.mode} ({self.policy.describe()})")

        manifest = self.build_repo_manifest()
        self.log(f"Manifest: {manifest['file_count']} files, {manifest['module_count']} modules, "
                 f"{manifest['tool_count']} tools")

        health = self.collect_health_signals(manifest)

        ranked = self.process_issues(health)

        repairs = self.run_repair_cycle(ranked)

        duration = time.time() - self.start_time
        rollback_stats = self.rollback.get_stats()
        issue_summary = self.issue_graph.summary()

        self.report = {
            "timestamp": time.time(),
            "duration_seconds": round(duration, 3),
            "mode": self.policy.mode,
            "manifest": {
                "file_count": manifest["file_count"],
                "module_count": manifest["module_count"],
                "tool_count": manifest["tool_count"],
                "test_targets": len(manifest.get("test_targets", [])),
            },
            "health": {
                name: {
                    "status": r.get("status", "ok"),
                    "issues_count": len(r.get("issues", [])),
                }
                for name, r in health.items()
            },
            "issues": issue_summary,
            "repairs": {
                "attempted": len(repairs),
                "promoted": sum(1 for r in repairs if r.get("status") == "promoted"),
                "rolled_back": sum(1 for r in repairs if r.get("status", "").startswith("rollback")),
                "failed": sum(1 for r in repairs if r.get("status") == "failed"),
            },
            "rollback_stats": rollback_stats,
            "audit_log": self._audit_log,
        }

        self._save_report()
        self._print_summary()

        return self.report

    def _save_report(self):
        os.makedirs(REPORT_DIR, exist_ok=True)
        report_path = os.path.join(REPORT_DIR, f"boot_audit_{int(time.time())}.json")
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(self.report, f, indent=2, default=str)
            self.log(f"Report saved: {report_path}")
        except Exception as e:
            self.log(f"Failed to save report: {e}")

        latest_path = os.path.join(REPORT_DIR, "latest.json")
        try:
            with open(latest_path, "w", encoding="utf-8") as f:
                json.dump(self.report, f, indent=2, default=str)
        except Exception:
            pass

    def _print_summary(self):
        stats = self.rollback.get_stats()
        print()
        print("  +---------------------------------------+")
        print(f"  |  BOOT AUDIT COMPLETE                    |")
        print(f"  |  Mode: {self.policy.mode:<31s}|")
        print(f"  |  Duration: {self.report['duration_seconds']:<7.3f}s                      |")
        print(f"  |  Total issues: {self.report['issues']['total']:<5d}                         |")
        print(f"  |  Repairs attempted: {self.report['repairs']['attempted']:<3d}                    |")
        print(f"  |  Promoted: {self.report['repairs']['promoted']:<3d}  Rolled back: {self.report['repairs']['rolled_back']:<3d}            |")
        print(f"  |  Success rate: {stats['success_rate']:<5.1f}%                     |")
        print("  +---------------------------------------+")
        print()


def boot_audit(mode: str = "") -> dict:
    actual_mode = mode or os.environ.get("SELFREPAIR_MODE", "safe")
    orchestrator = BootAuditOrchestrator(mode=actual_mode)
    return orchestrator.run()
