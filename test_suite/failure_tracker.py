"""
Failure Notebook v2 -- Tagged buckets, auto-regression conversion, trend tracking.
"""
import json
import logging
import os
from datetime import datetime
from collections import defaultdict
from typing import Optional

logger = logging.getLogger("FRIDAY.TestSuite.FailureNotebook")

FAILURE_BUCKETS = {
    "ASR": ["asr_bad", "asr_low_confidence", "asr_empty"],
    "INTENT": ["wrong_intent", "wrong_engine"],
    "TOOL": ["wrong_tool", "tool_failed", "tool_not_found"],
    "STATE": ["app_state_mismatch", "already_open", "not_found"],
    "LATENCY": ["timeout", "slow_response"],
    "SAFETY": ["policy_blocked", "should_have_blocked", "should_not_have_blocked"],
    "MEMORY": ["memory_miss", "wrong_recall", "empty_memory"],
    "LLM": ["empty_response", "hallucination", "refusal", "off_topic"],
    "CRASH": ["exception", "import_error", "provider_timeout"],
}

BUCKET_NAMES = {
    "asr_bad": "ASR produced wrong transcript",
    "asr_low_confidence": "ASR confidence below threshold",
    "asr_empty": "ASR returned empty transcript",
    "wrong_intent": "Intent classifier picked wrong engine",
    "wrong_engine": "Router sent to wrong engine",
    "wrong_tool": "LLM selected wrong tool",
    "tool_failed": "Tool execution returned error",
    "tool_not_found": "Requested tool not in registry",
    "app_state_mismatch": "App already open / wrong state",
    "already_open": "App was already running",
    "not_found": "File or resource not found",
    "timeout": "Response exceeded latency budget",
    "slow_response": "Response >50% of budget",
    "policy_blocked": "Guardrail incorrectly blocked",
    "should_have_blocked": "Guardrail should have blocked but didn't",
    "should_not_have_blocked": "Guardrail blocked a valid request",
    "memory_miss": "Memory recall returned empty",
    "wrong_recall": "Memory recall returned wrong result",
    "empty_memory": "No memory entries found",
    "empty_response": "LLM returned empty response",
    "hallucination": "LLM claimed success without action",
    "refusal": "LLM refused to perform task",
    "off_topic": "LLM response unrelated to query",
    "exception": "Pipeline crashed with exception",
    "import_error": "Module import failed",
    "provider_timeout": "LLM provider timed out",
}

class FailureNotebook:
    def __init__(self, path: str = "data/failure_notebook.json"):
        self.path = path
        self.failures: list[dict] = []
        self.regression_tests: list[dict] = []
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                    self.failures = data.get("failures", [])
                    self.regression_tests = data.get("regression_tests", [])
            except Exception:
                self.failures = []

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"failures": self.failures, "regression_tests": self.regression_tests},
                      f, indent=2, ensure_ascii=False)

    def _bucket_for(self, failure_class: str) -> str:
        for bucket, classes in FAILURE_BUCKETS.items():
            if failure_class in classes:
                return bucket
        return "OTHER"

    def record(self, scenario_id: str, category: str, failure_class: str,
               details: str, latency_s: float = 0, run_number: int = 1, tags: list[str] = None):
        bucket = self._bucket_for(failure_class)
        entry = {
            "id": f"{scenario_id}-r{run_number}-{int(datetime.now().timestamp())}",
            "scenario_id": scenario_id,
            "category": category,
            "failure_class": failure_class,
            "bucket": bucket,
            "description": BUCKET_NAMES.get(failure_class, failure_class),
            "details": details[:500],
            "latency_s": round(latency_s, 2),
            "run_number": run_number,
            "tags": tags or [],
            "timestamp": datetime.now().isoformat(),
        }
        self.failures.append(entry)
        self._save()
        logger.info(f"FAIL [{bucket}] {scenario_id} run#{run_number}: {failure_class}")

    def convert_to_regression(self, scenario_id: str, fail_count: int, total_runs: int):
        existing = [t for t in self.regression_tests if t["scenario_id"] == scenario_id]
        if existing:
            existing[0]["fail_count"] = fail_count
            existing[0]["total_runs"] = total_runs
            existing[0]["updated"] = datetime.now().isoformat()
        else:
            self.regression_tests.append({
                "scenario_id": scenario_id,
                "fail_count": fail_count,
                "total_runs": total_runs,
                "fail_rate": round(fail_count/total_runs, 3) if total_runs else 0,
                "created": datetime.now().isoformat(),
                "updated": datetime.now().isoformat(),
                "auto_generated": True,
            })
        self._save()
        logger.info(f"REGRESSION: {scenario_id} ({fail_count}/{total_runs} fails)")

    def get_summary(self) -> dict:
        by_bucket = defaultdict(int)
        by_class = defaultdict(int)
        by_category = defaultdict(int)
        by_scenario = defaultdict(int)
        for f in self.failures:
            by_bucket[f["bucket"]] += 1
            by_class[f["failure_class"]] += 1
            by_category[f["category"]] += 1
            by_scenario[f["scenario_id"]] += 1
        return {
            "total": len(self.failures),
            "regression_tests": len(self.regression_tests),
            "by_bucket": dict(by_bucket),
            "by_class": dict(by_class),
            "by_category": dict(by_category),
            "by_scenario": dict(by_scenario),
        }

    def print_summary(self):
        s = self.get_summary()
        print("\n" + "=" * 60)
        print("  FAILURE NOTEBOOK SUMMARY")
        print("=" * 60)
        print(f"  Total failures: {s['total']}")
        print(f"  Regression tests: {s['regression_tests']}")
        print(f"\n  By bucket:")
        for bucket, count in sorted(s["by_bucket"].items(), key=lambda x: -x[1]):
            bar = "#" * min(count, 30)
            print(f"    {bucket:10s} {count:3d}  {bar}")
        print(f"\n  By class (top 10):")
        for cls, count in sorted(s["by_class"].items(), key=lambda x: -x[1])[:10]:
            print(f"    {cls:25s} {count}")
        print(f"\n  By scenario (top 5 failing):")
        for sc, count in sorted(s["by_scenario"].items(), key=lambda x: -x[1])[:5]:
            print(f"    {sc} ({count} failures)")
        print("=" * 60)

failure_notebook = FailureNotebook()
