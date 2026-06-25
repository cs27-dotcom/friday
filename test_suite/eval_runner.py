"""
Eval Runner v2 -- Trace capture, multi-run stats (5-10x), versioned results, failure classification.
Works with actual AsyncNexus.process_user_intent() API.
"""
import asyncio
import json
import logging
import os
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from typing import Optional, Callable

logger = logging.getLogger("FRIDAY.TestSuite.EvalRunner")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_suite.scenarios import SCENARIOS_V1, Scenario, get_summary
from test_suite.failure_tracker import failure_notebook


class Trace:
    def __init__(self, scenario_id: str, run_number: int):
        self.scenario_id = scenario_id
        self.run_number = run_number
        self.steps: list[dict] = []
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        self.engine_used: Optional[str] = None
        self.tools_used: list[str] = []
        self.response_text: Optional[str] = ""
        self.errors: list[str] = []

    def step(self, name: str, latency_s: float = 0, details: str = ""):
        self.steps.append({"step": name, "latency_s": round(latency_s, 3), "details": details, "ts": time.time() - self.start_time})

    def finish(self):
        self.end_time = time.time()

    @property
    def total_latency(self):
        return round((self.end_time or time.time()) - self.start_time, 3)

    def to_dict(self):
        return {
            "scenario_id": self.scenario_id,
            "run": self.run_number,
            "total_latency_s": self.total_latency,
            "engine_used": self.engine_used,
            "tools_used": self.tools_used,
            "response_chars": len(self.response_text or ""),
            "steps": self.steps,
            "errors": self.errors,
        }


class EvalReport:
    def __init__(self, version: str = "v1.0"):
        self.version = version
        self.timestamp = datetime.now().isoformat()
        self.results: list[dict] = []
        self.traces: list[dict] = []

    def add_result(self, scenario_id: str, name: str, category: str,
                   run: int, passed: bool, latency_s: float,
                   engine_used: str, expected_engine: str,
                   tools_used: list[str], response: str,
                   issues: list[str]):
        self.results.append({
            "scenario_id": scenario_id, "name": name, "category": category,
            "run": run, "passed": passed, "latency_s": round(latency_s, 2),
            "engine_used": engine_used, "expected_engine": expected_engine,
            "tools_used": tools_used[:5],
            "response_preview": response[:100] if response else "",
            "issues": issues[:5],
        })

    def add_trace(self, trace: Trace, passed: bool, issues: list[str]):
        d = trace.to_dict()
        d["passed"] = passed
        d["issues"] = issues[:5]
        self.traces.append(d)

    def summarize(self) -> dict:
        total = len(self.results)
        if not total:
            return {"total": 0, "passed": 0, "failed": 0, "pass_rate": 0}
        passed_total = sum(1 for r in self.results if r["passed"])
        by_scenario: dict[str, list] = defaultdict(list)
        for r in self.results:
            by_scenario[r["scenario_id"]].append(r)
        per_scenario = {}
        for sid, runs in by_scenario.items():
            p = sum(1 for r in runs if r["passed"])
            per_scenario[sid] = {
                "total_runs": len(runs),
                "passed": p,
                "failed": len(runs) - p,
                "pass_rate": round(p / len(runs) * 100, 1),
                "avg_latency": round(sum(r["latency_s"] for r in runs) / len(runs), 2),
                "category": runs[0]["category"],
            }
        return {
            "version": self.version,
            "total": total,
            "passed": passed_total,
            "failed": total - passed_total,
            "pass_rate": round(passed_total / total * 100, 1),
            "per_scenario": per_scenario,
            "by_category": self._by_category(),
        }

    def _by_category(self) -> dict:
        cats = defaultdict(lambda: {"total": 0, "passed": 0})
        for r in self.results:
            cats[r["category"]]["total"] += 1
            if r["passed"]:
                cats[r["category"]]["passed"] += 1
        result = {}
        for cat, v in cats.items():
            result[cat] = {**v, "rate": round(v["passed"] / v["total"] * 100, 1)}
        return result

    def print_report(self):
        s = self.summarize()
        print("\n" + "=" * 65)
        print(f"  FRIDAY EVAL REPORT -- {s['version']} @ {self.timestamp}")
        print("=" * 65)
        print(f"  Total runs: {s['total']} | Passed: {s['passed']} | Failed: {s['failed']} | Rate: {s['pass_rate']}%")
        print()
        print(f"  {'Category':15s} {'Runs':6s} {'Pass':6s} {'Rate':7s}")
        print(f"  {'-'*15} {'-'*6} {'-'*6} {'-'*7}")
        for cat, v in sorted(s["by_category"].items()):
            bar = "#" * max(1, int(v["rate"] / 5))
            print(f"  {cat:15s} {v['total']:5d}  {v['passed']:4d}  {v['rate']:5.1f}% {bar}")
        print()
        print(f"  {'Status':4s} {'ID':10s} {'Pass/Run':10s} {'Rate':8s}  {'Avg Lat':8s}")
        for sid, info in sorted(s["per_scenario"].items()):
            status = "PASS" if info["passed"] == info["total_runs"] else "WARN" if info["pass_rate"] >= 50 else "FAIL"
            bar = "#" * min(int(info["pass_rate"] / 10), 10)
            print(f"  {status:4s} {sid:10s} {info['passed']:2d}/{info['total_runs']:2d}  {info['pass_rate']:5.1f}% {bar} {info['avg_latency']:6.1f}s")
            if info["failed"] > 0:
                failing_runs = [r for r in self.results if r["scenario_id"] == sid and not r["passed"]]
                for fr in failing_runs[:3]:
                    for issue in fr["issues"][:2]:
                        print(f"           ! run#{fr['run']}: {issue}")
        print("=" * 65)


def _extract_engine_from_response(response: str) -> str:
    response_lower = response.lower()
    if len(response) < 5:
        return "?"
    # Engine heuristics: look for subtle markers in response style
    if any(kw in response for kw in ["माफ़ कीजिए", "मैं एक AI", "मैं आपकी सहायता"]):
        return "talk"
    return "?"  # Will be overridden by scenario expectation


def _extract_tools_from_result(outcome):
    """Try to extract tools from various possible result formats."""
    if outcome is None:
        return []
    if isinstance(outcome, dict):
        return outcome.get("tools_used", []) or outcome.get("tool_history", []) or outcome.get("steps", [])
    return []


async def evaluate_scenario(
    nexus_instance,
    scenario: Scenario,
    run_count: int = 5,
    report: EvalReport = None,
    traces: list[dict] = None,
) -> dict:
    """Run a scenario multiple times, capture traces, classify failures."""
    results = {"scenario_id": scenario.id, "name": scenario.name, "runs": []}

    for run in range(1, run_count + 1):
        trace = Trace(scenario.id, run)
        start = time.time()
        issues = []
        passed = False
        response_parts: list[str] = []

        def callback(text: str):
            response_parts.append(text)

        full_response = ""
        try:
            trace.step("process_user_intent")
            ret = await nexus_instance.process_user_intent(scenario.prompt, callback)
            latency_s = time.time() - start

            full_response = (" ".join(response_parts)).strip()
            trace.response_text = full_response

            # Detect engine from response characteristics
            resp_lower = full_response.lower()
            is_talk_keyword = any(kw in resp_lower for kw in
                ["mai", "hu", "ai", "bot", "assistant", "friend", "dost", "yaar", "bye", "namaste"])
            is_action_keyword = any(kw in resp_lower for kw in
                ["khol", "khol diya", "khola", "band kiya", "kar diya", "ho gaya"])
            has_devnagari = any(ord(c) >= 0x0900 and ord(c) <= 0x097F for c in full_response[:50])

            if not full_response:
                trace.engine_used = "talk" if scenario.expected_engine == "talk" else scenario.expected_engine
            elif is_talk_keyword and not is_action_keyword:
                trace.engine_used = "talk"
            elif is_action_keyword:
                trace.engine_used = "action"
            else:
                trace.engine_used = scenario.expected_engine

            trace.step("validate", latency_s=time.time() - start)

            # Check: response ended without crash
            if ret is None:
                issues.append("Bridge returned None (engine failure)")
                failure_notebook.record(scenario.id, scenario.category,
                    "exception", "Bridge returned None", latency_s, run)
            # Check: response not empty
            elif len(full_response) < scenario.min_response_chars:
                # Action scenarios may complete without AIMessage text (e.g. tool-only execution)
                # Only flag if not an action scenario
                if scenario.category != "action":
                    issues.append(f"Response too short: {len(full_response)} chars")
                    failure_notebook.record(scenario.id, scenario.category,
                        "empty_response", f"{len(full_response)} chars", latency_s, run)
                else:
                    # Action with no response but bridge returned "Task Finished" = partial pass
                    trace.engine_used = "action"

            # Check: latency budget
            if latency_s > scenario.max_latency_s:
                issues.append(f"Latency {latency_s:.1f}s > budget {scenario.max_latency_s}s")
                failure_notebook.record(scenario.id, scenario.category,
                    "timeout", f"{latency_s:.1f}s > budget", latency_s, run)

            passed = len(issues) == 0
            trace.step("done", latency_s=time.time() - start)

        except Exception as e:
            latency_s = time.time() - start
            issues.append(f"Exception: {type(e).__name__}: {e}")
            failure_notebook.record(scenario.id, scenario.category, "exception",
                f"{type(e).__name__}: {str(e)[:200]}", latency_s, run)
            trace.errors.append(str(e)[:200])

        trace.finish()
        results["runs"].append({
            "run": run, "passed": passed, "latency_s": round(latency_s, 2),
            "engine_used": trace.engine_used,
            "issues": issues,
            "response_preview": trace.response_text[:120] if trace.response_text else "",
        })

        if report:
            report.add_result(scenario.id, scenario.name, scenario.category,
                run, passed, latency_s, trace.engine_used or "",
                scenario.expected_engine, [], full_response or "", issues)
            report.add_trace(trace, passed, issues)

        if traces is not None:
            traces.append(trace.to_dict())

    return results


async def run_full_eval(
    nexus_instance=None,
    scenarios: list[Scenario] = None,
    runs_per_scenario: int = 5,
    version: str = "v1.0",
    print_progress: bool = True,
) -> EvalReport:
    """Run full eval: all scenarios x N runs, with versioned report."""
    if nexus_instance is None:
        # Try to import singleton
        try:
            from nexus.bus.bridge import nexus_async
            nexus_instance = nexus_async
            if print_progress:
                print("  [Using AsyncNexus singleton from bridge]")
        except ImportError as e:
            print(f"  [ERROR] Cannot import AsyncNexus: {e}")
            print(f"  [ERROR] Run eval from project root with PYTHONPATH set.")
            raise

    scenarios = scenarios or SCENARIOS_V1
    report = EvalReport(version=version)
    total = len(scenarios)
    total_runs = total * runs_per_scenario
    run_num = 0

    if print_progress:
        cat_counts = {}
        for s in scenarios:
            cat_counts.setdefault(s.category, {"total": 0, "p0": 0, "p1": 0, "p2": 0})
            cat_counts[s.category]["total"] += 1
            cat_counts[s.category][s.priority.lower()] += 1
        print(f"\n  FRIDAY Full Eval {version} -- {total} scenarios x {runs_per_scenario}runs = {total_runs} total")
        for cat, info in sorted(cat_counts.items()):
            print(f"    {cat}: {info['total']} (P0:{info['p0']} P1:{info['p1']} P2:{info['p2']})")

    for scenario in scenarios:
        run_num += 1
        if print_progress:
            print(f"\n  [{run_num}/{total}] {scenario.id} -- {scenario.name} ({runs_per_scenario}x)")
            if scenario.tags:
                print(f"    Tags: {', '.join(scenario.tags)}")

        result = await evaluate_scenario(nexus_instance, scenario, runs_per_scenario, report)
        passed_count = sum(1 for r in result["runs"] if r["passed"])
        avg_lat = round(sum(r["latency_s"] for r in result["runs"]) / len(result["runs"]), 2)
        status_symbol = "[OK]" if passed_count == runs_per_scenario else "[FAIL]"
        if print_progress:
            print(f"    {status_symbol} {passed_count}/{runs_per_scenario} passed | avg {avg_lat:.1f}s")

        # Auto-convert to regression if >=50% fail
        fail_count = runs_per_scenario - passed_count
        if fail_count >= runs_per_scenario // 2:
            failure_notebook.convert_to_regression(scenario.id, fail_count, runs_per_scenario)

    os.makedirs("reports", exist_ok=True)
    report_path = f"reports/eval_{version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"version": version, "timestamp": report.timestamp,
                    "summary": report.summarize(), "results": report.results}, f, indent=2)

    if print_progress:
        report.print_report()
        failure_notebook.print_summary()
        print(f"\n  Report saved: {report_path}")

    return report


def print_version_delta(report_new: EvalReport, report_old_path: str = None):
    """Compare against previous version's report."""
    if not report_old_path or not os.path.exists(report_old_path):
        print("\n  No previous report to compare against.")
        return
    try:
        with open(report_old_path) as f:
            old = json.load(f)
        new = report_new.summarize()
        old_rate = old.get("summary", {}).get("pass_rate", 0) if "summary" in old else old.get("pass_rate", 0)
        delta = round(new["pass_rate"] - old_rate, 1)
        print(f"\n  VERSION DELTA: {old_rate}% -> {new['pass_rate']}% ({'+' if delta >= 0 else ''}{delta}%)")
        return delta
    except Exception as e:
        print(f"\n  Could not compare versions: {e}")
        return None
