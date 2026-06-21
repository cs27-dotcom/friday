"""
Release Pipeline: Shadow -> Canary -> Wider Rollout
Runs eval in increasing scope, gates progress on pass rates.
"""
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime

logger = logging.getLogger("FRIDAY.ReleasePipeline")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_suite.scenarios import SCENARIOS_V1, get_scenarios
from test_suite.eval_runner import run_full_eval, EvalReport
from test_suite.failure_tracker import failure_notebook

REPORT_DIR = "reports"
REQUIRED_PASS_RATES = {
    "shadow": 0.60,
    "canary": 0.75,
    "wider": 0.90,
    "full": 0.95,
}
REQUIRED_CATEGORY_RATES = {
    "shadow": {"talk": 0.80, "action": 0.50},
    "canary": {"talk": 0.85, "action": 0.70, "mission": 0.50},
    "wider": {"talk": 0.95, "action": 0.85, "mission": 0.75, "memory": 0.80},
}


class ReleaseGate:
    def __init__(self, name: str, required_pass_rate: float, required_category_rates: dict,
                 scenarios_filter: dict, runs_per_scenario: int):
        self.name = name
        self.required_pass_rate = required_pass_rate
        self.required_category_rates = required_category_rates
        self.scenarios_filter = scenarios_filter
        self.runs_per_scenario = runs_per_scenario
        self.report: EvalReport = None
        self.passed = False
        self.start_time: float = 0
        self.end_time: float = 0

    def select_scenarios(self):
        scenarios = SCENARIOS_V1
        if "priority" in self.scenarios_filter:
            scenarios = [s for s in scenarios if s.priority == self.scenarios_filter["priority"]]
        if "categories" in self.scenarios_filter:
            scenarios = [s for s in scenarios if s.category in self.scenarios_filter["categories"]]
        if "tags" in self.scenarios_filter:
            scenarios = [s for s in scenarios if any(t in s.tags for t in self.scenarios_filter["tags"])]
        if "max_scenarios" in self.scenarios_filter:
            scenarios = scenarios[:self.scenarios_filter["max_scenarios"]]
        return scenarios

    async def run(self, nexus_instance=None):
        self.start_time = time.time()
        scenarios = self.select_scenarios()
        print(f"\n{'='*65}")
        print(f"  RELEASE GATE: {self.name.upper()}")
        print(f"  Required: {self.required_pass_rate*100:.0f}% overall")
        print(f"  Scenarios: {len(scenarios)} x {self.runs_per_scenario}runs = {len(scenarios)*self.runs_per_scenario}")
        print(f"{'='*65}")

        self.report = await run_full_eval(
            nexus_instance, scenarios=scenarios,
            runs_per_scenario=self.runs_per_scenario,
            version=f"v1.0-{self.name}",
            print_progress=True,
        )

        self.end_time = time.time()
        summary = self.report.summarize()
        self.passed = self._gate_passed(summary)

        os.makedirs(REPORT_DIR, exist_ok=True)
        report_path = os.path.join(REPORT_DIR, f"release_{self.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({"gate": self.name, "passed": self.passed, "summary": summary,
                       "timestamp": datetime.now().isoformat(),
                       "duration_min": round((self.end_time - self.start_time) / 60, 1)}, f, indent=2)

        print(f"\n  GATE {self.name.upper()}: {'[OK] PASSED' if self.passed else '[FAIL] BLOCKED'} "
              f"({summary['pass_rate']:.1f}% >= {self.required_pass_rate*100:.0f}%)")
        return self.passed

    def _gate_passed(self, summary: dict) -> bool:
        if summary["pass_rate"] < self.required_pass_rate * 100:
            logger.warning(f"Gate {self.name}: overall {summary['pass_rate']:.1f}% < {self.required_pass_rate*100:.0f}%")
            return False
        for cat, required in self.required_category_rates.items():
            cat_data = summary["by_category"].get(cat, {})
            actual = cat_data.get("rate", 0)
            if actual < required * 100:
                logger.warning(f"Gate {self.name}: category '{cat}' {actual:.1f}% < {required*100:.0f}%")
                return False
        return True


async def run_release_pipeline(nexus_instance=None):
    """Run shadow -> canary -> wider -> full sequentially, stop on failure."""
    print("\n" + "=" * 65)
    print("  FRIDAY RELEASE PIPELINE")
    print(f"  Started: {datetime.now().isoformat()}")
    print(f"  Strategy: Shadow (60%) -> Canary (75%) -> Wider (90%) -> Full (95%)")
    print("=" * 65)

    gates = [
        ReleaseGate("shadow", REQUIRED_PASS_RATES["shadow"], REQUIRED_CATEGORY_RATES.get("shadow", {}),
                    {"categories": ["talk", "action"], "priority": "P0", "tags": ["smoke"]}, 10),
        ReleaseGate("canary", REQUIRED_PASS_RATES["canary"], REQUIRED_CATEGORY_RATES.get("canary", {}),
                    {"categories": ["talk", "action", "mission", "memory"], "priority": "P0"}, 7),
        ReleaseGate("wider", REQUIRED_PASS_RATES["wider"], REQUIRED_CATEGORY_RATES.get("wider", {}),
                    {"categories": ["talk", "action", "mission", "memory", "web", "math"]}, 5),
        ReleaseGate("full", REQUIRED_PASS_RATES["full"], {},
                    {}, 5),
    ]

    pipeline_start = time.time()
    for i, gate in enumerate(gates):
        print(f"\n  >>> Stage {i+1}/4: {gate.name.upper()} <<<")
        passed = await gate.run(nexus_instance)
        if not passed:
            print(f"\n  [FAIL] PIPELINE BLOCKED at {gate.name.upper()} gate.")
            _pipeline_report(gates, time.time() - pipeline_start)
            return gate.name
        print(f"  [OK] {gate.name.upper()} gate cleared. Advancing to next stage.")

    _pipeline_report(gates, time.time() - pipeline_start)
    print(f"\n  [OK] ALL GATES PASSED -- Ready for production release!")
    return None


def _pipeline_report(gates: list[ReleaseGate], duration_s: float):
    print("\n" + "=" * 65)
    print("  PIPELINE SUMMARY")
    print("=" * 65)
    print(f"  Duration: {duration_s/60:.1f} min")
    table = []
    for g in gates:
        if g.report:
            s = g.report.summarize()
            rate = s["pass_rate"]
            status = "[OK]" if g.passed else "[FAIL]"
            table.append(f"    {status} {g.name:7s}  {rate:6.1f}%  (need {g.required_pass_rate*100:.0f}%)  {s['total']:3d} runs")
        elif g.end_time:
            table.append(f"    [FAIL] {g.name:7s}  FAILED (no report)")
        else:
            table.append(f"    [- ] {g.name:7s}  SKIPPED")
    for line in table:
        print(line)
    print("=" * 65)
