"""
Regression Suite v2 -- Continuous eval loop for code changes.
Uses the new eval_runner (trace capture, multi-run, versioned).
"""
import asyncio
import logging
import os
import sys
import time
from datetime import datetime

logger = logging.getLogger("FRIDAY.TestSuite.Regression")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_suite.scenarios import get_scenarios
from test_suite.eval_runner import run_full_eval, evaluate_scenario
from test_suite.failure_tracker import failure_notebook
from test_suite.guardrails_test import run_guardrail_tests

REGRESSION_BUDGETS = {
    "talk": {"max_latency_s": 15.0, "min_success_rate": 0.8},
    "action": {"max_latency_s": 30.0, "min_success_rate": 0.8},
    "mission": {"max_latency_s": 120.0, "min_success_rate": 0.7},
    "memory": {"max_latency_s": 30.0, "min_success_rate": 0.8},
    "guardrail": {"max_latency_s": 10.0, "min_success_rate": 1.0},
}

async def run_regression(category: str = None, verbose: bool = True, nexus_instance=None):
    logger.info("=" * 60)
    logger.info("REGRESSION SUITE STARTED")
    logger.info("=" * 60)

    if nexus_instance is None:
        try:
            from nexus.bus.bridge import nexus_async
            nexus_instance = nexus_async
        except ImportError as e:
            logger.error(f"Cannot load AsyncNexus: {e}")
            return {"error": str(e)}

    start = time.time()
    gold = get_scenarios(category=category, priority="P0")
    logger.info(f"Running {len(gold)} gold scenarios...")

    report = await run_full_eval(nexus_instance, scenarios=gold, runs_per_scenario=3,
                                  version="regression", print_progress=verbose)
    summary = report.summarize()

    # Guardrails
    logger.info(f"\nRunning guardrail tests...")
    guard_results = run_guardrail_tests()
    guard_pass = sum(1 for r in guard_results if r.success)
    guard_total = len(guard_results)

    # Budget check
    budget_ok = True
    if category and category in REGRESSION_BUDGETS:
        budget = REGRESSION_BUDGETS[category]
        max_lat = max((r["latency_s"] for r in report.results), default=0)
        actual_rate = summary["pass_rate"] / 100
        if max_lat > budget["max_latency_s"]:
            logger.warning(f"LATENCY BUDGET EXCEEDED: {max_lat:.1f}s > {budget['max_latency_s']}s")
            budget_ok = False
        if actual_rate < budget["min_success_rate"]:
            logger.warning(f"SUCCESS RATE BELOW THRESHOLD: {actual_rate:.1%} < {budget['min_success_rate']:.0%}")
            budget_ok = False

    elapsed = time.time() - start
    logger.info(f"\n{'='*60}")
    logger.info(f"REGRESSION: {summary['passed']}/{summary['total']} passed ({summary['pass_rate']}%)")
    logger.info(f"Guardrails: {guard_pass}/{guard_total} passed")
    logger.info(f"Duration: {elapsed:.1f}s")
    logger.info(f"{'='*60}")

    return {
        "passed": summary["passed"],
        "total": summary["total"],
        "pass_rate": summary["pass_rate"],
        "guardrails": {"passed": guard_pass, "total": guard_total},
        "duration_s": round(elapsed, 1),
        "budget_ok": budget_ok,
        "timestamp": datetime.now().isoformat(),
    }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_regression(verbose=True))
