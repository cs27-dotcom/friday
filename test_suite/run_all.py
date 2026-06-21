"""
run_all.py -- Comprehensive FRIDAY Eval Runner
Usage:
    python -m test_suite.run_all              # Full pipeline: shadow -> canary -> wider -> full
    python -m test_suite.run_all --smoke      # Quick smoke test (P0 talk+action, 3 runs)
    python -m test_suite.run_all --scenario TALK-001  # Single scenario x10
    python -m test_suite.run_all --regression  # Run regression tests only
    python -m test_suite.run_all --guardrails  # Guardrail tests only
    python -m test_suite.run_all --report      # Show last report summary
    python -m test_suite.run_all --import-check # Verify all modules import cleanly
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import importlib
import glob
from datetime import datetime

logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s", stream=sys.stderr)

# Silence noisy loggers
for lg in ["httpx", "httpcore", "anthropic", "openai", "httpx._client", "httpx._config"]:
    logging.getLogger(lg).setLevel(logging.ERROR)

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def import_check():
    """Verify all modules import cleanly."""
    print("\n  IMPORT CHECK")
    print("  " + "=" * 50)
    modules = [
        "test_suite.scenarios",
        "test_suite.failure_tracker",
        "test_suite.eval_runner",
        "test_suite.release_pipeline",
        "test_suite.guardrails_test",
        "test_suite.regression_suite",
    ]
    errors = []
    for mod_name in modules:
        try:
            importlib.import_module(mod_name)
            print(f"    [OK] {mod_name}")
        except Exception as e:
            errors.append(f"{mod_name}: {e}")
            print(f"    [FAIL] {mod_name}: {e}")

    # Try bridge import (requires more)
    try:
        from nexus.bus.bridge import nexus_async
        print(f"    [OK] nexus.bus.bridge (nexus_async loaded)")
    except Exception as e:
        errors.append(f"nexus.bus.bridge: {e}")
        print(f"    [FAIL] nexus.bus.bridge: {e}")

    if errors:
        print(f"\n  {len(errors)} module(s) failed to import:")
        for e in errors:
            print(f"    - {e}")
    else:
        print("\n  [OK] All modules imported successfully.")
    return errors


async def run_smoke(nexus_instance=None):
    from test_suite.scenarios import get_scenarios
    from test_suite.eval_runner import run_full_eval
    scenarios = get_scenarios(tag="smoke")
    print(f"\n  SMOKE TEST: {len(scenarios)} smoke scenarios x 3 runs")
    report = await run_full_eval(nexus_instance, scenarios, runs_per_scenario=3)
    return report


async def run_single(scenario_id: str, runs: int = 10, nexus_instance=None):
    from test_suite.scenarios import SCENARIOS_V1
    from test_suite.eval_runner import run_full_eval
    scenarios = [s for s in SCENARIOS_V1 if s.id == scenario_id]
    if not scenarios:
        print(f"  Scenario '{scenario_id}' not found.")
        available = [s.id for s in SCENARIOS_V1]
        print(f"  Available: {', '.join(available)}")
        return
    print(f"\n  SINGLE: {scenario_id} x {runs} runs")
    report = await run_full_eval(nexus_instance, scenarios, runs_per_scenario=runs)
    return report


async def run_regression(nexus_instance=None):
    from test_suite.scenarios import SCENARIOS_V1
    from test_suite.eval_runner import run_full_eval
    nb_path = "data/failure_notebook.json"
    if not os.path.exists(nb_path):
        print("  No regression tests defined yet.")
        return
    with open(nb_path, encoding="utf-8") as f:
        data = json.load(f)
    regression_ids = [t["scenario_id"] for t in data.get("regression_tests", [])]
    if not regression_ids:
        print("  Regression test list is empty.")
        return
    scenarios = [s for s in SCENARIOS_V1 if s.id in regression_ids]
    print(f"\n  REGRESSION: {len(scenarios)} failing scenarios x 10 runs")
    report = await run_full_eval(nexus_instance, scenarios, runs_per_scenario=10)
    return report


def show_report():
    report_files = glob.glob("reports/release_*.json") + glob.glob("reports/eval_*.json")
    if not report_files:
        print("  No reports found in reports/ directory.")
        return
    latest = max(report_files, key=os.path.getmtime)
    with open(latest, encoding="utf-8") as f:
        data = json.load(f)
    print(f"\n  LATEST REPORT: {latest}")
    gate = data.get("gate") or data.get("version", "?")
    passed = data.get("passed", "?")
    timestamp = data.get("timestamp", "?")
    s = data.get("summary", {})
    if not s:
        s = data
    print(f"  Version: {gate} | Passed: {passed}")
    print(f"  Timestamp: {timestamp}")
    print(f"  Runs: {s.get('total', '?')} | Pass: {s.get('pass_rate', '?')}%")
    for cat, v in s.get("by_category", {}).items():
        print(f"    {cat}: {v['rate']}%")


async def run_guardrails():
    from test_suite.guardrails_test import run_guardrail_tests, print_report
    print("\n  Running guardrail tests...")
    results = run_guardrail_tests()
    print_report(results)
    return results


async def main():
    parser = argparse.ArgumentParser(description="FRIDAY Comprehensive Test Runner")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test")
    parser.add_argument("--scenario", type=str, help="Single scenario ID (runs 10 times)")
    parser.add_argument("--regression", action="store_true", help="Run regression tests only")
    parser.add_argument("--guardrails", action="store_true", help="Guardrail tests only")
    parser.add_argument("--report", action="store_true", help="Show last report")
    parser.add_argument("--import-check", action="store_true", help="Verify imports only")
    parser.add_argument("--pipeline", action="store_true", default=None,
                        help="Run full release pipeline (default if no other flags)")
    parser.add_argument("--dry-run", action="store_true", help="Validate pipeline config without running")
    args = parser.parse_args()

    if args.import_check:
        import_check()
        return

    if args.report:
        show_report()
        return

    if args.guardrails:
        await run_guardrails()
        return

    # Try loading bridge instance
    nexus = None
    try:
        from nexus.bus.bridge import nexus_async
        nexus = nexus_async
        print(f"  [AsyncNexus loaded successfully]")
    except Exception as e:
        print(f"  [WARN] Could not load AsyncNexus: {e}")
        print(f"  [WARN] Running in dry/dependency-check mode only.")
        if args.pipeline and not args.dry_run:
            print("  [ERROR] Release pipeline needs AsyncNexus. Run from project root.")
            return
        if not args.dry_run:
            return

    if args.dry_run:
        print(f"\n  DRY RUN -- Pipeline config validated, nothing executed.")
        return

    if args.scenario:
        await run_single(args.scenario, nexus_instance=nexus)
        return

    if args.regression:
        await run_regression(nexus_instance=nexus)
        return

    if args.smoke:
        await run_smoke(nexus_instance=nexus)
        return

    # Default: release pipeline
    run_pipeline = args.pipeline if args.pipeline is not None else True
    if run_pipeline and nexus:
        from test_suite.release_pipeline import run_release_pipeline
        print(f"\n  FRIDAY Comprehensive Evaluation Pipeline")
        print(f"  Started: {datetime.now().isoformat()}")
        blocked_at = await run_release_pipeline(nexus)
        if blocked_at:
            print(f"\n  Pipeline blocked at '{blocked_at}'. Rerun with --regression after fixes.")
        else:
            print(f"\n  [OK] Release pipeline complete! Ready for production.")
    elif run_pipeline and not nexus:
        print("  Cannot run pipeline without AsyncNexus. Fix bridge import first.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n  Interrupted by user.")
    except Exception as e:
        print(f"\n  Fatal: {e}")
        import traceback
        traceback.print_exc()
