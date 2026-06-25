import os
import time
import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional

from action.selfrepair.issuegraph import Issue
from action.selfrepair.policies import RepairPolicy


@dataclass
class RepairPlan:
    plan_id: str = ""
    issue_type: str = ""
    summary: str = ""
    steps: list[dict] = field(default_factory=list)
    target_files: list[str] = field(default_factory=list)
    tier: int = 0
    requires_tests: bool = False
    requires_branch: bool = False
    estimated_risk: str = "low"
    created_at: float = field(default_factory=time.time)


_STEP_TEMPLATES = {
    "syntax_error": [
        {"action": "read_file", "description": "Read the file with syntax error"},
        {"action": "fix_syntax", "description": "Apply syntax fix"},
        {"action": "verify_parse", "description": "Verify AST parse succeeds"},
        {"action": "verify_import", "description": "Verify module imports cleanly"},
    ],
    "import_error": [
        {"action": "read_file", "description": "Read the file with import error"},
        {"action": "check_dependency", "description": "Check if dependency exists"},
        {"action": "fix_import", "description": "Fix import path or add dependency"},
        {"action": "verify_import", "description": "Verify import succeeds"},
    ],
    "config_error": [
        {"action": "read_config", "description": "Read the config file"},
        {"action": "fix_config", "description": "Fix configuration"},
        {"action": "verify_config", "description": "Verify config loads correctly"},
    ],
    "missing_dependency": [
        {"action": "identify_dependency", "description": "Identify missing dependency"},
        {"action": "install_dependency", "description": "Install or add to requirements"},
        {"action": "verify_import", "description": "Verify import succeeds"},
    ],
    "failing_test": [
        {"action": "read_test", "description": "Read the failing test"},
        {"action": "analyze_failure", "description": "Analyze root cause of failure"},
        {"action": "fix_code", "description": "Fix the underlying code"},
        {"action": "run_test", "description": "Run the failing test"},
        {"action": "run_related", "description": "Run related tests for regression"},
    ],
    "lint_error": [
        {"action": "read_file", "description": "Read the file with lint error"},
        {"action": "apply_lint_fix", "description": "Apply auto-format or lint fix"},
        {"action": "verify_lint", "description": "Verify lint passes"},
    ],
    "window_matcher_failure": [
        {"action": "read_file", "description": "Read app_engine.py"},
        {"action": "analyze_pattern", "description": "Analyze window matching"},
        {"action": "fix_matcher", "description": "Add window title mapping"},
        {"action": "verify_pattern", "description": "Verify matcher covers target"},
    ],
    "hallucinated_tool_call": [
        {"action": "read_mcp_config", "description": "Read MCP config"},
        {"action": "check_tool_name", "description": "Check tool name in registry"},
        {"action": "fix_tool_name", "description": "Correct tool name or add alias"},
        {"action": "verify_tool", "description": "Verify tool resolves correctly"},
    ],
    "dead_code": [
        {"action": "read_file", "description": "Read the file"},
        {"action": "analyze_unused", "description": "Analyze unused imports/variables"},
        {"action": "remove_dead", "description": "Remove dead code"},
        {"action": "verify_import", "description": "Verify module still works"},
    ],
}


class RepairPlanner:

    def __init__(self, policy: RepairPolicy):
        self.policy = policy

    def build_repair_plan(self, issue: Issue) -> Optional[RepairPlan]:
        templates = _STEP_TEMPLATES.get(issue.type)
        if not templates:
            return None

        steps = [dict(s, file=issue.filepath) for s in templates]
        tier = issue.suggested_tier
        risk = "low"
        if tier >= 2:
            risk = "medium"
        if tier >= 3:
            risk = "high"

        plan_id = f"plan_{int(time.time())}_{hashlib.md5(issue.issue_id.encode()).hexdigest()[:8]}"

        return RepairPlan(
            plan_id=plan_id,
            issue_type=issue.type,
            summary=f"Fix {issue.type}: {issue.summary}",
            steps=steps,
            target_files=[issue.filepath] if issue.filepath else [],
            tier=tier,
            requires_tests=tier >= 1,
            requires_branch=tier >= 2,
            estimated_risk=risk,
        )

    def build_repair_plan_raw(self, issue_type: str, summary: str, filepath: str = "") -> Optional[RepairPlan]:
        fake_issue = Issue(type=issue_type, summary=summary, filepath=filepath)
        return self.build_repair_plan(fake_issue)
