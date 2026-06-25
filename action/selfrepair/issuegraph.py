import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from action.selfrepair.policies import ISSUE_TIERS


@dataclass
class Issue:
    issue_id: str = ""
    type: str = "unknown"
    severity: int = 3
    summary: str = ""
    detail: str = ""
    filepath: str = ""
    lineno: int = 0
    source: str = ""
    context: str = ""
    timestamp: float = field(default_factory=time.time)
    suggested_tier: int = 3
    metadata: dict = field(default_factory=dict)


_NORMALIZERS = {
    "SyntaxError": "syntax_error",
    "ImportError": "import_error",
    "ModuleNotFoundError": "import_error",
    "IndentationError": "syntax_error",
    "TabError": "syntax_error",
    "TypeError": "type_error",
    "NameError": "type_error",
    "AttributeError": "type_error",
    "KeyError": "type_error",
    "IndexError": "type_error",
    "ValueError": "type_error",
    "FileNotFoundError": "config_error",
    "TimeoutError": "timeout_error",
    "ConnectionError": "timeout_error",
    "OSError": "runtime_error",
    "RuntimeError": "runtime_error",
    "AssertionError": "failing_test",
    "PermissionError": "sandbox_policy_violation",
    "subprocess.CalledProcessError": "runtime_error",
    "json.JSONDecodeError": "config_error",
}

_KEYWORD_MAP = [
    (r"cannot import|no module named|import error", "import_error"),
    (r"invalid syntax|unexpected indent|expected an indent", "syntax_error"),
    (r"is not defined|undefined name|not defined", "type_error"),
    (r"no attribute|has no attribute|object has no attribute", "type_error"),
    (r"expected.*but found|type mismatch|cannot be converted", "type_error"),
    (r"test.*failed|FAILED|AssertionError|assert.*failed", "failing_test"),
    (r"timeout|timed out|deadline exceeded", "timeout_error"),
    (r"dead code|unused import|unused variable|imported but unused", "dead_code"),
    (r"WINDOW_MATCH_FAIL|window.*not found|SetForegroundWindow", "window_matcher_failure"),
    (r"MCP_TOOL_NOT_FOUND|MCP_SESSION_LOST|MCP_CONNECTION", "hallucinated_tool_call"),
    (r"sandbox.*block|restricted.*import|policy.*violation", "sandbox_policy_violation"),
    (r"alignment.*veto|drift.*detected|constitution.*tampered", "alignment_drift"),
    (r"guardrail.*block|injection.*detected|output.*leak", "guardrail_bypass"),
    (r"no such option|unrecognized argument|missing required", "config_error"),
    (r"dependency.*not found|package.*not installed|pip.*error", "missing_dependency"),
    (r"lint.*error|E\d{3}|W\d{3}|F\d{3}", "lint_error"),
]


class IssueGraph:

    def __init__(self):
        self.issues: list[Issue] = []
        self._classified: dict[str, list[Issue]] = {}

    def normalize(self, error_text: str, filepath: str = "") -> str:
        for pattern, category in _KEYWORD_MAP:
            if re.search(pattern, error_text, re.IGNORECASE):
                return category

        exc_match = re.search(r"(\w+(?:Error|Exception|Warning|Failure))", error_text)
        if exc_match:
            return _NORMALIZERS.get(exc_match.group(1), "runtime_error")

        return "runtime_error"

    def add_issue(self, issue: Issue):
        issue.suggested_tier = ISSUE_TIERS.get(issue.type, 3)
        issue.issue_id = f"{issue.type}_{int(issue.timestamp)}_{len(self.issues)}"
        self.issues.append(issue)
        self._classified.setdefault(issue.type, []).append(issue)

    def add_from_health(self, check_name: str, errors: list[dict]):
        for err in errors:
            issue = Issue(
                type=self.normalize(err.get("error", ""), err.get("file", "")),
                summary=err.get("summary", err.get("error", "")),
                detail=err.get("detail", err.get("error", "")),
                filepath=err.get("file", ""),
                lineno=err.get("line", 0),
                source=check_name,
                context=err.get("context", ""),
                metadata=err,
            )
            self.add_issue(issue)

    def prioritize(self) -> list[Issue]:
        sorted_issues = sorted(self.issues, key=lambda x: (x.suggested_tier, x.severity))
        return sorted_issues

    def by_type(self, issue_type: str) -> list[Issue]:
        return self._classified.get(issue_type, [])

    def by_tier(self, max_tier: int) -> list[Issue]:
        return [i for i in self.issues if i.suggested_tier <= max_tier]

    def summary(self) -> dict:
        counts = {}
        for issue in self.issues:
            counts[issue.type] = counts.get(issue.type, 0) + 1
        return {
            "total": len(self.issues),
            "by_type": counts,
            "by_tier": {
                str(t): len(self.by_tier(t)) for t in sorted(set(i.suggested_tier for i in self.issues))
            },
        }

    def clear(self):
        self.issues.clear()
        self._classified.clear()
