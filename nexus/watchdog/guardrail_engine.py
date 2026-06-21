"""
FRIDAY — Guardrail Engine (Phase 11: SAFE/POWER/DEV + OTel Spans)
==================================================================
Enforces tool_policies.json at runtime:
- SAFE  → only low-risk tools, no human approval needed
- POWER → all tools, high-risk ones need human approval
- DEV   → all tools, no approval, coding-optimized

Also integrates with observability for audit logging + OTel spans.
"""
import json, os, logging, time
from typing import List, Any, Optional

logger = logging.getLogger("FRIDAY.Guardrails")

POLICIES_PATH = "system_internal/config/tool_policies.json"


class GuardrailEngine:
    """
    Runtime enforcement of FRIDAY's operating modes.
    Every tool call goes through this gate before execution.
    """

    def __init__(self):
        self.policies   = self._load_policies()
        self.mode       = "POWER"          # default — override via set_mode()
        self.audit_log  = []               # in-memory audit trail
        logger.info(f"🛡️  Guardrail Engine loaded. Current mode: {self.mode}")

    def _load_policies(self) -> dict:
        if os.path.exists(POLICIES_PATH):
            with open(POLICIES_PATH) as f:
                return json.load(f).get("modes", {})
        logger.warning("tool_policies.json not found — using permissive defaults")
        return {
            "SAFE":  {"allowed_tools": ["browse_the_web"], "requires_human_approval": False, "high_risk_tools": []},
            "POWER": {"allowed_tools": ["ALL"],            "requires_human_approval": True,  "high_risk_tools": ["execute_system_command"]},
            "DEV":   {"allowed_tools": ["ALL"],            "requires_human_approval": False, "high_risk_tools": []},
        }

    def set_mode(self, mode: str) -> str:
        """Switch operating mode. Returns confirmation."""
        mode = mode.upper()
        if mode not in self.policies:
            return f"❌ Unknown mode '{mode}'. Available: {list(self.policies.keys())}"
        self.mode = mode
        policy    = self.policies[mode]
        logger.info(f"🛡️  Mode switched to: {mode}")
        return (
            f"🛡️  FRIDAY MODE: {mode}\n"
            f"   {policy.get('description', '')}\n"
            f"   Human approval: {'✅ Required for high-risk' if policy.get('requires_human_approval') else '❌ Not required'}\n"
            f"   Max context: {policy.get('max_context_tokens', '∞')} tokens\n"
            f"   Preferred model: {policy.get('preferred_model', 'auto')}"
        )

    def get_mode(self) -> str:
        return self.mode

    def filter_tools(self, all_tools: List[Any]) -> List[Any]:
        """
        Filter tool list based on current mode's allowed_tools policy.
        Returns allowed subset.
        """
        policy  = self.policies.get(self.mode, {})
        allowed = policy.get("allowed_tools", ["ALL"])

        if "ALL" in allowed:
            filtered = all_tools
        else:
            filtered = [t for t in all_tools
                        if hasattr(t, "name") and t.name in allowed]

        logger.debug(f"🛡️  Mode {self.mode}: {len(filtered)}/{len(all_tools)} tools allowed")
        return filtered

    def check_tool(self, tool_name: str, auto_approve: bool = False) -> dict:
        """
        Check if a specific tool is allowed in current mode.
        For high-risk tools in POWER mode: requests human approval.

        Returns:
            {"allowed": bool, "approved": bool, "reason": str}
        """
        from nexus.observability.tracer import trace
        policy     = self.policies.get(self.mode, {})
        allowed    = policy.get("allowed_tools", ["ALL"])
        high_risk  = policy.get("high_risk_tools", [])
        needs_appr = policy.get("requires_human_approval", False)

        with trace("guardrail.check_tool", {
            "guardrail.tool": tool_name,
            "guardrail.mode": self.mode,
            "guardrail.allowed": "ALL" in allowed or tool_name in allowed,
            "guardrail.high_risk": tool_name in high_risk,
        }, span_type="guardrail"):
            if "ALL" not in allowed and tool_name not in allowed:
                result = {"allowed": False, "approved": False,
                          "reason": f"Tool '{tool_name}' blocked in {self.mode} mode"}
                self._audit(tool_name, "BLOCKED", result["reason"])
                return result

            if tool_name in high_risk and needs_appr and not auto_approve:
                if self._request_human_approval(tool_name):
                    result = {"allowed": True, "approved": True, "reason": "Human approved"}
                else:
                    result = {"allowed": False, "approved": False, "reason": "Human denied"}
                self._audit(tool_name, "APPROVED" if result["approved"] else "DENIED", result["reason"])
                return result

            result = {"allowed": True, "approved": True, "reason": f"Allowed in {self.mode} mode"}
            self._audit(tool_name, "ALLOWED", result["reason"])
            return result

    def _request_human_approval(self, tool_name: str) -> bool:
        """
        CLI approval prompt for high-risk tool in POWER mode.
        In production: replace with GUI dialog / webhook.
        """
        print(f"\n⚠️  FRIDAY POWER MODE — High-Risk Tool Request")
        print(f"   Tool: {tool_name}")
        print(f"   This action requires explicit approval.")
        try:
            resp = input("   Approve? [y/N]: ").strip().lower()
            return resp in ("y", "yes", "approve")
        except (EOFError, KeyboardInterrupt):
            return False  # Deny on interrupt

    def _audit(self, tool_name: str, action: str, reason: str):
        """Append to in-memory audit log (also persisted by observability)."""
        entry = {
            "timestamp": time.time(),
            "mode":      self.mode,
            "tool":      tool_name,
            "action":    action,
            "reason":    reason,
        }
        self.audit_log.append(entry)
        # Keep last 1000 entries
        if len(self.audit_log) > 1000:
            self.audit_log = self.audit_log[-1000:]

    def get_audit_log(self, limit: int = 20) -> str:
        """Return recent audit log entries."""
        recent = self.audit_log[-limit:]
        if not recent:
            return "📋 Audit log is empty."

        lines = [f"🛡️  Guardrail Audit Log (last {len(recent)} entries):"]
        for e in reversed(recent):
            ts  = time.strftime("%H:%M:%S", time.localtime(e["timestamp"]))
            lines.append(f"  [{ts}] {e['action']:<8} {e['tool']:<30} ({e['mode']})")
        return "\n".join(lines)

    def get_mode_info(self) -> str:
        """Return current mode details."""
        policy = self.policies.get(self.mode, {})
        allowed = policy.get("allowed_tools", ["ALL"])
        high    = policy.get("high_risk_tools", [])
        return (
            f"🛡️  Current Mode: {self.mode}\n"
            f"   Description  : {policy.get('description', 'N/A')}\n"
            f"   Allowed Tools: {'ALL ✅' if 'ALL' in allowed else str(len(allowed)) + ' tools'}\n"
            f"   High-Risk    : {', '.join(high) if high else 'none'}\n"
            f"   Approval Req : {'✅ Yes' if policy.get('requires_human_approval') else '❌ No'}\n"
            f"   Max Tokens   : {policy.get('max_context_tokens', '∞')}\n"
            f"   Pref Model   : {policy.get('preferred_model', 'auto')}\n"
            f"   Audit entries: {len(self.audit_log)}"
        )


# Global singleton
guardrail = GuardrailEngine()
