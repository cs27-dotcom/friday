"""
FRIDAY Verification + Recovery Engine
======================================
Observe → Act → Verify → Recover loop.
Desktop: UIA-based verification.
Web: Playwright-based verification with state classification.
"""
import logging
import time
from typing import Callable, Optional

logger = logging.getLogger("FRIDAY.VerifyEngine")


class VerifyRecoverEngine:
    def __init__(self):
        self._desktop = None
        self._web = None

    def _get_desktop(self):
        if self._desktop is None:
            from action.desktop.uia_engine import desktop_service
            self._desktop = desktop_service
        return self._desktop

    def _get_web(self):
        if self._web is None:
            from action.web.web_engine import web_agent
            self._web = web_agent
        return self._web

    def verify_desktop(self, expected: dict, timeout: float = 3.0) -> dict:
        """Verify desktop state after an action."""
        return self._get_desktop().verify_after_action("desktop", expected, timeout)

    def verify_web(self, expected_url_contains: str = "", expected_text: str = "",
                   timeout: float = 3.0) -> dict:
        """Verify web page state with state classification."""
        agent = self._get_web()
        if not agent.is_running:
            return {"passed": [], "failed": ["Browser not running"]}
        checks = agent.verify_state(expected_url_contains, expected_text, timeout=timeout)
        state = agent.classify_page_state()
        checks["page_state"] = state
        return checks

    def safe_desktop_click(self, element_name: str = "", automation_id: str = "",
                           max_retries: int = 2) -> str:
        """Desktop click with recovery loop."""
        svc = self._get_desktop()
        return svc.safe_execute(
            lambda: svc.click(element_name, automation_id),
            name=element_name, automation_id=automation_id, max_retries=max_retries,
        )

    def execute_with_verify(self, action_fn: Callable, verify_fn: Callable,
                            recovery_fn: Optional[Callable] = None,
                            max_attempts: int = 3) -> str:
        """Generic execute → verify → recover loop.
        
        Args:
            action_fn: The action to execute
            verify_fn: Returns dict with 'passed' and 'failed' lists
            recovery_fn: Optional recovery callback
            
        Returns:
            Result string
        """
        for attempt in range(max_attempts):
            result = action_fn()

            if "failed" in result.lower() or "error" in result.lower():
                if attempt < max_attempts - 1:
                    logger.info(f"Recovery attempt {attempt + 1}: action failed, retrying...")
                    time.sleep(0.3 * (attempt + 1))
                    if recovery_fn:
                        recovery_fn()
                    continue
                return f"Failed after {max_attempts} attempts: {result}"

            checks = verify_fn()
            if not checks.get("failed"):
                return result

            logger.info(f"Verification failed ({len(checks.get('failed', []))} issues), attempt {attempt + 1}")
            if attempt < max_attempts - 1:
                time.sleep(0.5 * (attempt + 1))
                if recovery_fn:
                    recovery_fn()
                continue

            return f"Action succeeded but verification failed: {'; '.join(checks.get('failed', []))}"

        return "Max attempts reached"


verify_engine = VerifyRecoverEngine()
