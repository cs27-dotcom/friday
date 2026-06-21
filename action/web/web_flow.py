"""
FRIDAY WebFlow Engine — Multi-step web workflow orchestrator
==============================================================
Pattern: Act → Classify → Verify → Next
Each step is a typed WebStep with selectors, expected outcomes, and recovery.
"""
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger("FRIDAY.WebFlow")


class StepType(Enum):
    NAVIGATE = "navigate"
    CLICK = "click"
    FILL = "fill"
    SELECT = "select"
    EXTRACT = "extract"
    VERIFY = "verify"
    WAIT = "wait"
    SCREENSHOT = "screenshot"
    SCROLL = "scroll"
    KEYPRESS = "keypress"
    CHECKPOINT = "checkpoint"


class StepStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass
class WebStep:
    step_type: StepType
    description: str = ""
    selector: str = ""
    value: str = ""
    expected_url: str = ""
    expected_text: str = ""
    role: str = ""
    label: str = ""
    placeholder: str = ""
    testid: str = ""
    timeout: float = 10.0
    retry_count: int = 2
    is_checkpoint: bool = False
    checkpoint_prompt: str = ""
    status: StepStatus = StepStatus.PENDING
    error: str = ""
    result: str = ""


@dataclass
class WebFlowResult:
    goal: str
    steps: list = field(default_factory=list)
    passed: int = 0
    failed: int = 0
    blocked: int = 0
    session_id: str = "default"
    final_url: str = ""
    final_state: str = ""

    @property
    def success(self) -> bool:
        return self.failed == 0 and self.blocked == 0

    def summary(self) -> str:
        lines = [
            f"Web Flow: {self.goal}",
            f"Session: {self.session_id}",
            f"Steps: {len(self.steps)} total | {self.passed} passed | {self.failed} failed | {self.blocked} blocked",
            f"Final URL: {self.final_url}",
            f"Final State: {self.final_state}",
            f"Status: {'✅ SUCCESS' if self.success else '❌ FAILED' if self.failed else '⏸ BLOCKED'}",
        ]
        for i, s in enumerate(self.steps):
            icon = {"passed": "✅", "failed": "❌", "blocked": "⏸", "running": "▶️", "pending": "⬜"}
            lines.append(f"  {icon.get(s.status.value, '⬜')} Step {i+1}: {s.step_type.value} — {s.description}")
            if s.result:
                lines.append(f"       Result: {s.result[:80]}")
            if s.error:
                lines.append(f"       Error: {s.error[:80]}")
        return "\n".join(lines)


class WebFlowEngine:
    """Orchestrates multi-step web workflows with auto-verify + recovery."""

    def __init__(self):
        self._agent = None

    def _get_agent(self):
        if self._agent is None:
            from action.web.web_engine import web_agent
            self._agent = web_agent
        return self._agent

    def execute_flow(self, goal: str, steps: list, session_id: str = "default",
                     headless: bool = False) -> WebFlowResult:
        """Execute a multi-step web workflow.
        
        Args:
            goal: Human-readable goal description
            steps: List of dicts with step definitions
            session_id: Session for cookie persistence
            headless: Run browser headless
            
        Returns:
            WebFlowResult with step-by-step outcomes
        """
        agent = self._get_agent()
        result = WebFlowResult(goal=goal, session_id=session_id)
        parsed_steps = []

        for s in steps:
            if isinstance(s, dict):
                st = s.get("type", "click")
                parsed_steps.append(WebStep(
                    step_type=StepType(st),
                    description=s.get("description", st),
                    selector=s.get("selector", ""),
                    value=s.get("value", ""),
                    expected_url=s.get("expected_url", ""),
                    expected_text=s.get("expected_text", ""),
                    role=s.get("role", ""),
                    label=s.get("label", ""),
                    placeholder=s.get("placeholder", ""),
                    testid=s.get("testid", ""),
                    timeout=s.get("timeout", 10.0),
                    retry_count=s.get("retry_count", 2),
                    is_checkpoint=s.get("checkpoint", False),
                    checkpoint_prompt=s.get("checkpoint_prompt", ""),
                ))
            elif isinstance(s, WebStep):
                parsed_steps.append(s)

        if not agent.is_running:
            start_r = agent.start(headless=headless, session_id=session_id)
            logger.info(f"WebFlow: {start_r}")

        for step in parsed_steps:
            result.steps.append(step)

            if step.status != StepStatus.PENDING:
                continue

            step.status = StepStatus.RUNNING
            logger.info(f"WebFlow Step [{step.step_type.value}]: {step.description}")

            if step.is_checkpoint:
                result.blocked += 1
                step.status = StepStatus.BLOCKED
                step.result = f"Checkpoint: {step.checkpoint_prompt}"
                continue

            try:
                output = self._execute_step(step, agent)
                step.result = output

                # Auto-verify if expected state provided
                if step.expected_url or step.expected_text:
                    verify = agent.verify_state(step.expected_url, step.expected_text)
                    if verify.get("failed"):
                        step.status = StepStatus.FAILED
                        step.error = f"Verify: {'; '.join(verify['failed'])}"
                        result.failed += 1
                        continue

                step.status = StepStatus.PASSED
                result.passed += 1

            except Exception as e:
                step.status = StepStatus.FAILED
                step.error = str(e)
                result.failed += 1
                logger.error(f"WebFlow step failed: {e}")

        result.final_url = agent.get_url() if agent.is_running else ""
        result.final_state = agent.classify_page_state().get("state", "unknown") if agent.is_running else "stopped"

        return result

    def _execute_step(self, step: WebStep, agent) -> str:
        """Execute a single typed step."""
        from action.web.web_engine import web_agent as agent_ref

        kwargs = {
            "timeout": step.timeout,
            "expected_url": step.expected_url,
            "expected_text": step.expected_text,
        }

        if step.step_type == StepType.NAVIGATE:
            return agent.navigate(step.value or step.selector, **kwargs)

        if step.step_type == StepType.CLICK:
            return agent.click(
                text=step.selector, role=step.role, label=step.label or step.role,
                testid=step.testid, **kwargs
            )

        if step.step_type == StepType.FILL:
            return agent.fill(
                text=step.selector, label=step.label or step.role,
                placeholder=step.placeholder, testid=step.testid,
                value=step.value, **kwargs
            )

        if step.step_type == StepType.SELECT:
            return agent.select_option(text=step.selector, value=step.value, label=step.label)

        if step.step_type == StepType.EXTRACT:
            return agent.extract_text(step.selector or "body")

        if step.step_type == StepType.VERIFY:
            v = agent.verify_state(step.expected_url, step.expected_text)
            if v.get("failed"):
                return f"Verify failed: {'; '.join(v['failed'])}"
            return f"Verify passed: {'; '.join(v.get('passed', ['OK']))}"

        if step.step_type == StepType.WAIT:
            return agent.wait_for(step.selector, step.timeout)

        if step.step_type == StepType.SCREENSHOT:
            return agent.screenshot(step.value or "flow_screenshot.png")

        if step.step_type == StepType.SCROLL:
            return agent.scroll(step.value or "down")

        if step.step_type == StepType.KEYPRESS:
            return agent.press_key(step.value or "Enter")

        return f"Unknown step type: {step.step_type}"

    def plan_flow_from_goal(self, goal: str) -> list:
        """Auto-plan a WebFlow from a natural language goal.
        
        Uses keyword patterns to generate structured steps.
        For complex goals, use the LLM planner instead.
        """
        goal_lower = goal.lower()
        steps = []

        # Extract search query if present
        search_keywords = ["search", "find", "look up", "google", "search for"]
        search_query = ""
        for kw in search_keywords:
            if kw in goal_lower:
                search_query = goal.split(kw, 1)[-1].strip().strip('"').strip("'")
                break

        if any(w in goal_lower for w in ["google", "search web", "find on internet"]):
            steps.append({"type": "navigate", "description": "Go to Google", "value": "https://google.com", "expected_url": "google"})
            if search_query:
                steps.append({"type": "fill", "description": f"Search for {search_query}", "selector": "Search", "value": search_query, "role": "combobox", "label": "Search"})
                steps.append({"type": "click", "description": "Click Google Search", "selector": "Google Search", "expected_url": "search"})

        elif any(w in goal_lower for w in ["login", "sign in"]):
            steps.append({"type": "navigate", "description": "Go to login page", "value": goal, "expected_url": "login"})
            steps.append({"type": "checkpoint", "description": "Enter credentials", "checkpoint": True, "checkpoint_prompt": "User needs to enter login credentials"})

        elif any(w in goal_lower for w in ["youtube", "video", "watch"]):
            steps.append({"type": "navigate", "description": "Go to YouTube", "value": "https://youtube.com", "expected_url": "youtube"})
            if search_query:
                steps.append({"type": "fill", "description": f"Search {search_query}", "selector": "Search", "value": search_query, "placeholder": "Search"})
                steps.append({"type": "click", "description": "Search button", "selector": "Search", "role": "button"})

        elif any(w in goal_lower for w in ["amazon", "flipkart", "shop", "buy"]):
            site = "amazon" if "amazon" in goal_lower else "flipkart" if "flipkart" in goal_lower else "amazon"
            steps.append({"type": "navigate", "description": f"Go to {site}", "value": f"https://www.{site}.com", "expected_url": site})
            if search_query:
                steps.append({"type": "fill", "description": f"Search {search_query}", "selector": "Search", "value": search_query, "placeholder": "Search"})
                steps.append({"type": "click", "description": "Search button", "selector": "Go", "role": "button"})

        if not steps:
            steps.append({"type": "navigate", "description": "Go to URL", "value": goal, "expected_url": goal.split()[0] if " " not in goal else ""})

        steps.append({"type": "extract", "description": "Extract page content", "selector": "body"})
        return steps


web_flow = WebFlowEngine()
