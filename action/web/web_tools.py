"""
FRIDAY Web Tools — Playwright-based browser automation.
All tools use DOM/ARIA selectors (testid > role+name > label > text).
Every action auto-verifies. Recovery ladder built-in.
"""
import logging
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.WebTools")


def _agent():
    from action.web.web_engine import web_agent
    return web_agent


# ── Session Management ───────────────────────────────────────────────────

@tool
def web_start(headless: bool = False, session_id: str = "default") -> str:
    """
    Start the web browser with session persistence.
    Cookies/login state are saved/restored automatically per session_id.
    
    headless: Set True to run without visible window
    session_id: Named session for cookie persistence (default: 'default')
    
    Example: web_start() or web_start(session_id='shopping')
    """
    return _agent().start(headless=headless, session_id=session_id)


@tool
def web_stop(save_session: bool = True) -> str:
    """
    Close the browser and save session (cookies + localStorage).
    Next web_start(session_id=...) will restore the session.
    """
    return _agent().stop(save_session=save_session)


@tool
def web_save_session(session_id: str = "") -> str:
    """
    Save current browser session (cookies, localStorage, sessionStorage).
    Use named sessions for different workflows (e.g., 'shopping', 'email', 'social').
    
    session_id: Name for this session (default: current session name)
    Example: web_save_session('logged_in')
    """
    return _agent().save_session(session_id or None)


@tool
def web_list_sessions() -> str:
    """List all saved browser sessions with their sizes."""
    return _agent().list_sessions()


# ── Navigation ───────────────────────────────────────────────────────────

@tool
def web_navigate(url: str, expected_url: str = "", expected_text: str = "") -> str:
    """
    Navigate the browser to a URL. Auto-verifies expected URL/text after load.
    
    url: Full URL or domain (e.g., 'google.com' or 'https://github.com')
    expected_url: Optional — verify URL contains this after navigation
    expected_text: Optional — verify this text appears on the page
    
    Example: web_navigate('google.com')
             web_navigate('amazon.in', expected_url='amazon', expected_text='Hello')
    """
    return _agent().navigate(url, expected_url=expected_url, expected_text=expected_text)


@tool
def web_current_url() -> str:
    """Get the current URL of the browser page."""
    return _agent().get_url()


@tool
def web_page_title() -> str:
    """Get the title of the current browser page."""
    return _agent().get_title()


# ── Actions with Auto-Verify + Recovery ──────────────────────────────────

@tool
def web_click(text: str = "", css: str = "", role: str = "",
              aria_label: str = "", testid: str = "", label: str = "",
              expected_url: str = "", expected_text: str = "") -> str:
    """
    Click an element. Uses priority selectors: testid > role+name > label > text > css.
    Auto-waits for visibility + stability. Retries with alternate selectors on failure.
    Auto-verifies expected URL/text after click.
    
    text: Visible text of the element (e.g., 'Submit', 'Login', 'Next')
    css: CSS selector (last resort)
    role: ARIA role (e.g., 'button', 'link', 'menuitem')
    testid: data-testid attribute (most stable)
    label: aria-label attribute
    expected_url: Verify URL after click
    expected_text: Verify text on page after click
    
    Example: web_click('Search')
             web_click(role='button', label='Close')
             web_click('Save', expected_url='settings')
    """
    return _agent().click(text=text, css=css, role=role, aria_label=aria_label,
                          testid=testid, label=label,
                          expected_url=expected_url, expected_text=expected_text)


@tool
def web_fill(text: str = "", css: str = "", aria_label: str = "",
             placeholder: str = "", value: str = "", testid: str = "",
             label: str = "", expected_url: str = "", expected_text: str = "") -> str:
    """
    Fill text into an input field. Uses priority selectors.
    Auto-verifies expected state after fill.
    
    text: Label text near the input (e.g., 'Search', 'Email', 'Password')
    placeholder: Placeholder text of the input
    aria_label: ARIA label of the input
    testid: data-testid attribute (most stable)
    value: The text to type
    
    Example: web_fill('Search', value='python tutorial')
             web_fill(placeholder='Enter email', value='test@example.com')
    """
    return _agent().fill(text=text, css=css, aria_label=aria_label,
                         placeholder=placeholder, value=value,
                         testid=testid, label=label,
                         expected_url=expected_url, expected_text=expected_text)


@tool
def web_select(text: str = "", css: str = "", value: str = "",
               label: str = "") -> str:
    """
    Select an option from a dropdown/select element.
    
    text: Visible text or label of the select element
    value: Option value to select
    label: aria-label of the select
    
    Example: web_select('Country', value='India')
    """
    return _agent().select_option(text=text, css=css, value=value, label=label)


@tool
def web_wait(selector: str = "", seconds: float = 2.0, state: str = "visible") -> str:
    """
    Wait for an element to appear or wait N seconds.
    
    selector: CSS selector to wait for (empty = just wait N seconds)
    seconds: Time to wait
    state: Element state to wait for ('visible', 'attached', 'hidden')
    
    Example: web_wait('.result') or web_wait(seconds=3)
    """
    return _agent().wait_for(selector, seconds, state)


@tool
def web_scroll(direction: str = "down", amount: int = 500) -> str:
    """
    Scroll the page up or down.
    
    direction: 'down' or 'up'
    amount: Pixels to scroll
    
    Example: web_scroll('down', 300)
    """
    return _agent().scroll(direction, amount)


@tool
def web_press_key(key: str = "Enter") -> str:
    """
    Press a keyboard key (Enter, Tab, Escape, ArrowDown, etc.)
    
    key: Key name (Enter, Tab, Escape, ArrowDown, ArrowUp, etc.)
    
    Example: web_press_key('Enter') or web_press_key('Tab')
    """
    return _agent().press_key(key)


# ── Content Extraction ───────────────────────────────────────────────────

@tool
def web_get_text(selector: str = "body") -> str:
    """
    Extract visible text from the current page or a specific element.
    
    selector: CSS selector (default: 'body' = entire page)
    
    Example: web_get_text() or web_get_text('h1') or web_get_text('.result')
    """
    return _agent().get_text_content() if selector == "body" else _agent().extract_text(selector)


@tool
def web_extract_structured() -> str:
    """
    Extract structured data from current page: URL, title, links, inputs, images.
    Better than raw text for understanding page structure.
    """
    return _agent().extract_structured()


@tool
def web_list_elements(selector: str = "button, a, input, textarea, select, [role=button]") -> str:
    """
    List all interactive elements on the current page.
    Shows tag, text, role, aria_label, testid, and visibility.
    
    selector: CSS selector to filter elements (optional)
    
    Example: web_list_elements() or web_list_elements('button')
    """
    agent = _agent()
    elements = agent.get_page_elements(selector)
    if not elements:
        return "No interactive elements found."
    lines = [f"Page elements ({len(elements)} found):"]
    for e in elements[:40]:
        parts = []
        if e.get("tag"): parts.append(f"<{e['tag']}>")
        if e.get("text"): parts.append(f"\"{e['text']}\"")
        if e.get("role"): parts.append(f"role={e['role']}")
        if e.get("testid"): parts.append(f"testid={e['testid']}")
        if e.get("aria_label"): parts.append(f"aria=\"{e['aria_label']}\"")
        if e.get("href"): parts.append(f"->{e['href']}")
        lines.append(f"  {' '.join(parts)}")
    if len(elements) > 40:
        lines.append(f"  ... and {len(elements) - 40} more")
    return "\n".join(lines)


# ── Screenshot / Page State ──────────────────────────────────────────────

@tool
def web_screenshot(path: str = "web_screenshot.png") -> str:
    """
    Take a screenshot of the current page.
    
    path: Where to save the PNG file
    Example: web_screenshot('google_home.png')
    """
    return _agent().screenshot(path)


@tool
def web_classify_state() -> str:
    """
    Classify the current page state.
    Detects: success/error/OTP/auth/CAPTCHA/modal/unknown.
    Useful after login/submit to determine what happened.
    
    Example: web_classify_state() -> 'success page' or 'error: invalid password'
    """
    agent = _agent()
    state = agent.classify_page_state()
    lines = [f"Page State: {state['state']}"]
    lines.append(f"URL: {state['url']}")
    lines.append(f"Title: {state['title']}")
    if state['has_modal']:
        lines.append("Modal/Dialog detected on page")
    if len(state['all_states']) > 1:
        lines.append(f"All signals: {', '.join(state['all_states'])}")
    return "\n".join(lines)


# ── Verification ─────────────────────────────────────────────────────────

@tool
def web_verify(expected_url_contains: str = "", expected_text: str = "") -> str:
    """
    Verify the current page state after an action.
    Checks URL and visible text to confirm expected result.
    
    expected_url_contains: Part of the URL expected
    expected_text: Text that should appear on the page
    
    Example: web_verify(expected_url_contains='success', expected_text='Thank you')
    """
    agent = _agent()
    checks = agent.verify_state(expected_url_contains, expected_text)
    if checks.get("failed"):
        return f"Verify failed: {'; '.join(checks['failed'])}"
    return f"Verify passed: {'; '.join(checks.get('passed', ['OK']))}"


# ── Flow Execution ───────────────────────────────────────────────────────

@tool
def web_run_flow(goal: str, headless: bool = False, steps: str = "") -> str:
    """
    Execute a multi-step web workflow with auto-verify + recovery.
    If steps not provided, FRIDAY auto-plans based on the goal.
    
    goal: What you want to do (e.g., 'Search Google for AI news')
    headless: Run without visible window (default: False)
    steps: Optional JSON array of step definitions for precise control.
           Each step: {"type": "navigate|click|fill|wait|verify|extract|checkpoint",
                       "description": "...", "selector": "...", "value": "...",
                       "expected_url": "...", "expected_text": "..."}
    
    Example: web_run_flow('Google par AI news search karo')
             web_run_flow('Login to amazon.in and check orders', headless=True)
    """
    from action.web.web_flow import web_flow as wf

    if steps:
        import json
        try:
            parsed_steps = json.loads(steps)
        except json.JSONDecodeError:
            return f"Invalid steps JSON: {steps}"
    else:
        parsed_steps = wf.plan_flow_from_goal(goal)

    result = wf.execute_flow(goal, parsed_steps, headless=headless)
    return result.summary()


# ── Dialog / Tab Management ──────────────────────────────────────────────

@tool
def web_handle_dialog(accept: bool = True) -> str:
    """
    Accept or dismiss a browser dialog/alert/prompt.
    
    accept: True = OK/Accept, False = Cancel/Dismiss
    Example: web_handle_dialog() or web_handle_dialog(False)
    """
    return _agent().handle_dialog(accept)


@tool
def web_new_tab(url: str = "") -> str:
    """
    Open a new browser tab. Optionally navigate to a URL.
    
    url: Optional URL to load in the new tab
    Example: web_new_tab('https://google.com')
    """
    return _agent().open_new_tab(url)


@tool
def web_switch_tab(index: int = 0) -> str:
    """
    Switch to a different browser tab by index (0 = first tab).
    
    index: Tab number (0-based)
    Example: web_switch_tab(0) or web_switch_tab(1)
    """
    return _agent().switch_to_tab(index)


@tool
def web_step_history() -> str:
    """
    Show the last 20 web actions with their results.
    Useful for debugging multi-step flows.
    """
    history = _agent().get_step_history()
    if not history:
        return "No web actions recorded yet."
    lines = [f"Web Step History ({len(history)} actions):"]
    for i, h in enumerate(history):
        action = h.get("action", "?")
        sel = h.get("selector", h.get("url", ""))
        res = (h.get("result", "") or "")[:60]
        lines.append(f"  {i+1}. {action}: {sel}")
        if res:
            lines.append(f"       -> {res}")
    return "\n".join(lines)


web_tools = [
    web_start, web_stop, web_save_session, web_list_sessions,
    web_navigate, web_current_url, web_page_title,
    web_click, web_fill, web_select, web_wait, web_scroll, web_press_key,
    web_get_text, web_extract_structured, web_list_elements,
    web_screenshot, web_classify_state,
    web_verify, web_run_flow,
    web_handle_dialog, web_new_tab, web_switch_tab,
    web_step_history,
]
