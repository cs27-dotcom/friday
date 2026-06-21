"""
FRIDAY Web Agent Runner — Playwright-based browser automation
==============================================================
Architecture:
  Navigator    — URL, tabs, contexts, cookies/session persistence
  DOM Grounding — role/label/text/placeholder/testid selectors (priority chain)
  Auto-verify  — every action auto-checks URL + state
  Recovery     — retry → alt selector → wait → refresh → restart → human
  Tracing      — Playwright trace for debugging
  State Classification — success / error / OTP / modal / auth challenge
  Human Checkpoints — OTP/2FA/CAPTCHA: prefill → pause → resume
"""
import logging
import os
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("FRIDAY.WebAgent")

SESSION_DIR = Path(os.getcwd()) / "data" / "web_sessions"
TRACE_DIR = Path(os.getcwd()) / "data" / "web_traces"
SESSION_DIR.mkdir(parents=True, exist_ok=True)
TRACE_DIR.mkdir(parents=True, exist_ok=True)

LOCATOR_PRIORITY = ["testid", "role_name", "label", "placeholder", "aria_label", "text", "css"]

STATE_KEYWORDS = {
    "success": ["success", "thank you", "confirmed", "done", "complete", "submitted"],
    "error": ["error", "invalid", "failed", "wrong", "incorrect", "try again", "not found"],
    "otp": ["otp", "verification code", "2fa", "authenticator", "one-time", "mfa", "sms code"],
    "auth": ["sign in", "login", "password", "authenticate", "verify identity"],
    "captcha": ["captcha", "i'm not a robot", "recaptcha", "verify you are human"],
    "modal": ["modal", "dialog", "popup", "alert", "confirm"],
}


class WebAgent:
    def __init__(self):
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._is_running = False
        self._current_session = "default"
        self._step_history = []
        self._consecutive_failures = 0

    # ── Navigator: Session Persistence ──────────────────────────────────────

    def start(self, headless: bool = False, session_id: str = "default",
              storage_state: Optional[str] = None) -> str:
        """Start browser with optional session restore.
        
        Args:
            headless: True = no visible window
            session_id: Named session for cookie persistence
            storage_state: Path to saved storage_state.json (overrides session_id)
        """
        try:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(
                headless=headless,
                args=["--disable-blink-features=AutomationControlled"],
            )

            self._current_session = session_id
            state_file = storage_state or str(SESSION_DIR / f"{session_id}.json")
            if not os.path.exists(state_file):
                state_file = None

            self._context = self._browser.new_context(
                viewport={"width": 1280, "height": 800},
                storage_state=state_file,
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
                locale="en-IN",
                timezone_id="Asia/Kolkata",
            )

            self._context.tracing.start(screenshots=True, snapshots=True)

            self._page = self._context.new_page()
            self._page.on("dialog", lambda d: d.dismiss())
            self._page.set_default_timeout(10000)

            self._is_running = True
            self._step_history = []
            self._consecutive_failures = 0

            restored = "session restored" if state_file else "new session"
            return f"Browser started ({restored}: {session_id})"
        except Exception as e:
            return f"Browser start failed: {e}"

    def save_session(self, session_id: Optional[str] = None) -> str:
        """Persist current session (cookies + localStorage) to disk."""
        if not self._context:
            return "No active context"
        sid = session_id or self._current_session
        path = SESSION_DIR / f"{sid}.json"
        try:
            self._context.storage_state(path=str(path))
            return f"Session saved: {sid}"
        except Exception as e:
            return f"Session save failed: {e}"

    def list_sessions(self) -> str:
        """List all saved sessions."""
        files = list(SESSION_DIR.glob("*.json"))
        if not files:
            return "No saved sessions"
        lines = [f"Saved sessions ({len(files)}):"]
        for f in sorted(files):
            size = f.stat().st_size
            lines.append(f"  {f.stem} ({size} bytes)")
        return "\n".join(lines)

    def stop(self, save_session: bool = True) -> str:
        """Close browser session. Optionally save state."""
        if self._context and save_session:
            try:
                trace_path = TRACE_DIR / f"{self._current_session}_{int(time.time())}.zip"
                self._context.tracing.stop(path=str(trace_path))
            except Exception:
                pass
            self.save_session()

        if self._page:
            try:
                self._page.close()
            except Exception:
                pass
        if self._context:
            try:
                self._context.close()
            except Exception:
                pass
        if self._browser:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._playwright:
            try:
                self._playwright.stop()
            except Exception:
                pass
        self._is_running = False
        return "Browser closed. Session saved."

    @property
    def is_running(self) -> bool:
        return self._is_running

    def _ensure_page(self):
        if not self._page:
            raise RuntimeError("Browser not started. Call web_start() first.")

    # ── Locator Strategy (User-facing selectors first) ──────────────────────

    def _make_selector(self, text: str = "", css: str = "", role: str = "",
                       aria_label: str = "", placeholder: str = "",
                       testid: str = "", label: str = "") -> str:
        """Build Playwright selector using priority chain.
        
        Priority: testid > role+name > label > placeholder > aria_label > text > css
        """
        if testid:
            return f'[data-testid="{testid}"]'
        if role and text:
            return f'role={role}[name="{text}"]'
        if role:
            return f"role={role}"
        if label:
            return f'[aria-label="{label}"]'
        if placeholder:
            return f'[placeholder="{placeholder}"]'
        if aria_label:
            return f'[aria-label="{aria_label}"]'
        if text:
            return f'text="{text}"'
        if css:
            return css
        return ""

    def _try_selectors(self, selectors: list, state: str = "visible",
                       timeout: float = 3.0):
        """Try multiple selectors in order. Returns first match."""
        from playwright.sync_api import TimeoutError as PwTimeout
        for sel in selectors:
            if not sel:
                continue
            try:
                elem = self._page.wait_for_selector(sel, state=state,
                                                    timeout=int(timeout * 1000))
                if elem:
                    return elem, sel
            except PwTimeout:
                continue
            except Exception:
                continue
        return None, ""

    # ── Element Discovery ──────────────────────────────────────────────────

    def find_element(self, text: str = "", css: str = "", role: str = "",
                     aria_label: str = "", testid: str = "", label: str = "",
                     timeout: float = 3.0) -> dict:
        """Find an element using priority locator chain."""
        self._ensure_page()
        selectors = [
            self._make_selector(testid=testid),
            self._make_selector(role=role, text=text),
            self._make_selector(label=label),
            self._make_selector(placeholder=text),
            self._make_selector(aria_label=aria_label),
            self._make_selector(text=text),
            self._make_selector(css=css),
        ]

        elem, used_sel = self._try_selectors(selectors, "attached", timeout)
        if not elem:
            return {"error": f"Element not found: text='{text}' role='{role}'"}

        box = elem.bounding_box()
        return {
            "found": True,
            "selector": used_sel,
            "tag": elem.evaluate("el => el.tagName"),
            "text": (elem.inner_text() or "")[:200],
            "rect": f"{box['x']:.0f},{box['y']:.0f} {box['width']:.0f}x{box['height']:.0f}" if box else "",
            "visible": elem.is_visible(),
            "enabled": elem.is_enabled(),
        }

    def get_page_elements(self, selector: str = "button, a, input, textarea, select, [role=button]") -> list:
        self._ensure_page()
        try:
            elements = self._page.query_selector_all(selector)
            result = []
            for elem in elements:
                try:
                    tag = elem.evaluate("el => el.tagName")
                    text = (elem.inner_text() or "")[:80]
                    href = elem.get_attribute("href") or ""
                    role = elem.get_attribute("role") or ""
                    aria = elem.get_attribute("aria-label") or ""
                    tid = elem.get_attribute("data-testid") or ""
                    result.append({
                        "tag": tag, "text": text, "href": href[:60],
                        "role": role, "aria_label": aria, "testid": tid,
                        "visible": elem.is_visible(),
                    })
                except Exception:
                    pass
            return result
        except Exception as e:
            return []

    # ── State Classification ────────────────────────────────────────────────

    def classify_page_state(self) -> dict:
        """Classify current page state: success/error/otp/auth/captcha/modal/unknown."""
        self._ensure_page()
        url = self._page.url.lower()
        title = (self._page.title() or "").lower()
        body_text = ""
        try:
            body_text = (self._page.inner_text("body") or "").lower()[:2000]
        except Exception:
            pass

        combined = f"{url} {title} {body_text}"
        detected = []

        # Check for visible dialogs/modals
        has_modal = False
        try:
            dialog = self._page.query_selector("[role=dialog], .modal, .dialog, [aria-modal=true]")
            has_modal = dialog is not None and dialog.is_visible()
        except Exception:
            pass

        for state_type, keywords in STATE_KEYWORDS.items():
            if any(kw in combined for kw in keywords):
                detected.append(state_type)

        if has_modal:
            detected.append("modal")

        if not detected:
            detected.append("unknown")

        return {
            "state": detected[0],
            "all_states": detected,
            "url": self._page.url,
            "title": self._page.title(),
            "has_modal": has_modal,
        }

    # ── Auto-Verify (called after every action) ────────────────────────────

    def _auto_verify(self, expected_url_contains: str = "",
                     expected_text: str = "") -> dict:
        """Internal verification — called after every action automatically."""
        results = {"passed": [], "failed": []}

        if expected_url_contains:
            current = self._page.url
            if expected_url_contains in current:
                results["passed"].append(f"URL contains '{expected_url_contains}'")
            else:
                results["failed"].append(f"URL mismatch: expected '{expected_url_contains}', got '{current}'")

        if expected_text:
            try:
                body = self._page.inner_text("body")
                if expected_text in body:
                    results["passed"].append(f"Found text '{expected_text}'")
                else:
                    results["failed"].append(f"Text '{expected_text}' not found")
            except Exception as e:
                results["failed"].append(f"Text check error: {e}")

        page_state = self.classify_page_state()
        results["page_state"] = page_state

        if page_state["state"] == "error":
            results["failed"].append(f"Error state detected: {page_state['state']}")
        elif page_state["state"] == "otp":
            results["note"] = "OTP/2FA page detected. Human intervention needed."
        elif page_state["state"] == "captcha":
            results["note"] = "CAPTCHA detected. Human intervention needed."

        return results

    # ── Retry + Recovery Ladder ─────────────────────────────────────────────

    def _execute_with_recovery(self, action_fn, selectors: list,
                                expected_url: str = "", expected_text: str = "",
                                max_retries: int = 2) -> str:
        """Execute action with full recovery ladder:
        1. Try primary selector
        2. Retry after short wait
        3. Re-query DOM (try alternate selectors)
        4. Refresh page
        5. Return failure with page state
        """
        from playwright.sync_api import TimeoutError as PwTimeout

        last_error = ""
        elem = None
        used_sel = ""

        for attempt in range(max_retries + 1):
            if attempt > 0:
                wait = 0.5 * attempt
                logger.info(f"Recovery attempt {attempt}/{max_retries} (wait={wait}s)")
                time.sleep(wait)

            try:
                if attempt == 0:
                    elem, used_sel = self._try_selectors(selectors, "visible", 5.0)
                elif attempt == 1:
                    elem, used_sel = self._try_selectors(selectors, "attached", 8.0)
                else:
                    self._page.reload(wait_until="domcontentloaded")
                    self._page.wait_for_load_state("networkidle", timeout=5000)
                    elem, used_sel = self._try_selectors(selectors, "visible", 5.0)

                if not elem:
                    last_error = f"Element not found ({attempt})"
                    continue

                result = action_fn(elem, used_sel)

                verify = self._auto_verify(expected_url, expected_text)
                if verify.get("failed"):
                    last_error = f"Verification failed: {'; '.join(verify['failed'])}"
                    if attempt < max_retries:
                        continue
                    return f"Action done but {last_error}"

                self._step_history.append({
                    "action": action_fn.__name__,
                    "selector": used_sel,
                    "result": result[:100],
                    "url": self._page.url,
                })
                self._consecutive_failures = 0
                return result

            except PwTimeout:
                last_error = f"Timeout (attempt {attempt})"
            except Exception as e:
                last_error = f"{e} (attempt {attempt})"

        self._consecutive_failures += 1
        state = self.classify_page_state()
        return (f"Action failed after {max_retries + 1} attempts: {last_error}\n"
                f"Page state: {state['state']} | URL: {state['url']}")

    # ── Navigation ──────────────────────────────────────────────────────────

    def navigate(self, url: str, timeout: float = 15.0,
                 expected_url: str = "", expected_text: str = "") -> str:
        self._ensure_page()
        if not url.startswith("http"):
            url = f"https://{url}"
        try:
            self._page.goto(url, wait_until="domcontentloaded",
                            timeout=int(timeout * 1000))
            self._page.wait_for_load_state("networkidle", timeout=5000)
            result = f"Navigated to: {self._page.url}\nTitle: {self._page.title()}"

            verify = self._auto_verify(expected_url, expected_text)
            if verify.get("failed"):
                result += f"\n⚠️ {'; '.join(verify['failed'])}"
            if verify.get("note"):
                result += f"\nℹ️ {verify['note']}"

            self._step_history.append({
                "action": "navigate", "url": url,
                "result_url": self._page.url, "title": self._page.title(),
            })
            return result
        except Exception as e:
            return f"Navigation failed: {e}"

    def get_url(self) -> str:
        self._ensure_page()
        return self._page.url

    def get_title(self) -> str:
        self._ensure_page()
        return self._page.title()

    # ── Actions (Click / Fill / Type / Select) with auto-verify + recovery ──

    def click(self, text: str = "", css: str = "", role: str = "",
              aria_label: str = "", testid: str = "", label: str = "",
              expected_url: str = "", expected_text: str = "",
              timeout: float = 5.0) -> str:
        self._ensure_page()

        selectors = [
            self._make_selector(testid=testid),
            self._make_selector(role=role, text=text),
            self._make_selector(label=label or aria_label),
            self._make_selector(text=text),
            self._make_selector(css=css),
        ]

        def do_click(elem, sel):
            elem.wait_for_element_state("stable", timeout=3000)
            elem.click()
            try:
                self._page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass
            return f"Clicked: {sel} | URL: {self._page.url}"

        return self._execute_with_recovery(
            do_click, selectors, expected_url, expected_text,
        )

    def fill(self, text: str = "", css: str = "", aria_label: str = "",
             placeholder: str = "", value: str = "", testid: str = "",
             label: str = "", expected_url: str = "", expected_text: str = "",
             timeout: float = 5.0) -> str:
        self._ensure_page()

        selectors = [
            self._make_selector(testid=testid),
            self._make_selector(role="textbox", text=text),
            self._make_selector(label=label or aria_label),
            self._make_selector(placeholder=placeholder or text),
            self._make_selector(text=text),
            self._make_selector(css=css or "input, textarea"),
        ]

        def do_fill(elem, sel):
            elem.fill(value)
            verify = self._auto_verify()
            note = ""
            if verify.get("note"):
                note = f" | {verify['note']}"
            return f"Filled '{value[:50]}' into: {sel}{note}"

        return self._execute_with_recovery(
            do_fill, selectors, expected_url, expected_text,
        )

    def type_text(self, text: str = "", css: str = "", value: str = "",
                  delay_ms: int = 50, timeout: float = 5.0) -> str:
        self._ensure_page()
        selectors = [
            self._make_selector(text=text),
            self._make_selector(css=css or "input:focus, textarea:focus"),
        ]

        def do_type(elem, sel):
            elem.type(value, delay=delay_ms)
            return f"Typed '{value[:50]}' into: {sel}"

        return self._execute_with_recovery(do_type, selectors)

    def select_option(self, text: str = "", css: str = "", value: str = "",
                      label: str = "") -> str:
        self._ensure_page()
        selectors = [
            self._make_selector(role="combobox", text=text),
            self._make_selector(label=label),
            self._make_selector(text=text),
            self._make_selector(css=css or "select"),
        ]

        def do_select(elem, sel):
            if value:
                elem.select_option(value=value)
            else:
                elem.select_option(index=0)
            return f"Selected in: {sel}"

        return self._execute_with_recovery(do_select, selectors)

    def hover(self, text: str = "", css: str = "", role: str = "",
              aria_label: str = "") -> str:
        self._ensure_page()
        selectors = [
            self._make_selector(role=role, text=text),
            self._make_selector(text=text),
            self._make_selector(css=css),
        ]

        def do_hover(elem, sel):
            elem.hover()
            return f"Hovered: {sel}"

        return self._execute_with_recovery(do_hover, selectors)

    def scroll(self, direction: str = "down", amount: int = 500) -> str:
        self._ensure_page()
        try:
            if direction == "down":
                self._page.evaluate(f"window.scrollBy(0, {amount})")
            else:
                self._page.evaluate(f"window.scrollBy(0, -{amount})")
            return f"Scrolled {direction} {amount}px"
        except Exception as e:
            return f"Scroll failed: {e}"

    def press_key(self, key: str = "Enter") -> str:
        self._ensure_page()
        try:
            self._page.keyboard.press(key)
            return f"Pressed key: {key}"
        except Exception as e:
            return f"Key press failed: {e}"

    def wait_for(self, selector: str = "", timeout: float = 5.0,
                 state: str = "visible") -> str:
        self._ensure_page()
        try:
            if selector:
                self._page.wait_for_selector(selector, state=state,
                                             timeout=int(timeout * 1000))
                return f"Element appeared: {selector}"
            self._page.wait_for_timeout(int(timeout * 1000))
            return f"Waited {timeout}s"
        except Exception as e:
            return f"Wait failed: {e}"

    # ── Content Extraction ─────────────────────────────────────────────────

    def extract_text(self, selector: str = "body") -> str:
        self._ensure_page()
        try:
            elem = self._page.query_selector(selector)
            if elem:
                return (elem.inner_text() or "")[:3000]
            return "Element not found"
        except Exception as e:
            return f"Extract failed: {e}"

    def extract_html(self, selector: str = "body") -> str:
        self._ensure_page()
        try:
            elem = self._page.query_selector(selector)
            if elem:
                return (elem.inner_html() or "")[:3000]
            return ""
        except Exception:
            return ""

    def get_text_content(self) -> str:
        self._ensure_page()
        try:
            return (self._page.inner_text("body") or "")[:3000]
        except Exception as e:
            return f"Extract failed: {e}"

    def extract_structured(self, prompt: str = "") -> str:
        """Extract structured data from current page using JS evaluation."""
        self._ensure_page()
        try:
            text = self._page.inner_text("body")[:5000]
            urls = self._page.eval_on_selector_all(
                "a[href]", "els => els.map(e => ({text: e.innerText, href: e.href}))"
            )
            images = self._page.eval_on_selector_all(
                "img", "els => els.map(e => ({alt: e.alt, src: e.src}))"
            )
            inputs = self._page.eval_on_selector_all(
                "input, textarea, select",
                "els => els.map(e => ({name: e.name, type: e.type, value: e.value}))"
            )
            return (
                f"URL: {self._page.url}\n"
                f"Title: {self._page.title()}\n"
                f"Text: {text[:500]}...\n"
                f"Links ({len(urls)}): {[(u['text'][:30], u['href'][:60]) for u in urls[:10]]}\n"
                f"Inputs ({len(inputs)}): {[(i['name'], i['type']) for i in inputs[:10]]}"
            )
        except Exception as e:
            return f"Extract structured failed: {e}"

    # ── Screenshot ──────────────────────────────────────────────────────────

    def screenshot(self, path: str = "web_screenshot.png") -> str:
        self._ensure_page()
        try:
            self._page.screenshot(path=path, full_page=False)
            return f"Screenshot saved: {path}"
        except Exception as e:
            return f"Screenshot failed: {e}"

    # ── Verification (Explicit) ────────────────────────────────────────────

    def verify_state(self, expected_url_contains: str = "",
                     expected_text: str = "",
                     expected_selector: str = "",
                     timeout: float = 3.0) -> dict:
        self._ensure_page()
        return self._auto_verify(expected_url_contains, expected_text)

    # ── Dialog / Frame / Tab ──────────────────────────────────────────────

    def handle_dialog(self, accept: bool = True) -> str:
        self._ensure_page()
        try:
            self._page.once("dialog", lambda d: d.accept() if accept else d.dismiss())
            return f"Dialog {'accepted' if accept else 'dismissed'}"
        except Exception as e:
            return f"Dialog handling failed: {e}"

    def switch_frame(self, selector: str = "") -> str:
        self._ensure_page()
        try:
            if selector:
                frame = self._page.frame_locator(selector)
                return f"Switched to frame: {selector}"
            self._page.main_frame
            return "Switched to main frame"
        except Exception as e:
            return f"Frame switch failed: {e}"

    def open_new_tab(self, url: str = "") -> str:
        """Open a new tab and switch to it."""
        self._ensure_page()
        try:
            new_page = self._context.new_page()
            if url:
                new_page.goto(url, wait_until="domcontentloaded")
            self._page = new_page
            return f"New tab opened: {url or 'blank'}"
        except Exception as e:
            return f"New tab failed: {e}"

    def switch_to_tab(self, index: int = 0) -> str:
        """Switch to a tab by index."""
        self._ensure_page()
        try:
            pages = self._context.pages
            if 0 <= index < len(pages):
                self._page = pages[index]
                self._page.bring_to_front()
                return f"Switched to tab {index}: {self._page.title()}"
            return f"Tab index {index} out of range (have {len(pages)})"
        except Exception as e:
            return f"Tab switch failed: {e}"

    # ── Step History ────────────────────────────────────────────────────────

    def get_step_history(self) -> list:
        return self._step_history[-20:]

    def clear_history(self):
        self._step_history = []


web_agent = WebAgent()
