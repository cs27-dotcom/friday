import os
import time
import logging
import subprocess
from typing import Dict, Any, Optional, List

import pyautogui
import win32gui
import win32con
import psutil

try:
    from pywinauto import Application, Desktop
    HAS_PYWINAUTO = True
except ImportError:
    HAS_PYWINAUTO = False

logger = logging.getLogger("FRIDAY.Action.AppEngine")


# Common window-title hints for verification
WINDOW_TITLES: Dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "whatsapp": "whatsapp",
    "discord": "discord",
    "notion": "notion",
    "calculator": "calculator",
    "notepad": "notepad",
    "blender": "blender",
    "code": "visual studio code",
    "vs code": "visual studio code",
    "excel": "excel",
    "word": "word",
}


class IndustrialAppEngine:
    """
    2030 Industrial OS Control Engine:
    Fuses UIA (UI Automation), Win32, and Visual Grounding for 100% reliable control.
    """

    def __init__(self):
        self._focused_hwnd: Optional[int] = None

    def _canonical_title_hint(self, app_name: str) -> str:
        """
        Map an app_name to a better window-title hint for verification.
        """
        low = app_name.lower().strip()
        return WINDOW_TITLES.get(low, low)

    def launch_and_verify(self, app_name: str) -> str:
        """
        Launches an app via Protocol, Registry/Path, Store AUMID, or Shell.
        Returns a human‑readable SUCCESS/FAILURE string instead of throwing.
        """
        from action.skills.app_discovery import get_app_path, is_store_app

        # Normalize just in case someone passes extra spaces
        app_name = app_name.strip()
        title_hint = self._canonical_title_hint(app_name)

        # 1. Try URI Protocol (Fastest for modern apps like Spotify, Chrome, etc.)
        protocol_map = {
            "spotify": "spotify:",
            "chrome": "googlechrome:",
            "google chrome": "googlechrome:",
            "whatsapp": "whatsapp:",
            "discord": "discord:",
            "notion": "notion:",
            "calculator": "calculator:",
        }

        if app_name.lower() in protocol_map:
            proto = protocol_map[app_name.lower()]
            logger.info(f"Launching via Protocol: {proto}")
            # Use 'start' via shell for protocol handlers
            os.system(f'start "" "{proto}"')
            time.sleep(2)
            if self.verify_window_exists(title_hint, timeout=10):
                return f"SUCCESS: {app_name} launched via protocol."
            # even if protocol returned, but no window, report failure
            return f"FAILURE: {app_name} protocol launched but no window appeared."

        # 2. Try Registry/Executable Path
        path = get_app_path(app_name)
        aumid = is_store_app(app_name)

        if path:
            logger.info(f"Launching executable: {path}")
            try:
                # Run the actual EXE directly
                subprocess.Popen(
                    [path],
                    shell=False,
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                )
            except FileNotFoundError as e:
                logger.error(f"Executable not found for {app_name}: {e}")
                return f"FAILURE: Executable not found for {app_name}. Check installation."
            except Exception as e:
                logger.error(f"Launch error for {app_name}: {e}")
                return f"FAILURE: Could not launch {app_name}: {e}"
        elif aumid:
            # 3. Store App (UWP) by AUMID
            logger.info(f"Launching Store App: {aumid}")
            try:
                os.system(f'start "" "explorer" "shell:appsFolder\\{aumid}"')
            except Exception as e:
                logger.error(f"Store launch error for {app_name}: {e}")
                return f"FAILURE: Could not launch Store app {app_name}: {e}"
        else:
            # 4. Final fallback: shell launch (app must be on PATH)
            logger.info(f"Falling back to shell launch: {app_name}")
            try:
                # 'start "" app_name' pattern avoids treating app_name as window title
                subprocess.Popen(
                    f'start "" "{app_name}"',
                    shell=True,
                )
            except FileNotFoundError as e:
                logger.error(f"Shell launch failed for {app_name}: {e}")
                return (
                    f"FAILURE: Command '{app_name}' not found. "
                    "Try another name or install the app."
                )
            except Exception as e:
                logger.error(f"Shell launch error for {app_name}: {e}")
                return f"FAILURE: Could not launch {app_name}: {e}"

        # Observation turn (Verify)
        if self.verify_window_exists(title_hint):
            return f"SUCCESS: {app_name} is now open and focused."
        # Try once more with class-name fallback
        if self._find_window_by_title(app_name):
            return f"SUCCESS: {app_name} found via class-name fallback."
        return f"WINDOW_NOT_FOUND: {app_name} failed to appear in time."

    def verify_window_exists(self, window_title: str, timeout: int = 15) -> bool:
        """Industrial Observer: Waits for a window to appear with typed failure."""
        import re as _re
        norm_title = _re.sub(r'\d+\.\d+(\.\d+)?', '', window_title).strip().lower()
        start = time.time()
        while time.time() - start < timeout:
            hwnd = self._find_window_by_title(window_title)
            if not hwnd and norm_title != window_title.lower():
                hwnd = self._find_window_by_title(norm_title)
            if hwnd:
                try:
                    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                    try:
                        import ctypes
                        cur_thread = ctypes.windll.kernel32.GetCurrentThreadId()
                        win_thread = ctypes.windll.user32.GetWindowThreadProcessId(hwnd, None)
                        ctypes.windll.user32.AttachThreadInput(cur_thread, win_thread, True)
                        win32gui.SetForegroundWindow(hwnd)
                        ctypes.windll.user32.AttachThreadInput(cur_thread, win_thread, False)
                    except Exception:
                        win32gui.SetForegroundWindow(hwnd)
                    self._focused_hwnd = hwnd
                    return True
                except Exception as e:
                    logger.warning(f"Window '{window_title}' found but focus failed: {e}")
                    self._focused_hwnd = hwnd
                    return True
            time.sleep(1)
        logger.warning(f"WINDOW_MATCH_FAIL: '{window_title}' not found in {timeout}s")
        return False

    def type_into_app(self, text: str, target_app: str = "active") -> str:
        """Types with 2030 precision into the target app."""
        if target_app != "active":
            self.verify_window_exists(self._canonical_title_hint(target_app), timeout=5)

        time.sleep(0.5)
        pyautogui.typewrite(text, interval=0.01)
        pyautogui.press("enter")
        return f"Typed input into {target_app}."

    def click_ui_element(self, element_name: str, app_name: str = "active") -> str:
        """
        2030 Standard: Uses UIA Tree to find and click buttons by name.
        Far more reliable than coordinates.
        """
        if not HAS_PYWINAUTO:
            return "Error: pywinauto not installed."

        try:
            # Connect to the window
            target = "active" if app_name == "active" else app_name
            app = Application(backend="uia").connect(
                path=self._get_process_path(target), timeout=5
            )
            window = app.top_window()

            # Find element by name/text
            element = window.child_window(
                title_re=f".*{element_name}.*", control_type="Button"
            )
            element.click_input()
            return f"SUCCESS: Clicked element '{element_name}' in {app_name}."
        except Exception as e:
            logger.warning(
                f"UIA Click failed for '{element_name}' in '{app_name}': {e}. "
                "Falling back to basic Enter key."
            )
            pyautogui.press("enter")  # Basic fallback
            return f"Performed fallback action for '{element_name}'."

    def send_whatsapp_message(self, contact_name: str, message: str) -> str:
        """
        Sends a WhatsApp message using pyautogui UI automation.
        1. Opens/focuses WhatsApp Desktop
        2. Ctrl+N → new chat
        3. Types contact name → selects first result
        4. Types message → Enter to send
        """
        if not self.verify_window_exists("whatsapp", timeout=3):
            result = self.launch_and_verify("whatsapp")
            if "FAILURE" in result:
                return f"❌ {result}"
        else:
            hwnd = self._find_window_by_title("whatsapp")
            if hwnd:
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                win32gui.SetForegroundWindow(hwnd)

        time.sleep(1.5)
        pyautogui.hotkey('ctrl', 'n')
        time.sleep(0.5)
        pyautogui.typewrite(contact_name, interval=0.05)
        time.sleep(1)
        pyautogui.press('down')
        time.sleep(0.3)
        pyautogui.press('enter')
        time.sleep(1)
        pyautogui.typewrite(message, interval=0.02)
        time.sleep(0.3)
        pyautogui.press('enter')

        return f"✅ WhatsApp message sent to '{contact_name}'."

    def run_shell_command(self, command: str) -> str:
        """
        Executes a native Windows shell command (CMD/PowerShell).
        Use this for file operations like 'mkdir', 'type', 'dir', or 'git'.
        Far more reliable than GUI automation.
        """
        # Security: Prevent destructive commands
        forbidden = ["format", "rd /s", "del /s", "net user", "shutdown"]
        if any(f in command.lower() for f in forbidden):
            return "Error: Command restricted for system integrity."

        try:
            result = subprocess.run(
                ["powershell.exe", "-Command", command],
                capture_output=True,
                text=True,
                timeout=20,
                shell=False,
            )
            output = result.stdout if result.stdout else result.stderr
            return (
                f"SHELL OUTPUT:\n{output}" if output else "SUCCESS: Command executed (No output)."
            )
        except Exception as e:
            logger.error(f"Shell Error: {e}")
            return f"FAILURE: {str(e)}"

    def _find_window_by_title(self, title: str) -> Optional[int]:
        import re
        target = title.lower().strip()
        # Strip version numbers, brackets, PID for fuzzy matching
        def _normalize(s: str) -> str:
            s = re.sub(r'\d+\.\d+(\.\d+)?', '', s)  # version numbers
            s = re.sub(r'\[.*?\]', '', s)            # [brackets]
            s = re.sub(r'\(.*?\)', '', s)             # (parentheses)
            s = re.sub(r'\s+', ' ', s).strip()
            return s.lower()

        def callback(hwnd, hwnds):
            if win32gui.IsWindowVisible(hwnd):
                text = win32gui.GetWindowText(hwnd)
                if not text:
                    return
                norm_text = _normalize(text)
                if target in norm_text or target in text.lower():
                    hwnds.append(hwnd)
                # Also check class name fallback
                elif hwnds:
                    return
                else:
                    cls = win32gui.GetClassName(hwnd).lower()
                    if target in cls:
                        hwnds.append(hwnd)

        hwnds: List[int] = []
        win32gui.EnumWindows(callback, hwnds)
        return hwnds[0] if hwnds else None

    def _get_process_path(self, app_name: str) -> str:
        for proc in psutil.process_iter(["name", "exe"]):
            try:
                if app_name.lower() in (proc.info["name"] or "").lower():
                    return proc.info["exe"] or ""
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return ""


app_engine = IndustrialAppEngine()


def verify_execution(app_name: str, timeout: int = 15) -> bool:
    """Global wrapper for industrial verification."""
    return app_engine.verify_window_exists(
        app_engine._canonical_title_hint(app_name), timeout
    )