"""
FRIDAY Desktop Tools — UIA-based semantic desktop control tools.
All tools use UIA element tree, not coordinates or pyautogui.
"""
import logging
import time
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.DesktopTools")

_desktop_service = None

def _get_desktop():
    global _desktop_service
    if _desktop_service is None:
        from action.desktop.uia_engine import desktop_service as ds
        _desktop_service = ds
    return _desktop_service


@tool
def desktop_scan(window_title: str = "") -> str:
    """
    Scan the foreground (or named) window using UIA accessibility tree.
    Returns a structured map of all UI elements — buttons, inputs, menus, tabs, labels.
    Much more reliable than screenshot-based analysis.
    
    window_title: Optional. Leave empty for foreground window.
    Example: desktop_scan() or desktop_scan('Settings')
    """
    svc = _get_desktop()
    return svc.get_foreground_info() if not window_title else (
        svc._reader.get_element_tree(window_title, max_elements=50)
    )


@tool
def desktop_click(element_name: str = "", automation_id: str = "", control_type: str = "") -> str:
    """
    Click a UI element identified by its name/automation_id/control type.
    Uses UIA, NOT coordinates. Validates visibility/enabled before clicking.
    
    element_name: The visible text/label of the element (e.g., 'Save', 'OK', 'Start')
    automation_id: Or use automation_id if name is unreliable
    control_type: Optional filter like 'Button', 'MenuItem', 'CheckBox'
    
    Example: desktop_click('Save') or desktop_click('OK', control_type='Button')
    """
    svc = _get_desktop()
    return svc.click(element_name, automation_id, control_type)


@tool
def desktop_type_text(element_name: str = "", text: str = "", automation_id: str = "") -> str:
    """
    Type text into an input field identified by name/automation_id.
    Uses UIA ValuePattern if available, else fallback to send keys.
    
    element_name: Label/name of the input field
    text: Text to enter
    automation_id: Alternative identifier
    
    Example: desktop_type_text('Search', 'python tutorial')
    """
    svc = _get_desktop()
    return svc.set_text(element_name, automation_id, text)


@tool
def desktop_get_text(element_name: str = "", automation_id: str = "") -> str:
    """
    Read the current content/value from a text field or element.
    
    element_name: Label/name of the element
    automation_id: Alternative identifier
    """
    svc = _get_desktop()
    return svc.get_text(element_name, automation_id)


@tool
def desktop_focus(window_title: str) -> str:
    """
    Bring a window to foreground by its title.
    
    window_title: Window title (partial match supported)
    Example: desktop_focus('Notepad') or desktop_focus('Visual Studio Code')
    """
    svc = _get_desktop()
    return svc.focus_window(window_title)


@tool
def desktop_launch(app_name: str) -> str:
    """
    Launch a desktop application by name.
    Uses Windows app launch strategies: URI protocol, EXE path, Store AUMID.
    
    app_name: e.g., 'notepad', 'chrome', 'calculator', 'whatsapp', 'spotify'
    Example: desktop_launch('calculator')
    """
    from action.skills.app_engine import app_engine
    return app_engine.launch_and_verify(app_name)


@tool
def desktop_list_elements() -> str:
    """
    List all interactive elements (buttons, inputs, menus) in the current foreground window.
    Quick overview of what's clickable/actionable on screen.
    """
    svc = _get_desktop()
    return svc.get_foreground_info()


desktop_tools = [
    desktop_scan, desktop_click, desktop_type_text,
    desktop_get_text, desktop_focus, desktop_launch,
    desktop_list_elements,
]
