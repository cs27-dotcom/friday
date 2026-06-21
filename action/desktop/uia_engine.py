"""
FRIDAY Desktop Action Service — UIA-based semantic desktop control
==================================================================
Architecture:
  1. Window discovery layer — foreground window, handle, title, pid
  2. Element discovery layer — UIA tree: buttons, inputs, menus, tabs, labels
  3. Action layer — click, invoke, set value, expand, select (after validation)
  4. Verification layer — structural + state + navigation checks
  5. Recovery loop — retry → requery → fallback → human
"""
import logging
import time
from typing import Optional

logger = logging.getLogger("FRIDAY.DesktopService")

# Control type name map for readability
_CONTROL_NAMES = {
    50000: "Window", 50001: "Pane", 50002: "Button", 50003: "CheckBox",
    50004: "ComboBox", 50006: "Edit", 50007: "Hyperlink", 50008: "Image",
    50009: "ListItem", 50010: "ListControl", 50011: "Menu", 50012: "MenuBar",
    50013: "MenuItem", 50014: "ProgressBar", 50015: "RadioButton",
    50016: "ScrollBar", 50017: "Slider", 50018: "Spinner", 50019: "StatusBar",
    50020: "Tab", 50021: "TabItem", 50022: "Text", 50023: "ToolBar",
    50024: "ToolTip", 50025: "Tree", 50026: "TreeItem", 50027: "Custom",
    50028: "Group", 50029: "Thumb", 50030: "DataGrid", 50031: "DataItem",
    50032: "Document", 50033: "SplitButton", 50034: "CalendarControl",
    50035: "TitleBar", 50036: "Header", 50037: "HeaderItem",
    50038: "Table", 50039: "AppBar", 50041: "Separator", 50042: "SemanticZoom",
}


def _rect_str(r) -> str:
    """Format a UIA Rect as 'x,y w,h' string."""
    if r is None:
        return ""
    return f"{r.left},{r.top} {r.right - r.left}x{r.bottom - r.top}"


class UIATreeReader:
    """Reads/parses UIA element tree for foreground window."""

    def get_foreground_window(self):
        import uiautomation as uia
        return uia.GetForegroundControl()

    def get_desktop_root(self):
        import uiautomation as uia
        return uia.GetRootControl()

    def get_window_info(self, window=None):
        """Return structured info about a window."""
        if window is None:
            window = self.get_foreground_window()
        return {
            "name": window.Name,
            "class_name": window.ClassName,
            "automation_id": window.AutomationId,
            "handle": window.NativeWindowHandle,
            "control_type": _CONTROL_NAMES.get(window.ControlType, f"Ctrl_{window.ControlType}"),
            "rect": _rect_str(window.BoundingRectangle),
            "is_visible": window.IsOffscreen == False,
            "is_enabled": window.IsEnabled,
            "is_focused": window.HasKeyboardFocus,
            "process_id": window.ProcessId,
            "children_count": len(window.GetChildren()),
        }

    def _element_to_dict(self, elem, depth: int = 0, max_depth: int = 5, max_children: int = 50):
        """Convert a UIA element to a serializable dict."""
        if depth > max_depth:
            return None

        result = {
            "name": elem.Name,
            "ctrl_type": _CONTROL_NAMES.get(elem.ControlType, f"Ctrl_{elem.ControlType}"),
            "automation_id": elem.AutomationId,
            "class_name": elem.ClassName,
            "rect": _rect_str(elem.BoundingRectangle),
            "is_visible": not elem.IsOffscreen,
            "is_enabled": elem.IsEnabled,
            "has_kb_focus": elem.HasKeyboardFocus,
            "value": self._get_element_value(elem),
        }

        children = elem.GetChildren()
        if children and depth < max_depth:
            result["children"] = []
            for child in children[:max_children]:
                child_dict = self._element_to_dict(child, depth + 1, max_depth, max_children)
                if child_dict:
                    result["children"].append(child_dict)

        return result

    def _get_element_value(self, elem):
        """Try to get the current value/selection of an element."""
        try:
            val_pattern = elem.GetPattern(elem.GetSupportedPatterns()[0]) if elem.GetSupportedPatterns() else None
        except Exception:
            val_pattern = None

        if val_pattern:
            try:
                if hasattr(val_pattern, 'Value'):
                    return val_pattern.Value
                if hasattr(val_pattern, 'IsSelected'):
                    return val_pattern.IsSelected
                if hasattr(val_pattern, 'CurrentValue'):
                    return val_pattern.CurrentValue
            except Exception:
                pass
        return None

    def get_element_tree(self, window_name: str = "", max_depth: int = 5, max_elements: int = 100) -> dict:
        """Get the UIA element tree for a window.
        
        Args:
            window_name: Window title filter. Empty = foreground window.
            max_depth: How deep to traverse the tree.
            max_elements: Max elements to return (safety limit).
            
        Returns:
            Dict with window info and element tree.
        """
        import uiautomation as uia

        if window_name:
            window = uia.WindowControl(searchDepth=1, Name=window_name)
            if not window.Exists(1):
                return {"error": f"Window '{window_name}' not found"}
        else:
            window = self.get_foreground_window()

        info = self.get_window_info(window)
        tree = self._element_to_dict(window, max_depth=max_depth)
        return {"window": info, "element_tree": tree}

    def find_element(self, name: str = "", automation_id: str = "", control_type: str = "", from_window=None):
        """Find a UI element by name, automation_id, and/or control_type."""
        import uiautomation as uia

        if from_window is None:
            from_window = self.get_foreground_window()

        ctrl_type = None
        if control_type:
            reverse_map = {v: k for k, v in _CONTROL_NAMES.items()}
            ctrl_type = reverse_map.get(control_type)

        conditions = []
        if name:
            conditions.append(f"Name='{name}'")
        if automation_id:
            conditions.append(f"AutomationId='{automation_id}'")
        if ctrl_type is not None:
            type_name = control_type.replace("Control", "") + "Control"
            try:
                ctrl_class = getattr(uia, type_name)
            except AttributeError:
                ctrl_class = uia.Control
        else:
            ctrl_class = uia.Control

        try:
            found = from_window.FindFirst(uia.TreeScope.Subtree, ctrl_class.CreateControlCondition())
            if found and found.Name == name if name else True:
                return found
        except Exception:
            pass

        children = from_window.GetChildren()
        for child in children:
            if name and name.lower() in child.Name.lower():
                return child
            if automation_id and child.AutomationId == automation_id:
                return child
            if ctrl_type and child.ControlType == ctrl_type:
                return child

        for child in children:
            result = self.find_element(name, automation_id, control_type, child)
            if result:
                return result

        return None

    def get_accessible_elements(self, window_name: str = "") -> list:
        """Get a flat list of all actionable elements in a window."""
        import uiautomation as uia

        if window_name:
            window = uia.WindowControl(searchDepth=1, Name=window_name)
            if not window.Exists(1):
                return []
        else:
            window = self.get_foreground_window()

        actionable_types = {50002, 50003, 50004, 50006, 50007, 50013, 50015, 50020, 50021, 50026, 50033}
        elements = []

        def walk(elem, depth=0):
            if depth > 6:
                return
            ct = elem.ControlType
            if ct in actionable_types and elem.Name and not elem.IsOffscreen:
                elements.append({
                    "name": elem.Name,
                    "ctrl_type": _CONTROL_NAMES.get(ct, f"Ctrl_{ct}"),
                    "automation_id": elem.AutomationId,
                    "is_enabled": elem.IsEnabled,
                    "rect": _rect_str(elem.BoundingRectangle),
                })
            for child in elem.GetChildren():
                walk(child, depth + 1)

        walk(window)
        return elements


class DesktopActionService:
    """Semantic desktop action layer — click, type, invoke with verification."""

    def __init__(self):
        self._reader = UIATreeReader()
        self._last_verify = {}

    # ── Window Discovery ───────────────────────────────────────────────────

    def get_foreground_info(self) -> str:
        """Get structured info about the currently focused window."""
        info = self._reader.get_window_info()
        controls = self._reader.get_accessible_elements()
        lines = [f"Foreground Window: {info['name']}  [{info['class_name']}]"]
        lines.append(f"  Handle: {info['handle']}  PID: {info['process_id']}")
        lines.append(f"  Rect: {info['rect']}")
        lines.append(f"  Children: {info['children_count']}")
        if controls:
            lines.append(f"\nAccessible elements ({len(controls)} found):")
            for c in controls[:30]:
                flag = "" if c["is_enabled"] else " [DISABLED]"
                lines.append(f"  [{c['ctrl_type']}] \"{c['name']}\"{flag}  id={c['automation_id']}")
            if len(controls) > 30:
                lines.append(f"  ... and {len(controls) - 30} more")
        return "\n".join(lines)

    def find_foreground_window(self):
        return self._reader.get_foreground_window()

    # ── Pre-Click Validation ───────────────────────────────────────────────

    def _validate_element(self, elem) -> dict:
        """Validate element state before action."""
        issues = []
        if not elem:
            return {"valid": False, "issues": ["Element not found"]}

        try:
            if elem.IsOffscreen:
                issues.append("Element is off-screen (not visible)")
            if not elem.IsEnabled:
                issues.append("Element is disabled")
            if not elem.IsKeyboardFocusable and not elem.GetSupportedPatterns():
                issues.append("Element has no supported interaction patterns")

            return {
                "valid": len(issues) == 0,
                "issues": issues,
                "name": elem.Name,
                "ctrl_type": _CONTROL_NAMES.get(elem.ControlType, f"Ctrl_{elem.ControlType}"),
                "automation_id": elem.AutomationId,
            }
        except Exception as e:
            return {"valid": False, "issues": [f"Validation error: {e}"]}

    # ── Semantic Actions ───────────────────────────────────────────────────

    def click(self, name: str = "", automation_id: str = "", control_type: str = "") -> str:
        """Click an element identified by name, automation_id, or control type."""
        elem = self._reader.find_element(name, automation_id, control_type)
        if not elem:
            return f"Element not found: name='{name}' id='{automation_id}' type='{control_type}'"

        validation = self._validate_element(elem)
        if not validation["valid"]:
            return f"Click blocked: {'; '.join(validation['issues'])}"

        try:
            import uiautomation as uia
            elem.GetInvokePattern().Invoke()
            return f"Clicked '{validation['name']}' [{validation['ctrl_type']}]"
        except Exception:
            try:
                elem.Click()
                return f"Click-sent to '{validation['name']}' [{validation['ctrl_type']}]"
            except Exception as e2:
                try:
                    elem.GetLegacyIAccessiblePattern().DoDefaultAction()
                    return f"Default action done on '{validation['name']}'"
                except Exception:
                    return f"Click failed: {e2}"

    def set_text(self, name: str = "", automation_id: str = "", text: str = "") -> str:
        """Set text in an input field identified by name/automation_id."""
        elem = self._reader.find_element(name, automation_id, "Edit")
        if not elem:
            return f"Input field not found: name='{name}'"

        validation = self._validate_element(elem)
        if not validation["valid"]:
            return f"Input blocked: {'; '.join(validation['issues'])}"

        try:
            elem.GetValuePattern().SetValue(text)
            return f"Set text in '{validation['name']}': {text[:50]}"
        except Exception:
            try:
                elem.Click()
                elem.SendKeys("{Ctrl}a")  # select all
                elem.SendKeys(text)
                return f"Typed '{text[:50]}' into '{validation['name']}'"
            except Exception as e:
                return f"Set text failed: {e}"

    def get_text(self, name: str = "", automation_id: str = "") -> str:
        """Get current text from a field."""
        elem = self._reader.find_element(name, automation_id, "Edit")
        if not elem:
            elem = self._reader.find_element(name, automation_id)
        if not elem:
            return ""

        try:
            return elem.GetValuePattern().Value or ""
        except Exception:
            return elem.Name or ""

    def select(self, name: str = "", automation_id: str = "", item: str = "") -> str:
        """Select an item in a ComboBox or List."""
        elem = self._reader.find_element(name, automation_id, "ComboBox")
        if not elem:
            return f"Selection control not found: '{name}'"

        try:
            elem.Expand()
            time.sleep(0.3)
            item_elem = self._reader.find_element(item, from_window=elem)
            if item_elem:
                item_elem.GetInvokePattern().Invoke()
                return f"Selected '{item}' in '{name}'"
            return f"Item '{item}' not found in '{name}'"
        except Exception as e:
            return f"Select failed: {e}"

    def focus_window(self, window_name: str) -> str:
        """Bring a window to foreground by title."""
        import uiautomation as uia
        window = uia.WindowControl(searchDepth=1, Name=window_name)
        if window.Exists(1):
            window.SetFocus()
            return f"Focused window: {window_name}"
        return f"Window not found: {window_name}"

    # ── Post-Action Verification ──────────────────────────────────────────

    def verify_after_action(self, action_type: str, expected: dict, timeout: float = 3.0) -> dict:
        """Verify the result of an action occurred.
        
        Checks:
        - Structural: expected element present/visible?
        - State: expected value / selected tab / opened dialog?
        - Navigation: window changed, new window opened?
        """
        import uiautomation as uia
        deadline = time.time() + timeout

        results = {"passed": [], "failed": []}

        while time.time() < deadline:
            # Structural check
            if "element_name" in expected:
                elem = self._reader.find_element(expected["element_name"])
                if elem and not elem.IsOffscreen:
                    results["passed"].append(f"Element '{expected['element_name']}' is visible")
                else:
                    results["failed"].append(f"Element '{expected['element_name']}' not found")
                    time.sleep(0.3)
                    continue

            # Window check
            if "window_title" in expected:
                window = uia.WindowControl(searchDepth=1, Name=expected["window_title"])
                if window.Exists(0):
                    results["passed"].append(f"Window '{expected['window_title']}' is open")
                else:
                    results["failed"].append(f"Window '{expected['window_title']}' not found")
                    time.sleep(0.3)
                    continue

            break

        return results

    # ── Recovery Loop ─────────────────────────────────────────────────────

    def safe_execute(self, action_fn, name: str = "", automation_id: str = "",
                     control_type: str = "", max_retries: int = 2) -> str:
        """Execute action with retry + requery fallback.
        
        Recovery ladder:
          1. Retry same action after short state refresh
          2. Re-query element tree
          3. Try alternate selector (automation_id if name was used, vice versa)
          4. Return failure for fallback handling
        """
        last_error = ""

        for attempt in range(max_retries + 1):
            if attempt > 0:
                time.sleep(0.5 * attempt)
                logger.info(f"Recovery attempt {attempt} for: {name or automation_id}")

            try:
                result = action_fn()
                if "failed" not in result.lower() and "error" not in result.lower() and "not found" not in result.lower():
                    return result
                last_error = result
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Attempt {attempt} failed: {e}")

            if attempt == 0 and ("not found" in last_error or "not found" in last_error):
                switcher = automation_id if name else name
                if switcher:
                    logger.info(f"Retrying with alternate selector: {switcher}")
                    try:
                        alt_elem = self._reader.find_element(switcher)
                        if alt_elem:
                            return self.click(switcher)
                    except Exception:
                        pass

        return f"Action failed after {max_retries + 1} attempts: {last_error}"


desktop_service = DesktopActionService()
