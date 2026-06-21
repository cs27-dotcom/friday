"""
Screen Analyzer — GUI-Libra-style desktop understanding for FRIDAY 2030
=======================================================================
FRIDAY already has UIA-first desktop control (sub-ms queries via uiautomation).
This module adds a VISION-BASED FALLBACK when UIA/DOM can't identify elements:
  - Electron/Chromium apps that ignore UIA
  - Games, custom canvases, DirectX surfaces
  - Java/Swing apps with broken accessibility trees
  - Visual verification of action outcomes

Flow:
  1. Take screenshot (via PIL.ImageGrab or mss)
  2. Send to FRIDAY's existing LLM provider (vision-capable)
  3. LLM returns structured element data (type, bounding box, text, interactability)
  4. Cache per-application (screens change rarely)

Architecture mirrors GUI-Libra's "see screenshot → think → output action"
philosophy but uses FRIDAY's existing LLM instead of a dedicated VLM,
avoiding the ~2-8GB RAM a local VLM would need.
"""

import asyncio
import base64
import io
import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional

logger = logging.getLogger("FRIDAY.ScreenAnalyzer")


class ElementType(Enum):
    BUTTON = "button"
    TEXT_FIELD = "text_field"
    DROPDOWN = "dropdown"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    LINK = "link"
    ICON = "icon"
    LABEL = "label"
    LIST = "list"
    TABLE = "table"
    IMAGE = "image"
    DIALOG = "dialog"
    MENU = "menu"
    TAB = "tab"
    SLIDER = "slider"
    SCROLLBAR = "scrollbar"
    PANE = "pane"
    UNKNOWN = "unknown"


@dataclass
class ScreenElement:
    element_type: ElementType
    bbox: tuple[int, int, int, int]    # (x1, y1, x2, y2) in screen coords
    text: str = ""
    confidence: float = 0.0
    interactable: bool = True
    role: str = ""
    automated_id: str = ""              # UIA-like identifier
    children: list = field(default_factory=list)


@dataclass
class ScreenState:
    """Full analysis of a desktop screenshot."""
    elements: list[ScreenElement]
    width: int
    height: int
    focused_window: str = ""
    active_dialog: bool = False
    summary: str = ""                   # Natural language description
    analysis_ms: float = 0.0
    captured_at: float = 0.0


class ScreenAnalyzer:
    """
    Vision-based desktop screen understanding (fallback when UIA fails).
    
    Uses FRIDAY's existing LLM provider (not a dedicated VLM) to analyze
    screenshots and return structured element data. This is intentionally
    stateless and stateless — each call captures + analyzes fresh.
    
    Cache hints: caller should cache ScreenState per (window_class, title)
    since desktop UIs change infrequently between user actions.
    """

    def __init__(self, llm_call_fn=None):
        """
        Args:
            llm_call_fn: async callable taking (prompt, image_bytes) -> str.
                         Defaults to FRIDAY's nexus bridge if None.
        """
        self._llm_call = llm_call_fn
        self._cache: dict[str, tuple[float, ScreenState]] = {}
        self._cache_ttl = 2.0  # seconds — desktop can change fast

    async def analyze(self, force: bool = False) -> Optional[ScreenState]:
        """
        Capture screenshot + analyze via vision LLM.
        
        Args:
            force: If True, bypass cache and always re-analyze.
            
        Returns:
            ScreenState with all detected elements, or None on error.
        """
        try:
            from PIL import ImageGrab
        except ImportError:
            logger.error("PIL not installed — cannot capture screenshots")
            return None

        screenshot = ImageGrab.grab()
        w, h = screenshot.size
        cache_key = f"fullscreen_{w}x{h}"

        # Check cache
        if not force and cache_key in self._cache:
            ts, state = self._cache[cache_key]
            if time.time() - ts < self._cache_ttl:
                return state

        # Convert to bytes
        buf = io.BytesIO()
        screenshot.save(buf, format="PNG", compress_level=1)
        img_bytes = buf.getvalue()

        t0 = time.time()

        elements = await self._analyze_with_llm(img_bytes, w, h)

        state = ScreenState(
            elements=elements,
            width=w,
            height=h,
            analysis_ms=(time.time() - t0) * 1000,
            captured_at=time.time(),
        )

        # Cache it
        self._cache[cache_key] = (time.time(), state)

        logger.debug("ScreenAnalyzer: %d elements in %.0fms",
                     len(elements), state.analysis_ms)
        return state

    async def _analyze_with_llm(
        self, img_bytes: bytes, width: int, height: int
    ) -> list[ScreenElement]:
        """Send screenshot to vision LLM and parse structured response."""
        b64 = base64.b64encode(img_bytes).decode()

        prompt = """You are FRIDAY's desktop screen analyzer. Look at this screenshot and list every interactive and informational UI element visible.

For each element return a JSON object with:
- type: one of [button, text_field, dropdown, checkbox, radio, link, icon, label, list, table, dialog, menu, tab, slider, scrollbar, pane]
- bbox: [x1, y1, x2, y2] in screen pixel coordinates
- text: the visible text/label (empty string if none)
- interactable: true if user can click/type/drag on it
- role: ARIA-like role (e.g., "submit button", "search input", "navigation link")

Return ONLY a JSON array. No markdown, no explanation.
Example: [{"type":"button","bbox":[100,200,250,230],"text":"OK","interactable":true,"role":"button"}]

Be thorough — list every button, input field, link, icon, label, dialog, menu item, checkbox, etc. Include ALL visible text elements as "label" type elements.
"""

        try:
            response = await self._call_llm_vision(prompt, b64)
        except Exception as e:
            logger.error("Vision LLM call failed: %s", e)
            return []

        elements = self._parse_response(response, width, height)
        return elements

    async def _call_llm_vision(self, prompt: str, image_b64: str) -> str:
        """Call the vision-capable LLM."""
        if self._llm_call:
            return await self._llm_call(prompt, image_b64)

        from cognition.models.llm_engine import get_default_provider

        provider = get_default_provider()
        if provider is None:
            logger.error("No LLM provider available")
            return "[]"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}",
                            "detail": "auto",
                        },
                    },
                ],
            }
        ]

        try:
            resp = await provider.acomplete(messages)
            return resp.choices[0].message.content or "[]"
        except Exception as e:
            logger.error("Provider vision call failed: %s", e)
            return "[]"

    def _parse_response(
        self, raw: str, width: int, height: int
    ) -> list[ScreenElement]:
        """Parse LLM JSON response into ScreenElement list."""
        raw = raw.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            lines = raw.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw = "\n".join(lines)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Try to find JSON array in the text
            import re
            match = re.search(r"\[.*?\]", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    logger.warning("Could not parse vision response: %s", raw[:200])
                    return []
            else:
                logger.warning("No JSON in vision response: %s", raw[:200])
                return []

        if not isinstance(data, list):
            data = [data]

        elements = []
        for item in data:
            try:
                bbox = item.get("bbox", [0, 0, 10, 10])
                if len(bbox) != 4:
                    continue
                # Clamp to screen bounds
                x1, y1, x2, y2 = bbox
                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))
                x2 = max(x1 + 1, min(x2, width))
                y2 = max(y1 + 1, min(y2, height))

                # Parse element type
                type_str = item.get("type", "unknown").lower().replace(" ", "_")
                try:
                    etype = ElementType(type_str)
                except ValueError:
                    etype = ElementType.UNKNOWN

                elem = ScreenElement(
                    element_type=etype,
                    bbox=(x1, y1, x2, y2),
                    text=item.get("text", ""),
                    confidence=item.get("confidence", 0.5),
                    interactable=item.get("interactable", True),
                    role=item.get("role", ""),
                )
                elements.append(elem)
            except Exception:
                continue

        return elements

    async def get_element_at(
        self, x: int, y: int, force: bool = False
    ) -> Optional[ScreenElement]:
        """Find the topmost interactable element at screen coordinates."""
        state = await self.analyze(force=force)
        if not state:
            return None

        best = None
        best_area = float("inf")
        for elem in state.elements:
            x1, y1, x2, y2 = elem.bbox
            if x1 <= x <= x2 and y1 <= y <= y2:
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:
                    best = elem
                    best_area = area

        return best

    async def find_element(
        self,
        text: str = "",
        elem_type: Optional[ElementType] = None,
        interactable: Optional[bool] = None,
    ) -> list[ScreenElement]:
        """Find elements matching criteria in current screen."""
        state = await self.analyze()
        if not state:
            return []

        results = []
        text_lower = text.lower()
        for elem in state.elements:
            if text and text_lower not in elem.text.lower():
                continue
            if elem_type and elem.element_type != elem_type:
                continue
            if interactable is not None and elem.interactable != interactable:
                continue
            results.append(elem)

        return results

    def invalidate_cache(self):
        """Force next analyze() to capture fresh."""
        self._cache.clear()

    async def describe_app(
        self, app_name: str, force: bool = False
    ) -> Optional[str]:
        """
        Get a natural language description of the current app screen.
        Useful for LLM context when deciding next action.
        """
        state = await self.analyze(force=force)
        if not state:
            return None

        lines = [f"Screen: {app_name} ({state.width}x{state.height})"]
        lines.append(f"Elements found: {len(state.elements)}")
        lines.append("")

        # Group by type for readability
        by_type: dict[str, list[ScreenElement]] = {}
        for e in state.elements:
            key = e.element_type.value
            by_type.setdefault(key, []).append(e)

        for etype, elems in sorted(by_type.items()):
            labels = [e.text for e in elems if e.text]
            if labels:
                lines.append(f"  {etype}s: {', '.join(labels[:8])}")
            else:
                lines.append(f"  {etype}s: {len(elems)} found")

        lines.append("")
        lines.append(f"Analysis: {state.analysis_ms:.0f}ms")
        return "\n".join(lines)


# ── Integration helpers ──────────────────────────────────────────────

_analyzer: Optional[ScreenAnalyzer] = None


def get_analyzer(llm_call_fn=None) -> ScreenAnalyzer:
    """Get or create the global ScreenAnalyzer singleton."""
    global _analyzer
    if _analyzer is None:
        _analyzer = ScreenAnalyzer(llm_call_fn=llm_call_fn)
    return _analyzer


async def vision_fallback_action(
    query: str,
    uia_result: Optional[dict] = None,
) -> Optional[str]:
    """
    Vision-based fallback when UIA fails to find a target element.
    
    Args:
        query: Original user command (e.g., "click the submit button")
        uia_result: What UIA returned (or None if UIA wasn't tried)
        
    Returns:
        Action instruction string with coordinates, or None.
        
    Example output:
        "Click at (850, 420) — element: 'Submit' button. Confidence: 0.87"
    """
    analyzer = get_analyzer()
    state = await analyzer.analyze(force=True)

    if not state or not state.elements:
        return None

    # Build detailed context for the LLM to decide the next action
    elements_json = []
    for i, elem in enumerate(state.elements[:50]):  # Limit to 50 elements
        elements_json.append({
            "id": i,
            "type": elem.element_type.value,
            "bbox": list(elem.bbox),
            "text": elem.text,
            "interactable": elem.interactable,
        })

    context = {
        "task": query,
        "uia_failed": uia_result or "UIA returned no results",
        "screen_elements": elements_json,
        "screen_size": {"w": state.width, "h": state.height},
    }

    # Use existing LLM to decide what to do
    from cognition.models.llm_engine import get_default_provider

    provider = get_default_provider()
    if provider is None:
        return None

    messages = [
        {
            "role": "system",
            "content": (
                "You are FRIDAY's vision fallback. UIA failed to find the element. "
                "Based on the screen elements below, decide the best action. "
                "Return a JSON object with: "
                "action (click/type/scroll/wait), target_element_id, coordinates [x,y], "
                "text_to_type (if action=type), and reasoning."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(context, indent=2),
        },
    ]

    try:
        resp = await provider.acomplete(messages)
        decision = resp.choices[0].message.content
        return decision
    except Exception as e:
        logger.error("vision_fallback_action error: %s", e)
        return None
