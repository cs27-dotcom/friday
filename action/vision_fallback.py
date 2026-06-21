"""
FRIDAY Vision Fallback Layer — screenshot + OCR + template matching
=====================================================================
Used ONLY when UIA (desktop) and DOM (web) are unavailable.
Order: OCR → template matching → LLaVA vision → human help
"""
import logging
import os
import time
from io import BytesIO

logger = logging.getLogger("FRIDAY.VisionFallback")


class VisionFallback:
    """Last-resort vision layer for inaccessible apps (games, custom canvas, legacy)."""

    def __init__(self):
        self._tesseract_available = False
        self._llava_available = False
        self._check_capabilities()

    def _check_capabilities(self):
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self._tesseract_available = True
        except Exception:
            pass

        try:
            import requests
            r = requests.get("http://localhost:11434/api/tags", timeout=1)
            if r.status_code == 200:
                models = [m["name"] for m in r.json().get("models", [])]
                if any("llava" in m for m in models):
                    self._llava_available = True
        except Exception:
            pass

    def capture_screen(self, path: str = "vision_fallback_screen.png") -> str:
        """Capture screen to file for analysis."""
        try:
            from mss import mss
            with mss() as sct:
                sct.shot(output=path)
            return path
        except ImportError:
            try:
                from PIL import ImageGrab
                img = ImageGrab.grab()
                img.save(path)
                return path
            except Exception as e:
                return f""

    def ocr_screen(self, lang: str = "eng") -> str:
        """Extract all text from screen using OCR."""
        if not self._tesseract_available:
            return "Tesseract OCR not available."

        import pytesseract
        from PIL import Image

        path = self.capture_screen()
        if not path:
            return "Screen capture failed."

        try:
            img = Image.open(path)
            data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)

            texts = []
            for i, text in enumerate(data["text"]):
                text = text.strip()
                if text and int(data["conf"][i]) > 30:
                    x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                    texts.append({"text": text, "conf": data["conf"][i], "rect": f"{x},{y},{w},{h}"})

            if texts:
                lines = [f"OCR found {len(texts)} text items:"]
                for t in texts[:40]:
                    lines.append(f"  [{t['rect']}] \"{t['text']}\" (conf={t['conf']}%)")
                return "\n".join(lines)
            return "No text found via OCR."
        except Exception as e:
            return f"OCR error: {e}"

    def ocr_find_text(self, target: str, lang: str = "eng") -> str:
        """Find text on screen and return its position."""
        if not self._tesseract_available:
            return ""

        import pytesseract
        from PIL import Image

        path = self.capture_screen()
        if not path:
            return ""

        try:
            img = Image.open(path)
            data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)

            for i, text in enumerate(data["text"]):
                if target.lower() in text.strip().lower():
                    x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                    return f"{x + w // 2},{y + h // 2}"

            return ""
        except Exception:
            return ""

    def describe_screen(self, prompt: str = "What's on this screen?") -> str:
        """Use LLaVA vision model to describe the screen."""
        if not self._llava_available:
            return "LLaVA vision not available. Try OCR instead."

        path = self.capture_screen()
        if not path:
            return "Screen capture failed."

        try:
            import requests
            import base64

            with open(path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()

            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "llava",
                    "prompt": prompt,
                    "images": [img_b64],
                    "stream": False,
                },
                timeout=30,
            )
            if response.status_code == 200:
                return response.json().get("response", "No description")
            return f"LLaVA error: {response.status_code}"
        except Exception as e:
            return f"LLaVA failed: {e}"


vision_fallback = VisionFallback()
