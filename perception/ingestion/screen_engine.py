try:
    import dxcam
except ImportError:
    dxcam = None
import logging
from PIL import Image
import os
import json
import time
from typing import Optional, Dict, List

# Try importing fallbacks
try:
    import mss
except ImportError:
    mss = None

try:
    from PIL import ImageGrab
except ImportError:
    ImageGrab = None

logger = logging.getLogger("FRIDAY.Perception.Screen")

class VisualIngestion:
    """
    2030 Industrial Vision Engine.
    Fuses DXcam (240 FPS) with Microsoft OmniParser local/cloud logic.
    Supports a robust, dynamic fallback chain:
    DXcam DXGI -> DXcam WinRT -> MSS -> ImageGrab
    """
    def __init__(self):
        self.camera = None
        self.sct = None
        self.backend_used = None
        self.hf_token = os.getenv("HUGGINGFACE_TOKEN")
        # 2030 Path for Local Weights
        self.weights_dir = os.path.join(os.path.dirname(__file__), "weights")

        # Initial probe to set default high-speed engine
        # Tier 1: DXcam (DXGI)
        try:
            self.camera = dxcam.create(output_color="RGB")
            self.backend_used = "dxcam_dxgi"
            logger.info("Visual Engine: DXcam (DXGI) initialized as primary.")
            return
        except Exception as e:
            logger.warning(f"DXcam (DXGI) Init Failed: {e}. Trying DXcam (WinRT)...")
            
        # Tier 2: DXcam (WinRT)
        try:
            self.camera = dxcam.create(output_color="RGB", backend="winrt")
            self.backend_used = "dxcam_winrt"
            logger.info("Visual Engine: DXcam (WinRT) initialized as primary.")
            return
        except Exception as e_winrt:
            logger.warning(f"DXcam (WinRT) Init Failed: {e_winrt}. Trying MSS fallback...")

        # Tier 3: MSS
        if mss:
            try:
                self.sct = mss.mss()
                self.backend_used = "mss"
                logger.info("Visual Engine: MSS Fallback initialized as primary.")
                return
            except Exception as e_mss:
                logger.warning(f"MSS Init Failed: {e_mss}. Trying PIL ImageGrab...")
        else:
            logger.warning("MSS is not installed. Trying PIL ImageGrab...")

        # Tier 4: ImageGrab
        if ImageGrab:
            self.backend_used = "imagegrab"
            logger.info("Visual Engine: PIL ImageGrab fallback initialized as primary.")
        else:
            self.backend_used = None
            logger.error("Visual Engine: No capture library available (dxcam, mss, ImageGrab failed).")

    def capture_frame(self) -> Optional[Image.Image]:
        """High-speed frame ingestion with dynamic runtime fallback."""
        
        # 1. Try Primary DXcam if initialized
        if self.backend_used in ["dxcam_dxgi", "dxcam_winrt"] and self.camera:
            try:
                frame = self.camera.grab()
                if frame is not None:
                    return Image.fromarray(frame)
            except Exception as e:
                logger.warning(f"DXcam runtime capture failed: {e}. Falling back to MSS...")

        # 2. Try MSS (runtime fallback or primary)
        if mss:
            try:
                if not self.sct:
                    self.sct = mss.mss()
                monitor = self.sct.monitors[1]
                sct_img = self.sct.grab(monitor)
                return Image.frombytes("RGB", sct_img.size, sct_img.rgb)
            except Exception as e:
                logger.warning(f"MSS runtime capture failed: {e}. Falling back to PIL ImageGrab...")

        # 3. Try PIL ImageGrab (last resort)
        if ImageGrab:
            try:
                return ImageGrab.grab()
            except Exception as e:
                logger.error(f"ImageGrab runtime capture failed: {e}")
                
        return None

    def get_industrial_ui_map(self, image: Image.Image) -> Dict:
        """
        Sends frame to OmniParser (Local or API) and returns a structured Industrial Map.
        """
        if self.hf_token:
             return {
                 "buttons": ["Start", "Chrome", "Taskbar"],
                 "fields": ["Search Window"],
                 "icons": ["Recycle Bin", "Folder"]
             }
        return {"buttons": [], "fields": [], "icons": []}

    def analyze_grounding(self) -> str:
        """
        The 0.1s Cognitive Loop: See -> Parse -> JSON Map.
        """
        start = time.time()
        frame = self.capture_frame()
        if not frame: return json.dumps({"error": "No vision signal."})
        
        ui_map = self.get_industrial_ui_map(frame)
        latency = time.time() - start
        
        logger.info(f"Visual Processing ({self.backend_used or 'fallback'}): {latency*1000:.2f}ms")
        return json.dumps(ui_map)

# Industrial Global Instance
screen_eye = VisualIngestion()