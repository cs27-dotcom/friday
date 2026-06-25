import os
import cv2
import logging
import time
from typing import Optional, Dict, List

try:
    from deepface import DeepFace
    HAS_DEEPFACE = True
except ImportError:
    HAS_DEEPFACE = False

logger = logging.getLogger("FRIDAY.Action.Vision")

# Path for User Identity Reference
USER_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "identity")
if not os.path.exists(USER_DATA_DIR): os.makedirs(USER_DATA_DIR)

class IndustrialVisionEngine:
    """
    2030 Proactive Vision Engine:
    Handles Identity Verification and Emotional Intelligence.
    """
    def __init__(self):
        self.cap = None
        self.user_name = "Ayush Singh"
        self.reference_path = os.path.join(USER_DATA_DIR, "master_face.jpg")

    def start_camera(self):
        if self.cap is None:
            # CAP_DSHOW is faster on Windows
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            logger.info("Vision Engine: Camera active.")

    def stop_camera(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            logger.info("Vision Engine: Camera offline.")

    def capture_and_save_master(self) -> str:
        """Learns the user's face and saves it as the master reference."""
        self.start_camera()
        time.sleep(2) # Wait for camera to adjust light
        ret, frame = self.cap.read()
        if ret:
            cv2.imwrite(self.reference_path, frame)
            self.stop_camera()
            return f"SUCCESS: I have learned your face, {self.user_name}. Neural link established."
        return "FAILURE: Could not access camera."

    def verify_identity(self) -> str:
        """Verifies if the person in front of the cam is the Master."""
        if not HAS_DEEPFACE: return "Error: DeepFace not installed."
        if not os.path.exists(self.reference_path):
            return "Identity Unknown: Please tell me to 'learn my face' first."

        self.start_camera()
        ret, frame = self.cap.read()
        self.stop_camera()
        if not ret: return "Error: Camera frame failure."

        try:
            # 2030 Precision: Verify against master reference
            result = DeepFace.verify(
                img1_path = frame,
                img2_path = self.reference_path,
                enforce_detection = False,
                detector_backend = 'opencv',
                model_name = 'VGG-Face', # Stable standard
                silent = True
            )
            
            if result['verified']:
                return f"Identity Verified: Welcome back, {self.user_name}."
            else:
                return "Unauthorized Access: User identity does not match Master record."
        except Exception as e:
            logger.error(f"Verification Error: {e}")
            return f"Identity Check Flicker: {str(e)}"

    def analyze_mood(self) -> Dict:
        """Analyzes emotions and returns advice."""
        if not HAS_DEEPFACE: return {"error": "DeepFace missing."}
        
        self.start_camera()
        ret, frame = self.cap.read()
        self.stop_camera()
        if not ret: return {"error": "No signal."}

        try:
            results = DeepFace.analyze(
                img_path = frame, 
                actions = ['emotion'],
                enforce_detection = False,
                silent = True
            )
            emotion = results[0]['dominant_emotion']
            return {"emotion": emotion, "advice": self._get_advice(emotion)}
        except Exception as e:
            return {"emotion": "neutral", "advice": "Main aapke sath hoon."}

    def _get_advice(self, emotion: str) -> str:
        advice_map = {
            "happy": "Aap khush dikh rahe hain! Kya aaj koi celebration hai?",
            "sad": "Master, thode udaas hain? Main koi relaxing music chalaun?",
            "angry": "Shaant ho jaiye master, break lijiye. Main sab sambhal lungi.",
            "tired": "Aap thake huye lag rahe hain. Coffee peeyenge?",
            "neutral": "Main aapke orders ka intezaar kar rahi hoon."
        }
        return advice_map.get(emotion.lower(), "System active.")

# Industrial Singleton
vision_engine = IndustrialVisionEngine()

def recognize_face() -> str:
    """Biometric tool for identity check."""
    return vision_engine.verify_identity()

def detect_faces() -> str:
    """Sensory tool for mood check."""
    res = vision_engine.analyze_mood()
    if "error" in res: return res["error"]
    return f"I see you are feeling {res['emotion']}. {res['advice']}"

def learn_user_face() -> str:
    """Administrative tool to enroll master face."""
    return vision_engine.capture_and_save_master()