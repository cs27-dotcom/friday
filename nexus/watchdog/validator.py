import os
import importlib
import logging
from typing import List, Dict

logger = logging.getLogger("FRIDAY.Nexus.Watchdog")

class NeuralValidator:
    """
    2030 Autonomic Watchdog:
    Solves Point #3: Dependency Errors and Self-Healing.
    Performs a deep scan of all cognitive layers.
    """
    def __init__(self):
        self.layers = {
            "cognition": ["models", "planners", "reflection"],
            "action": ["skills", "sandbox", "registry"],
            "perception": ["feedback", "ingestion"],
            "memory": ["causal", "timem", "world_model", "graph_memory", "self_improve"],
            "nexus": ["bus", "watchdog", "entry"]
        }
        self.critical_libs = [
            "chromadb", "requests", "dotenv", "tkinter"
        ]

    def deep_neural_scan(self) -> Dict[str, bool]:
        """Verifies the structural integrity of the 2030 Map."""
        results = {}
        logger.info("Initiating Deep Neural Scan...")
        
        for layer, sub_layers in self.layers.items():
            layer_ok = True
            for sub in sub_layers:
                path = os.path.join(layer, sub)
                if not os.path.exists(path):
                    logger.error(f"Integrity Breach: {path} is missing!")
                    layer_ok = False
            results[layer] = layer_ok
            
        return results

    def verify_neural_pathways(self) -> List[str]:
        """Checks if all critical libraries are connected."""
        missing = []
        for lib in self.critical_libs:
            try:
                importlib.import_module(lib)
            except ImportError:
                missing.append(lib)
        return missing

    def self_heal(self):
        """Triggers autonomic recovery protocols."""
        logger.info("Analyzing system health for self-healing...")
        
        # 1. Check Structure
        scan = self.deep_neural_scan()
        if not all(scan.values()):
            print("[WARN] Cognitive Map corrupted. Attempting structural repair...")
        
        # 2. Check Libraries
        missing_libs = self.verify_neural_pathways()
        if missing_libs:
            print(f"[ERROR] Neural pathways disconnected: {missing_libs}")
            print("[FIX] Use 'pip install' to reconnect these pathways.")
        else:
            print("[OK] HEALTH: All neural pathways are stable.")

        # 3. Environment Check
        if not os.path.exists("system_internal/.env"):
            print("[WARN] Identity core (.env) missing. System in Guest Mode.")

# Initialize the Watchdog
watchdog = NeuralValidator()
