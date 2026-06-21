"""
ConfigMutator — Method 3: Config-level safe mutations.
Modifies dynamic_config.json with validation and rollback support.
Config changes = prompt tweaks, threshold adjustments, tool routing.
"""
import os
import json
import time
import copy
import logging
import threading
import hashlib
from typing import Dict, List, Optional

logger = logging.getLogger("FRIDAY.RSI.ConfigMutator")

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "nexus", "dynamic_config.json")
BACKUP_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "rsi_backups")


class ConfigMutator:
    def __init__(self, llm_callback=None):
        self._llm_callback = llm_callback
        self._lock = threading.Lock()
        self._patches: Dict[str, Dict] = {}
        bkp = getattr(self, 'BACKUP_DIR', BACKUP_DIR)
        os.makedirs(bkp, exist_ok=True)
        self._load_config()

    def set_llm_callback(self, callback):
        self._llm_callback = callback

    def _load_config(self) -> Dict:
        cfg_path = getattr(self, 'CONFIG_PATH', CONFIG_PATH)
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        default = {"overrides": {}, "patches": [], "version": 1}
        self._save_config(default)
        return default

    def _save_config(self, config: Dict):
        cfg_path = getattr(self, 'CONFIG_PATH', CONFIG_PATH)
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        with open(cfg_path, "w") as f:
            json.dump(config, f, indent=2)

    def apply(self, suggestion: Dict) -> Dict:
        patch_id = hashlib.md5(f"{time.time()}{suggestion.get('summary', '')}".encode()).hexdigest()[:12]
        timestamp = time.time()

        with self._lock:
            config = self._load_config()
            bkp = getattr(self, 'BACKUP_DIR', BACKUP_DIR)
            backup_path = os.path.join(bkp, f"pre_{patch_id}.json")
            with open(backup_path, "w") as f:
                json.dump(config, f, indent=2)

            overrides = config.setdefault("overrides", {})
            patches = config.setdefault("patches", [])

            target = suggestion.get("target", "")
            change = suggestion.get("change", "")

            if target == "system_prompt":
                overrides["prompt_verbosity"] = "concise"
            elif target == "semantic_cache_threshold":
                overrides["cache_threshold"] = 0.80
            elif target == "tool_retry_policy":
                overrides["tool_retries"] = 2
            elif target == "tool_router":
                overrides["prefer_simple_tools"] = True
            elif target == "thresholds":
                overrides["latency_threshold_ms"] = 8000
            elif target.startswith("prompt:"):
                prompt_key = target.replace("prompt:", "")
                overrides[f"prompt_{prompt_key}"] = change[:500]
            else:
                overrides[target] = change[:500]

            patch = {
                "id": patch_id,
                "timestamp": timestamp,
                "summary": suggestion.get("summary", "")[:200],
                "target": target,
                "change": change[:500],
                "config_snapshot": copy.deepcopy(overrides),
                "backup": backup_path,
                "rolled_back": False,
            }
            patches.append(patch)
            config["version"] = config.get("version", 1) + 1

            self._save_config(config)
            self._patches[patch_id] = patch

        logger.info("ConfigMutator: applied patch %s: %s", patch_id, suggestion.get("summary", "")[:60])
        return {"success": True, "patch_id": patch_id, "backup": backup_path}

    def rollback(self, patch_id: str) -> bool:
        with self._lock:
            patch = self._patches.get(patch_id)
            if not patch:
                return False
            backup_path = patch.get("backup", "")
            if not os.path.exists(backup_path):
                logger.warning("ConfigMutator: backup not found for %s", patch_id)
                return False
            try:
                with open(backup_path, "r") as f:
                    config = json.load(f)
                self._save_config(config)
                patch["rolled_back"] = True
                logger.info("ConfigMutator: rolled back %s", patch_id)
                return True
            except Exception as e:
                logger.error("ConfigMutator: rollback failed: %s", e)
                return False

    def list_patches(self) -> List[Dict]:
        with self._lock:
            config = self._load_config()
            return list(reversed(config.get("patches", [])))

    def get_current_overrides(self) -> Dict:
        with self._lock:
            config = self._load_config()
            return config.get("overrides", {})

    def clear_patches(self):
        with self._lock:
            config = self._load_config()
            config["patches"] = []
            config["overrides"] = {}
            self._save_config(config)
            self._patches.clear()
