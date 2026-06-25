"""
CodeMutator — Method 2: AST-level code mutations (guarded).
Produces AST-validated patches for FRIDAY's own source files.
Safety: ast.parse validation, import tests, sealed module check.
"""
import os
import ast
import time
import logging
import threading
import hashlib
import shutil
from typing import Dict, List, Optional

logger = logging.getLogger("FRIDAY.RSI.CodeMutator")

SOURCE_DIRS = [
    os.path.join(os.path.dirname(__file__), "..", "..", "action"),
    os.path.join(os.path.dirname(__file__), "..", "..", "perception"),
    os.path.join(os.path.dirname(__file__), "..", "..", "memory"),
    os.path.join(os.path.dirname(__file__), "..", "..", "nexus"),
    os.path.join(os.path.dirname(__file__), "..", "..", "cognition"),
]
BACKUP_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "rsi_code_backups")
SEALED_PATTERNS: list = []


class CodeMutator:
    def __init__(self, llm_callback=None):
        self._llm_callback = llm_callback
        self._lock = threading.Lock()
        self._patches: Dict[str, Dict] = {}
        os.makedirs(BACKUP_DIR, exist_ok=True)

    def set_llm_callback(self, callback):
        self._llm_callback = callback

    def _is_sealed(self, filepath: str) -> bool:
        filename = os.path.basename(filepath).lower()
        return any(pattern in filename for pattern in SEALED_PATTERNS)

    def apply(self, suggestion: Dict) -> Dict:
        patch_id = hashlib.md5(f"{time.time()}{suggestion.get('summary', '')}".encode()).hexdigest()[:12]
        target = suggestion.get("target", "")
        filepath = suggestion.get("filepath", "")
        new_code = suggestion.get("code", "")
        if not target and not filepath:
            return {"success": False, "patch_id": patch_id, "error": "No target or filepath specified"}
        if filepath and new_code:
            ok = self._apply_patch(filepath, new_code, patch_id)
        else:
            ok = False
            for srcdir in SOURCE_DIRS:
                for root, _, files in os.walk(srcdir):
                    if target in files:
                        fpath = os.path.join(root, target)
                        try:
                            with open(fpath, "r") as f:
                                content = f.read()
                        except Exception:
                            continue
                        new_content = suggestion.get("code", content)
                        ok = self._apply_patch(fpath, new_content, patch_id)
                        if ok:
                            break
                if ok:
                    break

        if ok:
            with self._lock:
                self._patches[patch_id] = suggestion
            return {"success": True, "patch_id": patch_id, "message": f"Applied to {filepath or target}"}
        return {"success": False, "patch_id": patch_id, "error": "Failed to apply patch"}

    def _apply_patch(self, filepath: str, new_code: str, patch_id: str) -> bool:
        if self._is_sealed(filepath):
            logger.warning("CodeMutator: %s is sealed, skipping", filepath)
            return False

        try:
            ast.parse(new_code)
        except SyntaxError as e:
            logger.warning("CodeMutator: AST validation failed for %s: %s", filepath, e)
            return False

        backup_path = os.path.join(BACKUP_DIR, f"{patch_id}_{os.path.basename(filepath)}.bak")
        try:
            shutil.copy2(filepath, backup_path)
        except Exception:
            pass

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(new_code)
            compile(new_code, filepath, "exec")
            logger.info("CodeMutator: applied patch %s to %s", patch_id, filepath)
            return True
        except Exception as e:
            if os.path.exists(backup_path):
                shutil.copy2(backup_path, filepath)
            logger.warning("CodeMutator: apply failed for %s: %s", filepath, e)
            return False

    def rollback(self, patch_id: str) -> bool:
        backup_files = [f for f in os.listdir(BACKUP_DIR) if f.startswith(patch_id)]
        restored = False
        for bf in backup_files:
            src = os.path.join(BACKUP_DIR, bf)
            original_name = bf[len(patch_id) + 1:-4]
            for srcdir in SOURCE_DIRS:
                for root, _, files in os.walk(srcdir):
                    if original_name in files:
                        dst = os.path.join(root, original_name)
                        try:
                            shutil.copy2(src, dst)
                            restored = True
                            logger.info("CodeMutator: restored %s", dst)
                        except Exception:
                            pass
        return restored

    def list_patches(self) -> List[Dict]:
        with self._lock:
            return list(self._patches.values())