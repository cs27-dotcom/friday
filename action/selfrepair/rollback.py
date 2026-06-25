import os
import json
import shutil
import time
import hashlib

BACKUP_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "memory", "causal", "data", "selfrepair")
ROLLBACK_INDEX_PATH = os.path.join(BACKUP_ROOT, "rollback_index.json")


class RollbackManager:

    def __init__(self):
        os.makedirs(BACKUP_ROOT, exist_ok=True)
        self._index = self._load_index()

    def _load_index(self) -> dict:
        if os.path.isfile(ROLLBACK_INDEX_PATH):
            try:
                with open(ROLLBACK_INDEX_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"rollbacks": [], "snapshots": {}}

    def _save_index(self):
        with open(ROLLBACK_INDEX_PATH, "w", encoding="utf-8") as f:
            json.dump(self._index, f, indent=2)

    def snapshot_before(self, filepath: str, issue_id: str = "") -> str:
        if not os.path.isfile(filepath):
            return ""

        rel_path = filepath.replace("\\", "/")
        file_hash = hashlib.md5(open(filepath, "rb").read()).hexdigest()[:12]
        snapshot_id = f"snap_{int(time.time())}_{file_hash}"
        backup_path = os.path.join(BACKUP_ROOT, snapshot_id + ".bak")

        shutil.copy2(filepath, backup_path)

        entry = {
            "id": snapshot_id,
            "timestamp": time.time(),
            "filepath": rel_path,
            "backup_path": backup_path,
            "hash": file_hash,
            "issue_id": issue_id,
            "rolled_back": False,
        }
        self._index["snapshots"][snapshot_id] = entry
        self._save_index()
        return snapshot_id

    def rollback(self, snapshot_id: str) -> bool:
        entry = self._index["snapshots"].get(snapshot_id)
        if not entry:
            return False

        backup_path = entry["backup_path"]
        if not os.path.isfile(backup_path):
            return False

        orig_path = entry["filepath"]
        abs_path = orig_path if os.path.isabs(orig_path) else os.path.join(os.getcwd(), orig_path)
        abs_path = os.path.normpath(abs_path)

        shutil.copy2(backup_path, abs_path)
        entry["rolled_back"] = True
        entry["rolled_back_at"] = time.time()
        self._save_index()
        return True

    def store_outcome(self, issue: dict, patch: dict, result: dict):
        record = {
            "id": f"out_{int(time.time())}_{hashlib.md5(json.dumps(issue).encode()).hexdigest()[:8]}",
            "timestamp": time.time(),
            "issue_type": issue.get("type", "unknown"),
            "issue_summary": issue.get("summary", ""),
            "patch_id": patch.get("id", ""),
            "patch_files": patch.get("files", []),
            "result": result.get("status", "unknown"),
            "result_detail": result.get("detail", ""),
            "snapshots": patch.get("snapshots", []),
        }
        self._index["rollbacks"].append(record)
        if len(self._index["rollbacks"]) > 500:
            self._index["rollbacks"] = self._index["rollbacks"][-500:]
        self._save_index()

        try:
            from action.self_improve.lesson_store import get_lesson_store
            store = get_lesson_store()
            if result.get("status") == "promoted":
                lesson_text = (
                    f"[BootAudit] Auto-repaired {issue.get('type', 'unknown')}: "
                    f"{issue.get('summary', '')}. "
                    f"Patched files: {', '.join(patch.get('files', []))}. "
                    f"Verification: {result.get('detail', '')}"
                )
                store.extract_and_store(
                    error=issue.get("summary", ""),
                    action=f"auto_repair:{issue.get('type')}",
                    context=lesson_text,
                )
        except Exception:
            pass

    def get_history(self, limit: int = 20) -> list[dict]:
        return self._index["rollbacks"][-limit:]

    def get_stats(self) -> dict:
        total = len(self._index["rollbacks"])
        promoted = sum(1 for r in self._index["rollbacks"] if r.get("result") == "promoted")
        failed = sum(1 for r in self._index["rollbacks"] if r.get("result") == "failed")
        active_snapshots = sum(
            1 for s in self._index["snapshots"].values() if not s.get("rolled_back")
        )
        return {
            "total_repairs": total,
            "promoted": promoted,
            "failed": failed,
            "success_rate": round(promoted / total * 100, 1) if total > 0 else 0.0,
            "active_snapshots": active_snapshots,
        }
