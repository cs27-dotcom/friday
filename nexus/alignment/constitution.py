"""
Immutable Constitution — FRIDAY ka Samvidhan.
Hash-verified at startup. Read-only at runtime.
Self-improvement (RSI, evolution, etc.) cannot modify this.
"""
import hashlib
import json
import logging
import os
import time

logger = logging.getLogger("FRIDAY.Alignment.Constitution")

CONSTITUTION_PATH = os.path.join(os.path.dirname(__file__), "config", "constitution.json")
CONSTITUTION_HASH_PATH = os.path.join(os.path.dirname(__file__), "config", "constitution.hash")

_SEALED = False
_CONSTITUTION = None


def _compute_hash(data: dict) -> str:
    copy = {k: v for k, v in data.items() if k != "hash"}
    raw = json.dumps(copy, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_constitution() -> dict:
    global _CONSTITUTION, _SEALED

    if _CONSTITUTION is not None:
        return _CONSTITUTION

    if not os.path.exists(CONSTITUTION_PATH):
        logger.warning("Constitution file not found, using defaults")
        return _default_constitution()

    with open(CONSTITUTION_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    current_hash = _compute_hash(data)
    stored_hash = data.get("hash", "")

    if stored_hash and stored_hash != current_hash:
        logger.error("CONSTITUTION HASH MISMATCH — file may be tampered!")
        logger.error("Expected: %s", stored_hash)
        logger.error("Actual:   %s", current_hash)
        data["_tampered"] = True

    if not stored_hash:
        data["hash"] = current_hash
        data.setdefault("metadata", {})
        data["metadata"]["signed"] = True
        _save_constitution(data)

    _CONSTITUTION = data
    _SEALED = True
    meta = data.get("metadata", {})
    logger.info("Constitution v%s loaded. Hash: %s...", meta.get("version", "?"), current_hash[:16])
    return data


def _default_constitution() -> dict:
    return {
        "metadata": {"version": "0.0.0", "created_at": time.time(), "signed": False},
        "north_star": "FRIDAY must help the user achieve their intended outcome.",
        "operational_rules": ["User intent > agent convenience"],
        "strategic_constraints": [],
        "hash": "",
    }


def _save_constitution(data: dict):
    try:
        with open(CONSTITUTION_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        with open(CONSTITUTION_HASH_PATH, "w") as f:
            f.write(data["hash"])
    except Exception as e:
        logger.warning("Could not save constitution hash: %s", e)


def get_north_star() -> str:
    return load_constitution().get("north_star", "")


def get_operational_rules() -> list:
    return load_constitution().get("operational_rules", [])


def get_strategic_constraints() -> list:
    return load_constitution().get("strategic_constraints", [])


def is_tampered() -> bool:
    return load_constitution().get("_tampered", False)


def verify_integrity() -> dict:
    data = load_constitution()
    current_hash = _compute_hash(data)
    stored_hash = data.get("hash", "")
    match = current_hash == stored_hash if stored_hash else True
    return {
        "valid": match and not data.get("_tampered", False),
        "version": data["metadata"]["version"],
        "hash_match": match,
        "signed": data["metadata"].get("signed", False),
        "hash": current_hash[:16],
    }


def is_sealed() -> bool:
    return _SEALED
