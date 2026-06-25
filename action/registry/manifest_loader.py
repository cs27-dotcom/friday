"""
Capability Manifest — FRIDAY 2030 Layer 2
===========================================
Startup par manifest load hota hai jisme tools, hidden modules,
dependencies, feature flags, aur health status hota hai.
"""
import json
import os
import logging
import time
from typing import Optional

logger = logging.getLogger("FRIDAY.ManifestLoader")

_MANIFEST_PATH = os.path.join(os.path.dirname(__file__), "capabilities.json")

_SCAN_IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
    ".idea", ".vscode", ".next", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "chroma_db", "qdrant_db", "vector_store", "vectorstore", ".chromadb", ".qdrant",
    "traces", "exports", "charts", "screenshots",
    "web_sessions", "session_data",
    "backups", "rsi_backups", "rsi_code_backups",
    "vendor", "packages", "site-packages",
    "Lib", "Scripts",
}

_SCAN_SKIP_EXT = {
    ".db", ".sqlite", ".sqlite3",
    ".pyc", ".pyo",
    ".zip", ".tar", ".gz", ".rar",
    ".bak", ".backup",
    ".log",
    ".png", ".jpg", ".jpeg", ".gif", ".ico",
    ".whl", ".egg",
    ".pdf", ".docx", ".xlsx",
}


def _discover_modules() -> dict:
    """Scan the repo for Python modules — both exposed and hidden."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    modules = {}
    for dirpath, dirnames, filenames in os.walk(root):
        base = os.path.basename(dirpath)
        if base in _SCAN_IGNORE_DIRS or base.startswith("."):
            dirnames.clear()
            continue
        for f in filenames:
            if f.endswith(".py") and f != "__init__.py":
                mod_path = os.path.join(os.path.relpath(dirpath, root), f).replace("\\", "/")
                modules[mod_path] = {"exists": True}
    return modules


def _get_feature_flags() -> dict:
    return {
        "voice_mode": True,
        "streaming_pipeline": True,
        "pipecat_bridge": True,
        "system_tools": True,
        "graph_memory": True,
        "code_search": True,
        "semantic_cache": True,
        "rsi_self_improve": True,
        "world_model": True,
        "alignment_engine": True,
    }


def generate_manifest(registry, tools_list: list = None) -> dict:
    """Generate full capability manifest from registry + scan."""

    tool_entries = registry.export_json() if registry else []

    discovered = _discover_modules()
    flags = _get_feature_flags()

    hidden_modules = {
        k: v for k, v in discovered.items()
        if not any(t.get("file_path", "").endswith(k) for t in tool_entries)
    }

    manifest = {
        "version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_tools": len(tool_entries),
        "total_modules": len(discovered),
        "tools": tool_entries,
        "hidden_modules": list(hidden_modules.keys()),
        "feature_flags": flags,
        "dependencies": _get_dependencies(),
        "system": _get_system_info(),
    }
    return manifest


def _get_dependencies() -> dict:
    """Read installed packages."""
    deps = {}
    try:
        import importlib.metadata as im
        for d in im.distributions():
            deps[d.metadata['Name']] = d.version
    except Exception:
        try:
            import pkg_resources
            for d in pkg_resources.working_set:
                deps[d.key] = d.version
        except Exception:
            pass
    return deps


def _get_system_info() -> dict:
    import platform
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "memory_mode": os.getenv("FRIDAY_MEMORY_MODE", "normal"),
    }


def save_manifest(manifest: dict):
    """Persist manifest to JSON."""
    os.makedirs(os.path.dirname(_MANIFEST_PATH), exist_ok=True)
    with open(_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    logger.info("Manifest saved: %d tools, %d hidden modules",
                manifest["total_tools"], len(manifest.get("hidden_modules", [])))


def load_manifest() -> Optional[dict]:
    """Load manifest from disk."""
    if not os.path.exists(_MANIFEST_PATH):
        logger.warning("No manifest found at %s", _MANIFEST_PATH)
        return None
    try:
        with open(_MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error("Failed to load manifest: %s", e)
        return None


def get_system_manifest() -> str:
    """Tool: Return full system capability manifest as formatted text."""
    manifest = load_manifest()
    if not manifest:
        return "No capability manifest available. Run startup first."

    lines = [
        f"FRIDAY Capability Manifest v{manifest['version']}",
        f"Generated: {manifest.get('generated_at', 'unknown')}",
        f"",
        f"Tools: {manifest['total_tools']} total",
        f"Modules: {manifest['total_modules']} total ({len(manifest.get('hidden_modules', []))} hidden)",
        f"",
        "Feature Flags:",
    ]
    for flag, enabled in manifest.get("feature_flags", {}).items():
        icon = "ON" if enabled else "OFF"
        lines.append(f"  [{icon}] {flag}")

    lines.append("")
    lines.append("Registered Tools:")
    for t in manifest.get("tools", []):
        status = "OK" if t.get("health_ok") else ("FAIL" if t.get("health_ok") is False else "?")
        lines.append(f"  [{status}] {t['name']:25s} ({t['category']:8s}) {t['description'][:60]}")

    sys_info = manifest.get("system", {})
    lines.extend([
        "",
        f"System: {sys_info.get('platform', '?')}",
        f"Python: {sys_info.get('python', '?')}",
        f"Mode: {sys_info.get('memory_mode', '?')}",
    ])
    return "\n".join(lines)