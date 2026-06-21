"""
FRIDAY File Watcher Service — Layer 1+2+3 of the hot-reload pipeline
====================================================================
Architecture:
  Observer (watchdog) → Event Normalizer → Debounce/Coalescer → Classifier → Action Queue
"""

import os, time, json, hashlib, threading, logging, queue
from pathlib import Path
from typing import Set, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

logger = logging.getLogger("FRIDAY.Dev.Watcher")

# ═══════════════════════════════════════════════════════════════
# Event Types & Normalized Format
# ═══════════════════════════════════════════════════════════════

class FileEventType(Enum):
    CREATED = "created"
    MODIFIED = "modified"
    DELETED = "deleted"
    MOVED = "moved"

class ActionType(Enum):
    NONE = "none"
    HMR = "hmr"               # Hot Module Replacement (frontend modules)
    HOT_RELOAD = "hot_reload" # Process reload without full restart
    FULL_RESTART = "full_restart"
    FULL_REBUILD = "full_build"
    DEP_INSTALL = "dep_install"

@dataclass
class FileEvent:
    event_type: FileEventType
    file_path: str
    is_directory: bool = False
    dest_path: Optional[str] = None  # For moved events
    timestamp: float = field(default_factory=time.time)

@dataclass
class ClassifiedAction:
    action: ActionType
    events: List[FileEvent] = field(default_factory=list)
    reason: str = ""

# ═══════════════════════════════════════════════════════════════
# Classifier — File type → Project-aware action type
# ═══════════════════════════════════════════════════════════════

# Patterns for different action types
_HMR_EXTENSIONS = {".js", ".jsx", ".ts", ".tsx", ".vue", ".svelte", ".css", ".scss", ".less"}
_HOT_RELOAD_EXTENSIONS = {".py", ".rb", ".go", ".rs", ".env"}
_FULL_RESTART_EXTENSIONS = {".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
_DEP_EXTENSIONS = {"package.json", "requirements.txt", "Pipfile", "poetry.lock", "yarn.lock", "pnpm-lock.yaml"}

_IGNORE_PATTERNS = {
    "node_modules", ".git", "__pycache__", ".venv", "venv", "env",
    ".next", ".vite", "dist", "build", ".cache", ".idea", ".vscode",
    "*.pyc", "*.pyo", "*.swp", "*.swo", "*.tmp", ".DS_Store", "Thumbs.db",
}

def _should_ignore(path: str) -> bool:
    p = Path(path)
    for part in p.parts:
        if part in _IGNORE_PATTERNS:
            return True
    ext = p.suffix
    if ext in {".pyc", ".pyo", ".swp", ".swo", ".tmp"}:
        return True
    name = p.name
    if name in _DEP_EXTENSIONS:
        return False
    if name.startswith(".") and name not in {".env", ".env.local"}:
        return True
    return False

def classify_events(events: List[FileEvent], project_type: str = "react") -> ClassifiedAction:
    """Classify a batch of events into a single action."""
    if not events:
        return ClassifiedAction(ActionType.NONE)

    # Collect all unique file paths and extensions
    paths = {e.file_path for e in events}
    extensions = {Path(p).suffix for p in paths}
    names = {Path(p).name for p in paths}

    # Priority 1: Dependency changes → full rebuild
    dep_files = {"package.json", "requirements.txt", "Pipfile", "poetry.lock",
                 "yarn.lock", "pnpm-lock.yaml", "Gemfile", "Cargo.toml", "go.mod"}
    if names & dep_files:
        return ClassifiedAction(ActionType.DEP_INSTALL, events,
                                f"Dep manifest changed: {names & dep_files}")

    # Priority 2: Config/struct changes → full restart
    cfg_exts = {".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".conf"}
    if extensions & cfg_exts:
        cfg_files = [p for p in paths if Path(p).suffix in cfg_exts]
        return ClassifiedAction(ActionType.FULL_RESTART, events,
                                f"Config changed: {cfg_files}")

    # Priority 3: Backend code → hot reload (process restart)
    backend_exts = {".py", ".rb", ".go", ".rs", ".env", ".env.local"}
    if project_type in ("flask", "fullstack", "python-cli", "game-pygame"):
        if extensions & backend_exts:
            py_files = [p for p in paths if Path(p).suffix in backend_exts]
            return ClassifiedAction(ActionType.HOT_RELOAD, events,
                                    f"Backend code changed: {py_files}")

    # Priority 4: Frontend code → HMR
    fe_exts = {".js", ".jsx", ".ts", ".tsx", ".vue", ".svelte"}
    if project_type in ("react", "fullstack"):
        style_exts = {".css", ".scss", ".less"}
        if (extensions & fe_exts) or (extensions & style_exts):
            changed = [p for p in paths if Path(p).suffix in (fe_exts | style_exts)]
            # HMR only if we have an HMR-capable dev server
            if project_type == "react":
                return ClassifiedAction(ActionType.HMR, events,
                                        f"FE module changed: {changed}")
            return ClassifiedAction(ActionType.HOT_RELOAD, events,
                                    f"FE file changed: {changed}")

    # Priority 5: Static assets → HMR (if available) or nothing critical
    static_exts = {".html", ".svg", ".png", ".jpg", ".gif", ".ico", ".woff", ".woff2"}
    if extensions & static_exts:
        return ClassifiedAction(ActionType.HMR, events, "Static asset changed")

    return ClassifiedAction(ActionType.NONE, events, "Unwatched file type")


# ═══════════════════════════════════════════════════════════════
# Watcher Service — Observer + Debounce/Coalesce + Classifier
# ═══════════════════════════════════════════════════════════════

class WatcherService:
    """Full file watcher pipeline: observer → normalize → debounce → classify → callback."""

    def __init__(self, root_dir: str, project_type: str = "react",
                 debounce_ms: int = 300, burst_window_ms: int = 2000,
                 callback: Optional[Callable[[ClassifiedAction], None]] = None):
        self.root_dir = os.path.abspath(root_dir)
        self.project_type = project_type
        self.debounce_ms = debounce_ms
        self.burst_window_ms = burst_window_ms
        self.callback = callback

        self._observer = None
        self._event_queue: queue.Queue = queue.Queue()
        self._processing = False
        self._thread: Optional[threading.Thread] = None
        self._pending: Dict[str, FileEvent] = {}  # path → latest event
        self._last_flush = time.time()
        self._event_count = 0
        self._burst_mode = False

        # Watchdog handlers
        from watchdog.observers import Observer
        from watchdog.events import FileSystemEventHandler
        self._Observer = Observer

        class _Handler(FileSystemEventHandler):
            def __init__(self, svc):
                self.svc = svc

            def on_created(self, event):
                if not _should_ignore(event.src_path):
                    self.svc._event_queue.put(FileEvent(FileEventType.CREATED, event.src_path, event.is_directory))

            def on_modified(self, event):
                if not _should_ignore(event.src_path) and not event.is_directory:
                    self.svc._event_queue.put(FileEvent(FileEventType.MODIFIED, event.src_path, False))

            def on_deleted(self, event):
                if not _should_ignore(event.src_path):
                    self.svc._event_queue.put(FileEvent(FileEventType.DELETED, event.src_path, event.is_directory))

            def on_moved(self, event):
                if not _should_ignore(event.src_path):
                    self.svc._event_queue.put(FileEvent(FileEventType.MOVED, event.src_path, event.is_directory, event.dest_path))

        self._Handler = _Handler
        logger.info(f"WatcherService initialized: {root_dir} ({project_type})")

    def start(self):
        """Start the watcher (background thread + watchdog observer)."""
        if self._processing:
            return

        self._processing = True
        self._observer = self._Observer()
        handler = self._Handler(self)
        self._observer.schedule(handler, self.root_dir, recursive=True)
        self._observer.start()

        self._thread = threading.Thread(target=self._process_loop, daemon=True, name="friday-watcher")
        self._thread.start()
        logger.info(f"WatcherService started: watching {self.root_dir}")

    def stop(self):
        """Stop the watcher."""
        self._processing = False
        if self._observer:
            self._observer.stop()
            self._observer.join()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        logger.info("WatcherService stopped")

    def set_callback(self, callback: Callable[[ClassifiedAction], None]):
        self.callback = callback

    def _process_loop(self):
        """Background loop: drain queue → debounce/coalesce → classify → callback."""
        while self._processing:
            try:
                event = self._event_queue.get(timeout=0.1)
                self._handle_event(event)
            except queue.Empty:
                # Flush pending events after debounce window
                if self._pending and (time.time() - self._last_flush) * 1000 > self.debounce_ms:
                    self._flush()
            except Exception as e:
                logger.error(f"Watcher loop error: {e}")

    def _handle_event(self, event: FileEvent):
        """Coalesce: same path → replace with latest event."""
        self._pending[event.file_path] = event
        self._event_count += 1

        # Burst detection: if >10 events in burst_window, enter burst mode
        if self._event_count > 10:
            elapsed = (time.time() - self._last_flush) * 1000
            if elapsed < self.burst_window_ms:
                if not self._burst_mode:
                    self._burst_mode = True
                    logger.info(f"Watcher burst mode: {self._event_count} events in {elapsed:.0f}ms")
            else:
                self._event_count = 0
                self._burst_mode = False

        # Flush if burst done or debounce expired
        if self._burst_mode:
            if (time.time() - self._last_flush) * 1000 > self.burst_window_ms:
                self._flush()
        elif (time.time() - self._last_flush) * 1000 > self.debounce_ms:
            self._flush()

    def _flush(self):
        """Flush pending events → classify → callback."""
        if not self._pending:
            return

        events = list(self._pending.values())
        self._pending.clear()
        self._last_flush = time.time()
        self._event_count = 0
        self._burst_mode = False

        # Coalesce: deduplicate by path and sort by timestamp
        seen = {}
        for e in events:
            seen[e.file_path] = e
        deduped = list(seen.values())

        if not deduped:
            return

        # Classify
        action = classify_events(deduped, self.project_type)
        logger.info(f"Watcher flush: {len(deduped)} events → {action.action.value} ({action.reason[:80]})")

        # Callback
        if self.callback and action.action != ActionType.NONE:
            try:
                self.callback(action)
            except Exception as e:
                logger.error(f"Watcher callback error: {e}")

    @property
    def is_active(self) -> bool:
        return self._processing and (self._observer is not None and self._observer.is_alive())
