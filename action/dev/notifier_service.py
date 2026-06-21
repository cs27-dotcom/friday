"""
FRIDAY Runtime Notifier — Layer 5 of the hot-reload pipeline
=============================================================
In-process event bus + optional SSE endpoint for browser clients.

Architecture:
  EventBus (pub/sub) → SSE Stream (browser) + IPC Callbacks (internal)
"""

import os, json, logging, threading, time, queue
from typing import Dict, List, Callable, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

logger = logging.getLogger("FRIDAY.Dev.Notifier")


class NotificationLevel(Enum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"
    RELOAD = "reload"
    BUILD = "build"
    HEALTH = "health"


@dataclass
class Notification:
    level: NotificationLevel
    title: str
    message: str = ""
    service: str = ""
    data: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class EventBus:
    """In-process pub/sub event bus with SSE stream support."""

    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = {}
        self._sse_queues: List[queue.Queue] = []
        self._history: List[Notification] = []
        self._lock = threading.Lock()
        self._max_history = 100

    def subscribe(self, event_type: str, callback: Callable) -> Callable:
        """Subscribe to an event type. Returns unsubscribe function."""
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            self._subscribers[event_type].append(callback)

        def unsubscribe():
            with self._lock:
                if event_type in self._subscribers:
                    try:
                        self._subscribers[event_type].remove(callback)
                    except ValueError:
                        pass

        return unsubscribe

    def subscribe_all(self, callback: Callable) -> Callable:
        """Subscribe to ALL events."""
        return self.subscribe("*", callback)

    def publish(self, notification: Notification):
        """Publish a notification to all subscribers + SSE streams."""
        with self._lock:
            # History
            self._history.append(notification)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history:]

            # Internal subscribers
            event_type = notification.level.value
            subscribers = list(self._subscribers.get(event_type, []))
            all_subscribers = list(self._subscribers.get("*", []))

            # SSE queues
            sse_queues = list(self._sse_queues)

        # Notify subscribers (outside lock)
        for cb in subscribers + all_subscribers:
            try:
                cb(notification)
            except Exception as e:
                logger.error(f"Notifier callback error: {e}")

        # SSE queues
        msg = {
            "type": event_type,
            "title": notification.title,
            "message": notification.message,
            "service": notification.service,
            "data": notification.data,
            "timestamp": notification.timestamp,
        }
        for q in sse_queues:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass

    def register_sse_queue(self, q: queue.Queue):
        """Register an SSE consumer queue (max 50 items)."""
        with self._lock:
            self._sse_queues.append(q)

    def unregister_sse_queue(self, q: queue.Queue):
        with self._lock:
            if q in self._sse_queues:
                self._sse_queues.remove(q)

    def history(self, last_n: int = 20) -> List[dict]:
        """Get recent notification history."""
        with self._lock:
            items = self._history[-last_n:]
        return [
            {
                "level": n.level.value,
                "title": n.title,
                "message": n.message,
                "service": n.service,
                "data": n.data,
                "timestamp": n.timestamp,
            }
            for n in items
        ]

    def clear(self):
        """Clear history."""
        with self._lock:
            self._history.clear()


# Global singleton event bus
default_bus = EventBus()


def notify(level: NotificationLevel, title: str, message: str = "",
           service: str = "", data: dict = None):
    """Convenience function to publish to the default bus."""
    default_bus.publish(Notification(
        level=level, title=title, message=message,
        service=service, data=data or {},
    ))
