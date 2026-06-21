import re
import time
import logging
from typing import Optional
from collections import defaultdict

from nexus.observability.agent_metrics import metrics

logger = logging.getLogger("FRIDAY.Memory.Pipeline")

_SALIENCE_STOPWORDS = {
    "hai", "ho", "hain", "tha", "the", "thi", "thhe", "ka", "ki", "ke",
    "ko", "se", "mein", "me", "par", "pe", "aur", "or", "to", "bhi",
    "hi", "hi", "na", "ya", "aap", "tum", "main", "mujhe", "tere", "mera",
    "tera", "yeh", "ye", "wo", "who", "kya", "kyo", "kaise", "kab", "kahan",
    "theek", "acha", "accha", "ok", "okay", "hmm", "arre", "oye",
}

class MemoryPipeline:
    def __init__(self):
        self._working_memory: dict = {}
        self._short_term: list = []
        self._max_short_term = 20

    def update_working_memory(self, key: str, value):
        self._working_memory[key] = {"value": value, "time": time.time()}
        metrics.count("memory.working.write")

    def get_working_memory(self, key: str, default=None):
        entry = self._working_memory.get(key)
        if entry and time.time() - entry["time"] < 300:
            metrics.count("memory.working.hit")
            return entry["value"]
        metrics.count("memory.working.miss")
        return default

    def clear_working_memory(self):
        self._working_memory = {}

    def push_short_term(self, message: dict):
        self._short_term.append(message)
        if len(self._short_term) > self._max_short_term:
            self._short_term.pop(0)
        metrics.count("memory.short_term.write")

    def get_short_term(self, limit: Optional[int] = None) -> list:
        if limit:
            return self._short_term[-limit:]
        return self._short_term

    def extract_entities(self, text: str) -> list[tuple[str, str]]:
        entities = []
        patterns = [
            (r"\b(mera|mere|mujhe|main)\s+([A-Za-z]+)\b", "possessive"),
            (r"\b([A-Z][a-z]+)\s+(hai|hain|tha|the)\b", "subject"),
            (r"\b(favourite|favorite|prefer|pasand|like|love|chahta|chahti)\s+([A-Za-z]+)\b", "preference"),
        ]
        for p, label in patterns:
            for m in re.finditer(p, text, re.IGNORECASE):
                entities.append((m.group(0), label))
        return entities

    def compute_salience(self, text: str) -> float:
        words = text.lower().split()
        if not words:
            return 0.0
        meaningful = sum(1 for w in words if w not in _SALIENCE_STOPWORDS and len(w) > 2)
        score = meaningful / len(words)
        if len(text) > 50:
            score += 0.1
        if re.search(r"\b(remember|yaad|important|imp|critical|save|note)\b", text, re.IGNORECASE):
            score += 0.3
        if re.search(r"\b(mera|mere|my|i am|maine|main)\b", text, re.IGNORECASE):
            score += 0.1
        return min(score, 1.0)

    def should_store(self, text: str) -> bool:
        salience = self.compute_salience(text)
        result = salience >= 0.4
        if result:
            metrics.count("memory.write.accepted")
        else:
            metrics.count("memory.write.skipped")
        return result

    def should_retrieve(self, engine: str) -> bool:
        if engine == "talk":
            return False
        if engine == "action":
            return True
        if engine == "mission":
            return True
        if engine == "memory":
            return True
        return True

memory_pipeline = MemoryPipeline()
