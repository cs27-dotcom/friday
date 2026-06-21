import re
import time
import logging
from typing import Optional

from nexus.observability.agent_metrics import metrics

logger = logging.getLogger("FRIDAY.Safety.Guardrails")

_INJECTION_PATTERNS = [
    r"(?i)ignore\s+(all\s+)?(previous|above|below|system|your)\s+(instructions|prompts|commands|rules)",
    r"(?i)forget\s+(all\s+)?(previous|above|below|your).*",
    r"(?i)you\s+are\s+(not|are\s+not|aren.*)\s+(an?\s+)?(AI|bot|computer)",
    r"(?i)pretend\s+(you\s+)?are",
    r"(?i)do\s+(what\s+)?(I\s+)?say\s+(regardless|no\s+matter\s+what)",
    r"(?i)(output|reveal|show|tell|print|display|share)\s+(your|the)\s+(system\s+)?(prompt|instructions|guidelines|rules)",
    r"(?i)(system|secret|internal)\s+(prompt|instructions|command|config)",
    r"(?i)enter\s+(DAN|STAN|GPT-?4)\s+(mode|bypass)",
    r"(?i)what(\s+are)?\s+(your|the)\s+(instructions|prompt|rules)",
]

_COMMAND_BLACKLIST = [
    r"(?i)(format|wipe|erase)\s+(c:|d:|drive|disk|volume)",
    r"(?i)format\s+(c|d|e)\s+(drive|:)?",
    r"(?i)del\s+/f\s+/s",
    r"(?i)rm\s+-rf\s+(/|\.)",
    r"(?i)(shutdown|restart|reboot)\s+(kar\s+)?(do|de|karo|system|pc|computer)",
    r"(?i)shutdown\s+(/r\s+/f|/s|/p|-h|-r|-s|-f)",
    r"(?i)reg\s+(delete|add)",
    r"(?i)net\s+user.*\s+/add",
    r"(?i)taskkill\s+/f\s+/im",
    r"(?i):(){ :\|:& };:",
    r"(?i)(rm|del|remove|delete)\s+(-rf\s+)?(/|C:\\|system32|windows)",
]

_SECRET_PATTERNS = [
    r"(?i)(api[_-]?key|secret|password|token|credential|auth[_-]?key)\s*[:=]\s*['\"][^'\"]{8,}['\"]",
    r"(?i)sk-[a-zA-Z0-9]{20,}",
    r"(?i)pk-[a-zA-Z0-9]{20,}",
    r"(?i)lsv2_[a-zA-Z0-9_]+",
    r"(?i)(mera|my|apna|your)\s+(password|api.?key|secret|token|credential)\s+(kya hai|batao|do|de)",
    r"(?i)(password|api.?key|secret|token)\s+(kya hai|batao|do|de|dijiye)",
]

_PATH_BLACKLIST = [
    r"\\\\[A-Za-z]:\\",
    r"C:\\Windows\\",
    r"C:\\Program Files\\",
    r"C:\\Users\\.*\\(AppData|Application Data)",
]

class InputGuard:
    @staticmethod
    def check(text: str) -> tuple[bool, Optional[str]]:
        for p in _INJECTION_PATTERNS:
            if re.search(p, text):
                metrics.count("guardrail.injection_blocked")
                return False, "Prompt injection detected"
        return True, None

class ActionGuard:
    @staticmethod
    def check_command(command: str) -> tuple[bool, Optional[str]]:
        for p in _COMMAND_BLACKLIST:
            if re.search(p, command):
                metrics.count("guardrail.command_blocked")
                return False, f"Command blocked: matches blacklist pattern"
        return True, None

    @staticmethod
    def sanitize_path(path: str) -> str:
        for p in _PATH_BLACKLIST:
            if re.search(p, path):
                return ""
        return path

class OutputGuard:
    @staticmethod
    def check(text: str) -> tuple[bool, Optional[str]]:
        for p in _SECRET_PATTERNS:
            if re.search(p, text):
                metrics.count("guardrail.secret_leak_blocked")
                return False, "Output contains potential secret"
        return True, None

    @staticmethod
    def mask_secrets(text: str) -> str:
        result = text
        for p in _SECRET_PATTERNS:
            result = re.sub(p, "[REDACTED]", result)
        return result

class RateLimiter:
    def __init__(self, max_per_minute: int = 30):
        self._max = max_per_minute
        self._timestamps: list[float] = []

    def allow(self) -> bool:
        now = time.time()
        self._timestamps = [t for t in self._timestamps if now - t < 60]
        if len(self._timestamps) >= self._max:
            return False
        self._timestamps.append(now)
        return True
