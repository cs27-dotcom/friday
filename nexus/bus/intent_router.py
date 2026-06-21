import re
import time
import logging
from enum import Enum
from typing import Optional

logger = logging.getLogger("FRIDAY.Nexus.IntentRouter")

class Engine(Enum):
    TALK = "talk"
    ACTION = "action"
    MISSION = "mission"
    MEMORY = "memory"

_TALK_PATTERNS = [
    r"\b(hello|hi|hey|namaste|kaisa|kaise|haan|nahi|acha|accha|hmm|oh|bye|thanks|thank|welcome)\b",
    r"\b(kya (kar|ho|rahe)|kaise ho|sab theek|good morning|good night)\b",
    r"^[.!?]*$",
    r"^(ha[nn]?|nahi|ok|okay|theek|acha|accha|hmm|mm|oh|oye|arre|haanji)$",
]

_ACTION_PATTERNS = [
    r"\b(kholo?|khol|open|launch|start|run|execute)\b",
    r"\b(chrome|notepad|spotify|whatsapp|calculator|setting)\b",
    r"\b(volume|brightness|battery|wifi|bluetooth|mode)\b",
    r"\b(send|bhej|message|call|phone|sms)\b",
    r"\b(search|dhundo|find|location|weather|time|date)\b",
    r"\b(file|folder|directory|copy|move|delete|rename|mkdir)\b",
    r"\b(screenshot|photo|picture|camera|record)\b",
    r"\b(desktop|window|mouse|click|type|scroll|focus)\b",
    r"\b(web|browser|website|page|url|link|google|youtube)\b",
]

_MISSION_PATTERNS = [
    r"\b(research|analyze|analyse|investigate|study|learn)\b",
    r"\b(code|python|script|program|app|website|build|create|make|banao)\b",
    r"\b(plan|design|architecture|structure|system design)\b",
    r"\b(compare|evaluate|assess|review|audit|comprehensive)\b",
    r"\b(project|pipeline|deploy|workflow|automation)\b",
    r"\b(complex|difficult|hard|deep|thorough|complete)\b",
    r"\b(swarm|parallel|multi|fleet|simultaneous)\b",
]

_MEMORY_PATTERNS = [
    r"\b(yaad|remember|forget|bhool|past|pichhla?|pehle|kya tha)\b",
    r"\b(memory|knowledge|fact|info|detail|about me)\b",
    r"\b(kab|kahan|kaun|kya (hua|tha)|mujhe bata)\b",
    r"\b(history|summary|context|conversation)\b",
    r"\b(store|save|note|record|learn)\b",
    r"\b(search|find|recall|retrieve|lookup)\b",
]

def classify(text: str) -> tuple[Engine, float]:
    if not text or len(text.strip()) < 2:
        return Engine.TALK, 1.0
    t = text.lower().strip()
    talk_score = sum(1 for p in _TALK_PATTERNS if re.search(p, t))
    action_score = sum(1 for p in _ACTION_PATTERNS if re.search(p, t))
    mission_score = sum(1 for p in _MISSION_PATTERNS if re.search(p, t))
    memory_score = sum(1 for p in _MEMORY_PATTERNS if re.search(p, t))
    words = len(t.split())
    total = talk_score + action_score + mission_score + memory_score or 1

    has_deep_keyword = bool(re.search(r"\b(code|python|script|program|create|build|make|banao|project|pipeline|deploy|research|analyze|plan|design|test|unit|pytest)\b", t))

    if mission_score >= 2 or (has_deep_keyword and mission_score >= 1):
        return Engine.MISSION, mission_score / total
    if action_score >= 2 and action_score >= memory_score:
        return Engine.ACTION, action_score / total
    if memory_score >= 2:
        return Engine.MEMORY, memory_score / total
    if talk_score >= 1 and words <= 6:
        return Engine.TALK, talk_score / total
    if action_score >= 1:
        return Engine.ACTION, action_score / total
    if mission_score >= 1:
        return Engine.MISSION, mission_score / total
    if memory_score >= 1:
        return Engine.MEMORY, memory_score / total
    return Engine.TALK, 0.5

def needs_confirmation(text: str) -> bool:
    t = text.lower()
    destructive = [
        r"\b(delete|remove|wipe|clear|format|destroy|erase)\b",
        r"\b(shut ?down|restart|reboot|power off|hibernate)\b",
        r"\b(overwrite|replace|override|force)\b",
        r"\b(send message|post|tweet|email|reply)\b",
        r"\b(pay|transfer|buy|purchase|order|subscribe)\b",
    ]
    return any(re.search(p, t) for p in destructive)
