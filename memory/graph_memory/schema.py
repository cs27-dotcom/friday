"""
Graph Memory Schema — Node types, Edge types, and temporal metadata.
Based on GAAMA (4 node types) + A-MEM (Zettelkasten notes) + temporal graph blueprint.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum


class NodeType(str, Enum):
    USER = "user"
    AGENT = "agent"
    SESSION = "session"
    EPISODE = "episode"
    EVENT = "event"
    ENTITY = "entity"
    PREFERENCE = "preference"
    TASK = "task"
    TOOL_CALL = "tool_call"
    OUTCOME = "outcome"
    EMOTION = "emotion"
    CONCEPT = "concept"
    REFLECTION = "reflection"
    MEMORY_NOTE = "memory_note"


class EdgeType(str, Enum):
    SAID = "said"
    ASKED = "asked"
    PREFERRED = "preferred"
    USED = "used"
    CREATED = "created"
    CHANGED_TO = "changed_to"
    FAILED_AT = "failed_at"
    RESOLVED_BY = "resolved_by"
    BELONGS_TO_EPISODE = "belongs_to_episode"
    HAPPENED_BEFORE = "happened_before"
    HAPPENED_AFTER = "happened_after"
    MENTIONS = "mentions"
    CONFIRMS = "confirms"
    CONTRADICTS = "contradicts"
    CAUSES = "causes"
    LINKS_TO = "links_to"
    RELATED_TO = "related_to"
    EVOLVED_FROM = "evolved_from"
    SUMMARIZES = "summarizes"
    PROVENANCE = "provenance"


@dataclass
class TemporalEdge:
    source_id: str
    target_id: str
    edge_type: EdgeType
    created_at: float
    valid_from: float
    valid_to: Optional[float] = None
    last_accessed: float = 0.0
    confidence: float = 1.0
    salience: float = 0.5
    source_type: str = "extraction"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphNode:
    node_id: str
    node_type: NodeType
    label: str
    description: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    access_count: int = 0
    importance: float = 0.5
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryNote:
    note_id: str
    content: str
    keywords: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    context: str = ""
    embedding: Optional[List[float]] = None
    created_at: float = 0.0
    accessed_at: float = 0.0
    importance: float = 0.5
    linked_notes: List[str] = field(default_factory=list)
    source_turn_id: str = ""
    session_id: str = ""


NODE_TYPE_MAP = {
    "user": NodeType.USER,
    "agent": NodeType.AGENT,
    "session": NodeType.SESSION,
    "episode": NodeType.EPISODE,
    "event": NodeType.EVENT,
    "entity": NodeType.ENTITY,
    "preference": NodeType.PREFERENCE,
    "task": NodeType.TASK,
    "tool_call": NodeType.TOOL_CALL,
    "outcome": NodeType.OUTCOME,
    "emotion": NodeType.EMOTION,
    "concept": NodeType.CONCEPT,
    "reflection": NodeType.REFLECTION,
    "memory_note": NodeType.MEMORY_NOTE,
}

EDGE_TYPE_MAP = {
    "said": EdgeType.SAID,
    "asked": EdgeType.ASKED,
    "preferred": EdgeType.PREFERRED,
    "used": EdgeType.USED,
    "created": EdgeType.CREATED,
    "changed_to": EdgeType.CHANGED_TO,
    "failed_at": EdgeType.FAILED_AT,
    "resolved_by": EdgeType.RESOLVED_BY,
    "belongs_to_episode": EdgeType.BELONGS_TO_EPISODE,
    "happened_before": EdgeType.HAPPENED_BEFORE,
    "happened_after": EdgeType.HAPPENED_AFTER,
    "mentions": EdgeType.MENTIONS,
    "confirms": EdgeType.CONFIRMS,
    "contradicts": EdgeType.CONTRADICTS,
    "causes": EdgeType.CAUSES,
    "links_to": EdgeType.LINKS_TO,
    "evolved_from": EdgeType.EVOLVED_FROM,
    "summarizes": EdgeType.SUMMARIZES,
    "provenance": EdgeType.PROVENANCE,
}
