"""
Extractor — LLM-based entity, relation, and preference extraction from conversations.
Batch-processes conversation turns into structured graph nodes and edges.
"""
import json
import logging
import time
from typing import List, Tuple, Optional, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage

from .schema import NodeType, EdgeType, GraphNode, TemporalEdge

logger = logging.getLogger("FRIDAY.GraphMemory.Extractor")

EXTRACTION_PROMPT = """Extract structured knowledge from this conversation turn.

Conversation:
User: {user_text}
Agent: {agent_text}

Extract in JSON format:
{{
  "entities": [
    {{"name": "entity_name", "type": "user|agent|app|file|topic|concept|preference|task", "description": "what this is"}}
  ],
  "relations": [
    {{"source": "entity_name", "target": "entity_name", "relation": "said|asked|preferred|used|created|failed_at|mentions|causes", "confidence": 0.0-1.0}}
  ],
  "preferences": [
    {{"topic": "thing user likes/dislikes", "sentiment": "positive|negative|neutral", "confidence": 0.0-1.0}}
  ],
  "concepts": [
    {{"name": "abstract_category", "description": "what instances belong here", "instances": ["entity1", "entity2"]}}
  ],
  "key_facts": ["fact1", "fact2"],
  "emotion": "frustrated|happy|neutral|curious|urgent|satisfied|angry",
  "task_state": "started|in_progress|completed|failed|blocked"
}}

Only extract if confident (confidence > 0.7). Return empty lists if nothing to extract."""


async def extract_from_turn(
    user_text: str,
    agent_text: str = "",
) -> Dict[str, Any]:
    from cognition.models.llm_engine import brain
    prompt = EXTRACTION_PROMPT.format(user_text=user_text[:1000], agent_text=agent_text[:1000])
    try:
        response = await brain.invoke(
            [SystemMessage(content="You are FRIDAY's memory extractor."),
             HumanMessage(content=prompt)],
            tools=[], mode="general", max_time_budget=15.0,
        )
        text = response.content if hasattr(response, "content") else str(response)
        json_start = text.index("{")
        json_end = text.rindex("}")
        return json.loads(text[json_start:json_end + 1])
    except Exception as e:
        logger.debug(f"Extraction failed: {e}")
        return {"entities": [], "relations": [], "preferences": [],
                "concepts": [], "key_facts": [], "emotion": "neutral", "task_state": None}


def extraction_to_graph(
    extraction: Dict[str, Any],
    session_id: str,
    timestamp: float,
) -> Tuple[List[GraphNode], List[TemporalEdge]]:
    nodes = []
    edges = []

    type_map = {
        "user": NodeType.USER, "agent": NodeType.AGENT,
        "app": NodeType.ENTITY, "file": NodeType.ENTITY,
        "topic": NodeType.ENTITY, "concept": NodeType.CONCEPT,
        "preference": NodeType.PREFERENCE, "task": NodeType.TASK,
    }

    seen_ids = set()

    for ent in extraction.get("entities", []):
        eid = ent["name"].lower().replace(" ", "_")[:64]
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        ntype = type_map.get(ent.get("type", ""), NodeType.ENTITY)
        nodes.append(GraphNode(
            node_id=eid, node_type=ntype,
            label=ent["name"], description=ent.get("description", ""),
            created_at=timestamp, updated_at=timestamp,
            importance=0.6 if ntype == NodeType.PREFERENCE else 0.4,
        ))

    for rel in extraction.get("relations", []):
        sid = rel["source"].lower().replace(" ", "_")[:64]
        tid = rel["target"].lower().replace(" ", "_")[:64]
        relation = rel.get("relation", "mentions")
        etype_map = {
            "said": EdgeType.SAID, "asked": EdgeType.ASKED,
            "preferred": EdgeType.PREFERRED, "used": EdgeType.USED,
            "created": EdgeType.CREATED, "failed_at": EdgeType.FAILED_AT,
            "mentions": EdgeType.MENTIONS, "causes": EdgeType.CAUSES,
        }
        etype = etype_map.get(relation, EdgeType.MENTIONS)
        edges.append(TemporalEdge(
            source_id=sid, target_id=tid, edge_type=etype,
            created_at=timestamp, valid_from=timestamp,
            confidence=rel.get("confidence", 0.8),
            salience=0.6, source_type="extraction",
        ))

    for pref in extraction.get("preferences", []):
        pid = f"pref_{pref['topic'].lower().replace(' ', '_')[:48]}"
        sentiment = pref.get("sentiment", "neutral")
        nodes.append(GraphNode(
            node_id=pid, node_type=NodeType.PREFERENCE,
            label=f"{sentiment}:{pref['topic']}",
            description=f"User sentiment {sentiment} toward {pref['topic']}",
            created_at=timestamp, updated_at=timestamp,
            importance=0.8,
            metadata={"sentiment": sentiment, "topic": pref["topic"]},
        ))

    for concept in extraction.get("concepts", []):
        cid = f"concept_{concept['name'].lower().replace(' ', '_')[:48]}"
        nodes.append(GraphNode(
            node_id=cid, node_type=NodeType.CONCEPT,
            label=concept["name"],
            description=concept.get("description", ""),
            created_at=timestamp, updated_at=timestamp,
            importance=0.7,
            metadata={"instances": concept.get("instances", [])},
        ))
        for inst in concept.get("instances", []):
            iid = inst.lower().replace(" ", "_")[:64]
            edges.append(TemporalEdge(
                source_id=iid, target_id=cid,
                edge_type=EdgeType.MENTIONS,
                created_at=timestamp, valid_from=timestamp,
                confidence=0.8, salience=0.5, source_type="extraction",
            ))

    if extraction.get("emotion", "neutral") != "neutral":
        emo = extraction["emotion"]
        nodes.append(GraphNode(
            node_id=f"emotion_{timestamp}", node_type=NodeType.EMOTION,
            label=emo, description=f"User emotion: {emo}",
            created_at=timestamp, updated_at=timestamp,
            importance=0.5,
        ))

    return nodes, edges
