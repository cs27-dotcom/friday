"""
Reflection — Higher-order pattern discovery over stored memory notes.
Runs periodically (or on-demand) to synthesize Reflection nodes:
- Cross-session patterns
- Recurring user preferences
- Skill mastery levels
- Behavioral insights
- Contradiction detection
"""
import json
import logging
from typing import List, Optional
from langchain_core.messages import SystemMessage, HumanMessage

from .note_store import get_note_store
from .graph_store import get_graph_store
from .schema import NodeType, GraphNode, EdgeType, TemporalEdge

logger = logging.getLogger("FRIDAY.GraphMemory.Reflection")

REFLECTION_PROMPT = """You are FRIDAY's autobiographical reflection system.
Analyze these recent memory notes and identify patterns, insights, or new connections.

Recent Memories:
{memories}

Current User Model:
{user_model}

Identify:
1. RECURRING PATTERNS — behaviors or topics that appear repeatedly
2. PREFERENCES — confirmed or newly emerging preferences
3. CONTRADICTIONS — conflicting preferences or behaviors
4. SKILL LEVELS — user's apparent mastery of tools/topics
5. INSIGHTS — novel observations about the user

Respond in JSON:
{{
  "reflections": [
    {{
      "type": "pattern|preference|contradiction|skill|insight",
      "title": "short title",
      "content": "detailed reflection (1-3 sentences)",
      "confidence": 0.0-1.0,
      "related_notes": ["note_id_1", "note_id_2"],
      "suggested_tags": ["tag1", "tag2"]
    }}
  ]
}}

Only include reflections with confidence > 0.6. Return empty array if nothing meaningful found."""


async def synthesize_reflections(limit: int = 50):
    store = get_note_store()
    graph = get_graph_store()

    recent_notes = store.get_all_notes(limit=limit)
    if len(recent_notes) < 5:
        return

    memories_text = []
    for n in recent_notes:
        memories_text.append(f"Note: {n.content[:150]} | Tags: {', '.join(n.tags[:3])}")

    user_pref_nodes = []
    prefs = graph.search_nodes_by_label("", node_type=NodeType.PREFERENCE)
    user_pref_nodes = prefs[:10]
    user_model_text = "\n".join(f"  {n.label}: {n.description}" for n in user_pref_nodes)

    try:
        from cognition.models.llm_engine import brain
        prompt = REFLECTION_PROMPT.format(
            memories="\n".join(memories_text[-20:]),
            user_model=user_model_text or "No preferences recorded yet.",
        )
        response = await brain.invoke(
            [SystemMessage(content="You are FRIDAY's autobiographical reflection system."),
             HumanMessage(content=prompt)],
            tools=[], mode="general", max_time_budget=30.0,
        )
        text = response.content if hasattr(response, "content") else str(response)
        json_start = text.index("{")
        json_end = text.rindex("}")
        data = json.loads(text[json_start:json_end + 1])

        import time
        timestamp = time.time()
        reflections = data.get("reflections", [])
        count = 0
        for ref in reflections:
            confidence = ref.get("confidence", 0.0)
            if confidence < 0.6:
                continue
            ref_type = ref.get("type", "insight")
            title = ref.get("title", "Untitled Reflection")
            content = ref.get("content", "")
            tid = f"reflection_{title.lower().replace(' ', '_')[:32]}_{int(timestamp)}"
            graph.upsert_node(tid, NodeType.REFLECTION, title,
                              description=content, importance=confidence)
            for related in ref.get("related_notes", []):
                graph.add_edge(TemporalEdge(
                    source_id=tid, target_id=related,
                    edge_type=EdgeType.RELATED_TO,
                    created_at=timestamp, valid_from=timestamp,
                    confidence=confidence, salience=0.8,
                    source_type="reflection",
                ))
            for tag in ref.get("suggested_tags", []):
                tag_id = f"tag_{tag.lower().replace(' ', '_')[:48]}"
                graph.upsert_node(tag_id, NodeType.CONCEPT, tag, importance=0.5)
                graph.add_edge(TemporalEdge(
                    source_id=tid, target_id=tag_id,
                    edge_type=EdgeType.RELATED_TO,
                    created_at=timestamp, valid_from=timestamp,
                    confidence=0.7, salience=0.5,
                    source_type="reflection",
                ))
            count += 1

        if count:
            logger.info(f"Reflection: {count} new reflections synthesized")

    except Exception as e:
        logger.debug(f"Reflection synthesis skipped: {e}")


async def run_reflection_cycle():
    await synthesize_reflections(limit=50)
