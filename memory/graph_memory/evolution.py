"""
Evolution — Self-evolving memory links (A-MEM style).
When a new note/memory is added, it automatically:
1. Finds semantically similar existing memories
2. Creates links between them
3. Updates existing memories' context/tags based on new information
"""
import logging
import json
from typing import List, Optional
from langchain_core.messages import SystemMessage, HumanMessage

from .note_store import get_note_store
from .schema import MemoryNote

logger = logging.getLogger("FRIDAY.GraphMemory.Evolution")

EVOLUTION_PROMPT = """You are FRIDAY's memory evolution system. A new memory has been added.
Analyze the new memory and existing memories to decide:

1. Should the new memory LINK to any existing memories?
2. Should any existing memory's context, keywords, or tags EVOLVE based on this new info?

New Memory:
Content: {new_content}
Keywords: {new_keywords}
Tags: {new_tags}

Existing Memories:
{existing_memories}

Respond in JSON:
{{
  "links_to_create": [
    {{"existing_note_id": "...", "reason": "why they are related"}}
  ],
  "evolutions": [
    {{
      "note_id": "...",
      "updated_context": "new context string",
      "updated_keywords": ["keyword1", "keyword2"],
      "updated_tags": ["tag1", "tag2"],
      "reason": "why this memory should evolve"
    }}
  ]
}}

Only suggest links/evolutions if confidence > 0.7. Return empty arrays if none needed."""


async def evolve(new_note: MemoryNote):
    store = get_note_store()
    similar = store.search_similar(
        f"{' '.join(new_note.keywords)} {new_note.content[:200]}",
        k=5, threshold=0.3
    )

    if not similar:
        return

    existing_text = []
    for note, sim in similar:
        if note.note_id == new_note.note_id:
            continue
        existing_text.append(
            f"ID: {note.note_id}\nContent: {note.content[:200]}\n"
            f"Keywords: {note.keywords}\nTags: {note.tags}\nSimilarity: {sim:.2f}"
        )

    if not existing_text:
        return

    try:
        from cognition.models.llm_engine import brain
        prompt = EVOLUTION_PROMPT.format(
            new_content=new_note.content[:500],
            new_keywords=json.dumps(new_note.keywords),
            new_tags=json.dumps(new_note.tags),
            existing_memories="\n---\n".join(existing_text[:5]),
        )
        response = await brain.invoke(
            [SystemMessage(content="You are FRIDAY's memory evolution system."),
             HumanMessage(content=prompt)],
            tools=[], mode="general", max_time_budget=15.0,
        )
        text = response.content if hasattr(response, "content") else str(response)
        json_start = text.index("{")
        json_end = text.rindex("}")
        data = json.loads(text[json_start:json_end + 1])

        links = data.get("links_to_create", [])
        for link in links:
            eid = link.get("existing_note_id", "")
            if eid:
                current_links = new_note.linked_notes
                if eid not in current_links:
                    current_links.append(eid)
                store.update_linked_notes(new_note.note_id, current_links)

                existing_note = store.get_note(eid)
                if existing_note:
                    elinks = existing_note.linked_notes
                    if new_note.note_id not in elinks:
                        elinks.append(new_note.note_id)
                    store.update_linked_notes(eid, elinks)

        evolutions = data.get("evolutions", [])
        for evo in evolutions:
            eid = evo.get("note_id", "")
            if eid:
                updated = store.get_note(eid)
                if updated:
                    new_ctx = evo.get("updated_context", updated.context)
                    new_kw = list(set(updated.keywords + evo.get("updated_keywords", []))) if evo.get("updated_keywords") else None
                    new_tags = list(set(updated.tags + evo.get("updated_tags", []))) if evo.get("updated_tags") else None
                    store.update_note_fields(eid, context=new_ctx, keywords=new_kw, tags=new_tags)

        logger.info(f"Evolution: {len(links)} links, {len(evolutions)} evolutions for note {new_note.note_id[:12]}")

    except Exception as e:
        logger.debug(f"Evolution skipped: {e}")