"""
Forgetting — Salience-based decay, consolidation, and pruning.
Uses Memory Worth (success/failure counters) + adaptive exponential decay.
Nightly job: recompute scores, decay warm memories, summarize cold, prune forgotten.
"""
import logging
import time

from .graph_store import get_graph_store
from .note_store import get_note_store

logger = logging.getLogger("FRIDAY.GraphMemory.Forgetting")

DECAY_RATE_EPISODIC = 0.05
DECAY_RATE_SEMANTIC = 0.01
DECAY_RATE_PROCEDURAL = 0.02
HOT_THRESHOLD = 0.7
WARM_THRESHOLD = 0.4
COLD_THRESHOLD = 0.2
ACCESS_BOOST = 2.0
WORTH_BOOST = 1.5


async def run_forgetting_cycle():
    store = get_note_store()
    graph = get_graph_store()
    now = time.time()

    notes = store.get_all_notes(limit=5000)
    pruned = 0
    summarized = 0

    for note in notes:
        age_days = (now - note.created_at) / 86400
        access_recency = (now - note.accessed_at) / 86400

        base_decay = DECAY_RATE_EPISODIC
        decay = base_decay * age_days / max(1, ACCESS_BOOST * note.importance)
        salience = note.importance * (0.5 ** decay)

        mw = graph.get_memory_worth(note.note_id)
        if mw["total"] > 0:
            salience *= (1 + WORTH_BOOST * mw["ratio"])

        if salience < COLD_THRESHOLD:
            if len(note.content) > 300:
                summary = note.content[:200]
                existing_links = getattr(note, 'linked_notes', []) or []
                store.update_linked_notes(note.note_id, existing_links + ["_summarized"])
                summarized += 1

        if salience < 0.05 and age_days > 7:
            store.delete_note(note.note_id)
            pruned += 1

    if pruned > 0 or summarized > 0:
        logger.info(f"Forgetting: pruned {pruned}, summarized {summarized}")


def compute_strength(
    recency_days: float,
    access_frequency: int,
    salience: float,
    confidence: float,
    user_pinned: bool = False,
) -> float:
    if user_pinned:
        return 1.0
    wr, wf, ws, wc = 0.3, 0.2, 0.3, 0.2
    r_score = 0.5 ** (recency_days / 7)
    f_score = min(1.0, access_frequency / 10)
    return wr * r_score + wf * f_score + ws * salience + wc * confidence


def get_stale_edges(threshold_days: int = 90) -> list:
    graph = get_graph_store()
    conn = graph._get_conn()
    cutoff = time.time() - threshold_days * 86400
    rows = conn.execute("""
        SELECT edge_id, source_id, target_id, edge_type, last_accessed, confidence, salience
        FROM edges WHERE last_accessed < ? AND valid_to IS NULL
    """, (cutoff,)).fetchall()
    return [dict(r) for r in rows]