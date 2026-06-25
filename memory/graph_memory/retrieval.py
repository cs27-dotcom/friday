"""
Retrieval — Hybrid retrieval engine for graph memory.
Combines vector similarity (anchor nodes) + Personalized PageRank (graph traversal).
No LLM calls at query time — pure embedding + graph traversal.
"""
import logging
from typing import List, Optional, Tuple, Any
import numpy as np

from .note_store import get_note_store, _compute_embedding
from .graph_store import get_graph_store
from .schema import MemoryNote, GraphNode, EdgeType, NodeType

logger = logging.getLogger("FRIDAY.GraphMemory.Retrieval")

PPR_ITERATIONS = 20
PPR_DAMPING = 0.85
MAX_CONTEXT_TOKENS = 2000


def hybrid_retrieve(query: str, k_anchor: int = 5, max_hops: int = 2,
                    top_k: int = 10) -> Tuple[List[MemoryNote], List[GraphNode], str]:
    store = get_note_store()
    graph = get_graph_store()

    anchor_notes = store.search_similar(query, k=k_anchor, threshold=0.3)

    seed_node_ids = []
    for note, _ in anchor_notes:
        if note.keywords:
            seed_node_ids.extend(k.lower().replace(" ", "_")[:64] for k in note.keywords[:3])
        if note.tags:
            seed_node_ids.extend(t.lower().replace(" ", "_")[:64] for t in note.tags[:2])

    visited_from_graph = set()
    graph_context_nodes = []

    for seed in seed_node_ids:
        results = graph.traverse(seed, max_hops=max_hops, direction="both")
        for node, etype, salience in results:
            if node.node_id not in visited_from_graph:
                visited_from_graph.add(node.node_id)
                graph_context_nodes.append((node, etype, salience))

    scored_notes = list(anchor_notes)
    ppr_scores = _personalized_pagerank(graph, set(seed_node_ids), PPR_ITERATIONS, PPR_DAMPING)
    graph_context_nodes.sort(key=lambda x: ppr_scores.get(x[0].node_id, 0), reverse=True)

    note_texts = []
    seen_content = set()
    for note, sim in scored_notes:
        if note.content not in seen_content:
            seen_content.add(note.content)
            note_texts.append(f"[Memory: {note.content[:200]}]")

    for node, etype, salience in graph_context_nodes[:top_k]:
        key = f"{node.label}:{node.node_type.value}"
        if key not in seen_content:
            seen_content.add(key)
            mw = graph.get_memory_worth(node.node_id)
            mw_str = f" (success_rate={mw['ratio']:.0%})" if mw["total"] > 0 else ""
            note_texts.append(f"[Graph:{node.node_type.value}] {node.label}{mw_str} — {node.description[:100]}")

    context_parts = []
    total_chars = 0
    max_chars = MAX_CONTEXT_TOKENS * 4
    for text in note_texts:
        if total_chars + len(text) > max_chars:
            break
        context_parts.append(text)
        total_chars += len(text)
    context = "\n".join(context_parts)
    return [n for n, _ in scored_notes], [n for n, _, _ in graph_context_nodes], context


def _personalized_pagerank(graph: Any, seed_ids: set, iterations: int = 20,
                           damping: float = 0.85) -> dict:
    if not seed_ids:
        return {}
    scores = {sid: 1.0 / len(seed_ids) for sid in seed_ids}
    all_nodes = set(seed_ids)
    adjacency = {}

    for sid in seed_ids:
        neighbors = graph.traverse(sid, max_hops=1, direction="both")
        for node, _, _ in neighbors:
            all_nodes.add(node.node_id)
            adjacency.setdefault(sid, set()).add(node.node_id)
            adjacency.setdefault(node.node_id, set()).add(sid)

    for _ in range(iterations):
        new_scores = {}
        for node in all_nodes:
            rank = (1 - damping) / len(all_nodes)
            neighbors = adjacency.get(node, set())
            if neighbors:
                for neighbor in neighbors:
                    rank += damping * scores.get(neighbor, 0) / max(1, len(adjacency.get(neighbor, set())))
            new_scores[node] = rank
        scores = new_scores

    return scores


def classify_query(query: str) -> str:
    query_lower = query.lower()
    temporal_words = {"kal", "aaj", "pehle", "baad mein", "last week", "yesterday", "recent", "abhi"}
    relational_words = {"kaun", "kisne", "kiske saath", "kaise", "kyun", "kahan", "related", "linked"}
    preference_words = {"pasand", "prefer", "likes", "favourite", "favorite", "achha", "buri", "interest"}

    has_temporal = any(w in query_lower for w in temporal_words)
    has_relational = any(w in query_lower for w in relational_words)
    has_preference = any(w in query_lower for w in preference_words)

    if has_relational or (has_temporal and has_preference):
        return "graph"
    if has_preference or has_temporal:
        return "hybrid"
    return "vector"