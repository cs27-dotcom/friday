"""
Complexity-Aware Memory Recall for TiMem.
Three-step pipeline:
  1. Recall Planner — classifies query as simple/hybrid/complex
  2. Candidate Selection — hybrid score (semantic + BM25)
  3. LLM Gating — optional LLM filter for relevance
"""
import json
import time
import logging
from typing import Optional, List, Tuple, Dict
from enum import Enum
from .tmt import TemporalMemoryTree, TMTNode, MemoryLevel, LEVEL_NAMES

logger = logging.getLogger("FRIDAY.Memory.TiMem.Recall")


class QueryComplexity(Enum):
    SIMPLE = "simple"
    HYBRID = "hybrid"
    COMPLEX = "complex"


COMPLEXITY_KEYWORDS = {
    "complex": [
        "pattern", "habit", "usually", "always", "never", "tend to",
        "over time", "personality", "prefer", "characteristic",
        "describe me", "who am i", "my style", "recommend",
    ],
    "hybrid": [
        "compare", "related to", "connection", "similar",
        "last few days", "this week", "recently",
    ],
}

LEVEL_HINTS_SIMPLE = 0.6
LEVEL_HINTS_HYBRID = 0.4
LEVEL_HINTS_COMPLEX = 0.0


class RecallPlanner:
    def classify(self, query: str) -> QueryComplexity:
        q = query.lower().strip()

        complex_count = sum(1 for kw in COMPLEXITY_KEYWORDS["complex"] if kw in q)
        hybrid_count = sum(1 for kw in COMPLEXITY_KEYWORDS["hybrid"] if kw in q)

        if complex_count >= 1:
            return QueryComplexity.COMPLEX
        if hybrid_count >= 1:
            return QueryComplexity.HYBRID

        words = q.split()
        if len(words) <= 4:
            return QueryComplexity.SIMPLE
        if len(words) > 8:
            return QueryComplexity.COMPLEX

        return QueryComplexity.SIMPLE

    def get_recall_levels(self, complexity: QueryComplexity) -> List[MemoryLevel]:
        if complexity == QueryComplexity.SIMPLE:
            return [MemoryLevel.SEGMENT, MemoryLevel.SESSION, MemoryLevel.PROFILE]
        elif complexity == QueryComplexity.HYBRID:
            return [MemoryLevel.SEGMENT, MemoryLevel.SESSION, MemoryLevel.PROFILE]
        else:
            return [MemoryLevel.SEGMENT, MemoryLevel.SESSION, MemoryLevel.PROFILE]

    def extract_keywords(self, query: str) -> List[str]:
        stop_words = {
            "a", "an", "the", "is", "was", "are", "were", "in", "on", "at",
            "to", "for", "of", "with", "by", "about", "like", "what", "how",
            "when", "where", "who", "why", "do", "did", "does", "can", "could",
            "will", "would", "shall", "should", "may", "might", "i", "me", "my",
            "you", "your", "he", "she", "it", "we", "they", "this", "that",
            "these", "those", "and", "or", "but", "not", "no", "yes", "please",
            "kya", "kaise", "kyun", "kab", "kahan", "kaun", "kon", "kyu",
        }
        words = query.lower().split()
        return [w for w in words if w not in stop_words and len(w) > 2]


class ComplexityAwareRecall:
    def __init__(self, tmt: TemporalMemoryTree, llm_callback=None):
        self._tmt = tmt
        self._planner = RecallPlanner()
        self._llm_callback = llm_callback

    def set_llm_callback(self, callback):
        self._llm_callback = callback

    def recall(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.4,
    ) -> List[Tuple[TMTNode, float, str]]:
        complexity = self._planner.classify(query)
        levels = self._planner.get_recall_levels(complexity)
        keywords = self._planner.extract_keywords(query)

        logger.debug("Recall: complexity=%s, levels=%s, keywords=%s", complexity.value, [l.name for l in levels], keywords)

        all_candidates: List[Tuple[TMTNode, float]] = []
        seen_ids = set()

        for level in levels:
            candidates = self._tmt.hybrid_search(
                query=query,
                level=level,
                k=k,
                min_score=min_score,
            )
            for node, score in candidates:
                if node.node_id not in seen_ids:
                    all_candidates.append((node, score))
                    seen_ids.add(node.node_id)

        all_candidates.sort(key=lambda x: x[1], reverse=True)

        results = all_candidates[:k]

        enriched = []
        for node, score in results:
            context_level = self._describe_level(node)
            enriched.append((node, score, context_level))

        return enriched

    def recall_with_ancestors(
        self,
        query: str,
        k: int = 5,
        min_score: float = 0.4,
    ) -> List[Tuple[TMTNode, float, str]]:
        results = self.recall(query, k=k, min_score=min_score)
        enriched = []
        seen = set()

        for node, score, ctx in results:
            if node.node_id not in seen:
                enriched.append((node, score, ctx))
                seen.add(node.node_id)
            ancestors = self._tmt.get_ancestors(node.node_id)
            for anc in ancestors:
                if anc.node_id not in seen:
                    enriched.append((anc, score * 0.8, f"ancestor ({LEVEL_NAMES.get(anc.level.value, '?')})"))
                    seen.add(anc.node_id)

        return enriched[:k * 2]

    def format_for_context(self, results: List[Tuple[TMTNode, float, str]], max_tokens: int = 2000) -> str:
        parts = ["[TiMem Recall Results]"]
        char_count = 0

        for node, score, ctx in results:
            entry = f"  ({ctx}, relevance={score:.2f}) {node.content[:200]}"
            if char_count + len(entry) > max_tokens:
                parts.append("  ... (truncated)")
                break
            parts.append(entry)
            char_count += len(entry)

        return "\n".join(parts)

    def _describe_level(self, node: TMTNode) -> str:
        return LEVEL_NAMES.get(node.level.value, f"L{node.level.value}")



