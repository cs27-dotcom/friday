"""
FRIDAY — Online Evaluation Engine (LLM-as-a-Judge)
===================================================
Automatically scores every agent response on:
  - correctness:  Does it answer the user's question?
  - groundedness: Is it based on retrieved context or hallucinating?
  - tool_usage:   Did it use tools appropriately?
  - completeness: Does it fully address all aspects of the query?

Runs asynchronously in background — never blocks the main response.

Usage:
    from nexus.observability.eval import online_evaluator
    await online_evaluator.score(user_input, ai_response, context)
"""

import os
import json
import logging
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

logger = logging.getLogger("FRIDAY.Observability.Eval")

EVAL_SCORES_DB = "data/sql_memory/eval_scores.db"

PROMPT_TEMPLATES = {
    "correctness": """You are an AI quality evaluator. Score the following response CORRECTNESS from 0.0 to 1.0.

User Query: {query}
AI Response: {response}

Criteria:
- 1.0 = Perfectly answers the query, no errors
- 0.7 = Mostly correct, minor omissions
- 0.4 = Partially correct, some errors
- 0.0 = Completely wrong or irrelevant

Return ONLY a JSON object: {{"score": 0.0-1.0, "reason": "brief explanation"}}""",

    "groundedness": """You are an AI hallucination detector. Score GROUNDEDNESS from 0.0 to 1.0.

Context Provided: {context}
AI Response: {response}

Criteria:
- 1.0 = Fully grounded in context, no hallucination
- 0.7 = Mostly grounded, minor extrapolation
- 0.3 = Significant hallucination or fabricated facts
- 0.0 = Completely fabricated, no basis in context

Return ONLY a JSON object: {{"score": 0.0-1.0, "reason": "brief explanation"}}""",

    "tool_usage": """You are an AI tool-use evaluator. Score TOOL USAGE from 0.0 to 1.0.

User Query: {query}
AI Response: {response}

Criteria:
- 1.0 = Used right tools at right time, no unnecessary calls
- 0.7 = Mostly appropriate tool use
- 0.4 = Some unnecessary or wrong tool calls
- 0.0 = Should have used tools but didn't, or abused tools

Return ONLY a JSON object: {{"score": 0.0-1.0, "reason": "brief explanation"}}""",

    "completeness": """You are an AI completeness evaluator. Score COMPLETENESS from 0.0 to 1.0.

User Query: {query}
AI Response: {response}

Criteria:
- 1.0 = Fully addresses all aspects of the query
- 0.7 = Addresses main points, misses some details
- 0.4 = Addresses only part of the query
- 0.0 = Ignores the query entirely

Return ONLY a JSON object: {{"score": 0.0-1.0, "reason": "brief explanation"}}""",
}


@dataclass
class EvalResult:
    correctness: float = 0.0
    groundedness: float = 0.0
    tool_usage: float = 0.0
    completeness: float = 0.0
    latency_ms: float = 0.0
    error: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)


class OnlineEvaluator:
    """
    LLM-as-a-Judge evaluator that scores every response asynchronously.
    Uses a lightweight local model (Ollama phi4-mini) for speed & privacy.
    Falls back to any available HiveBrain provider.
    """

    def __init__(self):
        self._brain = None
        self._db_inited = False
        self._init_db()

    def _get_brain(self):
        if self._brain is None:
            try:
                from cognition.models.llm_engine import brain
                self._brain = brain
            except Exception:
                pass
        return self._brain

    def _init_db(self):
        import os as _os, sqlite3
        _os.makedirs(_os.path.dirname(EVAL_SCORES_DB), exist_ok=True)
        try:
            with sqlite3.connect(EVAL_SCORES_DB) as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS eval_scores (
                        id          INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp   REAL,
                        query_hash  TEXT,
                        correctness REAL,
                        groundedness REAL,
                        tool_usage  REAL,
                        completeness REAL,
                        latency_ms  REAL,
                        error       TEXT DEFAULT ''
                    );
                    CREATE INDEX IF NOT EXISTS idx_eval_ts ON eval_scores(timestamp);
                """)
            self._db_inited = True
        except Exception as e:
            logger.warning(f"Eval DB init failed: {e}")

    def _save_score(self, query_hash: str, result: EvalResult):
        if not self._db_inited:
            return
        try:
            import sqlite3
            with sqlite3.connect(EVAL_SCORES_DB) as conn:
                conn.execute(
                    """INSERT INTO eval_scores
                       (timestamp, query_hash, correctness, groundedness,
                        tool_usage, completeness, latency_ms, error)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (
                        time.time(), query_hash,
                        result.correctness, result.groundedness,
                        result.tool_usage, result.completeness,
                        result.latency_ms, result.error,
                    ),
                )
        except Exception:
            pass

    async def _judge(self, template_key: str, **kwargs) -> Dict[str, Any]:
        """Call LLM-as-a-judge and parse JSON response."""
        brain = self._get_brain()
        if not brain:
            return {"score": 0.0, "reason": "No LLM available"}

        prompt = PROMPT_TEMPLATES[template_key].format(**kwargs)

        try:
            from langchain_core.messages import HumanMessage
            response = await brain.ainvoke(
                [HumanMessage(content=prompt)],
                mode="lifestyle",
            )
            content = response.content.strip()
            # Extract JSON from potential markdown fences
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            return json.loads(content)
        except Exception as e:
            return {"score": 0.0, "reason": f"Judge error: {e}"}

    async def score(
        self,
        query: str,
        response: str,
        context: str = "",
    ) -> EvalResult:
        """
        Score a single query-response pair across 4 dimensions.
        Runs ALL 4 judges in parallel for speed.
        """
        started = time.time()
        result = EvalResult()

        import hashlib
        query_hash = hashlib.md5(query.encode()).hexdigest()[:16]

        try:
            import asyncio

            judges = await asyncio.gather(
                self._judge("correctness", query=query, response=response),
                self._judge("groundedness", context=context or query, response=response),
                self._judge("tool_usage", query=query, response=response),
                self._judge("completeness", query=query, response=response),
                return_exceptions=True,
            )

            for i, key in enumerate(["correctness", "groundedness", "tool_usage", "completeness"]):
                j = judges[i]
                if isinstance(j, dict):
                    setattr(result, key, float(j.get("score", 0.0)))
                    result.raw[key] = j
                elif isinstance(j, Exception):
                    result.error += f"{key}: {j}; "

            result.latency_ms = (time.time() - started) * 1000

        except Exception as e:
            result.error = str(e)
            result.latency_ms = (time.time() - started) * 1000

        self._save_score(query_hash, result)

        if not result.error:
            logger.debug(
                f"Eval: C={result.correctness:.2f} G={result.groundedness:.2f} "
                f"T={result.tool_usage:.2f} Co={result.completeness:.2f} "
                f"({result.latency_ms:.0f}ms)"
            )

        return result

    async def get_dashboard(self, hours: int = 24) -> str:
        """Return eval dashboard as formatted string."""
        import sqlite3
        since = time.time() - hours * 3600
        try:
            with sqlite3.connect(EVAL_SCORES_DB) as conn:
                rows = conn.execute(
                    """SELECT AVG(correctness), AVG(groundedness), AVG(tool_usage),
                              AVG(completeness), COUNT(*), SUM(CASE WHEN error!='' THEN 1 ELSE 0 END)
                       FROM eval_scores WHERE timestamp > ?""",
                    (since,),
                ).fetchone()

                if not rows or not rows[4]:
                    return "📊 No evaluation data yet."

                lines = [
                    "📊 Online Evaluation (last {}h)".format(hours),
                    f"   Evaluated Responses : {int(rows[4])}",
                    f"   Errors              : {int(rows[5])}",
                    "",
                    "   Dimension     Score",
                    "   ─────────────────────",
                    f"   Correctness   {rows[0]*100:.1f}%  {'█' * int(rows[0]*20)}",
                    f"   Groundedness  {rows[1]*100:.1f}%  {'█' * int(rows[1]*20)}",
                    f"   Tool Usage    {rows[2]*100:.1f}%  {'█' * int(rows[2]*20)}",
                    f"   Completeness  {rows[3]*100:.1f}%  {'█' * int(rows[3]*20)}",
                    "",
                    f"   Overall       {(rows[0]+rows[1]+rows[2]+rows[3])/4*100:.1f}%",
                ]
                return "\n".join(lines)
        except Exception:
            return "📊 Eval dashboard unavailable."


online_evaluator = OnlineEvaluator()
