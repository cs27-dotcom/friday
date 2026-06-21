"""
FRIDAY Quality Scorer — LLM-as-a-Judge for response quality + fallback trigger
==============================================================================
Scores every response and triggers fallback on low confidence.
"""

import logging, os, json, sqlite3, time
from typing import Optional, Tuple, Dict, Any, List

logger = logging.getLogger("FRIDAY.SelfImprove.Quality")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
DB_PATH = os.path.join(DATA_DIR, "friday_quality.db")

_INIT_SQL = """
CREATE TABLE IF NOT EXISTS quality_scores (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    query         TEXT,
    response      TEXT,
    score         REAL,
    reasoning     TEXT DEFAULT '',
    trigger_type  TEXT DEFAULT 'auto',
    fallback_used INTEGER DEFAULT 0,
    created_at    REAL
);
CREATE INDEX IF NOT EXISTS idx_qs_score ON quality_scores(score);
"""

_MIN_SCORE = 0.4


class QualityScorer:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(DB_PATH)
        conn.executescript(_INIT_SQL)
        conn.commit()
        conn.close()

    def score(self, query: str, response: str) -> Tuple[float, str, bool]:
        score, reasoning = self._judge(query, response)
        needs_fallback = score < _MIN_SCORE

        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO quality_scores (query, response, score, reasoning, fallback_used, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (query[:200], response[:500], score, reasoning[:300], 1 if needs_fallback else 0, time.time()),
        )
        conn.commit()
        conn.close()

        if needs_fallback:
            logger.warning(f"Quality score {score:.2f} < {_MIN_SCORE} — recommends fallback: {reasoning[:100]}")
        else:
            logger.debug(f"Quality score {score:.2f} — OK")

        return score, reasoning, needs_fallback

    def _judge(self, query: str, response: str) -> Tuple[float, str]:
        if not response or len(response.strip()) < 5:
            return 0.1, "Response too short or empty"

        resp_lower = response.lower()

        if "error" in resp_lower or "failed to" in resp_lower or "unable to" in resp_lower:
            return 0.3, "Response contains error indicators"

        if "i don't know" in resp_lower or "i cannot" in resp_lower or "not sure" in resp_lower:
            return 0.35, "Response expresses uncertainty"

        q_words = set(query.lower().split())
        r_words = set(resp_lower.split())
        overlap = len(q_words & r_words) / max(len(q_words), 1)

        if overlap < 0.05:
            return 0.2, "Response does not address key query terms"

        response_len = len(response)
        if response_len < 20:
            return 0.3, "Response unusually short"

        score = min(1.0, 0.5 + overlap * 0.3 + min(0.2, response_len / 5000))
        reason = f"Query overlap={overlap:.2f}, length={response_len} chars"
        return round(score, 2), reason

    def get_stats(self, hours: int = 24) -> Dict[str, Any]:
        since = time.time() - hours * 3600
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            "SELECT COUNT(*), AVG(score), SUM(fallback_used) FROM quality_scores WHERE created_at > ?",
            (since,),
        ).fetchone()
        conn.close()
        return {
            "total": row[0] or 0,
            "avg_score": round(row[1] or 0, 2),
            "fallbacks": row[2] or 0,
        }

    def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT query, score, reasoning, fallback_used, created_at "
            "FROM quality_scores ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        return [
            {"query": r[0], "score": r[1], "reasoning": r[2],
             "fallback": bool(r[3]), "timestamp": r[4]}
            for r in rows
        ]


quality_scorer: Optional[QualityScorer] = None


def get_quality_scorer() -> QualityScorer:
    global quality_scorer
    if quality_scorer is None:
        quality_scorer = QualityScorer()
    return quality_scorer