"""
FRIDAY — Observability Engine v3 (Phase 11 — OTel + SQLite + Rich Dashboard)
=============================================================================
3 export paths:
  1. SQLite (telemetry.db) — local queryable store
  2. OpenTelemetry spans — to Phoenix / OTLP collector
  3. CLI Rich dashboard — `show_dashboard()`
"""
import os, time, sqlite3, json, logging
from typing import Optional, List
from datetime import datetime, timedelta
from contextlib import contextmanager

logger = logging.getLogger("FRIDAY.Observability")

DB_PATH = "data/sql_memory/telemetry.db"
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


class ObservabilityEngine:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS invocations (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp     REAL,
                    session_id    TEXT,
                    provider      TEXT,
                    model_id      TEXT,
                    mode          TEXT,
                    latency_ms    REAL,
                    input_tokens  INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    total_tokens  INTEGER DEFAULT 0,
                    retries       INTEGER DEFAULT 0,
                    tools_used    TEXT    DEFAULT '[]',
                    tool_count    INTEGER DEFAULT 0,
                    memory_hits   INTEGER DEFAULT 0,
                    success       INTEGER DEFAULT 1,
                    error_msg     TEXT    DEFAULT '',
                    query_preview TEXT    DEFAULT '',
                    cost         REAL    DEFAULT 0.0
                );
            """)
            # ── Migration: add cost column if missing ──
            try:
                conn.execute("ALTER TABLE invocations ADD COLUMN cost REAL DEFAULT 0.0")
            except sqlite3.OperationalError:
                pass  # already exists
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS tool_usage (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp  REAL,
                    tool_name  TEXT,
                    mode       TEXT,
                    success    INTEGER DEFAULT 1,
                    latency_ms REAL    DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS skill_scores (
                    skill      TEXT PRIMARY KEY,
                    attempts   INTEGER DEFAULT 0,
                    successes  INTEGER DEFAULT 0,
                    avg_score  REAL    DEFAULT 0.0,
                    last_run   REAL
                );
                CREATE INDEX IF NOT EXISTS idx_inv_provider   ON invocations(provider);
                CREATE INDEX IF NOT EXISTS idx_inv_mode       ON invocations(mode);
                CREATE INDEX IF NOT EXISTS idx_inv_timestamp  ON invocations(timestamp);
                CREATE INDEX IF NOT EXISTS idx_tool_name      ON tool_usage(tool_name);
            """)

    def log_invocation(
        self,
        provider:      str,
        mode:          str,
        latency_ms:    float,
        model_id:      str   = "",
        input_tokens:  int   = 0,
        output_tokens: int   = 0,
        retries:       int   = 0,
        tools:         List  = None,
        memory_hits:   int   = 0,
        success:       bool  = True,
        error_msg:     str   = "",
        query_preview: str   = "",
        session_id:    str   = "",
        cost:          float = 0.0,
    ):
        tools_list  = tools or []
        tools_json  = json.dumps([t if isinstance(t, str) else getattr(t, 'name', str(t)) for t in tools_list])
        total_tok   = input_tokens + output_tokens

        # Emit OTel span for this invocation
        try:
            from nexus.observability.tracer import trace
            with trace("llm.invocation", {
                "llm.provider": provider,
                "llm.model": model_id,
                "llm.mode": mode,
                "llm.latency_ms": latency_ms,
                "llm.input_tokens": input_tokens,
                "llm.output_tokens": output_tokens,
                "llm.total_tokens": total_tok,
                "llm.success": success,
                "llm.tool_count": len(tools_list),
                "llm.memory_hits": memory_hits,
            }, span_type="llm"):
                pass
        except Exception:
            pass

        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO invocations
                    (timestamp, session_id, provider, model_id, mode, latency_ms,
                     input_tokens, output_tokens, total_tokens, retries,
                     tools_used, tool_count, memory_hits, success, error_msg, query_preview, cost)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    time.time(), session_id, provider, model_id, mode, latency_ms,
                    input_tokens, output_tokens, total_tok, retries,
                    tools_json, len(tools_list), memory_hits,
                    1 if success else 0, error_msg, query_preview[:100], cost
                ))
            logger.debug(f"Telemetry: {provider}/{mode} {latency_ms:.0f}ms {total_tok}tok")
        except Exception as e:
            logger.warning(f"Telemetry log failed: {e}")

    def log_tool_use(self, tool_name: str, mode: str = "", success: bool = True, latency_ms: float = 0):
        try:
            from nexus.observability.tracer import trace
            with trace("tool.use", {
                "tool.name": tool_name,
                "tool.mode": mode,
                "tool.success": success,
                "tool.latency_ms": latency_ms,
            }, span_type="tool"):
                pass
        except Exception:
            pass
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO tool_usage (timestamp, tool_name, mode, success, latency_ms) VALUES (?,?,?,?,?)",
                    (time.time(), tool_name, mode, 1 if success else 0, latency_ms)
                )
        except Exception:
            pass

    def update_skill_score(self, skill: str, score: float, success: bool = True):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO skill_scores (skill, attempts, successes, avg_score, last_run)
                    VALUES (?,1,?,?,?)
                    ON CONFLICT(skill) DO UPDATE SET
                        attempts  = attempts + 1,
                        successes = successes + ?,
                        avg_score = (avg_score * attempts + ?) / (attempts + 1),
                        last_run  = ?
                """, (skill, 1 if success else 0, score, time.time(),
                      1 if success else 0, score, time.time()))
        except Exception as e:
            logger.warning(f"Skill score update failed: {e}")

    def generate_dashboard_report(self, hours: int = 24) -> str:
        since = time.time() - hours * 3600
        lines = []

        try:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute("""
                    SELECT COUNT(*), AVG(latency_ms), SUM(total_tokens),
                           SUM(CASE WHEN success=0 THEN 1 ELSE 0 END),
                           SUM(cost)
                    FROM invocations WHERE timestamp > ?
                """, (since,)).fetchone()

                total, avg_lat, total_tok, errors, total_cost = row
                total    = total    or 0
                avg_lat  = avg_lat  or 0
                total_tok= total_tok or 0
                errors   = errors   or 0
                total_cost = total_cost or 0.0
                success_rate = round((total - errors) / max(total, 1) * 100, 1)

                lines.append("=" * 58)
                lines.append(f"  FRIDAY OBSERVABILITY DASHBOARD  (last {hours}h)")
                lines.append("=" * 58)
                lines.append(f"  Total Invocations : {total}")
                lines.append(f"  Avg Latency       : {avg_lat:.0f}ms")
                lines.append(f"  Total Tokens      : {total_tok:,}")
                lines.append(f"  Total Cost        : ${total_cost:.6f}")
                lines.append(f"  Success Rate      : {success_rate}%")
                lines.append(f"  Errors            : {errors}")
                lines.append("")

                providers = conn.execute("""
                    SELECT provider, COUNT(*), AVG(latency_ms), SUM(total_tokens),
                           SUM(CASE WHEN success=0 THEN 1 ELSE 0 END)
                    FROM invocations WHERE timestamp > ?
                    GROUP BY provider ORDER BY COUNT(*) DESC
                """, (since,)).fetchall()

                if providers:
                    lines.append("  Provider Breakdown:")
                    lines.append(f"  {'Provider':<12} {'Calls':>6} {'Avg Lat':>9} {'Tokens':>10} {'Errors':>7}")
                    lines.append("  " + "-" * 50)
                    for p, calls, lat, tok, err in providers:
                        p_val = p if p is not None else "unknown"
                        lat_val = lat if lat is not None else 0
                        tok_val = tok if tok is not None else 0
                        err_val = err if err is not None else 0
                        lines.append(f"  {p_val:<12} {calls:>6} {lat_val:>8.0f}ms {tok_val:>10,} {err_val:>7}")
                    lines.append("")

                modes = conn.execute("""
                    SELECT mode, COUNT(*), AVG(latency_ms)
                    FROM invocations WHERE timestamp > ?
                    GROUP BY mode ORDER BY COUNT(*) DESC
                """, (since,)).fetchall()

                if modes:
                    lines.append("  Mode Usage:")
                    for m, cnt, lat in modes:
                        m_val = m if m is not None else "unknown"
                        bar = "#" * min(int(cnt / max(total, 1) * 20), 20)
                        lines.append(f"  {m_val:<12} {cnt:>4}x  {bar}")
                    lines.append("")

                tools = conn.execute("""
                    SELECT tool_name, COUNT(*), AVG(CASE WHEN success=1 THEN 1.0 ELSE 0.0 END)*100
                    FROM tool_usage WHERE timestamp > ?
                    GROUP BY tool_name ORDER BY COUNT(*) DESC LIMIT 10
                """, (since,)).fetchall()

                if tools:
                    lines.append("  Top Tools Used:")
                    for t, cnt, sr in tools:
                        t_val = t if t is not None else "unknown"
                        sr_val = sr if sr is not None else 0.0
                        lines.append(f"  {t_val:<30} {cnt:>4}x  {sr_val:.0f}% ok")
                    lines.append("")

                skills = conn.execute("""
                    SELECT skill, attempts, successes, avg_score
                    FROM skill_scores ORDER BY avg_score DESC LIMIT 10
                """).fetchall()

                if skills:
                    lines.append("  Skill Benchmark Scores:")
                    for sk, att, succ, score in skills:
                        sk_val = sk if sk is not None else "unknown"
                        score_val = score if score is not None else 0.0
                        bar = "#" * int(score_val / 10)
                        lines.append(f"  {sk_val:<25} {score_val:>5.1f}/10  {bar}  ({succ}/{att})")
                    lines.append("")

                slow = conn.execute("""
                    SELECT query_preview, provider, mode, latency_ms
                    FROM invocations WHERE timestamp > ?
                    ORDER BY latency_ms DESC LIMIT 5
                """, (since,)).fetchall()

                if slow:
                    lines.append("  Slowest Queries:")
                    for qp, prov, md, lat in slow:
                        lat_val = lat if lat is not None else 0
                        qp_val = qp if qp else ""
                        lines.append(f"  [{prov}/{md}] {lat_val:.0f}ms — {qp_val[:45]}")
                    lines.append("")

        except Exception as e:
            lines.append(f"  Dashboard error: {e}")

        lines.append("=" * 58)
        return "\n".join(lines)

    def get_provider_health(self) -> dict:
        try:
            with sqlite3.connect(self.db_path) as conn:
                since = time.time() - 3600
                rows = conn.execute("""
                    SELECT provider,
                           AVG(latency_ms) as avg_lat,
                           AVG(CASE WHEN success=1 THEN 1.0 ELSE 0.0 END) as success_rate,
                           COUNT(*) as call_count
                    FROM invocations WHERE timestamp > ?
                    GROUP BY provider
                """, (since,)).fetchall()
                return {r[0]: {"avg_lat": r[1], "success_rate": r[2], "calls": r[3]} for r in rows}
        except Exception:
            return {}


observability = ObservabilityEngine()
