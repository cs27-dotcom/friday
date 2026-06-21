import time
import logging
from collections import defaultdict
from typing import Optional

logger = logging.getLogger("FRIDAY.Observability.Metrics")

class MetricsCollector:
    def __init__(self):
        self._counts: dict[str, int] = defaultdict(int)
        self._latencies: dict[str, list[float]] = defaultdict(list)
        self._errors: dict[str, int] = defaultdict(int)
        self._session_start = time.time()

    def count(self, key: str, n: int = 1):
        self._counts[key] += n

    def record_latency(self, key: str, duration_s: float):
        self._latencies[key].append(duration_s)
        self._counts[f"{key}.calls"] += 1

    def record_error(self, key: str):
        self._errors[key] += 1

    def get_summary(self) -> dict:
        summary = {}
        for key in set(list(self._counts.keys()) + list(self._errors.keys()) + list(self._latencies.keys())):
            c = self._counts.get(key, 0)
            e = self._errors.get(key, 0)
            lats = self._latencies.get(key, [])
            if lats:
                summary[key] = {
                    "count": c,
                    "errors": e,
                    "avg_s": round(sum(lats) / len(lats), 3),
                    "min_s": round(min(lats), 3),
                    "max_s": round(max(lats), 3),
                    "p50_s": round(sorted(lats)[len(lats)//2], 3),
                }
            else:
                summary[key] = {"count": c, "errors": e}
        summary["_session_duration_s"] = round(time.time() - self._session_start, 1)
        return summary

    def print_summary(self):
        s = self.get_summary()
        print("\n=== METRICS SUMMARY ===")
        for k, v in sorted(s.items()):
            if k.startswith("_"):
                continue
            parts = [f"{k}: {v['count']} calls"]
            if v.get("errors"):
                parts.append(f"{v['errors']} errors")
            if v.get("avg_s"):
                parts.append(f"avg={v['avg_s']}s p50={v['p50_s']}s max={v['max_s']}s")
            print("  " + " | ".join(parts))
        print(f"Session: {s['_session_duration_s']}s\n")

    def reset(self):
        self._counts.clear()
        self._latencies.clear()
        self._errors.clear()
        self._session_start = time.time()

metrics = MetricsCollector()
