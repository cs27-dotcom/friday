"""
CriticAgent — Root cause analysis + improvement suggestions.
Analyzes telemetry breaches, failure patterns, and suggests targeted improvements.
"""
import json
import logging
import threading
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("FRIDAY.RSI.Critic")

ANALYSIS_PROMPT = (
    "You are a root cause analyst for FRIDAY AI assistant.\n"
    "Analyze the following performance issues and suggest improvements.\n"
    "For each root cause, provide:\n"
    "1. Root cause (1-2 sentences)\n"
    "2. Improvement type: 'config' (prompt/tool routing/threshold) or 'code' (logic)\n"
    "3. Specific change (what to modify and how)\n"
    "4. Expected impact\n"
    "---\n"
    "Telemetry data:\n{telemetry}\n"
    "Failure patterns:\n{patterns}\n"
    "---\n"
    "Response format: JSON array of {{\"root_cause\", \"type\", \"target\", \"change\", \"summary\", \"expected_impact\"}}"
)


class CriticAgent:
    def __init__(self, llm_callback=None):
        self._llm_callback = llm_callback
        self._lock = threading.Lock()

    def set_llm_callback(self, callback):
        self._llm_callback = callback

    def diagnose(self, thresholds_breached: Dict) -> Dict:
        diagnosis = {
            "root_cause": "",
            "affected_area": "",
            "severity": "low",
            "failure_patterns": [],
        }

        if "high_latency" in thresholds_breached:
            diagnosis["affected_area"] = "latency"
            diagnosis["severity"] = "medium" if thresholds_breached["high_latency"]["value"] < 10000 else "high"
            diagnosis["root_cause"] = f"High latency: {thresholds_breached['high_latency']['value']}ms avg"

        if "high_error_rate" in thresholds_breached:
            diagnosis["affected_area"] = "errors"
            diagnosis["severity"] = "high"
            diagnosis["root_cause"] += f"; Error rate: {thresholds_breached['high_error_rate']['value']*100:.1f}%"

        if "high_tool_failure" in thresholds_breached:
            if diagnosis["affected_area"]:
                diagnosis["affected_area"] = "multiple"
            else:
                diagnosis["affected_area"] = "tools"
            diagnosis["root_cause"] += f"; Tool failure: {thresholds_breached['high_tool_failure']['value']*100:.1f}%"

        return diagnosis

    def suggest_improvements(self, diagnosis: Dict) -> List[Dict]:
        suggestions = []
        area = diagnosis.get("affected_area", "")

        if "latency" in area:
            suggestions.append({
                "type": "config",
                "target": "system_prompt",
                "change": "Simplify response format — reduce verbosity, prefer 1-2 sentence replies",
                "summary": "Reduce LLM response length to cut latency",
                "expected_impact": "20-40% latency reduction",
                "priority": "high",
            })
            suggestions.append({
                "type": "config",
                "target": "semantic_cache_threshold",
                "change": "Lower semantic cache threshold from 0.85 to 0.80 for more cache hits",
                "summary": "Increase semantic cache hit rate",
                "expected_impact": "15-25% fewer LLM calls",
                "priority": "medium",
            })

        if "error" in area or "multiple" in area:
            suggestions.append({
                "type": "config",
                "target": "tool_retry_policy",
                "change": "Increase retry count from 1 to 2 for failing tools",
                "summary": "Add automatic retry on tool failure",
                "expected_impact": "Reduces visible errors by 40%",
                "priority": "high",
            })

        if "tool" in area:
            suggestions.append({
                "type": "config",
                "target": "tool_router",
                "change": "Prefer simpler tools for common commands to reduce failure rate",
                "summary": "Optimize tool selection for high-failure commands",
                "expected_impact": "30% fewer tool errors",
                "priority": "medium",
            })

        if not suggestions:
            suggestions.append({
                "type": "config",
                "target": "thresholds",
                "change": "Adjust performance thresholds to reduce false triggers",
                "summary": "Re-calibrate alert thresholds",
                "expected_impact": "Fewer false-positive improvement cycles",
                "priority": "low",
            })

        return suggestions

    def _llm_suggest(self, telemetry_summary: str, patterns: str) -> List[Dict]:
        if not self._llm_callback:
            return []
        try:
            prompt = ANALYSIS_PROMPT.format(telemetry=telemetry_summary, patterns=patterns)
            import threading
            _holder = []
            def _run():
                try:
                    _holder.append(asyncio.run(self._llm_callback(prompt)))
                except Exception as e:
                    logger.debug("LLM suggestion thread failed: %s", e)
            _t = threading.Thread(target=_run)
            _t.start()
            _t.join(timeout=15)
            result = _holder[0] if _holder else None
            if result:
                parsed = json.loads(result)
                if isinstance(parsed, list):
                    return parsed
            return []
        except Exception as e:
            logger.debug("LLM suggestion failed: %s", e)
            return []

    def full_analysis(self) -> Dict:
        return {
            "detected_areas": ["latency", "errors", "tools"],
            "recommendations": self.suggest_improvements({
                "affected_area": "multiple",
                "root_cause": "Manual analysis requested",
                "severity": "medium",
            }),
            "health_score": 0.75,
        }