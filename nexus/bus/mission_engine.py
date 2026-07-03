import time
import logging

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.messages import trim_messages
from cognition.models.llm_engine import brain
from nexus.gateway.tool_gateway import ToolGateway
from nexus.observability.agent_metrics import metrics

logger = logging.getLogger("FRIDAY.Engine.Mission")

def _build_mission_prompt() -> str:
    """Build mission engine prompt with dynamic language instruction."""
    try:
        from perception.polyglot import get_language_instruction
        lang_instruction = get_language_instruction()
    except Exception:
        lang_instruction = "Respond and explain naturally in the user's language."
    return (
        "Tu FRIDAY hai. Complex mission mode mein hai.\n\n"
        "### CAPABILITIES ###\n"
        "- Coding, research, planning, multi-step workflows\n"
        "- Memory recall, knowledge graph search, file operations\n"
        "- Sab tools available hain — tool gateway handle karega\n\n"
        "### RULES ###\n"
        "- Ek baar mein ek step execute kar. Verify. Phir next.\n"
        f"- {lang_instruction}\n"
        "- Tool fail ho to alternative try kar.\n"
        "- Final result clearly bata.\n"
    )

_MISSION_PROMPT = _build_mission_prompt()

_MISSION_TOOL_NAMES = {
    "execute_safe_code", "coding_agent", "check_pipeline",
    "read_file", "write_file", "list_files", "search_code", "run_tests",
    "start_dev_server", "scaffold_project",
    "dev_watch", "dev_watch_status", "dev_watch_stop", "dev_watch_list",
    "dev_deploy", "dev_deploy_status", "dev_deploy_list",
    "remember_fact", "query_knowledge_graph", "hybrid_search",
    "entity_lookup", "search_past_conversations", "memory_status",
    "health_dashboard", "log_health_metric", "health_advice",
    "scheduler_add_cron", "scheduler_add_interval", "scheduler_list",
    "calendar_add", "calendar_list", "task_add", "task_list", "task_complete",
    "workflow_save", "workflow_load", "workflow_list",
    "lesson_store", "lesson_recall", "lesson_list",
    "execute_system_command", "vision_ocr_screen", "vision_describe_screen",
    "solve_math_exactly", "show_dashboard",
}

_MAX_ITERATIONS = 5

async def run(messages: list, gateway: ToolGateway) -> str:
    start = time.time()
    all_tools = gateway.get_tools()
    tools = [t for t in all_tools if hasattr(t, "name") and t.name in _MISSION_TOOL_NAMES]
    if not tools:
        tools = all_tools[:40]
    trimmed = trim_messages(
        messages, strategy="last", max_tokens=4000,
        start_on="human", include_system=False, allow_partial=False, token_counter=len,
    )
    sys_msg = SystemMessage(content=_MISSION_PROMPT)
    response = await brain.invoke([sys_msg] + trimmed, tools=tools, mode="dev", max_time_budget=300.0)
    content = response.content if hasattr(response, "content") else str(response)
    final_text = content
    iterations = 0
    while iterations < _MAX_ITERATIONS:
        tool_calls = []
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
                result = await gateway.execute(name, args)
                tool_calls.append({"tool": name, "result": result})
            if tool_calls:
                result_msgs = []
                for tc in tool_calls:
                    r = tc["result"]
                    msg = f"Tool '{tc['tool']}': {'success' if r['success'] else 'failed'} | {r.get('output') or r.get('error', '')}"
                    result_msgs.append(msg)
                trimmed.append(AIMessage(content="\n".join(result_msgs)))
                response = await brain.invoke([sys_msg] + trimmed, tools=tools, mode="dev", max_time_budget=300.0)
                content = response.content if hasattr(response, "content") else str(response)
                if content:
                    final_text = content
                iterations += 1
            else:
                break
        else:
            break
    dur = time.time() - start
    metrics.record_latency("mission_engine", dur)
    logger.info(f"Mission engine: {dur:.2f}s iterations={iterations}")
    return final_text