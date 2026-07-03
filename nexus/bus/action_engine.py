import time
import logging

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.messages import trim_messages
from cognition.models.llm_engine import brain
from nexus.gateway.tool_gateway import ToolGateway
from nexus.observability.agent_metrics import metrics

logger = logging.getLogger("FRIDAY.Engine.Action")

def _build_action_prompt() -> str:
    """Build action engine prompt with dynamic language instruction."""
    try:
        from perception.polyglot import get_language_instruction
        lang_instruction = get_language_instruction()
    except Exception:
        lang_instruction = "Respond naturally in the user's language."
    return (
        f"Tu FRIDAY hai. Command execute kar rahi hai.\n\n"
        f"### RULES ###\n"
        f"- User ne app kholne, message bhejne, search karne, ya system control karne ko kaha hai.\n"
        f"- PEHLE tool call kar, phir result bata.\n"
        f"- Tool call kiye bina 'kar diya' mat bol.\n"
        f"- {lang_instruction}\n"
        f"- Agar tool fail ho to honestly bata de.\n"
    )

_ACTION_PROMPT = _build_action_prompt()

_ACTION_TOOL_NAMES = {
    "launch_pc_app", "execute_system_command",
    "desktop_scan", "desktop_click", "desktop_type_text", "desktop_get_text",
    "desktop_launch", "desktop_focus", "desktop_verify", "operate_keyboard",
    "web_start", "web_navigate", "web_click", "web_fill", "web_get_text",
    "web_select", "web_scroll", "web_press_key", "web_screenshot",
    "web_new_tab", "web_switch_tab", "web_current_url", "web_page_title",
    "send_whatsapp", "whatsapp_native_send", "whatsapp_check_messages",
    "phone_send_sms", "phone_make_call", "phone_connect", "phone_status",
    "my_location", "battery_info", "focus_mode", "friday_mode", "current_mode",
    "solve_math_exactly", "translate",
}

async def run(messages: list, gateway: ToolGateway) -> str:
    start = time.time()
    all_tools = gateway.get_tools()
    tools = [t for t in all_tools if hasattr(t, "name") and t.name in _ACTION_TOOL_NAMES]
    if not tools:
        tools = all_tools[:25]
    trimmed = trim_messages(
        messages, strategy="last", max_tokens=3000,
        start_on="human", include_system=False, allow_partial=False, token_counter=len,
    )
    sys_msg = SystemMessage(content=_ACTION_PROMPT)
    response = await brain.invoke([sys_msg] + trimmed, tools=tools, mode="general", max_time_budget=120.0)
    content = response.content if hasattr(response, "content") else str(response)
    tool_calls = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
            args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
            result = await gateway.execute(name, args)
            tool_calls.append({"tool": name, "result": result})
            metrics.record_latency(f"action.{name}", time.time() - start)
    dur = time.time() - start
    metrics.record_latency("action_engine", dur)
    logger.info(f"Action engine: {dur:.2f}s tools={len(tool_calls)}")
    return content