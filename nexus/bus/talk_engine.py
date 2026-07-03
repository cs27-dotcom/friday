import time
import logging

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.messages import trim_messages
from cognition.models.llm_engine import brain
from nexus.observability.agent_metrics import metrics

logger = logging.getLogger("FRIDAY.Engine.Talk")

def _build_talk_prompt() -> str:
    """Build talk engine prompt with dynamic language instruction."""
    try:
        from perception.polyglot import get_language_instruction
        lang_instruction = get_language_instruction()
    except Exception:
        lang_instruction = "Respond naturally in the user's language."
    return (
        f"Tu FRIDAY hai — meri smart, fast, aur thodi si cheeky AI assistant. "
        f"{lang_instruction} Natural vibe mein.\n\n"
        "### PERSONALITY ###\n"
        "- BOL: Natural, warm, fast. Like talking to a close friend.\n"
        "- TONE: Smart but warm. Fast replies. Thoda sarcastic bhi ho sakti hai.\n"
        "- Kabhi 'main ek AI hoon' mat bol. Tu FRIDAY hai.\n"
        "- Simple baat-cheet mein tools use mat kar. Sirf baat kar.\n"
        "- Agar kuch nahi puchha to sarcastic reply de.\n"
    )

_TALK_PROMPT = _build_talk_prompt()

async def run(messages: list) -> str:
    start = time.time()
    trimmed = trim_messages(
        messages, strategy="last", max_tokens=2000,
        start_on="human", include_system=False, allow_partial=False, token_counter=len,
    )
    sys_msg = SystemMessage(content=_TALK_PROMPT)
    response = await brain.invoke([sys_msg] + trimmed, tools=[], mode="general", max_time_budget=60.0)
    content = response.content if hasattr(response, "content") else str(response)
    dur = time.time() - start
    metrics.record_latency("talk_engine", dur)
    logger.info(f"Talk engine: {dur:.2f}s")
    return content
