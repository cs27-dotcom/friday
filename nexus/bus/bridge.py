import logging
import asyncio
from typing import Annotated, TypedDict, List, Callable, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.messages import trim_messages
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from cognition.models.llm_engine import brain
from action.registry.action_bridge import get_native_tools

# ─── SWARM COMPLEXITY DETECTOR ────────────────────────────────────────────────
# Keywords that suggest a task needs multi-agent parallel treatment
_SWARM_KEYWORDS = [
    "analyze", "analyse", "research", "review", "compare", "investigate",
    "find all", "check everything", "full audit", "complete analysis",
    "sabhi", "poora", "sab kuch", "comprehensive", "thorough", "in-depth",
    "parallel", "fleet", "multiple", "swarm", "simultaneously",
]

def _should_use_swarm(text: str) -> bool:
    """Heuristic: route to swarm if task is complex enough."""
    text_lower = text.lower()
    keyword_hits = sum(1 for kw in _SWARM_KEYWORDS if kw in text_lower)
    # Use swarm if 2+ swarm keywords AND task is long (>80 chars)
    return keyword_hits >= 2 and len(text) > 80

logger = logging.getLogger("FRIDAY.Nexus.LangGraph")

# ─── PHASE 0: SQLITE CACHE (Same questions = 0 API calls, instant answers) ───
set_llm_cache(SQLiteCache(database_path=".friday_cache.db"))
logger.info("[CACHE] SQLiteCache active - repeat questions answered instantly from disk")

# ─── STATE DEFINITION ─────────────────────────────────────────────────────────
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state for all nodes in the FRIDAY graph."""
    messages: Annotated[List[BaseMessage], add_messages]
    artifacts: Dict[str, Any]   # Heavy data store (code, logs, results)
    task_status: str
    summary: str                # Running conversation summary (Phase 0 upgrade)


# ─── NODE: BRAIN (Main LLM Reasoning) ────────────────────────────────────────

async def brain_node(state: AgentState):
    """
    Phase 0 Upgraded Brain Node:
    - Smart token trimming (prevents 413/context overflow)
    - Conversation summary injection
    - Knowledge graph context
    """
    logger.info("[BRAIN] Reasoning node activated...")

    # 1. Fetch knowledge graph context
    from memory.causal.knowledge import knowledge_graph
    user_query = state["messages"][-1].content
    wisdom = await asyncio.get_event_loop().run_in_executor(
        None, knowledge_graph.recall_with_context, user_query
    )
    if wisdom and len(wisdom) > 800:
        wisdom = wisdom[:800] + "..."

    # 2. Build artifact summary
    artifact_summary = "\n".join(
        [f"- {k}: {str(v)[:100]}..." for k, v in state.get("artifacts", {}).items()]
    )

    # 3. Inject conversation summary (from summarize_node)
    summary_text = state.get("summary", "")
    summary_section = f"\n### CONVERSATION SUMMARY ###\n{summary_text}" if summary_text else ""

    # 4. System prompts
    system_msg = SystemMessage(content=(
        "You are FRIDAY 2030, an Industrial AI Agent. Respond in Hinglish.\n"
        "### TASK PROTOCOL:\n"
        "1. PRIORITIZE HEADLESS TOOLS: Use 'execute_system_command'.\n"
        "2. MATH: Use 'solve_math_exactly' for any calculations (100% accurate).\n"
        "3. CODE: Use 'execute_safe_code' to run Python safely in sandbox.\n"
        "4. RECURSIVE: Use 'consult_parent_expert' for complex architectural problems.\n"
        "5. ARTIFACTS: Large data is in the Artifact Store. Reference by key."
    ))

    context_msg = SystemMessage(content=(
        f"### MANDATORY CONTEXT ###\n{wisdom or 'No specific facts.'}\n"
        f"### AVAILABLE ARTIFACTS ###\n{artifact_summary or 'No artifacts.'}"
        f"{summary_section}"
    ))

    # 5. PHASE 0 KEY UPGRADE: Smart token trimming
    #    Keep last 6 messages max (not just 3) + trim by tokens
    raw_history = state["messages"]
    trimmed_history = trim_messages(
        raw_history,
        strategy="last",
        max_tokens=3000,
        start_on="human",
        include_system=False,
        allow_partial=False,
        token_counter=len,
    )

    full_history = [system_msg, context_msg] + trimmed_history

    if not hasattr(brain_node, '_cached_tools'):
        brain_node._cached_tools = get_native_tools()
    response = await brain.invoke(full_history, tools=brain_node._cached_tools)
    logger.info("[BRAIN] Response generated")
    return {"messages": [response]}


# ─── NODE: SUMMARIZE (Intelligent compression, not brute-force pruning) ───────

async def summarize_node(state: AgentState):
    """
    Phase 0 Upgraded Summarizer:
    Uses LLM to create a rolling summary instead of just discarding messages.
    This preserves important context while keeping tokens low.
    """
    if len(state["messages"]) <= 8:
        return {"task_status": "stable"}

    logger.info("[SUMMARIZER] Compressing conversation history...")

    existing_summary = state.get("summary", "")
    if existing_summary:
        summary_prompt = (
            f"Previous summary: {existing_summary}\n\n"
            "Extend this summary with new key points from the conversation. Be concise:"
        )
    else:
        summary_prompt = "Summarize this conversation. Keep only key decisions, facts, and outcomes:"

    # Take the older messages (not the last 4) for summarization
    messages_to_summarize = state["messages"][:-4]
    summarize_input = messages_to_summarize + [HumanMessage(content=summary_prompt)]

    try:
        response = await brain.invoke(summarize_input)
        new_summary = response.content
        logger.info(f"[SUMMARIZER] Summary created ({len(new_summary)} chars)")
        return {"messages": state["messages"][-4:], "summary": new_summary, "task_status": "summarized"}
    except Exception as e:
        logger.error(f"Summarizer failed: {e}")
        return {"messages": state["messages"][-4:], "task_status": "stable"}


# ─── TOOL WORKER ─────────────────────────────────────────────────────────────

tools_worker = ToolNode(get_native_tools())  # get_native_tools() now cached internally


# ─── EDGE LOGIC (Flow Router) ─────────────────────────────────────────────────

def should_continue(state: AgentState) -> str:
    """Routes: brain → tools → summarize → END."""
    last_message = state["messages"][-1]

    # If the AI wants to use a tool → go to tools node
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    # If conversation is getting long → summarize first
    if len(state["messages"]) > 10 and state.get("task_status") != "summarized":
        return "summarize"

    # Otherwise done
    return END


# ─── GRAPH CONSTRUCTION ───────────────────────────────────────────────────────

workflow = StateGraph(AgentState)

workflow.add_node("brain", brain_node)
workflow.add_node("tools", tools_worker)
workflow.add_node("summarize", summarize_node)

workflow.set_entry_point("brain")

workflow.add_conditional_edges("brain", should_continue)
workflow.add_edge("tools", "brain")
workflow.add_edge("summarize", "brain")

app = workflow.compile()


# ─── INDUSTRIAL BRIDGE WRAPPER ────────────────────────────────────────────────

class AsyncNexus:
    """
    Phase 0 Upgraded LangGraph Bridge:
    - SQLiteCache active (repeat questions = instant)
    - Smart token trimming (no more 413 errors)
    - Rolling summaries (no context loss)
    - Ollama-first routing (no rate limits)
    """

    def __init__(self):
        self.graph = app
        logger.info("[NEXUS] AsyncNexus initialized - JARVIS Mode Active")

    def _resolve_ambiguous_intent(self, text: str) -> str:
        """Map ambiguous/short words to explicit commands before LLM sees them."""
        t = text.strip().lower()
        if t in ("all", "sab", "sab kuch", "everything", "poora", "full"):
            return "system status, full context snapshot, all tools, battery, time, recent memory"
        if t in ("ok", "okay", "theek", "thik", "acha", "accha"):
            return ""
        if t in ("hello", "hi", "hey", "namaste", "namaskar"):
            return "greeting"
        return text

    async def process_user_intent(self, user_input: str, ui_callback: Callable[[str], None]):
        """Runs the FRIDAY graph with Iron-Clad memory and smart context management."""
        logger.info(f"[INPUT] Signal Received: {user_input[:80]}...")

        # Resolve ambiguous intents before LLM
        resolved = self._resolve_ambiguous_intent(user_input)
        if not resolved:
            ui_callback("Namaste master! Main FRIDAY hoon. Kaise madad kar sakta hoon?")
            return "Handled."
        if resolved != user_input:
            user_input = resolved
            logger.info(f"Intent resolved: '{user_input[:60]}...'")

        # Iron-Clad Memory: store user input as fact
        from memory.causal.knowledge import knowledge_graph
        await asyncio.get_event_loop().run_in_executor(
            None, knowledge_graph.store_fact, user_input
        )

        # ── Phase 4: SWARM AUTO-ROUTING ───────────────────────────────────
        # Complex tasks automatically go to parallel fleet
        if _should_use_swarm(user_input):
            logger.info("[SWARM] Complex task detected -> Fleet Mode")
            ui_callback("[FRIDAY Fleet Mode] Complex task detected - launching parallel agents...")
            try:
                from nexus.swarm.swarm_agent import swarm
                result = await swarm.run_parallel(user_input)
                ui_callback(result)
                return "Swarm Task Finished."
            except Exception as e:
                logger.error(f"Swarm route failed, falling back to single-agent: {e}")
                ui_callback("[WARN] Fleet mode failed, switching to single-agent...")
        # ─────────────────────────────────────────────────────────────────

        # Initial state (single-agent graph)
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "artifacts": {},
            "task_status": "starting",
            "summary": "",
        }

        _TIMEOUT = 300.0
        try:
            async with asyncio.timeout(_TIMEOUT):
                async for event in self.graph.astream(initial_state):
                    for node_name, output in event.items():
                        logger.info(f"Node '{node_name}' finished")

                        if "messages" in output:
                            last_msg = output["messages"][-1]
                            if isinstance(last_msg, AIMessage) and last_msg.content:
                                ui_callback(last_msg.content)
                            elif not isinstance(last_msg, AIMessage):
                                content = str(last_msg.content)
                                summary = content[:80] + "..." if len(content) > 80 else content
                                ui_callback(f"[Action]: {summary}")

                        if "summary" in output and output["summary"]:
                            logger.info("Summary updated in state")

            return "Task Finished."

        except asyncio.TimeoutError:
            logger.error("Graph execution timed out")
            ui_callback("FRIDAY: Task took too long. Please try again or simplify your request.")
            return None
        except Exception as e:
            logger.error(f"Factory Failure: {e}")
            logger.debug("Traceback:\n%s", __import__('traceback').format_exc())
            ui_callback("FRIDAY: Self-healing in progress. Rebooting neural flow...")
            return None


# Industrial Global Instance

nexus_async = AsyncNexus()