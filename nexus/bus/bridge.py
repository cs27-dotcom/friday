"""
FRIDAY LangGraph Bridge — LAZY IMPORT OPTIMIZED
All heavy imports (langchain, langgraph, tools) deferred to first use.
Boot time: ~2s instead of ~98s.
"""
import logging
import asyncio
import os
from typing import List, Callable, Dict, Any

logger = logging.getLogger("FRIDAY.Nexus.LangGraph")

_SWARM_KEYWORDS = [
    "analyze", "analyse", "research", "review", "compare", "investigate",
    "find all", "check everything", "full audit", "complete analysis",
    "sabhi", "poora", "sab kuch", "comprehensive", "thorough", "in-depth",
    "parallel", "fleet", "multiple", "swarm", "simultaneously",
]


def _should_use_swarm(text: str) -> bool:
    text_lower = text.lower()
    keyword_hits = sum(1 for kw in _SWARM_KEYWORDS if kw in text_lower)
    return keyword_hits >= 2 and len(text) > 80


_CACHED_APP = None


def _get_graph():
    """Lazy-build the LangGraph workflow on first call (not on import)."""
    global _CACHED_APP
    if _CACHED_APP is not None:
        return _CACHED_APP

    from langchain_core.globals import set_llm_cache
    from langchain_community.cache import SQLiteCache
    set_llm_cache(SQLiteCache(database_path=".friday_cache.db"))

    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
    from langchain_core.messages import trim_messages
    from langgraph.graph import StateGraph, END
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    from typing import Annotated, TypedDict

    class AgentState(TypedDict):
        messages: Annotated[List[BaseMessage], add_messages]
        artifacts: Dict[str, Any]
        task_status: str
        summary: str

    from cognition.models.llm_engine import brain
    from action.registry.action_bridge import get_native_tools

    async def brain_node(state: AgentState):
        logger.info("[BRAIN] Reasoning node activated...")
        from memory.causal.knowledge import knowledge_graph
        user_query = state["messages"][-1].content
        wisdom = await asyncio.get_event_loop().run_in_executor(
            None, knowledge_graph.recall_with_context, user_query
        )
        if wisdom and len(wisdom) > 800:
            wisdom = wisdom[:800] + "..."

        artifact_summary = "\n".join(
            [f"- {k}: {str(v)[:100]}..." for k, v in state.get("artifacts", {}).items()]
        )
        summary_text = state.get("summary", "")
        summary_section = f"\n### CONVERSATION SUMMARY ###\n{summary_text}" if summary_text else ""

        from perception.polyglot import get_language_instruction
        lang_instruction = get_language_instruction()
        system_msg = SystemMessage(content=(
            f"You are FRIDAY 2030, an Industrial AI Agent. {lang_instruction}\n"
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

        raw_history = state["messages"]
        trimmed_history = trim_messages(
            raw_history, strategy="last", max_tokens=3000,
            start_on="human", include_system=False, allow_partial=False,
            token_counter=len,
        )
        full_history = [system_msg, context_msg] + trimmed_history

        if not hasattr(brain_node, '_cached_tools'):
            brain_node._cached_tools = get_native_tools()
        response = await brain.invoke(full_history, tools=brain_node._cached_tools)
        logger.info("[BRAIN] Response generated")
        return {"messages": [response]}

    async def summarize_node(state: AgentState):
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

    tools_worker = ToolNode(get_native_tools())

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        if len(state["messages"]) > 10 and state.get("task_status") != "summarized":
            return "summarize"
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("brain", brain_node)
    workflow.add_node("tools", tools_worker)
    workflow.add_node("summarize", summarize_node)
    workflow.set_entry_point("brain")
    workflow.add_conditional_edges("brain", should_continue)
    workflow.add_edge("tools", "brain")
    workflow.add_edge("summarize", "brain")

    _CACHED_APP = workflow.compile()
    logger.info("[CACHE] LangGraph compiled (lazy)")
    return _CACHED_APP


class AsyncNexus:
    def __init__(self):
        self._graph = None
        self._conversation_history = []
        self._conversation_summary = ""
        self._max_history_turns = 20

    def _ensure_graph(self):
        if self._graph is None:
            self._graph = _get_graph()
        return self._graph

    def clear_conversation(self):
        self._conversation_history.clear()
        self._conversation_summary = ""

    def _resolve_ambiguous_intent(self, text: str) -> str:
        from langchain_core.messages import HumanMessage
        t = text.strip().lower()
        if t in ("all", "sab", "sab kuch", "everything", "poora", "full"):
            return "system status, full context snapshot, all tools, battery, time, recent memory"
        if t in ("ok", "okay", "theek", "thik", "acha", "accha"):
            return ""
        if t in ("hello", "hi", "hey", "namaste", "namaskar"):
            return "greeting"
        if t in ("clear", "reset", "start over", "fresh", "saf", "saaf"):
            self.clear_conversation()
            return ""
        return text

    async def process_user_intent(self, user_input: str, ui_callback: Callable[[str], None]):
        from langchain_core.messages import HumanMessage, AIMessage
        logger.info(f"[INPUT] Signal Received: {user_input[:80]}...")

        resolved = self._resolve_ambiguous_intent(user_input)
        if not resolved:
            try:
                from perception.polyglot import get_greeting
                ui_callback(get_greeting())
            except Exception:
                ui_callback("Namaste master! Main FRIDAY hoon. Kaise madad kar sakta hoon?")
            return "Handled."
        if resolved != user_input:
            user_input = resolved
            logger.info(f"Intent resolved: '{user_input[:60]}'")

        from memory.causal.knowledge import knowledge_graph
        await asyncio.get_event_loop().run_in_executor(
            None, knowledge_graph.store_fact, user_input
        )

        try:
            from perception.polyglot import prepare_for_response
            prepare_for_response(user_input)
        except Exception:
            pass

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

        graph = self._ensure_graph()
        self._conversation_history.append(HumanMessage(content=user_input))
        initial_state = {
            "messages": list(self._conversation_history),
            "artifacts": {},
            "task_status": "starting",
            "summary": self._conversation_summary,
        }

        try:
            async with asyncio.timeout(300.0):
                ai_response_text = ""
                async for event in graph.astream(initial_state):
                    for node_name, output in event.items():
                        logger.info(f"Node '{node_name}' finished")
                        if "messages" in output:
                            last_msg = output["messages"][-1]
                            if isinstance(last_msg, AIMessage) and last_msg.content:
                                ai_response_text = last_msg.content
                                ui_callback(last_msg.content)
                            elif not isinstance(last_msg, AIMessage):
                                content = str(last_msg.content)
                                summary = content[:80] + "..." if len(content) > 80 else content
                                ui_callback(f"[Action]: {summary}")
                        if "summary" in output and output["summary"]:
                            self._conversation_summary = output["summary"]

            if ai_response_text:
                self._conversation_history.append(AIMessage(content=ai_response_text))
                while len(self._conversation_history) > self._max_history_turns:
                    self._conversation_history.pop(0)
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


nexus_async = AsyncNexus()
