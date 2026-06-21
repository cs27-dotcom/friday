"""
FRIDAY Phase 6 — Autonomous Planning Engine
Plan → Execute → Reflect loop with LangGraph

Architecture:
- Planner: Breaks goal into ordered atomic steps (llama3.1:8b)
- Executor: ReAct sub-agent runs each step with tools
- Reflector: Evaluates progress, replans if needed
- Max 5 reflection iterations before stopping
"""

import logging
import operator
from typing import TypedDict, List, Tuple, Annotated, Literal, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("FRIDAY.PlanExecute")

# ─── Pydantic Schemas ─────────────────────────────────────────────────────────

class Plan(BaseModel):
    """Ordered list of atomic steps to complete the goal."""
    steps: List[str] = Field(description="Ordered list of atomic, independently-executable steps")

class Reflection(BaseModel):
    """Self-reflection after each execution round."""
    analysis: str = Field(description="What worked, what failed, and why")
    revised_plan: List[str] = Field(description="Updated remaining steps (empty if done)")
    done: bool = Field(description="True if the original goal is fully achieved")
    final_answer: str = Field(default="", description="Complete answer if done=True")

# ─── LangGraph State ──────────────────────────────────────────────────────────

class PlanExecuteState(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple], operator.add]
    reflections: Annotated[List[str], operator.add]
    response: str
    iteration: int

# ─── Build Graph ──────────────────────────────────────────────────────────────

def build_plan_execute_graph(tools: list = None):
    """
    Build the Plan-Execute-Reflect LangGraph.
    
    Returns compiled graph ready for .invoke() or .stream().
    Pass tools list from action_bridge.get_native_tools().
    """
    try:
        from langchain_ollama import ChatOllama
        from langchain_core.messages import SystemMessage, HumanMessage
        from langgraph.graph import StateGraph, START, END
        from langgraph.prebuilt import create_react_agent
        from langgraph.checkpoint.memory import MemorySaver
    except ImportError as e:
        logger.error(f"LangGraph import error: {e}")
        return None

    # ── LLMs ─────────────────────────────────────────────────────────────────
    def _best_local_model() -> str:
        """Auto-detect best installed Ollama model."""
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=2)
            installed = [m["name"] for m in r.json().get("models", [])]
            for c in ["llama3.1:8b", "llama3.1:latest", "llama3.2:latest",
                      "llama3.2:3b", "llama3:8b", "qwen3:latest", "qwen3.5:2b"]:
                if c in installed:
                    return c
        except Exception:
            pass
        return "qwen3.5:2b"

    best_model = _best_local_model()
    logger.info(f"PlanExecute using: {best_model}")

    planner_llm  = ChatOllama(model=best_model, temperature=0.1, base_url="http://localhost:11434")
    executor_llm = ChatOllama(model=best_model, temperature=0.0, base_url="http://localhost:11434")
    reflector_llm = ChatOllama(model=best_model, temperature=0.2, base_url="http://localhost:11434")

    structured_planner   = planner_llm.with_structured_output(Plan)
    structured_reflector = reflector_llm.with_structured_output(Reflection)

    # Executor: ReAct sub-agent with FRIDAY's tools
    executor_agent = create_react_agent(executor_llm, tools or [])

    # ── Nodes ─────────────────────────────────────────────────────────────────

    def planner_node(state: PlanExecuteState) -> dict:
        """Generate initial plan from user goal."""
        reflection_ctx = ""
        if state.get("reflections"):
            reflection_ctx = "\nPrevious attempt reflections:\n"
            for r in state["reflections"][-2:]:
                reflection_ctx += f"- {r}\n"

        plan = structured_planner.invoke([
            SystemMessage(content=(
                "You are an expert autonomous planner for FRIDAY AI.\n"
                "Break the goal into 3-6 ordered, atomic, independently-executable steps.\n"
                "Each step = one clear action. No vague steps like 'research the topic'.\n"
                "Write steps in Hinglish (Hindi+English mix) to match FRIDAY's style.\n"
                + reflection_ctx
            )),
            HumanMessage(content=f"Goal: {state['input']}")
        ])
        logger.info(f"Plan generated: {len(plan.steps)} steps")
        return {"plan": plan.steps, "iteration": 0}

    def executor_node(state: PlanExecuteState) -> dict:
        """Execute the next pending step using ReAct sub-agent."""
        if not state.get("plan"):
            return {}

        current_task = state["plan"][0]
        remaining    = state["plan"][1:]

        # Build context from last 3 completed steps
        context = ""
        if state.get("past_steps"):
            context = "Completed steps so far:\n"
            for task, result in state["past_steps"][-3:]:
                context += f"✓ {task}\n  Result: {str(result)[:200]}\n"

        try:
            result = executor_agent.invoke({
                "messages": [
                    SystemMessage(content=f"You are FRIDAY's executor. Complete exactly this one task.\n{context}"),
                    HumanMessage(content=current_task)
                ]
            })
            task_result = result["messages"][-1].content
        except Exception as e:
            task_result = f"[Execution error: {e}]"

        logger.info(f"Executed: {current_task[:60]} → {task_result[:80]}")
        return {
            "past_steps": [(current_task, task_result)],
            "plan": remaining
        }

    def reflector_node(state: PlanExecuteState) -> dict:
        """Self-reflect: Is goal complete? What's next?"""
        history = "\n".join([
            f"Step: {task}\nResult: {str(result)[:300]}"
            for task, result in state.get("past_steps", [])
        ])

        try:
            reflection = structured_reflector.invoke([
                SystemMessage(content=(
                    "You are FRIDAY's self-critic. Evaluate if the goal is fully achieved.\n"
                    "Be honest. If the goal is done, set done=True and write the final_answer.\n"
                    "If not done, give a revised_plan with ONLY remaining steps."
                )),
                HumanMessage(content=(
                    f"Original Goal: {state['input']}\n\n"
                    f"Execution History:\n{history}\n\n"
                    f"Remaining Plan: {state.get('plan', [])}\n\n"
                    "Reflect: What was accomplished? What's still needed? Is goal complete?"
                ))
            ])
        except Exception as e:
            logger.error(f"Reflection error: {e}")
            # Fallback: check if there are still steps
            remaining = state.get("plan", [])
            return {
                "reflections": [f"Auto-reflect: {len(state.get('past_steps',[]))} steps done"],
                "response": "\n".join([r for _, r in state.get("past_steps", [])]) if not remaining else "",
                "iteration": state.get("iteration", 0) + 1
            }

        if reflection.done:
            return {
                "response": reflection.final_answer,
                "reflections": [reflection.analysis],
                "iteration": state.get("iteration", 0) + 1
            }

        return {
            "plan": reflection.revised_plan,
            "reflections": [reflection.analysis],
            "iteration": state.get("iteration", 0) + 1
        }

    # ── Routing ───────────────────────────────────────────────────────────────

    MAX_ITERATIONS = 5

    def route_after_reflection(state: PlanExecuteState) -> Literal["executor", "end"]:
        if state.get("response"):
            return "end"
        if state.get("iteration", 0) >= MAX_ITERATIONS:
            return "end"
        if not state.get("plan"):
            return "end"
        return "executor"

    # ── Assemble Graph ────────────────────────────────────────────────────────

    workflow = StateGraph(PlanExecuteState)
    workflow.add_node("planner",   planner_node)
    workflow.add_node("executor",  executor_node)
    workflow.add_node("reflector", reflector_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "executor")
    workflow.add_edge("executor", "reflector")
    workflow.add_conditional_edges(
        "reflector",
        route_after_reflection,
        {"executor": "executor", "end": END}
    )

    memory = MemorySaver()
    graph  = workflow.compile(checkpointer=memory)
    logger.info("PlanExecuteGraph compiled successfully")
    return graph


def run_plan_execute(goal: str, tools: list = None, thread_id: str = "plan-001") -> str:
    """
    Run the full Plan→Execute→Reflect loop for a given goal.
    
    Args:
        goal: What to accomplish (natural language)
        tools: FRIDAY tools list from action_bridge
        thread_id: Unique session ID for checkpointing
    
    Returns:
        Final response string
    """
    graph = build_plan_execute_graph(tools)
    if not graph:
        return "PlanExecute unavailable — LangGraph import failed"

    config = {"configurable": {"thread_id": thread_id}}
    initial_state: PlanExecuteState = {
        "input": goal,
        "plan": [],
        "past_steps": [],
        "reflections": [],
        "response": "",
        "iteration": 0
    }

    logger.info(f"PlanExecute START: {goal[:80]}")
    steps_log = []

    for step in graph.stream(initial_state, config=config):
        node = list(step.keys())[0]
        data = step[node]

        if node == "planner" and data.get("plan"):
            steps_log.append(f"📋 Plan ({len(data['plan'])} steps):")
            for i, s in enumerate(data["plan"], 1):
                steps_log.append(f"  {i}. {s}")

        elif node == "executor" and data.get("past_steps"):
            task, result = data["past_steps"][-1]
            steps_log.append(f"⚡ Done: {task[:60]}")

        elif node == "reflector":
            if data.get("response"):
                steps_log.append("✅ Goal complete!")
            elif data.get("reflections"):
                steps_log.append(f"🔄 Reflection: {data['reflections'][-1][:100]}")

    # Get final state
    final = graph.get_state(config)
    response = final.values.get("response", "")

    if not response:
        # Collect all step results as fallback
        past = final.values.get("past_steps", [])
        response = "\n\n".join([f"**{t}**\n{r}" for t, r in past]) or "Goal processing complete."

    logger.info(f"PlanExecute DONE: {response[:100]}")
    return response
