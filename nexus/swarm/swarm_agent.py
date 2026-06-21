"""
FRIDAY Phase 4: Multi-Agent Swarm Fleet
=========================================
Implements LangGraph's parallel Send API to create a Fleet Manager.

Architecture (Supervisor + Fan-out):
  User Task
      ↓
  [Decomposer] — LLM breaks task into N subtasks
      ↓ (Send API — parallel fan-out)
  [Agent A] [Agent B] [Agent C]   ← run SIMULTANEOUSLY
      ↓           ↓         ↓
  results merged via operator.add
      ↓
  [Synthesizer] — combines all results into final answer
      ↓
  Final Answer (3x faster than sequential)

JARVIS Principle: "Divide and Conquer at lightspeed."
"""

import asyncio
import logging
import operator
from typing import Annotated, TypedDict, List, Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END, START
from langgraph.types import Send

logger = logging.getLogger("FRIDAY.Swarm.Fleet")


# ─── SWARM STATE ──────────────────────────────────────────────────────────────

class SwarmState(TypedDict):
    """State shared across the entire swarm fleet."""
    original_task: str
    subtasks: List[str]                           # Decomposed parallel tasks
    results: Annotated[List[str], operator.add]   # Parallel merge (fan-in)
    agent_count: int
    final_answer: str
    error: Optional[str]


class WorkerState(TypedDict):
    """State for each individual parallel worker agent."""
    subtask: str
    worker_id: int
    result: str


# ─── NODE: TASK DECOMPOSER ────────────────────────────────────────────────────

async def decompose_task(state: SwarmState) -> dict:
    """
    Fleet Manager node: LLM breaks a complex task into 2-4 parallel subtasks.
    Each subtask is independent and can be solved concurrently.
    """
    from cognition.models.llm_engine import brain

    logger.info(f"🧩 DECOMPOSER: Breaking task into parallel subtasks...")

    decompose_prompt = f"""You are a Fleet Manager AI. Break this complex task into 2-4 independent parallel subtasks.

TASK: {state['original_task']}

Rules:
- Each subtask must be INDEPENDENT (can run without the others)
- Each subtask should be specific and actionable
- Return ONLY a numbered list, one subtask per line
- No explanations, just the subtasks

Example format:
1. Research X topic and find key facts
2. Analyze Y component and identify issues  
3. Generate Z solution based on findings"""

    try:
        response = await brain.invoke([
            SystemMessage(content="You are a precise task decomposer. Output ONLY numbered subtasks."),
            HumanMessage(content=decompose_prompt)
        ])

        # Parse numbered list
        lines = response.content.strip().split('\n')
        subtasks = []
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                # Remove leading number/bullet
                clean = line.lstrip('0123456789.-•) ').strip()
                if len(clean) > 10:
                    subtasks.append(clean)

        if not subtasks:
            # Fallback: treat original as single task
            subtasks = [state['original_task']]

        # Cap at 4 agents
        subtasks = subtasks[:4]
        logger.info(f"✅ DECOMPOSER: Created {len(subtasks)} parallel subtasks")
        return {
            "subtasks": subtasks,
            "agent_count": len(subtasks),
        }

    except Exception as e:
        logger.error(f"Decomposer error: {e}")
        return {"subtasks": [state['original_task']], "agent_count": 1}


# ─── FAN-OUT: Send API (Parallel Dispatch) ────────────────────────────────────

def dispatch_parallel_agents(state: SwarmState) -> List[Send]:
    """
    LangGraph Send API: Dispatches each subtask to a PARALLEL worker agent.
    All workers run SIMULTANEOUSLY — not sequentially.

    3 subtasks → 3 agents running at once → 3x speed vs sequential.
    """
    logger.info(f"🛰️  DISPATCH: Launching {len(state['subtasks'])} parallel agents...")
    return [
        Send(
            "agent_worker",
            {"subtask": task, "worker_id": i + 1, "result": ""}
        )
        for i, task in enumerate(state["subtasks"])
    ]


# ─── NODE: AGENT WORKER (Runs N times in parallel) ───────────────────────────

async def agent_worker(state: WorkerState) -> dict:
    """
    Individual parallel worker agent.
    Each instance handles ONE subtask independently.
    Multiple instances run simultaneously via LangGraph's Send API.
    """
    from cognition.models.llm_engine import brain

    worker_id = state.get("worker_id", 1)
    subtask    = state.get("subtask", "")
    logger.info(f"⚙️  AGENT-{worker_id}: Starting → {subtask[:60]}...")

    worker_prompt = f"""You are Specialist Agent #{worker_id} in FRIDAY's AI fleet.
Your mission: Complete THIS specific subtask with precision.

SUBTASK: {subtask}

Instructions:
- Focus ONLY on this specific subtask
- Be thorough but concise
- Provide a clear, actionable result
- Use Hinglish for the response"""

    try:
        response = await brain.invoke([
            SystemMessage(content=f"You are Specialist Agent #{worker_id}. Complete your assigned subtask precisely."),
            HumanMessage(content=worker_prompt)
        ])
        result = response.content
        logger.info(f"✅ AGENT-{worker_id}: Completed ({len(result)} chars)")

        # Return result to be merged by operator.add
        formatted = f"\n### 🤖 Agent {worker_id} Result:\n**Subtask:** {subtask}\n**Result:**\n{result}"
        return {"results": [formatted]}

    except Exception as e:
        logger.error(f"AGENT-{worker_id} error: {e}")
        error_msg = f"\n### 🤖 Agent {worker_id}: ERROR\n{subtask}\nError: {e}"
        return {"results": [error_msg]}


# ─── NODE: SYNTHESIZER (Fan-in — Merge all results) ───────────────────────────

async def synthesize_results(state: SwarmState) -> dict:
    """
    Fleet Synthesizer: Combines all parallel agent results into one coherent answer.
    This is the fan-in step after all parallel agents complete.
    """
    from cognition.models.llm_engine import brain

    logger.info(f"🔀 SYNTHESIZER: Merging {len(state['results'])} agent results...")

    all_results = "\n".join(state["results"])

    synthesize_prompt = f"""You are the FRIDAY Fleet Synthesizer.
{len(state['results'])} specialist agents have completed their parallel work on this task:

ORIGINAL TASK: {state['original_task']}

AGENT RESULTS:
{all_results}

Your job:
1. Synthesize all results into ONE comprehensive, coherent answer
2. Eliminate redundancy
3. Ensure all key findings are included
4. Respond in Hinglish
5. Format clearly with key points highlighted"""

    try:
        response = await brain.invoke([
            SystemMessage(content="You are the FRIDAY Fleet Synthesizer. Combine parallel agent results."),
            HumanMessage(content=synthesize_prompt)
        ])

        final = (
            f"🛰️ **FRIDAY Fleet Report** ({len(state['results'])} agents worked in parallel)\n\n"
            f"{response.content}"
        )
        logger.info(f"✅ SYNTHESIZER: Final answer ready ({len(final)} chars)")
        return {"final_answer": final}

    except Exception as e:
        logger.error(f"Synthesizer error: {e}")
        # Fallback: just return raw results
        raw = "\n\n".join(state["results"])
        return {"final_answer": f"🛰️ Fleet Results (raw):\n{raw}"}


# ─── GRAPH CONSTRUCTION ───────────────────────────────────────────────────────

def _build_swarm_graph() -> StateGraph:
    """Builds the parallel swarm StateGraph."""

    builder = StateGraph(SwarmState)

    # Add nodes
    builder.add_node("decompose",   decompose_task)
    builder.add_node("agent_worker", agent_worker)
    builder.add_node("synthesize",  synthesize_results)

    # Entry → Decompose
    builder.add_edge(START, "decompose")

    # Decompose → Fan-out (parallel Send API)
    builder.add_conditional_edges(
        "decompose",
        dispatch_parallel_agents,  # Returns [Send(...), Send(...), ...]
        ["agent_worker"],           # All go to agent_worker node
    )

    # All workers → Synthesize (fan-in — waits for ALL workers)
    builder.add_edge("agent_worker", "synthesize")

    # Synthesize → END
    builder.add_edge("synthesize", END)

    return builder.compile()


# ─── SWARM ORCHESTRATOR ───────────────────────────────────────────────────────

class SwarmOrchestrator:
    """
    Phase 4 Fleet Manager:
    Runs complex tasks in parallel across multiple specialist agents.

    Usage:
        result = await swarm.run_parallel("Analyze this codebase and find bugs")
        # 3 agents run simultaneously: researcher + analyzer + debugger
    """

    def __init__(self):
        self.graph = _build_swarm_graph()
        logger.info("🛰️  SwarmOrchestrator ready — Fleet Mode Active")

    async def run_parallel(self, task: str, max_agents: int = 3) -> str:
        """
        Runs a task in parallel across multiple agents.
        Returns synthesized final answer.
        """
        logger.info(f"🚀 SWARM: Starting parallel execution for task: {task[:80]}...")

        initial_state: SwarmState = {
            "original_task": task,
            "subtasks": [],
            "results": [],
            "agent_count": 0,
            "final_answer": "",
            "error": None,
        }

        try:
            final_state = await self.graph.ainvoke(initial_state)
            answer = final_state.get("final_answer", "No result produced")

            agents_used = final_state.get("agent_count", 0)
            logger.info(f"✅ SWARM COMPLETE: {agents_used} agents, task done")
            return answer

        except Exception as e:
            logger.error(f"🔴 Swarm failure: {e}")
            # Fallback: single-agent execution
            from cognition.models.llm_engine import brain
            logger.warning("🔁 Swarm fallback → single agent")
            response = await brain.invoke([HumanMessage(content=task)])
            return response.content

    async def run_parallel_stream(self, task: str, callback) -> str:
        """
        Runs parallel swarm with real-time progress callbacks.
        callback(str) is called with status updates during execution.
        """
        callback(f"🛰️ Fleet Manager: Analyzing task...")

        initial_state: SwarmState = {
            "original_task": task,
            "subtasks": [],
            "results": [],
            "agent_count": 0,
            "final_answer": "",
            "error": None,
        }

        try:
            async for event in self.graph.astream(initial_state):
                for node_name, output in event.items():
                    if node_name == "decompose":
                        n = len(output.get("subtasks", []))
                        callback(f"🧩 Task decomposed → launching {n} parallel agents...")

                    elif node_name == "agent_worker":
                        results = output.get("results", [])
                        if results:
                            # Extract agent number from result header
                            header = results[0][:50] if results else ""
                            callback(f"✅ {header}...")

                    elif node_name == "synthesize":
                        callback(f"🔀 Synthesizing all agent results...")

            # Get final state
            final_state = await self.graph.ainvoke(initial_state)
            return final_state.get("final_answer", "No result")

        except Exception as e:
            logger.error(f"Swarm stream error: {e}")
            return await self.run_parallel(task)


# ─── GLOBAL SINGLETON ─────────────────────────────────────────────────────────
swarm = SwarmOrchestrator()
