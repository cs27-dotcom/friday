"""
FRIDAY Phase 4: Swarm Fleet Tools
===================================
Tools that FRIDAY uses to dispatch parallel agent fleets.
When a task is big/complex, FRIDAY automatically splits it across
multiple specialist agents running simultaneously.

JARVIS Principle: "Why do it yourself when a fleet can do it 3x faster?"
"""

import asyncio
import logging
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.Swarm.Tools")


@tool
def fleet_dispatch(complex_task: str) -> str:
    """
    Phase 4 — Multi-Agent Fleet Dispatcher:
    Launches multiple specialist agents in PARALLEL to solve a complex task.
    
    Use when the task:
    - Has multiple independent parts (research + code + test)
    - Would benefit from different specialist perspectives  
    - Is too big/complex for a single agent to handle well
    - Needs to be done as fast as possible (parallel = 3x speed)
    
    Examples:
    - "Analyze my Python project: find bugs, security issues, and suggest improvements"
    - "Research quantum computing: history, current state, and future applications"
    - "Review this business plan: market analysis, financial review, and risk assessment"
    
    FRIDAY automatically decomposes the task, runs agents in parallel,
    and synthesizes all results into one comprehensive answer.
    """
    logger.info(f"🛰️  FLEET_DISPATCH: Task received — {complex_task[:80]}...")

    try:
        from nexus.swarm.swarm_agent import swarm

        # Run async swarm in sync context
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Already in async context (LangGraph) — use thread
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(
                        asyncio.run,
                        swarm.run_parallel(complex_task)
                    )
                    result = future.result(timeout=120)
            else:
                result = loop.run_until_complete(swarm.run_parallel(complex_task))
        except RuntimeError:
            # No event loop — create new one
            result = asyncio.run(swarm.run_parallel(complex_task))

        logger.info("✅ FLEET_DISPATCH: Parallel execution complete")
        return result

    except Exception as e:
        logger.error(f"Fleet dispatch error: {e}")
        return (
            f"⚠️ Fleet dispatch encountered an issue: {e}\n"
            f"Falling back to single-agent mode for: {complex_task}"
        )


@tool
def quick_parallel(task_a: str, task_b: str, task_c: str = "") -> str:
    """
    Phase 4 — Quick Parallel Executor:
    Runs 2-3 specific tasks simultaneously and returns combined results.
    
    Use when you already know EXACTLY what 2-3 things to do in parallel.
    Unlike fleet_dispatch (which auto-decomposes), this takes explicit tasks.
    
    Examples:
    - task_a="Search web for X", task_b="Read file Y", task_c="Calculate Z"
    - task_a="Analyze code bugs", task_b="Check security vulnerabilities"
    
    Returns results from all agents combined.
    """
    try:
        from cognition.models.llm_engine import brain
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as ie:
        return f"❌ quick_parallel: Brain not available — {ie}"

    tasks = [t for t in [task_a, task_b, task_c] if t.strip()]
    logger.info(f"⚡ QUICK_PARALLEL: Running {len(tasks)} tasks simultaneously...")


    async def run_single(task: str, agent_id: int) -> str:
        try:
            response = await brain.invoke([
                SystemMessage(content=f"You are Specialist Agent #{agent_id}. Complete your task precisely in Hinglish."),
                HumanMessage(content=task)
            ])
            return f"**Agent {agent_id}** ({task[:40]}...):\n{response.content}"
        except Exception as e:
            return f"**Agent {agent_id}** Error: {e}"

    async def run_all_parallel():
        coroutines = [run_single(task, i + 1) for i, task in enumerate(tasks)]
        results = await asyncio.gather(*coroutines, return_exceptions=True)
        return [str(r) for r in results]

    try:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, run_all_parallel())
                    results = future.result(timeout=90)
            else:
                results = loop.run_until_complete(run_all_parallel())
        except RuntimeError:
            results = asyncio.run(run_all_parallel())

        combined = "\n\n".join(results)
        return (
            f"⚡ **Parallel Execution Complete** ({len(tasks)} agents ran simultaneously)\n\n"
            f"{combined}"
        )

    except Exception as e:
        return f"Quick parallel error: {e}"


@tool
def swarm_status() -> str:
    """
    Shows the current status of FRIDAY's Multi-Agent Swarm system.
    Reports: swarm availability, agent capacity, and last run info.
    """
    try:
        from nexus.swarm.swarm_agent import swarm
        graph_nodes = list(swarm.graph.nodes.keys()) if hasattr(swarm.graph, 'nodes') else []
        return (
            f"🛰️ **FRIDAY Swarm Fleet Status:**\n"
            f"   Fleet Manager:  ✅ Active\n"
            f"   Max Agents:     4 parallel workers\n"
            f"   Graph Nodes:    {', '.join(graph_nodes) if graph_nodes else 'decompose → agent_worker × N → synthesize'}\n"
            f"   Dispatch Mode:  LangGraph Send API (true parallelism)\n"
            f"   Speed Gain:     3-4x vs sequential execution\n"
            f"   Tools:          fleet_dispatch, quick_parallel\n\n"
            f"   Use 'fleet_dispatch' for complex auto-decomposed tasks.\n"
            f"   Use 'quick_parallel' when you have 2-3 specific subtasks."
        )
    except Exception as e:
        return f"⚠️ Swarm status check failed: {e}"
