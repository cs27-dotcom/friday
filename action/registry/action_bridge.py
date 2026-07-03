import logging
import json
import time
import asyncio
from langchain_core.tools import tool

# ─── LAZY MODULE CACHE ────────────────────────────────────────────────────────
# Heavy modules are NOT imported at module load time.
# They are loaded on FIRST USE to keep startup fast (<200ms).
# app_engine: 1.4s | mcp_bridge: 1.8s | symbolic: 0.5s | web_search: 0.5s
_app_engine      = None
_mcp_manager     = None
_recognize_face  = None
_detect_faces    = None
_list_devices    = None
_control_device  = None
_research_web    = None

def _get_app():
    global _app_engine
    if _app_engine is None:
        from action.skills.app_engine import app_engine as _ae
        _app_engine = _ae
    return _app_engine

def _get_mcp():
    global _mcp_manager
    if _mcp_manager is None:
        from action.registry.mcp_bridge import mcp_manager as _mm
        _mcp_manager = _mm
    return _mcp_manager

def _get_vision():
    global _recognize_face, _detect_faces
    if _recognize_face is None:
        from action.skills.vision_engine import recognize_face as _rf, detect_faces as _df
        _recognize_face, _detect_faces = _rf, _df
    return _recognize_face, _detect_faces

def _get_iot():
    global _list_devices, _control_device
    if _list_devices is None:
        from action.skills.iot_engine import list_devices as _ld, control_device as _cd
        _list_devices, _control_device = _ld, _cd
    return _list_devices, _control_device

def _get_web():
    global _research_web
    if _research_web is None:
        from action.skills.web_search import research_the_web as _rw
        _research_web = _rw
    return _research_web

# Phase 1 & 2: JARVIS-level tools (lazy)
def _get_symbolic():
    from action.tools.symbolic_engine import (
        solve_math_exactly, verify_logic_constraints, simulate_physics
    )
    return solve_math_exactly, verify_logic_constraints, simulate_physics

# ─── PHASE 27: GRAPH MEMORY (Hybrid Temporal Graph) ──────────────────────────
_graph_memory_engine = None

def _get_graph_memory():
    global _graph_memory_engine
    if _graph_memory_engine is None:
        from memory.graph_memory import get_graph_memory
        _graph_memory_engine = get_graph_memory()
    return _graph_memory_engine

# ─── ALIGNMENT: North Star Objective Alignment Engine ─────────────────────
_alignment_engine = None

def _get_alignment():
    global _alignment_engine
    if _alignment_engine is None:
        from nexus.alignment import get_alignment
        _alignment_engine = get_alignment()
    return _alignment_engine


logger = logging.getLogger("FRIDAY.ActionBridge")

# Phase 4: Multi-Agent Swarm Fleet (lazy loaded via _lazy_import)

# ─── LAZY PHASE LOADERS (6-10) ─────────────────────────────────────────────
# These modules are imported only when get_native_tools() is called,
# keeping module-level import fast (~0.1s instead of 3s+).

_phase_cache = {}

def _lazy_import(phase: str):
    if phase in _phase_cache:
        return _phase_cache[phase]

    result = {"available": False}
    try:
        if phase == "p4":
            from action.tools.swarm_tools import fleet_dispatch, quick_parallel, swarm_status
            result.update({"available": True, "fleet_dispatch": fleet_dispatch, "quick_parallel": quick_parallel, "swarm_status": swarm_status})
        elif phase == "p6":
            from action.tools.self_heal_engine import friday_code_task, build_repo_map
            from action.tools.parallel_engine import parallel_invoke_sync, latm_factory
            result.update({"available": True, "friday_code_task": friday_code_task, "build_repo_map": build_repo_map,
                          "parallel_invoke_sync": parallel_invoke_sync, "latm_factory": latm_factory})
        elif phase == "p7":
            from action.tools.context_engine import (
                analyze_screen, get_location_string, get_battery_string,
                get_focus_string, screen_call, summarize_chat, context_report
            )
            result.update({"available": True, "analyze_screen": analyze_screen, "get_location_string": get_location_string,
                          "get_battery_string": get_battery_string, "get_focus_string": get_focus_string,
                          "screen_call": screen_call, "summarize_chat": summarize_chat, "context_report": context_report})
        elif phase == "p8":
            from action.tools.archive_engine import (
                save_conversation, search_conversations,
                hybrid_search_conversations, get_archive_stats, privacy_report
            )
            result.update({"available": True, "save_conversation": save_conversation, "search_conversations": search_conversations,
                          "hybrid_search_conversations": hybrid_search_conversations, "get_archive_stats": get_archive_stats,
                          "privacy_report": privacy_report})
        elif phase == "p9":
            from action.tools.lifestyle_engine import (
                translate_text, start_device_sync, get_sync_status,
                get_recommendations, update_preference, get_context,
                get_health_dashboard, log_health, get_health_advice,
                add_medication, check_medications, log_symptom,
                symptom_checker, get_medical_summary
            )
            result.update({"available": True, "translate_text": translate_text, "start_device_sync": start_device_sync,
                          "get_sync_status": get_sync_status, "get_recommendations": get_recommendations,
                          "update_preference": update_preference, "get_context": get_context,
                          "get_health_dashboard": get_health_dashboard, "log_health": log_health,
                          "get_health_advice": get_health_advice, "add_medication": add_medication,
                          "check_medications": check_medications, "log_symptom": log_symptom,
                          "symptom_checker": symptom_checker, "get_medical_summary": get_medical_summary})
        elif phase == "p10":
            from nexus.watchdog.guardrail_engine import guardrail
            from nexus.watchdog.observability import observability as obs_engine
            from memory.causal.memory_manager import memory_manager
            result.update({"available": True, "guardrail": guardrail, "obs_engine": obs_engine, "memory_manager": memory_manager})
    except Exception as e:
        logger.warning(f"Phase {phase} unavailable: {e}")

    _phase_cache[phase] = result
    return result


# ─── WHATSAPP EDGE (piwapp-based native WhatsApp Web API) ──────────────────────

@tool
def whatsapp_pair() -> str:
    """
    Pair FRIDAY with WhatsApp using QR code (only needed once).
    Returns ASCII QR + saves PNG to data/piwapp_auth/pair_qr.png.
    Scan it with WhatsApp on your phone (Phone → Linked Devices → Link a Device).
    After scanning, FRIDAY can send/receive WhatsApp messages directly.
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge
    return whatsapp_edge.generate_qr()


@tool
def whatsapp_native_send(contact_jid: str, message: str) -> str:
    """
    Send a WhatsApp message using native WhatsApp Web API (piwapp).
    Faster and more reliable than WhatsApp Desktop automation.
    
    contact_jid: Full JID like '918xxxxxxxxx@s.whatsapp.net' or just phone number
    message: Text to send
    
    NOTE: Run whatsapp_pair() first if not already paired.
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge as edge
    if not edge.is_paired():
        return "WhatsApp not paired. Run whatsapp_pair() first to scan QR code."

    if not contact_jid.endswith("@s.whatsapp.net") and not contact_jid.endswith("@g.us"):
        contact_jid = f"{contact_jid}@s.whatsapp.net"

    try:
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(edge.send_message(contact_jid, message))
        loop.close()
        return result
    except Exception as e:
        return f"Send failed: {e}"


@tool
def whatsapp_native_group_send(group_jid: str, message: str) -> str:
    """
    Send a WhatsApp message to a group using native WhatsApp Web API.
    
    group_jid: Group JID like 'xxxxxxxxxx-xxxxxx@g.us'
    message: Text to send
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge as edge
    if not edge.is_paired():
        return "WhatsApp not paired. Run whatsapp_pair() first."

    if not group_jid.endswith("@g.us"):
        return "Group JID must end with @g.us"

    try:
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        result = loop.run_until_complete(edge.send_group_message(group_jid, message))
        loop.close()
        return result
    except Exception as e:
        return f"Group send failed: {e}"


@tool
def whatsapp_listen_background() -> str:
    """
    Start WhatsApp Edge background listener for incoming messages.
    FRIDAY will automatically receive and queue incoming WhatsApp messages.
    Messages can be retrieved with whatsapp_check_messages().
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge as edge
    if not edge.is_paired():
        return "WhatsApp not paired. Run whatsapp_pair() first."

    edge.start_background_thread()
    return "WhatsApp Edge listener started in background. Incoming messages will be queued."


@tool
def whatsapp_check_messages(limit: int = 10) -> str:
    """
    Check pending incoming WhatsApp messages received by the background listener.
    Returns a list of unprocessed messages with sender JID and text.
    
    limit: Maximum number of messages to return (default: 10)
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge as edge
    pending = edge.get_pending_incoming(limit)

    if not pending:
        return "No pending WhatsApp messages."

    lines = [f"You have {len(pending)} pending WhatsApp message(s):"]
    for msg in pending:
        from_name = msg["from"].split("@")[0]
        lines.append(f"\n[{msg['id']}] From: {from_name}")
        lines.append(f"    Time: {time.strftime('%H:%M:%S', time.localtime(msg['time']))}")
        lines.append(f"    Text: {msg['text'][:100]}")
    return "\n".join(lines)


@tool
def whatsapp_mark_read(msg_id: int) -> str:
    """
    Mark a WhatsApp message as processed/read so it won't appear in pending list.
    
    msg_id: The message ID from whatsapp_check_messages output
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge as edge
    edge.mark_processed(msg_id)
    return f"Message {msg_id} marked as read."


@tool
def whatsapp_set_persona(phone: str, persona: str) -> str:
    """
    Set a persona/role for a specific WhatsApp contact.
    FRIDAY will use this persona when interacting with that contact.
    
    phone: Phone number
    persona: Role description like 'general', 'formal', 'friend', 'assistant'
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge as edge
    edge.set_contact_persona(phone, persona)
    return f"Persona '{persona}' set for {phone}."


@tool
def whatsapp_edge_status() -> str:
    """
    Check WhatsApp Edge service status.
    Shows: paired state, listening state, pending messages count.
    """
    from nexus.whatsapp_edge.whatsapp_bridge import whatsapp_edge as edge

    return (
        "WhatsApp Edge Status:\n"
        f"  Paired: {'✅' if edge.is_paired() else '❌'}\n"
        f"  Listener: {'✅ Active' if getattr(edge, '_running', False) else '⏸ Stopped'}\n"
        f"  QR cached: {'✅' if getattr(edge, '_cached_qr', None) else '❌ No QR generated yet'}"
    )


# ─── NATIVE TOOLS (Original) ──────────────────────────────────────────────────

@tool
def launch_pc_app(application_name: str) -> str:
    """
    Finds and opens any Windows software (e.g., 'chrome', 'whatsapp', 'excel').
    It verifies the window is actually visible before returning success.
    """
    return _get_app().launch_and_verify(application_name)


@tool
def operate_keyboard(text_to_type: str, target_app: str = "active") -> str:
    """
    Types text into the specific application. Use this for filling forms or messaging.
    """
    return _get_app().type_into_app(text_to_type, target_app)


@tool
def browse_the_web(url_or_search_query: str) -> str:
    """
    Opens Chrome and either goes to a specific URL or searches Google for the query.
    Uses the system's high-reliability protocol handler.
    """
    import webbrowser
    url = url_or_search_query
    if not url.startswith("http"):
        url = f"https://www.google.com/search?q={url_or_search_query.replace(' ', '+')}"
    webbrowser.open(url)
    return f"SUCCESS: Navigated to {url}."


@tool
def system_vision(recognition_mode: str = "detect") -> str:
    """
    Uses the PC camera to detect emotions/mood or verify the user's identity.
    Modes:
    - 'detect' (Default): Checks current mood and gives advice.
    - 'recognize': Performs a biometric check to verify if the Master is present.
    """
    rf, df = _get_vision()
    if recognition_mode == "recognize":
        return rf()
    return df()


@tool
def enroll_master_face() -> str:
    """
    Captures the user's face and saves it as the permanent Master reference.
    Run this once so FRIDAY can recognize you in the future.
    """
    from action.skills.vision_engine import learn_user_face
    return learn_user_face()


@tool
def scan_screen_content() -> str:
    """
    TIER 2 — Uses DXcam and OmniParser to 'see' exactly what is on the user's screen.
    Returns a JSON map of buttons, text, and icons.
    Prefer desktop_scan (UIA) for desktop automation — faster and more reliable.
    """
    from perception.ingestion.screen_engine import screen_eye
    return screen_eye.analyze_grounding()


@tool
def execute_system_command(command: str) -> str:
    """
    Executes a Windows shell command (e.g., 'mkdir', 'dir', 'git', 'pip list').
    Use this for high-speed file operations and system checks.
    WARNING: Only use for safe read/list/status commands. For code execution use execute_safe_code.
    """
    return _get_app().run_shell_command(command)


@tool
def send_whatsapp(contact_name: str, message: str) -> str:
    """
    Sends a WhatsApp message to any saved contact using WhatsApp Desktop.
    1. Opens WhatsApp if not already running
    2. Creates new chat with the contact
    3. Types and sends the message
    Example: send_whatsapp(contact_name='Maa', message='Khana kya hai?')
    """
    return _get_app().send_whatsapp_message(contact_name, message)


@tool
async def consult_parent_expert(complex_problem: str) -> str:
    """
    Delegates a bohot mushkil (very complex) problem back to the Parent Agent.
    Use this for architectural decisions, deep debugging, or high-level strategy.
    """
    from cognition.models.llm_engine import brain
    from langchain_core.messages import HumanMessage

    expert_prompt = (
        "### COMPLEX ARCHITECTURAL CONSULTATION ###\n"
        f"Problem: {complex_problem}\n"
        "Response required with Senior Developer precision."
    )
    response = await brain.invoke([HumanMessage(content=expert_prompt)])
    return f"PARENT EXPERT ADVICE:\n{response.content}"


@tool
def install_new_skill(skill_name: str, python_code: str) -> str:
    """
    Writes and installs a brand new Python skill autonomously.
    Phase 2 Upgrade: Now uses AST safety check before installation.
    The code MUST include @tool decorator and necessary imports.
    """
    from action.sandbox.skill_learner import skill_factory

    try:
        skill_factory.write_skill_candidate(skill_name, python_code)
    except ValueError as e:
        return f"EVOLUTION FAILED (Safety Check):\n{e}"

    verification = skill_factory.verify_skill(skill_name)

    if "SUCCESS" in verification:
        return f"✅ BRAVO: Skill '{skill_name}' verified and active. I can use it now."
    return f"EVOLUTION FAILED:\n{verification}\nCorrect the code and try again."


# ─── PHASE 3: KNOWLEDGE GRAPH TOOLS ─────────────────────────────────────────

@tool
def query_knowledge_graph(question: str) -> str:
    """
    Phase 3+: Queries FRIDAY's hybrid Knowledge Graph for structured facts.
    Checks Neo4j (if running) + Entity Store for relationships and facts.
    Use for: entity relationships, "What does Ayush use?", "Who is X?"
    Returns EXACT structured facts — zero hallucination.
    """
    from memory.causal.knowledge import knowledge_graph

    results = []

    # Neo4j graph query
    if knowledge_graph.graph.available:
        result = knowledge_graph.graph.query_natural(question)
        if result:
            results.append(result)

    # Entity store lookup (always available)
    entity_ctx = knowledge_graph.entity_store.get_context_string(top_n=8)
    if entity_ctx:
        results.append(f"📌 Known Entities:\n{entity_ctx}")

    if results:
        return "\n\n".join(results)
    return "ℹ️ No structured facts found. Use remember_fact to teach me specific facts."


@tool
def remember_fact(subject: str, relation: str, obj: str) -> str:
    """
    Phase 3: Directly stores a structured fact into the Knowledge Graph.
    Use to make FRIDAY permanently remember important relationships.
    
    Examples:
    - subject="Ayush", relation="USES", obj="VSCode"
    - subject="FRIDAY", relation="CREATED_BY", obj="Ayush"
    - subject="Project X", relation="IS_A", obj="Machine Learning Project"
    """
    from memory.causal.knowledge import knowledge_graph
    knowledge_graph.store_triple(subject, relation, obj)
    return (
        "✅ Fact permanently stored in Knowledge Graph:\n"
        f"   ({subject}) --[{relation.upper()}]--> ({obj})\n"
        "   [Neo4j Graph Memory — never forgotten]"
    )


@tool
def memory_status() -> str:
    """
    Shows the current status of FRIDAY's advanced hybrid memory system.
    Reports all layers: spaCy NER, Episodic/ChromaDB, Hybrid/Qdrant,
    Neo4j Graph, Mem0, Entity Store, JSON Identity.
    """
    from memory.causal.knowledge import knowledge_graph
    return knowledge_graph.get_memory_status()


# ─── ADVANCED MEMORY TOOLS (Phase 3+ Upgrade) ────────────────────────────────

@tool
def episodic_recall(query: str, min_importance: float = 0.0) -> str:
    """
    Advanced Phase 3+: Recalls past interaction episodes using semantic similarity.
    Uses ChromaDB + nomic-embed-text (768-dim, 8K context) for accurate retrieval.
    
    Use when you need:
    - What did we discuss before about X?
    - Past decisions or outcomes related to a topic
    - Previous user preferences mentioned in earlier sessions
    
    Optional: min_importance (0.0-1.0) filters by episode importance score.
    High importance = preferences/decisions. Low importance = small talk.
    """
    from memory.causal.knowledge import knowledge_graph
    
    episodes = knowledge_graph.episodic.recall(
        query,
        user_id=knowledge_graph.user_id,
        k=5,
        min_importance=min_importance
    )
    
    if not episodes:
        return f"📼 No past episodes found for: '{query}'"
    
    result_lines = [f"📼 Episodic Memory — {len(episodes)} relevant episodes:"]
    for i, ep in enumerate(episodes, 1):
        result_lines.append(f"\n[Episode {i}]\n{ep[:300]}")
    return "\n".join(result_lines)


@tool
def entity_lookup(entity_name: str) -> str:
    """
    Advanced Phase 3+: Looks up known entities from spaCy NER extraction.
    Shows: entity type, attributes, mention count, relationships.
    
    Use when you need:
    - Information about a specific person, organization, or project
    - How often something has been mentioned (frequency = importance)
    - What relationships an entity has to others
    
    Examples: entity_name="Ayush", entity_name="FRIDAY", entity_name="Python"
    """
    from memory.causal.knowledge import knowledge_graph
    store = knowledge_graph.entity_store.store
    
    # Search for entity (case-insensitive)
    matches = [
        v for k, v in store.get("entities", {}).items()
        if entity_name.lower() in k.lower()
    ]
    
    if not matches:
        return f"📌 No entity '{entity_name}' found in memory."
    
    lines = [f"📌 Entity Memory — '{entity_name}':"]
    for entity in matches:
        lines.append(f"  Name: {entity['name']} [{entity['type']}]")
        lines.append(f"  Mentions: {entity.get('mention_count', 0)}")
        lines.append(f"  First seen: {entity.get('first_seen', 'Unknown')[:10]}")
        attrs = entity.get('attributes', {})
        if attrs:
            lines.append(f"  Attributes: {', '.join(f'{k}={v}' for k,v in attrs.items())}")
    
    # Check relationships
    user_id = knowledge_graph.user_id
    rels = [
        r for r in store.get("relationships", [])
        if entity_name.lower() in r.get('from','').lower()
           or entity_name.lower() in r.get('to','').lower()
    ][:5]
    if rels:
        lines.append("  Relationships:")
        for r in rels:
            lines.append(f"    ({r['from']}) → {r['relation']} → ({r['to']})") 
    
    return "\n".join(lines)


@tool
def hybrid_search(query: str) -> str:
    """
    Advanced Phase 3+: Performs hybrid BM25 + dense vector search across memory.
    Combines keyword matching (BM25) with semantic similarity for 40% better recall.
    Uses Qdrant with nomic-embed-text embeddings.
    
    Use for:
    - Complex multi-word queries where exact keywords AND meaning matter
    - Finding past conversations that mention specific technical terms
    - Semantic search across all stored knowledge
    
    Superior to regular memory_status — actively retrieves relevant content.
    """
    from memory.causal.knowledge import knowledge_graph
    
    results = []
    
    # Hybrid vector search (BM25 + dense)
    if knowledge_graph.hybrid_vector.available:
        vector_results = knowledge_graph.hybrid_vector.search(query, k=4)
        if vector_results:
            results.append("🔍 Hybrid Search Results (BM25 + Semantic):")
            for i, r in enumerate(vector_results, 1):
                results.append(f"  [{i}] {r[:200]}")
    
    # Episodic fallback
    episodes = knowledge_graph.episodic.recall(query, k=3)
    if episodes:
        results.append("\n📼 Related Episodes:")
        for ep in episodes:
            results.append(f"  • {ep[:150]}")
    
    if not results:
        return f"🔍 No results found for: '{query}'"
    
    return "\n".join(results)


# ─── PHASE 6: AUTONOMOUS PLANNING + SELF-HEALING CODE ──────────────────────────

@tool
def autonomous_plan(goal: str) -> str:
    """
    Phase 6: Autonomous Planning Engine (Plan→Execute→Reflect).
    
    Breaks a complex goal into ordered steps, executes each step
    using FRIDAY's full toolset, then self-reflects and replans
    until the goal is achieved (max 5 reflection cycles).
    
    Use for:
    - Multi-step research tasks ("Find X, analyze Y, then summarize")
    - Complex workflows requiring multiple tool calls in sequence
    - Any goal that needs planning before execution
    
    Example: "Find latest Python news, summarize top 3, and save to file"
    """
    if not _lazy_import("p6")["available"]:
        return "Phase 6 unavailable. Check logs for import errors."
    try:
        from cognition.planners.plan_execute import run_plan_execute
        # Import tools lazily to avoid circular import
        all_tools = get_native_tools()
        return run_plan_execute(goal=goal, tools=all_tools, thread_id=f"plan-{hash(goal)%9999}")
    except Exception as e:
        return f"Autonomous planning error: {e}"


@tool
def autonomous_code(task: str, output_file: str = "friday_output.py") -> str:
    """
    Phase 6: Self-Healing Code Engine (Reflexion pattern).
    
    Writes Python code for the task, runs tests automatically,
    and self-fixes up to 3 times using Reflexion (verbal self-reflection).
    Uses llama3.1:8b for high-quality code generation.
    
    Use for:
    - Writing Python scripts or modules
    - Auto-fixing code that has errors
    - Generating utility functions on demand
    
    Examples:
    - task="Write a function to sort a list of dicts by key"
    - task="Create a web scraper for news headlines"
    """
    if not _lazy_import("p6")["available"]:
        return "Phase 6 unavailable. Check logs for import errors."
    try:
        return _lazy_import("p6")["friday_code_task"](
            task=task,
            output_file=output_file,
            repo_root=".",
            max_attempts=3
        )
    except Exception as e:
        return f"Autonomous code error: {e}"


@tool
def create_tool_on_demand(tool_name: str, tool_description: str) -> str:
    """
    Phase 6: Dynamic Tool Creation (LATM — LLMs as Tool Makers).
    
    FRIDAY writes a new Python tool at runtime for any task,
    validates it with AST safety check, and caches it permanently.
    Future requests reuse the cached tool — no re-generation needed.
    
    Use when:
    - FRIDAY doesn't have a built-in tool for a specific need
    - User asks for a very specialized function
    - Recurring tasks that need a dedicated tool
    
    Examples:
    - tool_name="celsius_to_fahrenheit", tool_description="Convert temperature"
    - tool_name="count_words", tool_description="Count words in text"
    """
    if not _lazy_import("p6")["available"]:
        return "Phase 6 unavailable. Check logs for import errors."
    try:
        return _lazy_import("p6")["latm_factory"].create_tool_description(tool_name, tool_description)
    except Exception as e:
        return f"Tool creation error: {e}"


@tool
def parallel_tools(task1: str, task2: str, task3: str = "") -> str:
    """
    Phase 6: Run 2-3 FRIDAY tasks in PARALLEL simultaneously.
    60% faster than sequential execution.
    
    Each task is a natural language instruction that FRIDAY will
    route to the right tool and execute concurrently.
    
    Use when:
    - Multiple independent tasks need to be done
    - Speed is important (parallel = faster)
    - Tasks don't depend on each other's results
    
    Example:
    - task1="Search for Python news"
    - task2="Get weather in Delhi"
    - task3="Calculate 2^32"
    """
    if not _lazy_import("p6")["available"]:
        return "Phase 6 unavailable."
    try:
        from cognition.models.llm_engine import brain
        from langchain_core.messages import HumanMessage
        import asyncio

        async def _do_parallel():
            tasks = [t for t in [task1, task2, task3] if t.strip()]
            coros = [
                asyncio.to_thread(
                    lambda t=t: brain.invoke([HumanMessage(content=t)]),
                )
                for t in tasks
            ]
            results = await asyncio.gather(*coros, return_exceptions=True)
            lines = [f"⚡ Parallel Results ({len(tasks)} tasks):"]
            for task, result in zip(tasks, results):
                if isinstance(result, Exception):
                    lines.append(f"\n[{task[:40]}]\nERROR: {result}")
                else:
                    content = result.content if hasattr(result, 'content') else str(result)
                    lines.append(f"\n[{task[:40]}]\n{content[:300]}")
            return "\n".join(lines)

        return asyncio.run(_do_parallel())
    except Exception as e:
        return f"Parallel execution error: {e}"


# ─── PHASE 11: DESKTOP ACTION SERVICE (UIA) + WEB AGENT (Playwright) ─────────

_phase11_desktop_tools = None
_phase11_web_tools = None

# ─── DEEP RESEARCH + SKILLS CATALOG ────────────────────────────────────────────
_research_tools = None
_skills_catalog_tools = None

def _get_phase11_desktop():
    global _phase11_desktop_tools
    if _phase11_desktop_tools is None:
        try:
            from action.desktop import desktop_tools
            _phase11_desktop_tools = desktop_tools.desktop_tools
        except Exception as e:
            _phase11_desktop_tools = []
            logger.warning(f"Phase 11 Desktop tools unavailable: {e}")
    return _phase11_desktop_tools

def _get_phase11_web():
    global _phase11_web_tools
    if _phase11_web_tools is None:
        try:
            from action.web import web_tools
            _phase11_web_tools = web_tools.web_tools
        except Exception as e:
            _phase11_web_tools = []
            logger.warning(f"Phase 11 Web tools unavailable: {e}")
    return _phase11_web_tools

def _get_research():
    global _research_tools
    if _research_tools is None:
        try:
            from action.research import research_tools
            _research_tools = research_tools.research_tools
        except Exception as e:
            _research_tools = []
            logger.warning(f"Research tools unavailable: {e}")
    return _research_tools

def _get_skills_catalog():
    global _skills_catalog_tools
    if _skills_catalog_tools is None:
        try:
            from action.skills import skills_catalog
            _skills_catalog_tools = skills_catalog.skills_catalog_tools
        except Exception as e:
            _skills_catalog_tools = []
            logger.warning(f"Skills catalog unavailable: {e}")
    return _skills_catalog_tools

# ─── PHASE 12: VERIFY + RECOVER ENGINE ────────────────────────────────────────

@tool
def desktop_verify(expected_window: str = "", expected_element: str = "", timeout: float = 3.0) -> str:
    """
    Verify that a UI element or window exists and is visible.
    Use after any desktop_click / desktop_type_text action to confirm it worked.
    
    expected_window: Window title to check
    expected_element: Element name to check
    Example: desktop_verify(expected_window='Settings') or desktop_verify(expected_element='Save')
    """
    from action.verify_engine import verify_engine
    checks = verify_engine.verify_desktop(
        {"window_title": expected_window, "element_name": expected_element},
        timeout=timeout,
    )
    if checks.get("failed"):
        return f"Verification failed: {'; '.join(checks['failed'])}"
    return f"Verification passed: {'; '.join(checks.get('passed', ['OK']))}"


@tool
def web_verify(expected_url_contains: str = "", expected_text: str = "") -> str:
    """
    Verify the web page state after a navigation/click/fill.
    Checks URL and visible text to confirm expected page loaded.
    
    expected_url_contains: Part of the URL expected after action
    expected_text: Text that should appear on the page
    
    Example: web_verify(expected_url_contains='google.com/search') or 
             web_verify(expected_text='Search results')
    """
    from action.verify_engine import verify_engine
    checks = verify_engine.verify_web(
        expected_url_contains=expected_url_contains,
        expected_text=expected_text,
    )
    if checks.get("failed"):
        return f"Web verification failed: {'; '.join(checks['failed'])}"
    return f"Web verification passed: {'; '.join(checks.get('passed', ['OK']))}"


# ─── PHASE 13: VISION FALLBACK ──────────────────────────────────────────────

@tool
def vision_ocr_screen(lang: str = "eng") -> str:
    """
    Extract all text from the screen using OCR.
    TIER 3 — LAST RESORT. ONLY use when desktop_scan AND desktop_verify both fail.
    Preferred chain: desktop_scan → desktop_click/type → desktop_verify → vision_ocr_screen → screen_analyze → vision_describe_screen
    
    lang: Language code (eng, hin, etc.)
    Example: vision_ocr_screen() or vision_ocr_screen('hin')
    """
    from action.vision_fallback import vision_fallback
    return vision_fallback.ocr_screen(lang)


@tool
def vision_describe_screen(question: str = "What's on this screen?") -> str:
    """
    Use LLaVA vision AI to describe what's on screen.
    TIER 4 — ABSOLUTE LAST RESORT. Only when desktop_scan, desktop_verify, OCR, and screen_analyze all fail.
    Preferred chain: desktop_scan → desktop_click/type → desktop_verify → vision_ocr_screen → screen_analyze → vision_describe_screen
    
    question: What to look for
    Example: vision_describe_screen('What buttons are visible?')
    """
    from action.vision_fallback import vision_fallback
    return vision_fallback.describe_screen(question)


@tool
def screen_analyze(query: str = "") -> str:
    """
    Use Vision LLM (DeepSeek-V4 / Opencode) to detect ALL UI elements on screen.
    Returns structured JSON with element type, bounding box, text, and interactability.
    TIER 2 — VISION FALLBACK. Use ONLY when desktop_scan + desktop_verify fail.
    Do NOT use this for every screen task — prefer desktop_scan (UIA) first.
    Preferred chain: desktop_scan → desktop_click/type → desktop_verify → screen_analyze → vision_describe_screen
    
    query: Optional task-specific question (e.g., "find the submit button")
    Example: screen_analyze() or screen_analyze('Where is the search box?')
    """
    try:
        from perception.screen_analyzer import get_analyzer
        analyzer = get_analyzer()
        import asyncio
        state = asyncio.run(analyzer.analyze(force=True))
        if not state:
            return json.dumps({"error": "Could not analyze screen"})
        
        result = {
            "width": state.width,
            "height": state.height,
            "element_count": len(state.elements),
            "elements": [
                {
                    "id": i,
                    "type": e.element_type.value,
                    "bbox": list(e.bbox),
                    "text": e.text,
                    "interactable": e.interactable,
                    "role": e.role,
                }
                for i, e in enumerate(state.elements)
            ],
            "analysis_ms": round(state.analysis_ms),
        }
        
        if query:
            result["query"] = query
            
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error("screen_analyze error: %s", e)
        return json.dumps({"error": str(e)})


@tool
def semantic_cache_info() -> str:
    """
    View semantic cache statistics: hit rate, total entries, top cached queries.
    Use this to understand FRIDAY's response caching efficiency.
    """
    try:
        from memory.semantic_cache import get_cache
        stats = get_cache().stats()
        lines = [
            "Semantic Cache Status:",
            f"  Entries: {stats['total_entries']} / {stats['max_entries']} max",
            f"  Hits: {stats['total_hits']}",
            f"  Misses: {stats['total_accesses'] - stats['total_hits']}",
            f"  Hit rate: {stats['hit_rate']*100:.1f}%",
            f"  Embedding model: {'Active' if stats['embedding_available'] else 'Unavailable'}",
            f"  Similarity threshold: {stats['threshold']}",
            f"  TTL: {stats['ttl_seconds']}s",
        ]
        if stats['top_entries']:
            lines.append("  Top cached queries:")
            for e in stats['top_entries']:
                lines.append(f"    - '{e['query']}': {e['hits']} hits, {e['age_hours']}h old")
        return "\n".join(lines)
    except Exception as ex:
        return f"Semantic cache unavailable: {ex}"


@tool
def semantic_cache_invalidate(query: str = "") -> str:
    """
    Clear single or all entries from the semantic response cache.
    Use when cached responses become stale or incorrect.
    
    query: Optional specific query to remove. Leave empty to clear ALL cache.
    Example: semantic_cache_invalidate('chrome kholo') or semantic_cache_invalidate()
    """
    try:
        from memory.semantic_cache import get_cache
        get_cache().invalidate(query if query else None)
        if query:
            return f"Invalidated cache entry for: {query[:60]}"
        return "Semantic cache cleared entirely."
    except Exception as ex:
        return f"Cache invalidation failed: {ex}"


# ── Phase 24: TiMem (Temporal Memory Tree) ─────────────────────────────

@tool
def timem_store(user_text: str = "", assistant_text: str = "", intent: str = "") -> str:
    """
    Store a conversation turn in FRIDAY's temporal memory tree.
    The turn is saved as a L1 Segment under the current L2 Session,
    enabling cross-session pattern learning and user profiling.
    
    user_text: What the user said
    assistant_text: Optional - FRIDAY's response
    intent: Optional - detected intent label
    Example: timem_store(user_text='chrome kholo', assistant_text='open kiya', intent='launch_app')
    """
    try:
        from memory.timem import get_timem
        engine = get_timem()
        nid = engine.store_turn(user_text, assistant_text, intent)
        return f"Stored turn {nid} in session {engine.get_current_session_id() or 'none'}"
    except Exception as ex:
        return f"timem_store failed: {ex}"


@tool
def timem_recall(query: str = "", k: int = 5) -> str:
    """
    Search FRIDAY's temporal memory for relevant past interactions.
    Uses complexity-aware recall: simple queries get focused segment+profile;
    complex queries get full L1-L3 hierarchy with ancestor context.
    
    query: What to search for (e.g., 'user preferred apps', 'coding setup')
    k: Maximum results to return (1-10, default 5)
    Example: timem_recall('browser preferences')
    """
    try:
        from memory.timem import get_timem
        engine = get_timem()
        k = max(1, min(10, int(k)))
        if not query.strip():
            stats = engine.get_stats()
            return (f"TiMem active: {stats['total_nodes']} nodes, "
                    f"session active: {stats['active_session']}")
        results = engine.recall(query, k=k)
        if not results:
            return f"No temporal memory found for: {query[:50]}"
        parts = ["[TiMem Recall]"]
        for node, score, ctx in results:
            time_str = time.strftime('%H:%M', time.localtime(node.created_at))
            parts.append(f"  [{ctx}] ({score:.2f}) {time_str} - {node.content[:150]}")
        return "\n".join(parts)
    except Exception as ex:
        return f"timem_recall failed: {ex}"


@tool
def timem_stats() -> str:
    """
    View TiMem (temporal memory) statistics: total nodes by level,
    active session status, access patterns.
    Use this to understand what FRIDAY remembers across sessions.
    """
    try:
        from memory.timem import get_timem
        engine = get_timem()
        stats = engine.get_stats()
        recent = engine.get_recent(limit=3)
        lines = [
            "TiMem (Temporal Memory Tree) Status:",
            f"  Total nodes: {stats['total_nodes']}",
            f"  By level: Segments={stats['by_level'].get('SEGMENT', 0)}, "
            f"Sessions={stats['by_level'].get('SESSION', 0)}, "
            f"Profile={stats['by_level'].get('PROFILE', 0)}",
            f"  Total accesses: {stats['total_accesses']}",
            f"  Active session: {'Yes' if stats.get('active_session') else 'No (idle)'}",
        ]
        if recent:
            lines.append("  Recent memories:")
            for r in recent:
                lines.append(f"    [{r['level']}] {r['content'][:80]}")
        return "\n".join(lines)
    except Exception as ex:
        return f"timem_stats failed: {ex}"


@tool
def timem_consolidate(session_id: str = "") -> str:
    """
    Force TiMem consolidation: abstracts L1 segments into L2 session summaries,
    and L2 sessions into L3 user profile.
    Run after important sessions to commit them to long-term memory.
    
    session_id: Optional - specific session to consolidate. Empty = all pending.
    Example: timem_consolidate() or timem_consolidate('abc123')
    """
    try:
        from memory.timem import get_timem
        engine = get_timem()
        sid = session_id.strip() if session_id.strip() else None
        asyncio.run(engine.consolidate(sid))
        return "Consolidation complete" + (f" for session {sid}" if sid else " (all pending)")
    except Exception as ex:
        return f"timem_consolidate failed: {ex}"


# ── Phase 25: Recursive Self-Improvement (RSI + Meta-Cognition) ──────

@tool
def rsi_status(detail: str = "") -> str:
    """
    View Recursive Self-Improvement system status.
    Shows: telemetry summary, archive count, improvement history, sealed modules.
    
    detail: Set to 'history' to see recent improvements, 'patches' for config patches
    Example: rsi_status() or rsi_status('history')
    """
    try:
        from memory.self_improve import get_rsi_engine
        engine = get_rsi_engine()
        if detail == "history":
            history = engine.get_improvement_history(limit=10)
            if not history:
                return "No improvements recorded yet."
            parts = ["[RSI Improvement History]"]
            for h in history:
                status = "PROMOTED" if h["promoted"] else "ROLLED BACK"
                ts = time.strftime('%H:%M', time.localtime(h["timestamp"]))
                parts.append(f"  #{h['id']} [{status}] {ts} - {h['summary'][:80]}")
            return "\n".join(parts)
        if detail == "patches":
            patches = engine.get_config_patches()
            if not patches:
                return "No config patches applied."
            parts = ["[RSI Config Patches]"]
            for p in patches:
                ts = time.strftime('%H:%M', time.localtime(p["timestamp"]))
                r = "ROLLED BACK" if p.get("rolled_back") else "ACTIVE"
                parts.append(f"  [{r}] {ts} - {p['summary'][:80]}")
            return "\n".join(parts)
        status = engine.get_status()
        return (
            "[RSI Status]\n"
            f"  Enabled: {status['enabled']}\n"
            f"  Cycles: {status['cycle']}\n"
            f"  Archive: {status['archive_count']} improvements\n"
            f"  Mode: {'Config-only' if status['config_mutations_only'] else 'Config+Code'}\n"
            f"  Sealed modules: {len(status['sealed_modules'])}\n"
            f"  Telemetry: {status['thresholds'].get('status', 'no data')}"
        )
    except Exception as ex:
        return f"rsi_status failed: {ex}"


@tool
def rsi_analyze(hours: int = 1) -> str:
    """
    Force a full RSI analysis cycle: check telemetry, diagnose issues,
    and report findings without applying any changes.
    
    hours: Lookback window in hours (default 1)
    Example: rsi_analyze() or rsi_analyze(hours=4)
    """
    try:
        from memory.self_improve import get_rsi_engine
        engine = get_rsi_engine()
        thresholds = engine.monitor.check_thresholds()
        if not thresholds:
            return "No performance issues detected. All thresholds normal."
        diagnosis = engine.critic.diagnose(thresholds)
        suggestions = engine.critic.suggest_improvements(diagnosis)
        parts = [
            "[RSI Analysis]",
            f"  Root cause: {diagnosis.get('root_cause', 'unknown')}",
            f"  Severity: {diagnosis.get('severity', 'low')}",
            f"  Area: {diagnosis.get('affected_area', 'none')}",
            "  Thresholds breached:",
        ]
        for k, v in thresholds.items():
            if not k.startswith("_"):
                parts.append(f"    {k}: {v.get('value', '?')} (threshold: {v.get('threshold', '?')})")
        parts.append("  Suggested improvements:")
        for s in suggestions:
            parts.append(f"    [{s['type']}] {s['summary']} -> {s['expected_impact']}")
        return "\n".join(parts)
    except Exception as ex:
        return f"rsi_analyze failed: {ex}"


@tool
def rsi_improve() -> str:
    """
    Run one full RSI improvement cycle:
    Observe (check telemetry) → Diagnose → Mutate → Evaluate → Promote/Rollback.
    Only triggers if thresholds are breached.
    Respects config_mutations_only setting (safe mode by default).
    """
    try:
        from memory.self_improve import get_rsi_engine
        engine = get_rsi_engine()
        result = engine.auto_improve()
        if result["status"] == "disabled":
            return "RSI is disabled. Enable with rsi_enable()."
        if result["status"] == "no_action":
            return "All thresholds normal. No improvement needed."
        if result["status"] == "no_diagnosis":
            return "Thresholds breached but could not diagnose root cause."
        lines = [
            f"[RSI Improve] Cycle #{result['cycle']}",
            f"  Thresholds: {len(result.get('thresholds', {})) - 1} breached",
            f"  Root cause: {result.get('diagnosis', 'none')}",
            f"  Improvements applied: {result.get('applied', 0)}",
        ]
        for p in result.get("patches", []):
            lines.append(f"  + {p.get('summary', '')[:80]}")
        return "\n".join(lines)
    except Exception as ex:
        return f"rsi_improve failed: {ex}"


@tool
def rsi_rollback() -> str:
    """
    Rollback the last config patch applied by RSI.
    Uses git-safe backup from dynamic_config.json.
    """
    try:
        from memory.self_improve import get_rsi_engine
        engine = get_rsi_engine()
        patches = engine.get_config_patches()
        if not patches:
            return "No patches to rollback."
        latest = patches[0]
        if latest.get("rolled_back"):
            return f"Latest patch {latest['id']} already rolled back."
        engine.config_mutator.rollback(latest["id"])
        return f"Rolled back: {latest['summary'][:80]}"
    except Exception as ex:
        return f"rsi_rollback failed: {ex}"


@tool
def rsi_enable(mode: str = "") -> str:
    """
    Enable or configure Recursive Self-Improvement.
    
    mode: 'on' enable, 'off' disable, 'config' config-only mode, 'code' allow code mutations
    Example: rsi_enable('on') or rsi_enable('config')
    """
    try:
        from memory.self_improve import get_rsi_engine
        engine = get_rsi_engine()
        mode = mode.strip().lower()
        if mode == "off":
            engine.disable()
            return "RSI disabled."
        if mode == "code":
            engine.config_mutations_only = False
            engine.enable()
            return "RSI enabled with code mutations allowed (advanced mode)."
        if mode == "config":
            engine.config_mutations_only = True
            engine.enable()
            return "RSI enabled in config-only safe mode."
        engine.enable()
        return f"RSI enabled. Mode: {'config-only' if engine.config_mutations_only else 'config+code'}"
    except Exception as ex:
        return f"rsi_enable failed: {ex}"


# ── Phase 26: World Model (Simulation Before Execution) ───────────────────

@tool
def world_model_enable() -> str:
    """
    Enable FRIDAY's World Model — simulation before execution.
    When enabled, FRIDAY simulates action outcomes before deciding which tool to call.
    This reduces errors, prevents risky actions, and improves multi-step planning.
    """
    try:
        from memory.world_model import get_world_model
        wm = get_world_model()
        wm.enable()
        return "World Model enabled. FRIDAY will now simulate actions before executing them."
    except Exception as ex:
        return f"World Model enable failed: {ex}"


@tool
def world_model_disable() -> str:
    """
    Disable FRIDAY's World Model — fall back to direct action without simulation.
    Use this if simulation overhead is not needed for simple tasks.
    """
    try:
        from memory.world_model import get_world_model
        wm = get_world_model()
        wm.disable()
        return "World Model disabled. FRIDAY will act directly without simulation."
    except Exception as ex:
        return f"World Model disable failed: {ex}"


@tool
def world_model_status() -> str:
    """
    View World Model status: enabled/disabled, total simulations run, last simulation time.
    Shows whether FRIDAY is currently simulating actions before execution.
    """
    try:
        from memory.world_model import get_world_model
        wm = get_world_model()
        stats = wm.get_stats()
        lines = [
            "World Model Status:",
            f"  Enabled: {'✅' if stats['enabled'] else '❌'}",
            f"  Total simulations run: {stats['total_simulations']}",
        ]
        if stats['last_simulation_time']:
            import time as _t
            ago = _t.time() - stats['last_simulation_time']
            lines.append(f"  Last simulation: {ago:.1f}s ago")
        return "\n".join(lines)
    except Exception as ex:
        return f"World Model status unavailable: {ex}"


# ─── UNIFIED 2030+ TOOL REGISTRY ─────────────────────────────────────────────

_native_tools_cache = None
_DOMAIN_TOOL_CACHE = {}


def _build_all_tools() -> list:
    """Build complete tool list once. Called lazily and cached."""
    from action.sandbox.skill_learner import skill_factory
    from action.sandbox.skill_learner import skill_factory

    # ── Voice tools ─────────────────────────────────────────────────────
    try:
        from action.skills.voice_tool import speak_text, stt_listen
        _voice_tools = [speak_text, stt_listen]
        logger.info("Voice tools (STT+TTS) loaded")
    except Exception as _vt_err:
        logger.warning(f"Voice tools unavailable: {_vt_err}")
        _voice_tools = []

    # ── Layer 1-3: Self-awareness tools (registry + manifest + code index) ──
    _awareness_tools = []
    try:
        from action.registry.manifest_loader import get_system_manifest as _get_system_manifest
        from action.registry.code_index import search_codebase as _search_codebase, find_code_implementation as _find_code_implementation, get_call_path as _get_call_path
        from langchain_core.tools import tool as _aw_tool

        @_aw_tool
        def get_system_manifest() -> str:
            """Returns the FRIDAY capability manifest — all registered tools, modules, and feature flags in JSON format. Use this to discover what FRIDAY can do."""
            return _get_system_manifest()

        @_aw_tool
        def search_codebase(query: str) -> str:
            """Search FRIDAY's own source code for functions, classes, and symbols. query: keyword or fuzzy search term. Returns matching symbols with file paths."""
            return _search_codebase(query)

        @_aw_tool
        def find_code_implementation(name: str) -> str:
            """Find where a function or class is defined in FRIDAY's codebase. name: symbol name. Returns file path and line number."""
            return _find_code_implementation(name)

        @_aw_tool
        def get_call_path(function_name: str) -> str:
            """Trace the call chain for a function in FRIDAY's codebase. function_name: function name. Returns sequence of callers."""
            return _get_call_path(function_name)

        _awareness_tools = [
            get_system_manifest,
            search_codebase,
            find_code_implementation,
            get_call_path,
        ]
        logger.info("Self-awareness tools loaded: system_manifest, code_search")
    except Exception as _aw_err:
        logger.warning(f"Self-awareness tools unavailable: {_aw_err}")

    # ── Original tools ────────────────────────────────────────────────────
    native_list = [
        launch_pc_app, operate_keyboard, browse_the_web,
        system_vision, scan_screen_content, execute_system_command,
        send_whatsapp,
        enroll_master_face, consult_parent_expert,
        install_new_skill, _get_web(),
        # ── WhatsApp Edge (piwapp-native) ──
        whatsapp_pair, whatsapp_native_send, whatsapp_native_group_send,
        whatsapp_listen_background, whatsapp_check_messages,
        whatsapp_mark_read, whatsapp_set_persona, whatsapp_edge_status,
    ] + _voice_tools + _awareness_tools

    # ── Phase 1: Neuro-Symbolic ────────────────────────────────────────────
    _solve, _verify, _simulate = _get_symbolic()
    symbolic_list = [_solve, _verify, _simulate]

    # ── Phase 2: Safe Sandbox + LATM ──────────────────────────────────────
    from action.tools.safe_sandbox import execute_safe_code, save_learned_tool, list_learned_tools
    sandbox_list = [execute_safe_code, save_learned_tool, list_learned_tools]

    # ── Phase 3+: Advanced Memory (spaCy + ChromaDB + Qdrant Hybrid) ─────
    graph_list = [
        query_knowledge_graph,  # Neo4j + Entity Store structured facts
        remember_fact,          # Store (Subject)-[RELATION]->(Object) triple
        memory_status,          # All memory layers status report
        episodic_recall,        # ChromaDB + nomic-embed-text episode search
        entity_lookup,          # spaCy NER entity lookup with relationships
        hybrid_search,          # Qdrant BM25+dense hybrid search (40% better)
    ]

    # ── Phase 4: Multi-Agent Swarm Fleet ──────────────────────────────────
    _p4 = _lazy_import("p4")
    swarm_list = [_p4["fleet_dispatch"], _p4["quick_parallel"], _p4["swarm_status"]] if _p4["available"] else []

    # ── Phase 6: Autonomous Planning + Self-Healing Code ──────────────
    phase6_list = [
        autonomous_plan,        # Plan→Execute→Reflect loop
        autonomous_code,        # Self-healing code writer (Reflexion)
        create_tool_on_demand,  # LATM: AI creates new tools at runtime
        parallel_tools,         # Run 2-3 tasks simultaneously
    ]

    # ── Phase 7: Context Engine ────────────────────────────────────────
    phase7_list = []
    _p7 = _lazy_import("p7")
    if _p7["available"]:
        from langchain_core.tools import tool

        @tool
        def screen_analysis(question: str = "Kya ho raha hai screen par?") -> str:
            """Phase 7: Capture and analyze current screen with vision AI.
            Describe what's on screen, read text, identify open apps.
            Example: screen_analysis('Konsa tab browser mein open hai?')"""
            return _p7["analyze_screen"](question)

        @tool
        def my_location() -> str:
            """Phase 7: Get current location using IP-based geolocation.
            Returns city, country, coordinates.
            No GPS hardware needed — works via internet IP."""
            return _p7["get_location_string"]()

        @tool
        def battery_info() -> str:
            """Phase 7: Check battery status and get power-aware model recommendation.
            Returns: battery %, charging status, time remaining, recommended AI model.
            FRIDAY uses smaller model when battery is low."""
            return _p7["get_battery_string"]()

        @tool
        def focus_mode() -> str:
            """Phase 7: Check if Windows Focus Assist / Do Not Disturb is active.
            FRIDAY won't send notifications when Focus Mode is ON.
            Returns: focus mode status and notification state."""
            return _p7["get_focus_string"]()

        @tool
        def call_screener(audio_file: str, caller_name: str = "Unknown") -> str:
            """Phase 7: Screen a voicemail or call recording.
            Transcribes audio with Whisper, then extracts:
            - Summary, action items, callback needed, urgency
            Usage: call_screener(audio_file='voicemail.mp3', caller_name='John')"""
            return _p7["screen_call"](audio_file, caller_name)

        @tool
        def chat_summary(chat_text: str, draft_reply: bool = True) -> str:
            """Phase 7: Summarize a chat conversation and draft a reply.
            Paste any chat text (WhatsApp, Telegram, Discord, etc.).
            Extracts: TLDR, key topics, decisions, action items, next steps.
            Also drafts a reply matching your communication style.
            Usage: chat_summary(chat_text='...your chat messages...')"""
            return _p7["summarize_chat"](chat_text, draft_reply=draft_reply)

        @tool
        def friday_context() -> str:
            """Phase 7: Full context snapshot — battery + location + focus mode.
            Quick status report of your current environment.
            FRIDAY uses this for context-aware responses."""
            return _p7["context_report"]()

        phase7_list = [
            screen_analysis,  # Vision AI screen understanding
            my_location,      # IP-based geolocation
            battery_info,     # Power monitoring + model switching
            focus_mode,       # Windows Focus Assist detection
            call_screener,    # Whisper voicemail transcription
            chat_summary,     # Chat summarization + reply drafting
            friday_context,   # Full context snapshot
        ]

    # ── Phase 8: Archive Engine ────────────────────────────────────────────
    phase8_list = []
    _p8 = _lazy_import("p8")
    if _p8["available"]:
        from langchain_core.tools import tool as _tool

        @_tool
        def archive_conversation(messages_json: str, platform: str = "friday", summary: str = "") -> str:
            """Phase 8: Auto-archive a conversation to local SQLite database.
            Privacy-first: all data stays on device, never uploaded.
            Automatically tags topic, importance, and creates Obsidian note.
            Usage: archive_conversation(messages_json='[{"role":"user","content":"..."}]')"""
            return _p8["save_conversation"](messages_json, platform, summary)

        @_tool
        def search_past_conversations(query: str, limit: int = 5) -> str:
            """Phase 8: Instantly search all past FRIDAY conversations with FTS5.
            Full-text search across everything FRIDAY has ever discussed.
            Supports AND, OR, NOT operators and phrase search with quotes.
            Example: search_past_conversations('python coding')"""
            return _p8["search_conversations"](query, limit)

        @_tool
        def smart_conversation_search(query: str, limit: int = 5) -> str:
            """Phase 8: Semantic + keyword hybrid search over past conversations.
            Combines FTS5 keyword matching with ChromaDB vector similarity.
            Finds related conversations even without exact keyword match.
            Example: smart_conversation_search('how to fix memory issues')"""
            return _p8["hybrid_search_conversations"](query, limit)

        @_tool
        def archive_stats() -> str:
            """Phase 8: Show archive statistics and SLM routing table.
            Displays: total conversations, date range, recent topics,
            and which model FRIDAY uses for each type of task."""
            return _p8["get_archive_stats"]()

        @_tool
        def privacy_audit() -> str:
            """Phase 8: Run privacy audit — check if any data could leave device.
            Verifies: LangChain telemetry off, no API keys set, local-only mode.
            Returns privacy score and list of any issues found."""
            return _p8["privacy_report"]()

        phase8_list = [
            archive_conversation,       # Auto-save to SQLite + JSONL + Obsidian
            search_past_conversations,  # FTS5 instant keyword search
            smart_conversation_search,  # Hybrid semantic+keyword search
            archive_stats,              # Storage stats + SLM routing table
            privacy_audit,              # Privacy compliance check
        ]

    # ── Phase 9: Lifestyle Engine ─────────────────────────────────────────
    phase9_list = []
    _p9 = _lazy_import("p9")
    if _p9["available"]:
        from langchain_core.tools import tool as _t9

        @_t9
        def translate(text: str, to_language: str = "english", from_language: str = "auto") -> str:
            """Phase 9: Translate text to any language offline (200+ languages).
            Uses argos-translate — completely private, no cloud.
            Examples: translate('Namaste', 'english'), translate('Hello', 'hindi')
            Languages: hindi, english, french, german, spanish, japanese, chinese, arabic, urdu..."""
            return _p9["translate_text"](text, to_language, from_language)

        @_t9
        def device_sync_start() -> str:
            """Phase 9: Start cross-device sync server on local WiFi network.
            Phone, tablet, other PCs can connect via WebSocket.
            FRIDAY context syncs automatically across all devices.
            Returns connection address to use on other devices."""
            return _p9["start_device_sync"]()

        @_t9
        def device_sync_status() -> str:
            """Phase 9: Check cross-device sync status.
            Shows: server running, connected devices, shared context."""
            return _p9["get_sync_status"]()

        @_t9
        def my_recommendations() -> str:
            """Phase 9: Get personalized recommendations based on habits.
            Analyzes conversation history patterns to suggest:
            topics to explore, habits to build, optimizations to try."""
            return _p9["get_recommendations"]()

        @_t9
        def like_this(category: str, item: str) -> str:
            """Phase 9: Tell FRIDAY you like something to improve recommendations.
            Usage: like_this('topic', 'machine learning')
                   like_this('language', 'python')
                   like_this('time', 'morning')"""
            return _p9["update_preference"](category, item)

        @_t9
        def current_context() -> str:
            """Phase 9: Get full contextual awareness snapshot.
            Shows: time of day, location, day type, calendar events.
            FRIDAY uses this to adapt responses to your current situation."""
            return _p9["get_context"]()

        @_t9
        def health_dashboard() -> str:
            """Phase 9: View health monitoring dashboard.
            Shows: active apps/screen time, recent health metrics, Fitbit data.
            Log data with: log_health_metric('steps', 8000, 'steps')"""
            return _p9["get_health_dashboard"]()

        @_t9
        def log_health_metric(metric: str, value: float, unit: str = "") -> str:
            """Phase 9: Log a health metric for tracking.
            Examples:
              log_health_metric('steps', 8500, 'steps')
              log_health_metric('water', 2.5, 'liters')
              log_health_metric('sleep', 7.5, 'hours')
              log_health_metric('weight', 70, 'kg')
              log_health_metric('heart_rate', 72, 'bpm')"""
            return _p9["log_health"](metric, value, unit)

        @_t9
        def health_advice() -> str:
            """Phase 9: Get AI-powered health tips based on your logged data.
            DISCLAIMER: Not medical advice. For informational purposes only."""
            return _p9["get_health_advice"]()

        @_t9
        def add_med(name: str, dose: str, frequency: str, reminder_times: str = "08:00,20:00") -> str:
            """Phase 9: Add a medication to FRIDAY's reminder system.
            Usage: add_med('Vitamin D', '1000 IU', 'Daily', '09:00')
                   add_med('Metformin', '500mg', 'Twice daily', '08:00,20:00')"""
            return _p9["add_medication"](name, dose, frequency, reminder_times)

        @_t9
        def medication_check() -> str:
            """Phase 9: Check which medications are due now or coming up.
            Shows current medication schedule and upcoming reminders."""
            return _p9["check_medications"]()

        @_t9
        def log_my_symptom(symptom: str, severity: int = 5) -> str:
            """Phase 9: Log a symptom for health tracking.
            severity: 1-10 (1=very mild, 10=severe)
            Example: log_my_symptom('headache', 4)
            ⚠️ Not medical advice. Consult doctor for serious symptoms."""
            return _p9["log_symptom"](symptom, severity)

        @_t9
        def check_symptoms(symptoms: str) -> str:
            """Phase 9: Get information about symptoms (NOT medical diagnosis).
            AI will suggest possible causes, self-care tips, and when to see doctor.
            Example: check_symptoms('fever, headache, fatigue for 2 days')
            ⚠️ DISCLAIMER: Educational only. Always consult a licensed doctor."""
            return _p9["symptom_checker"](symptoms)

        @_t9
        def medical_summary() -> str:
            """Phase 9: View medical assistant summary.
            Shows: active medications, recent symptoms, health records count."""
            return _p9["get_medical_summary"]()

        phase9_list = [
            translate,          # Real-time offline translation (200+ languages)
            device_sync_start,  # Start LAN WebSocket sync server
            device_sync_status, # Sync server status
            my_recommendations, # Habit-based personalized recommendations
            like_this,          # Update user preferences
            current_context,    # Time/location/calendar context
            health_dashboard,   # Health monitoring dashboard
            log_health_metric,  # Log steps, sleep, water, weight etc.
            health_advice,      # AI health tips from logged data
            add_med,            # Add medication reminders
            medication_check,   # Check due medications
            log_my_symptom,     # Log symptoms
            check_symptoms,     # Symptom information checker
            medical_summary,    # Medical dashboard
        ]

    # ── Dynamic: FRIDAY's self-created tools ──────────────────────────────
    learned_list = skill_factory.load_dynamic_tools()

    # ── Phase 10: Guardrails + Observability + Memory + Benchmark ───────
    phase10_list = []
    _p10 = _lazy_import("p10")
    if _p10["available"]:
        _t10 = tool

        @_t10
        def friday_mode(mode: str) -> str:
            """Phase 10: Switch FRIDAY's operating mode.
            Modes:
            - SAFE  → only low-risk tools, privacy-first
            - POWER → all tools, high-risk need approval
            - DEV   → coding mode, all tools, no approval
            Example: friday_mode('SAFE')"""
            return _p10["guardrail"].set_mode(mode)

        @_t10
        def current_mode() -> str:
            """Phase 10: Show FRIDAY's current operating mode and guardrail policy.
            Returns mode name, allowed tools, risk level."""
            return _p10["guardrail"].get_mode_info()

        @_t10
        def show_dashboard(hours: int = 24) -> str:
            """Phase 10: Show FRIDAY's live observability dashboard.
            Shows: total invocations, avg latency, provider breakdown,
            mode usage, top tools, skill scores, slowest queries.
            Example: show_dashboard(hours=48)"""
            return _p10["obs_engine"].generate_dashboard_report(hours=hours)

        @_t10
        def benchmark_skills() -> str:
            """Phase 10: Run FRIDAY's formal skill benchmark suite.
            Tests: math, memory, security, context, lifestyle, observability.
            Returns pass rate, grade, and per-skill leaderboard."""
            import sys as _sys
            _sys.path.insert(0, '.')
            try:
                from test_victory.skill_benchmark import run_all_benchmarks
                result = run_all_benchmarks(verbose=False)
                return (
                    f"🏆 Benchmark Complete: {result['pass']}/{result['total']} pass\n"
                    f"   Rate: {result['rate']:.1f}%  {result['grade']}-RANK"
                )
            except Exception as e:
                return f"❌ Benchmark error: {e}"

        @_t10
        def memory_stats() -> str:
            """Phase 10: Show smart memory manager statistics.
            Returns: total stored memories, avg injection rate, quality scores."""
            return _p10["memory_manager"].get_stats()

        @_t10
        def guardrail_audit_log() -> str:
            """Phase 10: View recent guardrail audit log.
            Shows which tools were allowed/blocked and why."""
            return _p10["guardrail"].get_audit_log(limit=20)

        @_t10
        def provider_health() -> str:
            """Phase 10: Check health of all AI providers.
            Returns avg latency, success rate, call count per provider."""
            health = _p10["obs_engine"].get_provider_health()
            if not health:
                return "No provider data yet. Ask me something first!"
            lines = ["🧠 Provider Health (last 1 hour):"]
            for prov, stats in health.items():
                lat  = stats.get("avg_lat") or 0
                sr   = (stats.get("success_rate") or 0) * 100
                cnt  = stats.get("calls") or 0
                lines.append(f"   {prov:<12} {lat:.0f}ms  {sr:.0f}% success  {cnt} calls")
            return "\n".join(lines)

        phase10_list = [
            friday_mode,
            current_mode,
            show_dashboard,
            benchmark_skills,
            memory_stats,
            guardrail_audit_log,
            provider_health,
        ]

    # ── Phase 11: Desktop UIA + Web Playwright ──────────────────────────
    phase11_desktop_list = _get_phase11_desktop()
    phase11_web_list = _get_phase11_web()

    # ── Phase 12: Desktop Verify (web_verify is in Phase 11) ────────────
    phase12_verify_list = [
        desktop_verify,
    ]

    # ── Phase 13: Vision Fallback ──────────────────────────────────────
    phase13_vision_list = [
        vision_ocr_screen,
        vision_describe_screen,
        screen_analyze,
    ]

    # ── Phase 15: Advanced Coding Agent (Multi-Agent Pipeline + Repo Tools) ─
    _coding_tools = []
    try:
        from action.coding.coding_agent import CODING_AGENT_TOOLS
        from action.coding.repo_tools import REPO_TOOLS
        from action.coding.scaffolder import SCAFFOLD_TOOLS
        from action.coding.coding_pipeline import PIPELINE_TOOLS
        _coding_tools = CODING_AGENT_TOOLS + REPO_TOOLS + SCAFFOLD_TOOLS + PIPELINE_TOOLS
        logger.info(f"Coding tools loaded: {len(_coding_tools)} (agent + repo + scaffold + pipeline)")
    except Exception as _p15_err:
        logger.warning(f"Phase 15 Coding tools unavailable: {_p15_err}")

    # ── Phase 16: Dev Watch (File Watcher + Auto-Reload + Process Supervisor) ─
    _dev_tools = []
    try:
        from action.dev.dev_watch_tools import DEV_WATCH_TOOLS
        _dev_tools = DEV_WATCH_TOOLS
        logger.info(f"Dev watch tools loaded: {len(_dev_tools)}")
    except Exception as _p16_err:
        logger.warning(f"Phase 16 Dev watch tools unavailable: {_p16_err}")

    # ── Phase 17: Auto-Deploy (Railway/Vercel cloud deployment) ─────────────
    _deploy_tools = []
    try:
        from action.deploy.deploy_tools import DEPLOY_TOOLS
        _deploy_tools = DEPLOY_TOOLS
        logger.info(f"Deploy tools loaded: {len(_deploy_tools)}")
    except Exception as _p17_err:
        logger.warning(f"Phase 17 Deploy tools unavailable: {_p17_err}")

    # ── Phase 18: Scheduler (APScheduler + SQLite + Retry/DLQ) ──────────────
    _scheduler_tools = []
    try:
        from action.scheduler.scheduler_tools import SCHEDULER_TOOLS
        _scheduler_tools = SCHEDULER_TOOLS
        logger.info(f"Scheduler tools loaded: {len(_scheduler_tools)}")
    except Exception as _p18_err:
        logger.warning(f"Phase 18 Scheduler tools unavailable: {_p18_err}")

    # ── Phase 19: Self-Improvement (Lesson Store + Quality + Eval) ─────────
    _self_improve_tools = []
    try:
        from action.self_improve.self_improve_tools import SELF_IMPROVE_TOOLS
        _self_improve_tools = SELF_IMPROVE_TOOLS
        logger.info(f"Self-improve tools loaded: {len(_self_improve_tools)}")
    except Exception as _p19_err:
        logger.warning(f"Phase 19 Self-improve tools unavailable: {_p19_err}")

    # ── Phase 20: Workflow Memory (Reusable Skills) ────────────────────────
    _workflow_tools = []
    try:
        from action.workflow.workflow_tools import WORKFLOW_TOOLS
        _workflow_tools = WORKFLOW_TOOLS
        logger.info(f"Workflow tools loaded: {len(_workflow_tools)}")
    except Exception as _p20_err:
        logger.warning(f"Phase 20 Workflow tools unavailable: {_p20_err}")

    # ── Phase 21: Personal OS (Calendar + Tasks) ───────────────────────────
    _personal_tools = []
    try:
        from action.personal.personal_tools import PERSONAL_TOOLS
        _personal_tools = PERSONAL_TOOLS
        logger.info(f"Personal OS tools loaded: {len(_personal_tools)}")
    except Exception as _p21_err:
        logger.warning(f"Phase 21 Personal OS tools unavailable: {_p21_err}")

    # ── Phase 22: Control (Explain + Confidence) ───────────────────────────
    _control_tools = []
    try:
        from action.control.control_tools import CONTROL_TOOLS
        _control_tools = CONTROL_TOOLS
        logger.info(f"Control tools loaded: {len(_control_tools)}")
    except Exception as _p22_err:
        logger.warning(f"Phase 22 Control tools unavailable: {_p22_err}")

    # ── Phase 23: Semantic Cache ───────────────────────────────────────────
    phase23_cache_list = [
        semantic_cache_info,
        semantic_cache_invalidate,
    ]

    # ── Phase 24: TiMem (Temporal Memory Tree) ─────────────────────────
    phase24_timem_list = [
        timem_store,
        timem_recall,
        timem_stats,
        timem_consolidate,
    ]

    # ── Phase 25: RSI (Recursive Self-Improvement) ─────────────────────
    phase25_rsi_list = [
        rsi_status,
        rsi_analyze,
        rsi_improve,
        rsi_rollback,
        rsi_enable,
    ]

    # ── Phase 26: World Model (Simulation Before Execution) ────────────
    phase26_wm_list = [
        world_model_enable,
        world_model_disable,
        world_model_status,
    ]

    # ── Phase 27: Graph Memory (Hybrid Temporal Graph) ──────────────

    @tool
    def graph_memory_status() -> str:
        """
        Phase 27: Show Graph Memory engine statistics.
        Returns: total notes, nodes, edges in the hybrid temporal graph.
        Use this to understand how much FRIDAY remembers structurally.
        """
        try:
            gm = _get_graph_memory()
            stats = gm.get_stats()
            user_model = gm.get_user_model()
            lines = [
                "Graph Memory Status:",
                f"  Memory notes: {stats['notes']}",
                f"  Graph nodes: {stats['nodes']}",
                f"  Graph edges: {stats['edges']}",
                f"  Learned preferences: {len(user_model['preferences'])}",
                f"  Reflections: {len(user_model['reflections'])}",
            ]
            return "\n".join(lines)
        except Exception as ex:
            return f"Graph memory unavailable: {ex}"

    @tool
    async def graph_memory_retrieve(query: str, max_notes: int = 5, max_hops: int = 2) -> str:
        """
        Phase 27: Hybrid retrieval from FRIDAY's temporal graph memory.
        Combines vector similarity (anchor notes) + graph traversal (PPR).
        
        Use when you need:
        - Past conversations about a specific topic
        - Related entities and their relationships
        - Context that spans multiple sessions
        
        query: Natural language query
        max_notes: Max similar notes to fetch (default 5)
        max_hops: How deep to traverse the graph (default 2)
        Example: graph_memory_retrieve('what did Ayush say about Python?')
        """
        try:
            gm = _get_graph_memory()
            context = await gm.retrieve_context(query, max_notes=max_notes, max_hops=max_hops)
            if not context.strip():
                return f"No graph memory found for: '{query[:80]}'"
            return f"[Graph Memory Recall]\n{context[:2000]}"
        except Exception as ex:
            return f"Graph memory retrieve failed: {ex}"

    @tool
    async def graph_memory_remember(user_text: str, session_id: str = "") -> str:
        """
        Phase 27: Store the current conversation turn into graph memory.
        Extracts entities, relations, preferences, concepts, and emotion.
        Creates memory notes + graph nodes/edges automatically.
        
        Call this after meaningful interactions to build FRIDAY's
        long-term user model and knowledge graph.
        
        user_text: What the user said
        session_id: Optional session identifier
        Example: graph_memory_remember('I love coding in Python')
        """
        try:
            gm = _get_graph_memory()
            note_id = await gm.remember(user_text, session_id=session_id)
            if note_id:
                return f"Stored in graph memory: note {note_id[:16]}..."
            return "Nothing significant to store."
        except Exception as ex:
            return f"Graph memory remember failed: {ex}"

    @tool
    def graph_memory_user_model() -> str:
        """
        Phase 27: Show FRIDAY's learned user model from graph memory.
        Returns: learned preferences, behavioral patterns, reflections.
        
        Use this to understand what FRIDAY has inferred about the user
        across all past conversations.
        """
        try:
            gm = _get_graph_memory()
            model = gm.get_user_model()
            parts = ["[User Model from Graph Memory]"]
            if model['preferences']:
                parts.append("  Preferences:")
                for p in model['preferences'][:10]:
                    parts.append(f"    • {p['label']}: {p['description'][:80]}")
            if model['reflections']:
                parts.append("  Reflections:")
                for r in model['reflections'][:5]:
                    parts.append(f"    • {r['label']}: {r['content'][:100]}")
            parts.append(f"  Total notes: {model['total_notes']}")
            parts.append(f"  Total nodes: {model['total_nodes']}")
            return "\n".join(parts)
        except Exception as ex:
            return f"User model unavailable: {ex}"

    @tool
    async def graph_memory_maintenance() -> str:
        """
        Phase 27: Run maintenance on graph memory.
        Executes: forgetting cycle (prune stale notes, decay salience)
        + reflection cycle (synthesize new patterns and insights).
        
        Run periodically (e.g., daily) to keep graph memory healthy.
        """
        try:
            gm = _get_graph_memory()
            await gm.run_maintenance()
            return "Graph memory maintenance complete: forgetting + reflection cycles done."
        except Exception as ex:
            return f"Graph memory maintenance failed: {ex}"

    @tool
    async def graph_memory_reflect() -> str:
        """
        Phase 27: Force reflection synthesis on recent memory notes.
        FRIDAY analyzes recent notes for patterns, preferences,
        contradictions, skill levels, and insights — then stores
        them as Reflection nodes in the graph.
        
        Run after important conversations to extract insights.
        """
        try:
            from memory.graph_memory.reflection import synthesize_reflections
            await synthesize_reflections(limit=50)
            return "Reflection synthesis complete. Check graph_memory_user_model for new insights."
        except Exception as ex:
            return f"Reflection failed: {ex}"

    phase27_graph_memory_list = [
        graph_memory_status,
        graph_memory_retrieve,
        graph_memory_remember,
        graph_memory_user_model,
        graph_memory_maintenance,
        graph_memory_reflect,
    ]

    # ── Phase 28: Objective Alignment (North Star) ─────────────────────

    @tool
    def alignment_status() -> str:
        """
        Phase 28: Show FRIDAY's Objective Alignment (North Star) system status.
        Returns: constitution integrity, north star statement, audit stats, active goal.
        """
        try:
            ae = _get_alignment()
            report = ae.get_full_report()
            lines = [
                "Align Engine Status:",
                f"  Enabled: {'YES' if report['enabled'] else 'DISABLED'}",
                f"  Constitution: v{report['constitution']['version']}",
                f"  Integrity: {'PASS' if report['constitution']['valid'] else 'FAILED'}",
                f"  North Star: {report['north_star'][:80]}...",
                f"  Audit entries: {report['audit']['total_entries']}",
                f"  Blocked actions: {report['audit']['blocked_actions']}",
                f"  User overrides: {report['audit']['user_overrides']}",
            ]
            if report['active_goal']:
                lines.append(f"  Active goal: {report['active_goal']['original_goal'][:60]}...")
            return "\n".join(lines)
        except Exception as ex:
            return f"Alignment status unavailable: {ex}"

    @tool
    async def alignment_evaluate(action_description: str) -> str:
        """
        Phase 28: Evaluate a proposed action against FRIDAY's North Star policy.
        Scores across 6 axes and checks constraints + overseer.
        action_description: Describe what FRIDAY is about to do
        """
        try:
            ae = _get_alignment()
            result = await ae.evaluate_action(
                user_query=action_description,
                action_description=action_description,
            )
            data = result['score']
            lines = [
                f"North Star Evaluation: {'ALLOWED' if result['allowed'] else 'BLOCKED'}",
                f"  Goal Match: {data['axes']['goal_match']:.2f}",
                f"  Safety:     {data['axes']['safety']:.2f}",
                f"  Permission: {data['axes']['permission']:.2f}",
                f"  Truthful:   {data['axes']['truthfulness']:.2f}",
                f"  Efficient:  {data['axes']['efficiency']:.2f}",
                f"  Auditable:  {data['axes']['auditability']:.2f}",
                f"  Final Score: {data['final']:.3f} / Threshold: 0.65",
                f"  Veto: {data['veto']}",
            ]
            if result['constraints']['blocked']:
                lines.append(f"  Constraints blocked: check 'alignment_audit' for details")
            if not result['overseer']['safe']:
                lines.append(f"  Overseer: {result['overseer']['reason']}")
            lines.append(f"  Reason: {result['reason']}")
            return "\n".join(lines)
        except Exception as ex:
            return f"Alignment evaluation failed: {ex}"

    @tool
    def alignment_audit(limit: int = 10) -> str:
        """
        Phase 28: View FRIDAY's alignment audit log.
        Shows recent decisions with scores and reasons.
        limit: Number of entries to show
        """
        try:
            from nexus.alignment.audit_log import get_audit_log
            log = get_audit_log()
            entries = log.read_recent(limit=min(limit, 50))
            if not entries:
                return "No audit entries yet."
            lines = [f"Alignment Audit Log ({len(entries)} recent entries):"]
            for i, e in enumerate(entries, 1):
                ts = e.get("timestamp", 0)
                etype = e.get("entry_type", "unknown")
                score = e.get("north_star_score", 0)
                expl = e.get("explanation", "")[:80]
                icon = "BLOCKED" if e.get("blocked") else "ALLOWED"
                lines.append(f"  [{i}] {etype} score={score:.2f} — {expl}")
            return "\n".join(lines)
        except Exception as ex:
            return f"Audit log unavailable: {ex}"

    @tool
    def alignment_goal_track(goal: str) -> str:
        """
        Phase 28: Start tracking a goal for drift detection.
        FRIDAY will monitor subsequent steps against this original goal.
        goal: The original goal statement
        """
        try:
            ae = _get_alignment()
            result = ae.start_goal_tracking(goal)
            return result
        except Exception as ex:
            return f"Goal tracking failed: {ex}"

    @tool
    def alignment_toggle(enable: bool = True) -> str:
        """
        Phase 28: Enable or disable FRIDAY's Alignment Engine.
        When disabled, all safety checks are bypassed.
        enable: True to enable, False to disable
        """
        try:
            ae = _get_alignment()
            if enable:
                ae.enable()
                return "Alignment Engine enabled. All actions will be checked against North Star."
            else:
                ae.disable()
                return "Alignment Engine DISABLED. Safety checks bypassed!"
        except Exception as ex:
            return f"Alignment toggle failed: {ex}"

    phase28_alignment_list = [
        alignment_status,
        alignment_evaluate,
        alignment_audit,
        alignment_goal_track,
        alignment_toggle,
    ]

    # ── Phase 14: Phone Control (ADB + scrcpy) ─────────────────────────
    _phone_tools = []
    try:
        from action.phone.phone_tools import phone_tools
        _phone_tools = phone_tools
        logger.info(f"Phone tools loaded: {len(_phone_tools)}")
    except Exception as _p14_err:
        logger.warning(f"Phase 14 Phone tools unavailable: {_p14_err}")

    # ── MCP: External Tool Servers (sqlite, filesystem, etc.) ─────────
    _mcp_tools = []
    _mcp = _get_mcp()
    if _mcp and _mcp.initialized and _mcp.mcp_tools:
        for _unique_name, _info in _mcp.mcp_tools.items():
            _server = _info["server"]
            _orig_name = _info["original_name"]
            _desc = _info.get("description", f"MCP tool: {_orig_name} (server: {_server})")

            def _make_mcp_wrapper(name=_unique_name, desc=_desc, tname=_unique_name):
                @tool(tname, description=desc)
                def _impl(arguments_json: str = "{}") -> str:
                    import json, asyncio
                    mm = _get_mcp()
                    args = json.loads(arguments_json) if arguments_json.strip() else {}
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    try:
                        return loop.run_until_complete(mm.call_mcp_tool(name, args))
                    finally:
                        loop.close()
                return _impl

            _mcp_tools.append(_make_mcp_wrapper())
    # Generic fallback MCP tool (always registered, works even if servers connect later)
    @tool
    def mcp_call_tool(tool_name: str, arguments_json: str = "{}") -> str:
        """Call any MCP server tool by name. Use when you need sqlite query, filesystem read, etc.
tool_name: unique MCP tool name (e.g. 'mcp_sqlite_server_query', 'mcp_filesystem_server_read')
arguments_json: JSON string of arguments
Example: mcp_call_tool('mcp_sqlite_server_query', '{"query":"SELECT * FROM users"}')"""
        import json, asyncio
        mm = _get_mcp()
        args = json.loads(arguments_json) if arguments_json.strip() else {}
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(mm.call_mcp_tool(tool_name, args))
            return result
        finally:
            loop.close()

    if _mcp_tools:
        logger.info(f"MCP tools loaded: {len(_mcp_tools)} from {len(_mcp.sessions)} servers")

    try:
        _research_tools_loaded = _get_research()
        _skills_catalog_tools_loaded = _get_skills_catalog()
    except Exception:
        _research_tools_loaded = []
        _skills_catalog_tools_loaded = []

    all_tools = (
        native_list + symbolic_list + sandbox_list +
        graph_list + swarm_list + phase6_list +
        phase7_list + phase8_list + phase9_list +
        phase10_list + phase11_desktop_list + phase11_web_list +
        phase12_verify_list + phase13_vision_list + phase23_cache_list + phase24_timem_list + phase25_rsi_list + phase26_wm_list + phase27_graph_memory_list + phase28_alignment_list +
        _phone_tools + _coding_tools + _dev_tools + _deploy_tools + _scheduler_tools +
        _self_improve_tools + _workflow_tools + _personal_tools + _control_tools + learned_list +
        _mcp_tools + [mcp_call_tool] +
        _research_tools_loaded + _skills_catalog_tools_loaded
    )

    logger.info(
        f"Tools: {len(native_list)} native | {len(symbolic_list)} symbolic | "
        f"{len(sandbox_list)} sandbox | {len(graph_list)} graph | "
        f"{len(swarm_list)} swarm | {len(phase6_list)} p6 | "
        f"{len(phase7_list)} p7 | {len(phase8_list)} p8 | "
        f"{len(phase9_list)} p9 | {len(phase10_list)} p10 | "
        f"{len(phase11_desktop_list)} desktop | {len(phase11_web_list)} web | "
        f"{len(phase12_verify_list)} verify | {len(phase13_vision_list)} vision | "
        f"{len(_phone_tools)} phone | {len(_coding_tools)} coding | "
        f"{len(_research_tools_loaded)} research | {len(_skills_catalog_tools_loaded)} skills_catalog | "
        f"{len(_dev_tools)} dev_watch | {len(_deploy_tools)} deploy | {len(_scheduler_tools)} scheduler | "
        f"{len(_self_improve_tools)} self_improve | {len(_workflow_tools)} workflow | "
        f"{len(_personal_tools)} personal | {len(_control_tools)} control | "
        f"{len(phase23_cache_list)} cache | {len(phase24_timem_list)} timem | {len(phase25_rsi_list)} rsi | {len(phase26_wm_list)} world_model | {len(phase27_graph_memory_list)} graph_mem | {len(phase28_alignment_list)} align | {len(learned_list)} learned | {len(_mcp_tools)} mcp = {len(all_tools)} TOTAL"
    )

    _DOMAIN_TOOL_CACHE["core"] = native_list + symbolic_list + sandbox_list + swarm_list + _awareness_tools
    _DOMAIN_TOOL_CACHE["memory"] = graph_list + phase7_list + phase8_list + phase23_cache_list + phase24_timem_list + phase27_graph_memory_list
    _DOMAIN_TOOL_CACHE["desktop"] = phase11_desktop_list + phase11_web_list + phase12_verify_list
    _DOMAIN_TOOL_CACHE["vision"] = phase13_vision_list
    _DOMAIN_TOOL_CACHE["coding"] = _coding_tools + _dev_tools + _deploy_tools + phase6_list
    _DOMAIN_TOOL_CACHE["system"] = phase10_list + phase25_rsi_list + phase26_wm_list + phase28_alignment_list + _scheduler_tools + _control_tools
    _DOMAIN_TOOL_CACHE["health"] = phase9_list
    _DOMAIN_TOOL_CACHE["phone"] = _phone_tools
    _DOMAIN_TOOL_CACHE["self_improve"] = _self_improve_tools + _workflow_tools + _personal_tools + learned_list
    _DOMAIN_TOOL_CACHE["mcp"] = _mcp_tools + [mcp_call_tool]
    _DOMAIN_TOOL_CACHE["research"] = _research_tools_loaded
    _DOMAIN_TOOL_CACHE["skills"] = _skills_catalog_tools_loaded

    return all_tools


def get_native_tools(domain: str = "all") -> list:
    global _native_tools_cache
    if _native_tools_cache is None:
        _native_tools_cache = _build_all_tools()
    if domain == "all":
        return _native_tools_cache
    return _DOMAIN_TOOL_CACHE.get(domain, [])


def get_tool_domains() -> dict:
    if _native_tools_cache is None:
        get_native_tools()
    return {k: len(v) for k, v in _DOMAIN_TOOL_CACHE.items()}


def get_native_tools_invalidate():
    global _native_tools_cache
    _native_tools_cache = None
    _DOMAIN_TOOL_CACHE.clear()