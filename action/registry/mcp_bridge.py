import asyncio
import json
import logging
import os
from typing import Dict, Any, List, Optional
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from contextlib import AsyncExitStack

logger = logging.getLogger("FRIDAY.Action.MCPBridge")

class MCPBridgeManager:
    """
    Tier 2 2030 Bridge:
    Autonomously manages external tool servers with strict timeouts.
    """
    def __init__(self, config_path="system_internal/mcp_config.json"):
        self.config_path = config_path
        self.sessions = {} 
        self.mcp_tools = {} 
        self.exit_stack = AsyncExitStack()
        self.initialized = False
        self._background_tasks: set = set()

    async def initialize(self):
        """Loads and connects all configured MCP servers with timeout."""
        if not os.path.exists(self.config_path):
            logger.warning("MCP Config not found.")
            return

        try:
            with open(self.config_path, 'r') as f:
                config = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read MCP config: {e}")
            return

        tasks = []
        for server_name, server_config in config.get("mcpServers", {}).items():
            task = asyncio.create_task(self.connect_with_timeout(server_name, server_config))
            tasks.append(task)
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

        # Wait for all servers to finish connecting (with overall 30s timeout)
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=30.0)
            for t in pending:
                t.cancel()
                logger.warning(f"MCP server task cancelled (timeout)")

        self.initialized = True
        total = len(self.sessions)
        discovered = len(self.mcp_tools)
        if total > 0:
            logger.info(f"MCP Bridge: {total} servers connected, {discovered} tools discovered")
        else:
            logger.info("MCP Bridge: initialized (no servers connected)")

    async def connect_with_timeout(self, name: str, config: Dict[str, Any]):
        """Robust background connection with 10s grace period."""
        try:
            async with asyncio.timeout(10.0): 
                await self.connect_server(name, config)
        except Exception as e:
            logger.warning(f"MCP Server '{name}' bypassed: {e}")

    async def connect_server(self, name: str, config: Dict[str, Any]):
        """Robust stdio connection."""
        import subprocess
        # Resolve command with full path (winget-installed uv/node may not be on current PATH)
        command = config["command"]
        resolved = None
        try:
            resolved = subprocess.check_output(f"where {command}", shell=True).decode().strip().split("\n")[0].strip()
        except Exception:
            pass
        if resolved:
            command = resolved
        params = StdioServerParameters(
            command=command,
            args=config["args"],
            env=config.get("env", os.environ.copy())
        )
        
        transport_ctx = stdio_client(params)
        read, write = await self.exit_stack.enter_async_context(transport_ctx)
        
        session = ClientSession(read, write)
        await self.exit_stack.enter_async_context(session)
        await session.initialize()
        
        self.sessions[name] = session
        
        tools_response = await session.list_tools()
        for tool in tools_response.tools:
            unique_name = f"mcp_{name}_{tool.name}".replace("-", "_")
            self.mcp_tools[unique_name] = {
                "server": name,
                "original_name": tool.name,
                "description": tool.description,
                "input_schema": tool.inputSchema
            }
            logger.info(f"Integrated MCP Tool: {unique_name}")

    async def call_mcp_tool(self, unique_name: str, arguments: Dict[str, Any]) -> str:
        """Executes a tool with typed failure reasons."""
        tool_info = self.mcp_tools.get(unique_name)
        if not tool_info:
            # Check if server exists but tool doesn't
            server = unique_name.split("_", 2)[1] if unique_name.count("_") >= 2 else None
            available = [t for t in self.mcp_tools if server and server in t]
            hint = f" Available: {available[:3]}" if available else ""
            return f"MCP_TOOL_NOT_FOUND: '{unique_name}' not in tool catalog.{hint}"

        try:
            session = self.sessions.get(tool_info["server"])
            if not session:
                return f"MCP_SESSION_LOST: Server '{tool_info['server']}' disconnected."

            result = await session.call_tool(tool_info["original_name"], arguments)
            return str(result.content)
        except Exception as e:
            err_str = str(e)
            if "closed" in err_str.lower() or "disconnect" in err_str.lower():
                return f"MCP_CONNECTION_CLOSED: {err_str}"
            logger.error(f"MCP Execution Error ({unique_name}): {e}")
            return f"MCP_CALL_FAILED: {err_str}"

    async def shutdown(self):
        try:
            await self.exit_stack.aclose()
        except Exception as e:
            logger.debug(f"MCP shutdown (known anyio cancel-scope issue): {e}")

mcp_manager = MCPBridgeManager()
