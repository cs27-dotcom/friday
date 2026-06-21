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
        """Loads and connects all configured MCP servers in the background."""
        if not os.path.exists(self.config_path):
            logger.warning("MCP Config not found.")
            return

        try:
            with open(self.config_path, 'r') as f:
                config = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read MCP config: {e}")
            return

        # 2030 Standard: Non-blocking parallel initialization
        for server_name, server_config in config.get("mcpServers", {}).items():
            task = asyncio.create_task(self.connect_with_timeout(server_name, server_config))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        
        self.initialized = True
        logger.info("MCP Bridge: Background initialization triggered.")

    async def connect_with_timeout(self, name: str, config: Dict[str, Any]):
        """Robust background connection with 10s grace period."""
        try:
            async with asyncio.timeout(10.0): 
                await self.connect_server(name, config)
        except Exception as e:
            logger.warning(f"MCP Server '{name}' bypassed: {e}")

    async def connect_server(self, name: str, config: Dict[str, Any]):
        """Robust stdio connection."""
        params = StdioServerParameters(
            command=config["command"],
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
        """Executes a tool with runtime failover."""
        tool_info = self.mcp_tools.get(unique_name)
        if not tool_info:
            return f"Error: MCP Tool '{unique_name}' not found."
            
        try:
            session = self.sessions.get(tool_info["server"])
            if not session: return "Error: Server session lost."
            
            result = await session.call_tool(tool_info["original_name"], arguments)
            return str(result.content)
        except Exception as e:
            logger.error(f"MCP Execution Error ({unique_name}): {e}")
            return f"MCP Failure: {e}"

    async def shutdown(self):
        await self.exit_stack.aclose()

mcp_manager = MCPBridgeManager()
