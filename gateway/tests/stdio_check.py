"""Exercise an actual MCP session over stdin/stdout. The client only passes local, disposable app credentials."""

import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_client import TOOL, shape_arguments

SERVER = Path(__file__).resolve().parents[1] / "tools" / "local_mcp.py"


async def call_tool(client_id: str, secret: str, event: dict) -> tuple[str, dict]:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)],
                                   env={"GATEWAY_CLIENT_ID": client_id, "GATEWAY_CLIENT_SECRET": secret})
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        hello = await session.initialize()
        tools = (await session.list_tools()).tools
        if [t.name for t in tools] != [TOOL]:
            raise RuntimeError("Expected exactly one commentary tool")
        result = await session.call_tool(TOOL, shape_arguments(tools[0].inputSchema, event))
        if result.isError or not result.structuredContent:
            raise RuntimeError("Commentary tool failed or returned no structured response")
        return hello.protocolVersion, result.structuredContent
