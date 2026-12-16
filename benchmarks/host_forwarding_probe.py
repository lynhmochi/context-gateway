"""A three-tool MCP server that shows what a host puts in the model's context when a tool returns both a text block
and structuredContent. Used for docs/BENCHMARKS.md "Agent-side cost"; it exercises the host, not the gateway.

Run it through the host you care about and read the tool_result the host sent to the model, e.g. Copilot CLI:

    copilot -p "call probe_compact, probe_pretty and probe_text_differs once each" --allow-all-tools `
        --additional-mcp-config @probe.json --log-dir logs\\probe --log-level debug
    # probe.json: {"mcpServers": {"probe": {"type": "local", "command": "python", "args": ["benchmarks/host_forwarding_probe.py"], "tools": ["*"]}}}

then search the debug log for SAME-CONTENT-QWERTY and PACKAGE-RAW-TEXT-ZZZ (the "tool_result" entries of the next model request).
"""

from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel


class Out(BaseModel):
    v: str
    n: int


server = MCPServer("probe")
SAME = {"v": "SAME-CONTENT-QWERTY", "n": 42}


@server.tool(description="Probe A. Call once with no arguments.")
def probe_compact() -> Out:
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(SAME, separators=(",", ":")))], structured_content=SAME)


@server.tool(description="Probe B. Call once with no arguments.")
def probe_pretty() -> Out:
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(SAME, indent=2))], structured_content=SAME)


@server.tool(description="Probe C. Call once with no arguments.")
def probe_text_differs() -> Out:
    return CallToolResult(content=[TextContent(type="text", text="PACKAGE-RAW-TEXT-ZZZ")], structured_content={"v": "x", "n": 1})


if __name__ == "__main__":
    server.run("stdio")
