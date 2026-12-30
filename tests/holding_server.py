"""Serve a hand over stdio, for what a run leaves where a signal stops it.

    python tests/holding_server.py MADE

``grasp`` answers, and ``place`` is silent for longer than any run waits, then answers what its
contract does not hold. The file ``MADE`` holds each call made, by name.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


def _tool(name: str, given: dict[str, Any], returned: dict[str, Any]) -> dict[str, Any]:
    """Return the listing of a tool taking the fields ``given`` and answering ``returned``."""
    return {
        "name": name,
        "inputSchema": {"type": "object", "properties": given, "required": list(given)},
        "outputSchema": {"type": "object", "properties": returned, "required": list(returned)},
    }


GRIP = {"type": "string", "pattern": "^g_"}
PLACED = {"type": "string", "pattern": "^p_"}
LISTING = [
    _tool("grasp", {"mug": {"type": "string"}}, {"grip": GRIP}),
    _tool("place", {"grip": GRIP}, {"placed": PLACED}),
]
#: Each call made, in order.
CALLS: list[str] = []


async def listed(_: Any, __: Any) -> types.ListToolsResult:
    """List the hand's tools."""
    return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in LISTING])


async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    """Answer a grasp, and a place once no run waits for it."""
    CALLS.append(params.name)
    await anyio.Path(sys.argv[1]).write_text(" ".join(CALLS), encoding="utf-8")
    if params.name == "place":
        # A run that waits with no limit ends too, and fails the test that gave it one.
        await anyio.sleep(30)
    value = {"grip": "g_1"}
    text = types.TextContent(type="text", text=json.dumps(value))
    return types.CallToolResult(content=[text], structured_content=value)


async def main() -> None:
    """Serve until the client closes stdin."""
    server = Server("hand", on_list_tools=listed, on_call_tool=called)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
