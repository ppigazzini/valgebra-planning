"""Serve a robot over stdio that asks a person before it walks, for the command line's tests.

    python tests/asking_server.py

``confirm`` asks a yes or a no by a form, and only of a client whose call declares it takes one,
as MCP 2026-07-28 has a server do; it answers a call declaring none with error -32021. ``walk``
answers that the robot arrived.
"""

from __future__ import annotations

from typing import Any

import anyio
from mcp import MCPError, types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

YES: dict[str, Any] = {
    "type": "object",
    "properties": {"yes": {"type": "boolean"}},
    "required": ["yes"],
}


def _listing(name: str, field: str) -> dict[str, Any]:
    answer = {"type": "object", "properties": {field: {"type": "boolean"}}, "required": [field]}
    return {"name": name, "inputSchema": {"type": "object"}, "outputSchema": answer}


LISTING = [_listing("confirm", "yes"), _listing("walk", "arrived")]


async def listed(_: Any, __: Any) -> types.ListToolsResult:
    """List the two tools."""
    return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in LISTING])


async def called(
    context: Any, params: types.CallToolRequestParams
) -> types.CallToolResult | types.InputRequiredResult:
    """Answer one call."""
    if params.name == "walk":
        return types.CallToolResult(content=[], structured_content={"arrived": True})
    answer = (params.input_responses or {}).get("may it walk")
    if isinstance(answer, types.ElicitResult):
        said = answer.action == "accept" and (answer.content or {}).get("yes") is True
        return types.CallToolResult(content=[], structured_content={"yes": said})
    stated = context.session.client_capabilities
    if stated is None or stated.elicitation is None:
        needed = {"requiredCapabilities": {"elicitation": {"form": {}}}}
        raise MCPError(types.MISSING_REQUIRED_CLIENT_CAPABILITY, "no person to ask", needed)
    asked = types.ElicitRequestFormParams(message="May the robot walk?", requested_schema=YES)
    return types.InputRequiredResult(
        input_requests={"may it walk": types.ElicitRequest(params=asked)}
    )


async def main() -> None:
    """Serve until the client closes stdin."""
    server = Server("robot", on_list_tools=listed, on_call_tool=called)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
