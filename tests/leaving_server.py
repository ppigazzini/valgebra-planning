"""Serve a robot over stdio, for what a command says and does as its session ends.

    python tests/leaving_server.py MADE [silent]

``walk`` never answers, ``stop`` does, and ``leave`` ends the process. The file ``MADE`` holds each
call begun and each walk canceled, a line each. ``silent``, it lists no tool to the one that asks.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

RECORD: dict[str, Any] = {"type": "object", "additionalProperties": False}
TOOLS = [
    types.Tool(
        name=name,
        input_schema=RECORD,
        output_schema=RECORD | {"properties": {"done": {"type": "boolean"}}, "required": ["done"]},
    )
    for name in ("walk", "stop", "leave")
]


def _said(line: str) -> None:
    """Add ``line`` to the file the test reads."""
    with Path(sys.argv[1]).open("a", encoding="utf-8") as made:
        made.write(f"{line}\n")


async def listed(_: Any, __: Any) -> types.ListToolsResult:
    """List the robot's tools, or nothing for ever."""
    if sys.argv[2:] == ["silent"]:
        await anyio.sleep_forever()
    return types.ListToolsResult(tools=TOOLS)


async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    """Stop, walk until canceled, or end the process."""
    _said(params.name)
    if params.name == "leave":
        os._exit(3)
    if params.name == "walk":
        try:
            await anyio.sleep_forever()
        finally:
            _said("walk canceled")
    return types.CallToolResult(content=[], structured_content={"done": True})


SERVER = Server("robot", on_list_tools=listed, on_call_tool=called)


async def main() -> None:
    """Serve until the client closes stdin."""
    async with stdio_server() as (read, write):
        await SERVER.run(read, write, SERVER.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
