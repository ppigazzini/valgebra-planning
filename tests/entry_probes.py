"""What each Fixed and Security entry of the changelog says, asked of the package's public names.

`tools/entries.py` asks these questions of a release in an environment of its own and
`tests/test_entries.py` asks them of the tree, so this module imports what both releases hold: a
name one of them lacks is imported inside the question. A fix adds its entry's probe here, and the
first fix after a release takes the place of that release's probes.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mcp import Client, types
from mcp.server.lowlevel import Server

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import Events, proxy
from valgebra_planning.verify import verify


@dataclass(frozen=True)
class Probe:
    """One question asked of two cases: one the two releases answer apart, and a control.

    Both releases answer the control alike, so a question that stops short of the code the entry
    is about, in one release or in both, shows there. An answer is a JSON value, and one that ends
    in an error is ``raises`` and the error's name.
    """

    #: The words the entry opens with.
    entry: str
    question: Callable[[Any], Any]
    case: Any
    #: What the entry says the last release answers, and what it says this one does.
    then: Any
    now: Any
    control: Any
    alike: Any
    #: Whether Windows can be asked: it sends a process no SIGINT.
    windows: bool = True


def _read_after(ruled: dict[str, Any]) -> str:
    """Return how a read after a loop is judged fresh, an act in it under a test of a result.

    The tool's result has a field that may be `busy`, and ``ruled`` stands beside its properties.
    """
    text, state = {"type": "string"}, {"enum": ["idle", "busy"]}

    def tool(name: str, takes: dict[str, Any], gives: dict[str, Any], *, acts: bool = False) -> Any:
        record = {"type": "object", "properties": takes, "required": [*takes]}
        hints = {"readOnlyHint": not acts}
        return {
            name: read_contract(
                {"name": name, "inputSchema": record, "outputSchema": gives, "annotations": hints}
            )
        }

    status = {"type": "object", "properties": {"state": state}, "required": ["state"]} | ruled
    found = {"type": "object", "properties": {"code": text}, "required": ["code"]}
    tools = {
        **tool("find", {}, found),
        **tool("status", {}, status),
        **tool("reset", {}, found, acts=True),
        **tool("use", {"code": text}, found),
    }
    task = read_task("use the code", {"doors": {"type": "array"}}, True, fresh={"use": ["code"]})
    source = (
        "f = find()\nfor door in doors:\n    s = status()\n    if s.state == 'busy':\n"
        "        r = reset()\nu = use(code=f.code)\nreturn u\n"
    )
    links = verify(read_program(source, task.held), tools, task).links
    [read] = [link for link in links if link.claim.startswith("use.code is read after")]
    return read.verdict


def _record(**fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": [*fields]}


def _listed(name: str, gives: dict[str, Any], **takes: Any) -> dict[str, Any]:
    return {"name": name, "inputSchema": _record(**takes), "outputSchema": gives}


def _answered(value: dict[str, Any]) -> types.CallToolResult:
    text = types.TextContent(text=json.dumps(value))
    return types.CallToolResult(content=[text], structured_content=value)


def _walked_past_a_stop(rounds: int) -> bool:
    """Return whether a proxy makes a walk whose yes was asked in ``rounds`` before a stop."""
    yes = _record(answer={"const": "yes"})
    listing = [_listed("confirm", yes), _listed("walk", _record(done={"const": True}))]
    spec = {"name": "a walk needs a yes", "initial": "unasked", "bad": ["refused"]}
    steps = [
        {"from": "unasked", "tool": "confirm", "result": yes, "to": "asked"},
        {"from": "unasked", "tool": "walk", "to": "refused"},
        {"from": "asked", "event": "stopped", "to": "unasked"},
    ]

    async def session() -> bool:
        events, heard, stopped = Events(), asyncio.Event(), asyncio.Event()

        async def lists(_: Any, __: Any) -> types.ListToolsResult:
            return types.ListToolsResult(tools=[types.Tool.model_validate(one) for one in listing])

        async def calls(_: Any, params: types.CallToolRequestParams) -> Any:
            if params.name == "walk":
                return _answered({"done": True})
            heard.set()
            if rounds > 1 and params.request_state is None:
                return types.InputRequiredResult(request_state="a yes")
            await stopped.wait()
            return _answered({"answer": "yes"})

        robot: Server[Any] = Server("robot", on_list_tools=lists, on_call_tool=calls)
        async with Client(robot, validate_tool_results=False) as upstream:
            front = proxy(
                upstream,
                (await upstream.list_tools()).tools,
                {one["name"]: read_contract(one) for one in listing},
                policies=[read_policy(spec | {"transitions": steps})],
                events=events,
            )
            async with Client(front) as client:
                asking = asyncio.create_task(client.call_tool("confirm", {}))
                await heard.wait()
                for _ in range(20):
                    await asyncio.sleep(0)
                events.report("stopped")
                stopped.set()
                await asking
                return not (await client.call_tool("walk", {})).is_error

    return asyncio.run(session())


PROBES: tuple[Probe, ...] = (
    Probe(
        entry="A yes given before a stop admits no act after it where the question takes more",
        question=_walked_past_a_stop,
        case=2,
        then=True,
        now=False,
        control=1,
        alike=False,
    ),
    Probe(
        entry="A loop's iteration ages what was read before it only where some result may take it",
        question=_read_after,
        case={"not": {"properties": {"state": {"const": "busy"}}}},
        then="refuted",
        now="proven",
        control={},
        alike="refuted",
    ),
)
