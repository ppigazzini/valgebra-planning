"""What each Fixed and Security entry of the changelog says, asked of the package's public names.

`tools/entries.py` asks these questions of a release in an environment of its own and
`tests/test_entries.py` asks them of the tree, so this module imports what both releases hold: a
name one of them lacks is imported inside the question. A fix adds its entry's probe here, and the
first fix after a release takes the place of that release's probes.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from mcp import Client, types
from mcp.client.session import ElicitationFnT
from mcp.server.lowlevel import Server

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import Events, proxy
from valgebra_planning.servers import declaring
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


def _proxied(
    listing: list[dict[str, Any]],
    called: Callable[[types.CallToolRequestParams], Awaitable[Any]],
    session: Callable[[Client], Awaitable[bool]],
    person: ElicitationFnT | None = None,
    **rules: Any,
) -> bool:
    """Return what ``session`` does of a client of a proxy, its server's calls made by ``called``.

    A question goes to ``person``, and ``rules`` are the proxy's.
    """
    asked: dict[str, Any] = {} if person is None else {"elicitation_callback": person}

    async def lists(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(one) for one in listing])

    async def calls(_: Any, params: types.CallToolRequestParams) -> Any:
        return await called(params)

    async def run() -> bool:
        robot: Server[Any] = Server("robot", on_list_tools=lists, on_call_tool=calls)
        settings: dict[str, Any] = {"validate_tool_results": False, "input_required_max_rounds": 2}
        up = Client(robot, middleware=[declaring], **settings, **asked)
        async with up as upstream:
            tools = {one["name"]: read_contract(one) for one in listing}
            front = proxy(upstream, (await upstream.list_tools()).tools, tools, **rules)
            async with Client(front, **asked) as client:
                return await session(client)

    return asyncio.run(run())


async def _made(client: Client, tool: str, **arguments: Any) -> bool:
    return not (await client.call_tool(tool, arguments)).is_error


def _walked_past_a_stop(rounds: int) -> bool:
    """Return whether a proxy makes a walk whose yes was asked in ``rounds`` before a stop."""
    yes, done = _record(answer={"const": "yes"}), _record(done={"const": True})
    spec = {"name": "a walk needs a yes", "initial": "unasked", "bad": ["refused"]}
    steps = [
        {"from": "unasked", "tool": "confirm", "result": yes, "to": "asked"},
        {"from": "unasked", "tool": "walk", "to": "refused"},
        {"from": "asked", "event": "stopped", "to": "unasked"},
    ]
    events, flags = Events(), dict[str, asyncio.Event]()

    async def called(params: types.CallToolRequestParams) -> Any:
        if params.name == "walk":
            return _answered({"done": True})
        flags["heard"].set()
        if rounds > 1 and params.request_state is None:
            return types.InputRequiredResult(request_state="a yes")
        await flags["stopped"].wait()
        return _answered({"answer": "yes"})

    async def session(client: Client) -> bool:
        flags.update(heard=asyncio.Event(), stopped=asyncio.Event())
        asking = asyncio.create_task(client.call_tool("confirm", {}))
        await flags["heard"].wait()
        for _ in range(20):
            await asyncio.sleep(0)
        events.report("stopped")
        flags["stopped"].set()
        await asking
        return await _made(client, "walk")

    listing = [_listed("confirm", yes), _listed("walk", done)]
    policy = read_policy(spec | {"transitions": steps})
    return _proxied(listing, called, session, policies=[policy], events=events)


def _grasped_past_a_walk(*, asks: bool) -> bool:
    """Return whether a proxy lets a grasp take a distance just measured.

    Where the measure ``asks`` a person, the robot walks before the answer.
    """
    far, done = _record(distance={"type": "number"}), _record(done={"const": True})
    form = _record(near={"const": "yes"})
    measure = _listed("measure", far) | {"annotations": {"readOnlyHint": True}}
    grasp = _listed("grasp", done, distance={"type": "number"})
    rule = {"name": "since the last move", "sources": ["measure"], "only": True, "fresh": True}
    flow = read_flow(rule | {"sink": {"tool": "grasp", "argument": "distance"}})
    fronts: list[Client] = []

    async def called(params: types.CallToolRequestParams) -> Any:
        if params.name != "measure":
            return _answered({"done": True})
        if asks and params.request_state is None:
            asked = types.ElicitRequestFormParams(message="Near?", requested_schema=form)
            request = types.ElicitRequest(params=asked)
            return types.InputRequiredResult(request_state="1.2", input_requests={"near": request})
        return _answered({"distance": 1.2})

    async def person(context: Any, params: Any) -> types.ElicitResult:  # noqa: ARG001
        await fronts[0].call_tool("walk", {})
        return types.ElicitResult(action="accept", content={"near": "yes"})

    async def session(client: Client) -> bool:
        fronts.append(client)
        assert await _made(client, "measure")
        return await _made(client, "grasp", distance=1.2)

    listing = [measure, _listed("walk", done), grasp]
    asking = {"forwards_elicitation": {"measure": {"form": form}}}
    return _proxied(listing, called, session, person, flows=[flow], **asking)


def _grasped_as_the_robot_walks(rounds: int) -> bool:
    """Return whether a proxy lets the robot grasp after a walk its server works on, and a stop.

    The server answers the walk with its state alone in each of ``rounds``, past those its client
    makes where there are more than 2.
    """
    done = _record(done={"const": True})
    steps = [
        {"from": "still", "tool": "walk", "to": "walking"},
        {"from": "walking", "tool": "stop", "to": "still"},
        {"from": "walking", "tool": "grasp", "to": "fell"},
    ]
    spec = {"name": "no grasp as it walks", "initial": "still", "bad": ["fell"]}
    left = iter(range(rounds))

    async def called(params: types.CallToolRequestParams) -> Any:
        if params.name == "walk" and next(left, None) is not None:
            return types.InputRequiredResult(request_state="walking")
        return _answered({"done": True})

    async def session(client: Client) -> bool:
        assert await _made(client, "walk") is (rounds <= 2)
        assert await _made(client, "stop")
        return await _made(client, "grasp")

    policy = read_policy(spec | {"transitions": steps})
    listing = [_listed(name, done) for name in ("walk", "stop", "grasp")]
    return _proxied(listing, called, session, policies=[policy], preempts=["stop"])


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
        entry="A value read in several rounds is as old as the first",
        question=lambda asks: _grasped_past_a_walk(asks=asks),
        case=True,
        then=True,
        now=False,
        control=False,
        alike=True,
    ),
    Probe(
        entry="A call its server works on may act until it is answered",
        question=_grasped_as_the_robot_walks,
        case=9,
        then=True,
        now=False,
        control=1,
        alike=True,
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
