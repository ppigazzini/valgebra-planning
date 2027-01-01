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
from itertools import count
from typing import Any

from mcp import Client, MCPError, types
from mcp.client import MCPMessage, SendNext
from mcp.client.session import ElicitationFnT
from mcp.server import MCPServer
from mcp.server.lowlevel import Server
from pydantic import RootModel

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.privilege import read_privileges, updates
from valgebra_planning.proxy import Events, GateMiddleware, proxy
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


def _shown(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the calls a privilege update is shown by, from the first conditions to the second."""
    old, new = (read_privileges({"walk": [[1, 0, each, 0]]}) for each in rules)
    return [*updates(old, new)[0].witness]


def _told(source: str) -> str:
    """Return why `critique` refuses a program of a library of one tool, ``find``."""
    task = read_task("find", {}, {})
    find = read_contract({"name": "find", "inputSchema": _record(), "outputSchema": _record()})
    try:
        critique(source, {"find": find}, task)
    except ValueError as refused:
        return str(refused)
    return "read"


def _contract_told(spec: dict[str, Any]) -> str:
    """Return why a tool's entry is refused."""
    try:
        read_contract(spec)
    except ValueError as refused:
        return str(refused)
    return "read"


def _record(**fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": [*fields]}


def _listed(
    name: str, gives: dict[str, Any], hints: dict[str, bool] | None = None, **takes: Any
) -> dict[str, Any]:
    listed = {"name": name, "inputSchema": _record(**takes), "outputSchema": gives}
    return listed | {"annotations": hints or {}}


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


def _read_past_a_question(
    tools: dict[str, dict[str, Any]], read: dict[str, Any], rule: dict[str, Any], *, asks: bool
) -> bool:
    """Return whether a proxy lets a call to the last of ``tools`` take what the first returned.

    The first reads 1, then 2, and so on. Where it ``asks`` a person it does so in its first call,
    and returns what it read with the answer. A call to the next of ``tools``, or to the first again
    where there is none, is answered before the person is. Each call takes ``read``.
    """
    (source, *between), sink = list(tools)[:-1], list(tools)[-1]
    form = _record(near={"const": "yes"})
    fronts, reads = list[Client](), count(1)

    async def called(params: types.CallToolRequestParams) -> Any:
        if params.name != source:
            return _answered({"done": True})
        if params.request_state is not None:
            return _answered({"at": int(params.request_state)})
        at = next(reads)
        if asks and at == 1:
            asked = types.ElicitRequestFormParams(message="Near?", requested_schema=form)
            request = types.ElicitRequest(params=asked)
            return types.InputRequiredResult(request_state="1", input_requests={"near": request})
        return _answered({"at": at})

    async def person(context: Any, params: Any) -> types.ElicitResult:  # noqa: ARG001
        await fronts[0].call_tool((between or [source])[0], read)
        return types.ElicitResult(action="accept", content={"near": "yes"})

    async def session(client: Client) -> bool:
        fronts.append(client)
        assert await _made(client, source, **read)
        return await _made(client, sink, at=1, **read)

    sunk = {"sink": {"tool": sink, "argument": "at"}, "sources": [source], "only": True}
    asking = {"forwards_elicitation": {source: {"form": form}}}
    flow = read_flow({"name": "the latest reading"} | sunk | rule)
    listing = [_listed(name, **each) for name, each in tools.items()]
    return _proxied(listing, called, session, person, flows=[flow], **asking)


NUMBER, DONE = {"type": "number"}, _record(done={"const": True})


def _grasped_past_a_walk(*, asks: bool) -> bool:
    """Return whether a grasp takes a distance measured, the robot having walked as it ``asks``."""
    tools = {
        "measure": {"gives": _record(at=NUMBER), "hints": {"readOnlyHint": True}},
        "walk": {"gives": DONE},
        "grasp": {"gives": DONE, "at": NUMBER},
    }
    return _read_past_a_question(tools, {}, {"fresh": True}, asks=asks)


def _sent_past_a_second_reading(*, asks: bool) -> bool:
    """Return whether a notice takes a contact read, and read again and changed as it ``asks``."""
    parcel = {"parcel": {"type": "string"}}
    tools = {
        "look": {"gives": _record(at=NUMBER), "hints": {"readOnlyHint": True}, **parcel},
        "notify": {"gives": DONE, "at": NUMBER, **parcel},
    }
    return _read_past_a_question(tools, {"parcel": "p1"}, {"key": "parcel"}, asks=asks)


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


def _refused(source: str, tools: list[dict[str, Any]], **rules: Any) -> str:
    """Return the class of the error `critique` ends in, or ``read`` where it reads the program."""
    task = read_task("t", {}, {})
    try:
        critique(source, {one["name"]: read_contract(one) for one in tools}, task, **rules)
    except (ValueError, RecursionError) as error:
        return type(error).__name__
    return "read"


def _calls_a_policy_reads(calls: int) -> str:
    yes = _record(answer={"const": "yes"})
    steps = [{"from": "unasked", "tool": "confirm", "result": yes, "to": "asked"}]
    spec = {"name": "a yes is heard", "initial": "unasked", "bad": [], "transitions": steps}
    asks = _listed("confirm", _record(answer={"enum": ["yes", "no"]}))
    source = "".join(f"c{n} = confirm()\n" for n in range(calls)) + "return c1\n"
    return _refused(source, [asks], policies=[read_policy(spec)])


def _field_returned(depth: int) -> str:
    return _refused(
        f"c1 = look()\nreturn c1{'.a' * depth}\n", [_listed("look", {"type": "object"})]
    )


def _privileges_read(rule: list[Any]) -> str:
    """Return the class of the error a privilege policy of one ``rule`` ends in, or ``read``."""
    try:
        read_privileges({"move": [rule]})
    except (LookupError, ValueError) as error:
        return type(error).__name__
    return "read"


def _called_first(depth: int) -> str:
    """Return the tool a robot calls first, asked to grasp a cup or else to say why not."""
    cup = {"type": "string", "pattern": "^cup_[0-9]$"}
    text = {"type": "string"}
    tools = [
        _listed("ask", _record(answer={"enum": ["yes", "no"]}), object_id=cup),
        _listed("grasp", _record(status={"enum": ["held", "missed"]}), object_id=cup),
        _listed("say", _record(spoken={"enum": ["spoken"]}), text=text),
    ]
    yes = {"properties": {"answer": {"const": "yes"}}, "required": ["answer"]}
    asked = {
        "name": "a grasp needs a yes",
        "per": "object_id",
        "initial": "unasked",
        "bad": ["unallowed"],
        "transitions": [
            {"from": "unasked", "tool": "ask", "result": yes, "to": "allowed"},
            {"from": "unasked", "tool": "grasp", "to": "unallowed"},
        ],
    }
    task = read_task(
        "t", {"cup": cup, "sorry": text}, {"enum": ["held"]}, fallbacks=[{"enum": ["spoken"]}]
    )
    contracts = {tool["name"]: read_contract(tool) for tool in tools}
    found = plan(contracts, task, depth=depth, policies=[read_policy(asked)])
    return found.program.calls[0].tool if found.program else "none"


def _hand_seen(text: str) -> bool:
    """Return whether a proxy answers a hand its server writes as the JSON ``text``, or as a null.

    A server of no SDK writes a null, which the mcp SDK's own leaves out of what it writes.
    """
    listing = [_listed("held", {"type": ["object", "null"]})]
    told: list[str] = []

    async def writes(message: MCPMessage[Any], call_next: SendNext) -> dict[str, Any]:
        if message.method != "tools/call":
            return await call_next(message)
        return {"resultType": "complete", "content": [], "structuredContent": json.loads(text)}

    async def asked() -> bool:
        contracts = {one["name"]: read_contract(one) for one in listing}
        served = [types.Tool.model_validate(one) for one in listing]
        robot = Client(Server("robot"), middleware=[writes], validate_tool_results=False)
        async with robot as upstream:
            front = proxy(upstream, served, contracts, record=lambda one: told.append(one.outcome))
            async with Client(front, validate_tool_results=False) as client:
                await client.call_tool("held", {})
        return told == ["answered"]

    return asyncio.run(asked())


def _older_reads(gives: dict[str, Any]) -> bool:
    """Return whether a client of MCP 2025-11-25 lists a proxy's tools, one giving ``gives``."""
    listing = [_listed("look", gives), _listed("stop", _record())]
    contracts = {one["name"]: read_contract(one) for one in listing}
    served = [types.Tool.model_validate(one) for one in listing]

    async def asked() -> bool:
        async with Client(Server("robot")) as upstream:
            older = Client(proxy(upstream, served, contracts), mode="legacy")
            async with older as client:
                try:
                    return len((await client.list_tools()).tools) == len(listing)
                except MCPError:
                    return False

    return asyncio.run(asked())


class _Seen(RootModel[dict[str, str] | None]):
    """What a robot sees: each thing by its name, or nothing."""


def _gated(ends: str, *, mode: Any = "legacy") -> bool:
    """Return whether a gate in an SDK server passes a result that leads a policy to a bad state."""
    spec: dict[str, Any] = {"name": "no mug", "initial": "start", "bad": ["seen"]}
    seen = {"properties": {"cup": {"const": "mug"}}, "required": ["cup"]}
    step = {"from": "start", "tool": "look", "result": seen, "to": "seen"}

    def look() -> _Seen:
        return _Seen({"cup": ends})

    def server(*middleware: Any) -> MCPServer:
        held = MCPServer("robot", middleware=middleware)
        held.add_tool(look)
        return held

    async def asked() -> bool:
        async with Client(server(), mode="2026-07-28") as client:
            entry = (await client.list_tools()).tools[0]
        contracts = {"look": read_contract(entry.model_dump(by_alias=True, exclude_none=True))}
        rules = [read_policy({**spec, "transitions": [step]})]
        async with Client(server(GateMiddleware(contracts, policies=rules)), mode=mode) as client:
            return await _made(client, "look")

    return asyncio.run(asked())


def _text_of(value: object) -> str:
    """Return the text a proxy answers a result of ``value`` with."""
    listing = [_listed("look", {"type": ["object", "string", "null"]})]
    texts: list[str] = []

    async def called(_: types.CallToolRequestParams) -> Any:
        return types.CallToolResult(content=[], structured_content=value)

    async def session(client: Client) -> bool:
        answer = await client.call_tool("look", {})
        texts.extend(block.text for block in answer.content if isinstance(block, types.TextContent))
        return True

    _proxied(listing, called, session)
    return texts[0]


def _refused_to(offers: set[str]) -> bool:
    """Return whether a refusal tells a caller offered ``offers`` to call ``approve``."""
    listing = [_listed("approve", _record()), _listed("open", _record())]
    spec = {"name": "a door waits for a yes", "initial": "start", "bad": ["forced"]}
    steps = [
        {"from": "start", "tool": "approve", "to": "approved"},
        {"from": "start", "tool": "open", "to": "forced"},
    ]
    said: list[str] = []

    async def called(_: types.CallToolRequestParams) -> Any:
        return _answered({})

    async def session(client: Client) -> bool:
        answer = await client.call_tool("open", {})
        said.extend(block.text for block in answer.content if isinstance(block, types.TextContent))
        return "approve leads to" in said[0]

    policy = read_policy({**spec, "transitions": steps})
    rules: dict[str, Any] = {"policies": [policy], "offers": lambda _: offers}
    return _proxied(listing, called, session, **rules)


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
        entry="A flow rule with `key` admits what both of two readings out at once returned",
        question=lambda asks: _sent_past_a_second_reading(asks=asks),
        case=True,
        then=True,
        now=False,
        control=False,
        alike=True,
    ),
    Probe(
        entry="A program of more calls that a policy reads than one walk holds is refused",
        question=_calls_a_policy_reads,
        case=330,
        then="RecursionError",
        now="ProgramError",
        control=20,
        alike="read",
    ),
    Probe(
        entry="A program reads a value at most 24 fields below a variable",
        question=_field_returned,
        case=27,
        then="read",
        now="ProgramError",
        control=24,
        alike="read",
    ),
    Probe(
        entry="A malformed rule of a privilege policy is refused in one line that names its tool",
        question=_privileges_read,
        case=[1, 0],
        then="IndexError",
        now="ValueError",
        control=[1, 0, {}],
        alike="read",
    ),
    Probe(
        entry="A plan makes a call that some paths of both branches of a test read after that test",
        question=_called_first,
        case=6,
        then="say",
        now="ask",
        control=5,
        alike="ask",
    ),
    Probe(
        entry="A client of an MCP revision before 2026-07-28 reads the tools of a proxy",
        question=_older_reads,
        case={"type": "array"},
        then=False,
        now=True,
        control={"type": "object"},
        alike=True,
    ),
    Probe(
        entry="`GateMiddleware` in an `MCPServer` reads such a tool's result for a client of an",
        question=_gated,
        case="glass",
        then=False,
        now=True,
        control="mug",
        alike=False,
    ),
    Probe(
        entry="A null that a tool's output schema admits is answered as `null`",
        question=_hand_seen,
        case="null",
        then=False,
        now=True,
        control="{}",
        alike=True,
    ),
    Probe(
        entry="The text of a proxy's answer holds each letter as itself, `è` and not",
        question=_text_of,
        case={"said": "è"},
        then='{"said": "\\u00e8"}',
        now='{"said": "è"}',
        control={"said": "e"},
        alike='{"said": "e"}',
    ),
    Probe(
        entry="A refusal names no tool its caller is not offered, in a policy's ways on",
        question=_refused_to,
        case={"open"},
        then=True,
        now=False,
        control={"open", "approve"},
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
    Probe(
        entry="`privileges` shows a call for each argument a new policy widens",
        question=_shown,
        case=[
            {"speed": {"maximum": 0.5}, "place": {"enum": ["hall"]}},
            {"speed": {"maximum": 0.6}, "place": {"enum": ["hall"]}},
        ],
        then=[],
        now=[{"speed": 0.6}],
        control=[{"speed": {"maximum": 0.5}}, {"speed": {"maximum": 0.4}}],
        alike=[],
    ),
    Probe(
        entry="A schema refused in a library names where it stands",
        question=_contract_told,
        case={"name": "go", "inputSchema": {"type": "object"}, "outputSchema": {"type": "nubmer"}},
        then="keyword 'type' holds 'nubmer', as no schema may",
        now="tool 'go', outputSchema: keyword 'type' holds 'nubmer', as no schema may",
        control={"name": "go"},
        alike="tool 'go' has no inputSchema",
    ),
    Probe(
        entry="A program refused for `and` or `or`, for a `break`, for a stated type or for a name",
        question=_told,
        case="c1 = find()\nprint(c1)\nreturn c1\n",
        then="line 2: a call's result is bound to a name: `c2 = print(...)`",
        now=(
            "line 2: print is no tool, and a program calls the library's tools alone: leave it out"
        ),
        control="c1 = find()\nfind()\nreturn c1\n",
        alike="line 2: a call's result is bound to a name: `c2 = find(...)`",
    ),
    Probe(
        entry="`critique` and `repair` read a program past the byte order mark an editor writes",
        question=_told,
        case="\ufeffc1 = find()\nreturn c1\n",
        then="line 1: invalid non-printable character U+FEFF",
        now="read",
        control="c1 = find()\nreturn c1\n",
        alike="read",
    ),
)
