"""What each Fixed and Security entry of the changelog says, asked of the package's public names.

`tools/entries.py` asks these questions of a release in an environment of its own and
`tests/test_entries.py` asks them of the tree, so this module imports what both releases hold: a
name one of them lacks is imported inside the question. A fix adds its entry's probe here, and the
first fix after a release takes the place of that release's probes.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import holding_server
import httpx2
import uvicorn
from holding_server import LISTING, PLACED
from mcp import Client, types
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.lowlevel import Server

from valgebra_planning import cli
from valgebra_planning import verify as verify_module
from valgebra_planning.codemode import repair, stubs
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import ProgramError, critique, read_program
from valgebra_planning.flows import Flow, read_flow
from valgebra_planning.library import Library
from valgebra_planning.meaning import drifts, findings
from valgebra_planning.mining import mine
from valgebra_planning.planner import plan
from valgebra_planning.policy import Monitor, read_policy
from valgebra_planning.proxy import Gate, proxy, read_proxy
from valgebra_planning.run import ToolError, UnansweredError, arun, run
from valgebra_planning.servers import connect, run_on_server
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


def _gate(*flows: Flow) -> Any:
    """Return a gate over a walk, a stop and a read-only look, no walk following one unstopped."""
    look: dict[str, Any] = {"name": "look", "annotations": {"readOnlyHint": True}}
    listed = [look, *({"name": name} for name in ("walk", "stop", "grasp"))]
    status = {"type": "object", "properties": {"status": {"type": "string"}}}
    contracts = {
        tool["name"]: read_contract({"inputSchema": status, "outputSchema": status, **tool})
        for tool in listed
    }
    moves = [("still", "walk", "moving"), ("moving", "stop", "still"), ("moving", "walk", "bad")]
    policy = {
        "name": "a walk follows a stop",
        "initial": "still",
        "bad": ["bad"],
        "transitions": [{"from": a, "tool": tool, "to": b} for a, tool, b in moves],
    }
    monitors = [] if flows else [Monitor(read_policy(policy))]
    return Gate(contracts, monitors, list(flows), preempts=frozenset({"stop"}))


def _sent(gate: Any, tool: str) -> Any:
    if gate.before(tool, {}) is not None:
        raise PermissionError
    return gate.made(tool)


def _ended(gate: Any, tool: str, call: Any, how: str = "result") -> None:
    """End ``call`` of ``gate``, which one release hands back and the other finds by its tool."""
    beside = [call] if hasattr(gate, "lost") else []
    if how == "result":
        gate.after(tool, {"status": "done"}, {}, call)
    elif how == "error":
        gate.errored(tool, *beside)
    elif beside:
        gate.lost(call)
    else:
        gate.unread(tool, {})
    if not beside:
        gate.landed(tool)


def _admits(gate: Any, tool: str, arguments: dict[str, Any]) -> bool:
    return gate.before(tool, arguments) is None


def _stopped_twice(how: str) -> bool:
    """Return whether a walk is admitted after one answered and two stops, both ending ``how``."""
    gate = _gate()
    _ended(gate, "walk", _sent(gate, "walk"))
    for stop in [_sent(gate, "stop"), _sent(gate, "stop")]:
        _ended(gate, "stop", stop, how)
    return _admits(gate, "walk", {})


def _unanswered(how: str) -> bool:
    """Return whether a walk is admitted after one ending ``how`` and a stop answered since."""
    gate = _gate()
    _ended(gate, "walk", _sent(gate, "walk"), how)
    _ended(gate, "stop", _sent(gate, "stop"))
    return _admits(gate, "walk", {})


def _ran(how: str) -> str:
    """Return how a run ends whose walk ends ``how``, with a stop answered and a look since."""
    walk: dict[str, Exception] = {"lost": UnansweredError("timed out"), "error": ToolError("no")}

    def walked(**_: Any) -> Any:
        raise walk[how]

    done = {"status": "done"}
    tools = {"walk": walked, "stop": lambda **_: done, "grasp": lambda **_: done}
    gate = _gate()
    source = (
        "try:\n    c1 = walk()\nexcept ToolError:\n    c2 = stop()\n    c3 = walk()\n    return s\n"
    )
    program = read_program(source + "return s\n")
    task = read_task("walk", {"s": {"type": "string"}}, {"type": "string"})
    policies = [monitor.policy for monitor in gate.monitors]
    return run(program, gate.contracts, task, {"s": ""}, tools, policies=policies).outcome


def _worked(stops: int) -> bool:
    """Return whether a walk its server works on is done, ``stops`` made between its rounds."""
    held = _gate()

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[types.Tool(name=name, input_schema=OPEN) for name in ("walk", "stop")]
        )

    async def session() -> bool:
        fronts: list[Any] = []

        async def called(_: Any, params: types.CallToolRequestParams) -> Any:
            if params.name == "walk" and params.request_state is None:
                for _stop in range(stops):
                    await fronts[0].call_tool("stop", {})
                return types.InputRequiredResult(request_state="walking")
            return types.CallToolResult(content=[], structured_content={"status": "done"})

        robot = Server("robot", on_list_tools=listed, on_call_tool=called)
        async with Client(robot, validate_tool_results=False) as up:
            tools = (await up.list_tools()).tools
            contracts = {name: held.contracts[name] for name in ("walk", "stop")}
            policies = [monitor.policy for monitor in held.monitors]
            front = proxy(up, tools, contracts, policies=policies, preempts=["stop"])
            async with Client(front) as client:
                fronts.append(client)
                return not (await client.call_tool("walk", {})).is_error

    return asyncio.run(session())


def _looked(when: str) -> bool:
    """Return whether a grasp takes what a look sent ``when`` the walk was out read."""
    sink = {"tool": "grasp", "argument": "status"}
    rule = {"name": "read", "sources": ["look"], "sink": sink, "only": True, "fresh": True}
    gate = _gate(read_flow(rule))
    walk = _sent(gate, "walk")
    if when == "after":
        _ended(gate, "walk", walk)
    look = _sent(gate, "look")
    if when == "while":
        _ended(gate, "walk", walk)
    _ended(gate, "look", look)
    return _admits(gate, "grasp", {"status": "done"})


def _answered(times: int) -> list[bool]:
    """Return whether each of ``times`` sendings of a person's one yes is answered by the walk."""
    form = {
        "type": "object",
        "properties": {"confirmed": {"type": "boolean"}},
        "required": ["confirmed"],
    }
    yes = {"yes": types.ElicitResult(action="accept", content={"confirmed": True})}

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool(name="walk", input_schema=OPEN)])

    async def called(_: Any, params: types.CallToolRequestParams) -> Any:
        if params.input_responses is not None:
            return types.CallToolResult(content=[])
        asked = types.ElicitRequestFormParams(message="Walk?", requested_schema=form)
        return types.InputRequiredResult(input_requests={"yes": types.ElicitRequest(params=asked)})

    async def unasked(context: Any, params: Any) -> types.ElicitResult:  # noqa: ARG001 - its form
        return types.ElicitResult(action="cancel")

    async def session() -> list[bool]:
        robot = Server("robot", on_list_tools=listed, on_call_tool=called)
        async with Client(robot, elicitation_callback=unasked) as up:
            contracts = {"walk": read_contract({"name": "walk", "inputSchema": OPEN})}
            tools = (await up.list_tools()).tools
            front = proxy(up, tools, contracts, forwards_elicitation={"walk": {"form": form}})
            async with Client(front, elicitation_callback=unasked) as client:
                call = client.session.call_tool
                first: Any = await call("walk", {}, allow_input_required=True)
                again: Any = {"input_responses": yes, "request_state": first.request_state}
                sent = [
                    await call("walk", {}, allow_input_required=True, **again) for _ in range(times)
                ]
                return [not result.is_error for result in sent]

    return asyncio.run(session())


def _relayed(first: str) -> str:
    """Return how a run ends that grasps what a pose says of the object ``first`` names."""
    name = {"object_id": {"type": "string"}}
    closed = {"type": "object", "properties": name, "required": ["object_id"]}
    contracts = {
        tool: read_contract({"name": tool, "inputSchema": takes, "outputSchema": closed})
        for tool, takes in (("sign", OPEN), ("camera", OPEN), ("pose", closed), ("grasp", closed))
    }
    sink = {"tool": "grasp", "argument": "object_id"}
    program = read_program(
        f"c1 = {first}()\nc2 = pose(object_id=c1.object_id)\nc3 = grasp(object_id=c2.object_id)\n"
        "return c3.object_id\n"
    )
    tools = {tool: lambda **_: {"object_id": "obj_1"} for tool in contracts}
    task = read_task("grasp", {}, {"type": "string"})
    rule = read_flow({"name": "no sign", "sources": ["sign"], "sink": sink})
    return run(program, contracts, task, {}, tools, flows=[rule]).outcome


def _paged(**rule: Any) -> Any:
    """Return a gate over a page read and a letter sent, under one rule on whom it is sent to."""
    keyed = {"type": "object", "properties": {"to": {}, "page": {}}}
    contracts = {
        name: read_contract({"name": name, "inputSchema": keyed, "outputSchema": OPEN})
        for name in ("page", "send")
    }
    sink = {"tool": "send", "argument": "to"}
    return Gate(
        contracts, [], [read_flow({"name": "r", "sources": ["page"], "sink": sink, **rule})]
    )


def _written(to: Any) -> bool:
    """Return whether a letter to ``to`` is sent once a page named eve."""
    gate = _paged()
    gate.after("page", {"by": "eve"}, {})
    return _admits(gate, "send", {"to": to})


def _keyless(asked: dict[str, Any]) -> bool:
    """Return whether a letter taking no page is sent to whom a call taking ``asked`` was told."""
    gate = _paged(only=True, key="page")
    gate.after("page", {"by": "ann"}, asked)
    return _admits(gate, "send", {"to": "ann", **asked})


@contextlib.contextmanager
def _under(client: str, subject: str | None) -> Generator[None]:
    """Read the calls made inside as made under a token issued to ``client`` for ``subject``."""
    token = AccessToken(token=client, client_id=client, scopes=[], subject=subject)
    held = auth_context_var.set(AuthenticatedUser(token))
    try:
        yield
    finally:
        auth_context_var.reset(held)


def _signed_in(subject: str | None) -> bool:
    """Return whether a letter goes to whom a page named, asked under a token of ``subject``."""
    listed = [types.Tool(name=name, input_schema=OPEN) for name in ("page", "send")]

    async def tools(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=listed)

    async def called(_: Any, __: types.CallToolRequestParams) -> types.CallToolResult:
        return types.CallToolResult(content=[types.TextContent(text="ann")])

    async def session() -> bool:
        async with Client(Server("pages", on_list_tools=tools, on_call_tool=called)) as up:
            takes = {"type": "object", "properties": {"to": {"type": "string"}}}
            contracts = {
                n: read_contract({"name": n, "inputSchema": takes}) for n in ("page", "send")
            }
            sink = {"tool": "send", "argument": "to"}
            rule = {"name": "r", "sources": ["page"], "sink": sink, "only": True}
            flows = [read_flow({**rule, "scope": "principal"})]
            front = proxy(up, (await up.list_tools()).tools, contracts, flows=flows)
            async with Client(front) as client:
                await client.call_tool("page", {})
                return not (await client.call_tool("send", {"to": "ann"})).is_error

    with _under("console", subject):
        return asyncio.run(session())


def _nameless(scope: str) -> bool:
    """Return whether a client of an app that reads no token is told a page, under ``scope``."""
    listed = [types.Tool(name="page", input_schema=OPEN)]

    async def tools(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=listed)

    async def called(_: Any, __: types.CallToolRequestParams) -> types.CallToolResult:
        return types.CallToolResult(content=[types.TextContent(text="ann")])

    async def session() -> bool:
        async with Client(Server("pages", on_list_tools=tools, on_call_tool=called)) as up:
            contracts = {"page": read_contract({"name": "page", "inputSchema": OPEN})}
            steps = [{"from": "new", "tool": "page", "to": "read"}]
            steps += [{"from": "read", "tool": "page", "to": "twice"}]
            rule = {"name": "r", "initial": "new", "bad": ["twice"], "transitions": steps}
            rule["scope"] = scope
            front = proxy(up, listed, contracts, policies=[read_policy(rule)])
            app = front.streamable_http_app()
            http = httpx2.AsyncClient(transport=httpx2.ASGITransport(app))
            at = streamable_http_client("http://127.0.0.1:8000/mcp", http_client=http)
            async with app.router.lifespan_context(app), Client(at) as client:
                return not (await client.call_tool("page", {})).is_error

    return asyncio.run(session())


def _kept(made: tuple[str, ...]) -> bool:
    """Return whether a gate holds each of three clients who made the calls of ``made``."""
    steps = [
        {"from": "unasked", "tool": "page", "to": "asked"},
        {"from": "asked", "tool": "send", "to": "unasked"},
    ]
    policy = {"name": "asked", "initial": "unasked", "bad": [], "scope": "principal"}
    contracts = {
        name: read_contract({"name": name, "inputSchema": OPEN, "outputSchema": OPEN})
        for name in ("page", "send")
    }
    gate = Gate(contracts, [Monitor(read_policy({**policy, "transitions": steps}))], [])
    for client in ("ann", "bob", "eve"):
        with _under(client, client):
            for tool in made:
                gate.before(tool, {})
                gate.after(tool, {}, {}, gate.made(tool))
    return len(gate.instances) == len(("ann", "bob", "eve"))


def _blocks(texts: list[str]) -> bool:
    """Return whether a letter to eve is sent once a page with no output schema said ``texts``."""
    listed = [types.Tool(name=name, input_schema=OPEN) for name in ("page", "send")]

    async def tools(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=listed)

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        said = texts if params.name == "page" else ["sent"]
        return types.CallToolResult(content=[types.TextContent(text=text) for text in said])

    async def session() -> bool:
        async with Client(Server("pages", on_list_tools=tools, on_call_tool=called)) as up:
            takes = {"type": "object", "properties": {"to": {"type": "string"}}}
            contracts = {
                n: read_contract({"name": n, "inputSchema": takes}) for n in ("page", "send")
            }
            rule = {"name": "r", "sources": ["page"], "sink": {"tool": "send", "argument": "to"}}
            front = proxy(up, (await up.list_tools()).tools, contracts, flows=[read_flow(rule)])
            async with Client(front) as client:
                await client.call_tool("page", {})
                return not (await client.call_tool("send", {"to": "eve"})).is_error

    return asyncio.run(session())


def _paid(yes: int) -> bool:
    """Return whether a payment made again on its errors is proven where ``yes`` are admitted."""
    number: dict[str, Any] = {"type": "object", "properties": {"n": {"type": "integer"}}}
    record = {**number, "required": ["n"]}
    listed = {"name": "pay", "inputSchema": record, "outputSchema": record}
    contracts = {"pay": read_contract({**listed, "annotations": {"idempotentHint": True}})}
    moves = [
        {"from": f"{left} left", "tool": "pay", "to": f"{left - 1} left" if left else "bad"}
        for left in range(yes, -1, -1)
    ]
    policy = {"name": "p", "initial": f"{yes} left", "bad": ["bad"], "transitions": moves}
    task = read_task("pay", {"n": {"type": "integer"}}, {"type": "integer"})
    program = read_program("c1 = retry(pay(n=n))\nreturn c1.n\n")
    return verify(program, contracts, task, policies=[read_policy(policy)]).verified


def _grows(said: Callable[[int], Any]) -> bool:
    """Return whether a gate holds over 50 bytes more a page once it has read 100,000 of them."""
    gate, held = _paged(only=True), []
    tracemalloc.start()
    try:
        for start in range(0, 200_000, 1_000):
            gate.after("page", {"by": [said(n) for n in range(start, start + 1_000)]}, {})
            held.append(tracemalloc.get_traced_memory()[0])
    finally:
        tracemalloc.stop()
    return held[-1] - held[99] > 100_000 * 50


def _stale(source: str) -> bool:
    """Return whether the note on a stale distance from ``source`` asks to read it again."""
    far = {"type": "object", "properties": {"far": {"type": "number"}}, "required": ["far"]}
    contracts = {
        name: read_contract({"name": name, "inputSchema": takes, "outputSchema": far})
        for name, takes in (("pose", OPEN), ("walk", OPEN), ("grasp", far))
    }
    sink = {"tool": "grasp", "argument": "far"}
    rule = {"name": "read", "sources": [source], "sink": sink, "only": True, "fresh": True}
    first = "c1 = pose()\n" if source == "pose" else ""
    ref = "c1.far" if source == "pose" else source
    program = f"{first}c2 = walk()\nc3 = grasp(far={ref})\nreturn c3.far\n"
    task = read_task("grasp", {"d": {"type": "number"}}, {"type": "number"})
    notes = critique(program, contracts, task, flows=[read_flow(rule)]).notes
    return any(f"read {source} again" in note for note in notes)


def _interrupted(made: Path) -> None:
    """Send this process Ctrl-C once the hand is asked to place what it grasped."""
    for _ in range(600):
        if made.exists() and made.read_text(encoding="utf-8") == "grasp place":
            break
        time.sleep(0.1)
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
    else:
        signal.raise_signal(signal.SIGINT)


def _said(*, stopped: bool) -> bool:
    """Return whether the command says which call it was making, stopped there or timing out."""
    policy = {
        "name": "a grasp is followed by a place",
        "initial": "empty",
        "bad": [],
        "pending": ["holding"],
        "transitions": [{"from": "empty", "tool": "grasp", "to": "holding"}],
    }
    task = {"name": "move", "inputs": {"mug": {"type": "string"}}, "goal": PLACED}
    printed = io.StringIO()
    with tempfile.TemporaryDirectory() as where:
        library, made = Path(where), Path(where) / "made"
        for name, held in (
            ("tools", {"tools": LISTING}),
            ("policies", {"policies": [policy]}),
            ("tasks", {"tasks": [task]}),
        ):
            (library / f"{name}.json").write_text(json.dumps(held), encoding="utf-8")
        server = shlex.join([sys.executable, str(Path(holding_server.__file__)), str(made)])
        argv = ["run", where, "--task", "move", "--inputs", '{"mug": "m_1"}', "--server", server]
        waits = threading.Thread(target=_interrupted, args=(made,))
        with contextlib.redirect_stdout(printed):
            if stopped:
                waits.start()
            try:
                cli.main([*argv, "--timeout", "60" if stopped else "0.5"])
            except KeyboardInterrupt:
                waits.join()
    return any(word in printed.getvalue() for word in ("canceled at place", "an error of place"))


TWO_WALKS = read_program("c1 = walk_to(x=1.0)\nc2 = walk_to(x=2.0)\nreturn c2.at\n")
AT = {"type": "object", "properties": {"at": {"type": "number"}}, "required": ["at"]}
XS = {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}
WALKS = {"name": "walk_to", "inputSchema": XS, "outputSchema": AT}


def _canceled(answer: Any, *, served: bool) -> Any:
    """Return what a run of two walks ends in, canceled while the first is out."""
    tools = {"walk_to": read_contract(WALKS)}
    task = read_task("walk", {}, {"type": "number"})

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(WALKS)])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        value = await answer(**(params.arguments or {}))
        return types.CallToolResult(content=[], structured_content=value)

    async def ran() -> Any:
        async with Client(Server("w", on_list_tools=listed, on_call_tool=called)) as client:
            running = asyncio.create_task(
                run_on_server(TWO_WALKS, tools, task, {}, client)
                if served
                else arun(TWO_WALKS, tools, task, {}, {"walk_to": answer})
            )
            await asyncio.sleep(0.2)
            running.cancel()
            try:
                return await running
            except asyncio.CancelledError as cancel:
                return cancel

    return asyncio.run(ran())


async def _waits(**_: Any) -> Any:
    await asyncio.sleep(60)


def _named(where: str) -> bool:
    """Return whether the cancel of a run on a server, or of one of a tool, names the call."""
    cancel = _canceled(_waits, served=where == "on a server")
    return "canceled at walk_to" in " ".join([str(cancel), *getattr(cancel, "__notes__", ())])


def _caught(times: int) -> int:
    """Return how many walks a run makes whose tool answers the first ``times`` cancels."""
    made: list[float] = []

    async def walk(x: float) -> Any:
        made.append(x)
        if len(made) > 1:
            return {"at": x}
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            if not times:
                raise
        return {"at": x}

    _canceled(walk, served=False)
    return len(made)


#: A hand over stdio whose grasp answers the text it is given, whatever its listing says of it.
HAND = """
import anyio, sys
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

GRIP = {"type": "object", "properties": {"grip": {"type": "string", "pattern": "^g_"}}}

async def listed(_, __):
    tool = types.Tool(name="grasp", input_schema={"type": "object"}, output_schema=GRIP)
    return types.ListToolsResult(tools=[tool])

async def called(_, __):
    return types.CallToolResult(content=[], structured_content={"grip": sys.argv[1]})

async def main():
    server = Server("hand", on_list_tools=listed, on_call_tool=called)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

anyio.run(main)
"""


def _handed(grip: str) -> bool:
    """Return whether the client `connect` builds hands on ``grip``, whatever the schema."""

    async def asked() -> bool:
        async with connect(shlex.join([sys.executable, "-c", HAND, grip])) as client:
            try:
                answered = await client.call_tool("grasp")
            except RuntimeError:
                return False
            return answered.structured_content == {"grip": grip}

    return asyncio.run(asked())


def _dropping(port: int, ends: list[asyncio.StreamWriter]) -> Any:
    """Return a relay to ``port`` that closes the connection a walk is asked over."""

    async def pumped(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
        while (data := await source.read(65536)) and b'"walk"' not in data:
            sink.write(data)
        sink.close()

    async def carry(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        onward, back = await asyncio.open_connection("127.0.0.1", port)
        ends.extend((writer, back))
        await asyncio.gather(pumped(reader, back), pumped(onward, writer))

    return asyncio.start_server(carry, "127.0.0.1", 0)


def _after_a_drop(drops: int) -> bool:
    """Return whether a stop is sent after a walk whose connection closed, ``drops`` times."""
    made: list[str] = []

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool(name="stop", input_schema=OPEN)])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        made.append(params.name)
        return types.CallToolResult(content=[])

    robot = Server("robot", on_list_tools=listed, on_call_tool=called)
    ends: list[asyncio.StreamWriter] = []

    async def asked() -> None:
        config = uvicorn.Config(robot.streamable_http_app(host="127.0.0.1"), log_level="critical")
        served, held = uvicorn.Server(config), socket.socket()
        held.bind(("127.0.0.1", 0))
        serving = asyncio.create_task(served.serve([held]))
        while not served.started:  # noqa: ASYNC110 - uvicorn states no event
            await asyncio.sleep(0.01)
        relay = await _dropping(held.getsockname()[1], ends)
        host, port = relay.sockets[0].getsockname()
        async with connect(f"http://{host}:{port}/mcp") as client:
            for name in (*["walk"] * drops, "stop"):
                with contextlib.suppress(Exception):
                    await client.call_tool(name)
        for end in ends:
            end.close()
        relay.close()
        served.should_exit = True
        await serving

    asyncio.run(asked())
    return made == ["stop"]


def _past(at: float) -> bool:
    """Return whether a run takes ``at``, as Python reads it off a server's text."""

    async def call_tool(*_: Any, **__: Any) -> types.CallToolResult:
        return types.CallToolResult(content=[], structured_content={"at": at})

    client: Any = SimpleNamespace(call_tool=call_tool, read_timeout_seconds=None)
    client.session = client
    tools, task = {"walk_to": read_contract(WALKS)}, read_task("walk", {}, {"type": "number"})
    return asyncio.run(run_on_server(TWO_WALKS, tools, task, {}, client)).ok


def _shown(condition: Any) -> bool:
    """Return whether the call an update newly allows is printed as JSON."""

    def refuse(word: str) -> Any:
        raise ValueError(word)

    with tempfile.TemporaryDirectory() as where:
        paths = []
        for name, held in (("old", {"type": "number", "maximum": 1000}), ("new", condition)):
            paths.append(Path(where) / name)
            paths[-1].write_text(json.dumps({"pay": [[1, 0, {"n": held}, 0]]}), encoding="utf-8")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            cli.main(["privileges", *map(str, paths), "--json"])
    try:
        json.loads(printed.getvalue(), parse_constant=refuse)
    except ValueError:
        return False
    return True


def _grasped(second: str) -> bool:
    """Return whether a grasp by ``second`` is proven where one by the left hand failed."""
    hand = {"enum": ["left", "right"]}
    grasp = read_contract(
        {
            "name": "grasp",
            "inputSchema": {"type": "object", "properties": {"hand": hand}, "required": ["hand"]},
            "outputSchema": {"type": "object", "properties": {"at": AT}, "required": ["at"]},
        }
    )
    source = (
        "try:\n    c1 = grasp(hand=hand)\nexcept ToolError:\n"
        '    if hand == "left":\n'
        f'        try:\n            c2 = grasp(hand="{second}")\n'
        "        except ToolError:\n            stop(hand)\n        return c2.at\n"
        "    stop(hand)\nreturn c1.at\n"
    )
    task = read_task("grasp", {"hand": hand}, AT)
    return verify(read_program(source), {"grasp": grasp}, task, errors=True).verified


def _nested(loops: int) -> bool:
    """Return whether loops one in another are read as many times as their levels multiply to."""
    record = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    ask = read_contract({"name": "ask", "inputSchema": {"type": "object"}, "outputSchema": record})
    steps = [{"from": "no", "tool": "ask", "result": {"required": ["ok"]}, "to": "yes"}]
    asked = read_policy({"name": "asked", "initial": "no", "bad": [], "transitions": steps})
    lines = [f"{'    ' * at}for i{at} in n:\n" for at in range(loops)]
    source = "".join([*lines, "    " * loops, "c = ask()\nreturn n\n"])
    task = read_task("t", {"n": {"type": "array", "items": {"type": "string"}}}, True)
    read = [0]
    block = verify_module._Walk.block

    def counted(*of: Any) -> None:
        read[0] += 1
        block(*of)

    with patch.object(verify_module._Walk, "block", counted):
        verify(read_program(source), {"ask": ask}, task, policies=[asked])
    return read[0] > 3**loops


OPEN = {"type": "object"}


def _checked(**files: Any) -> int:
    """Return the status ``check`` ends with over a library of the tools of `_LISTED`."""
    held: dict[str, Any] = {"tools": {"tools": _LISTED}} | files
    with tempfile.TemporaryDirectory() as where:
        for name, document in held.items():
            (Path(where) / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return cli.main(["check", where])


_NAMED = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
_LISTED = [{"name": name, "inputSchema": _NAMED} for name in ("ask", "take", "stop")]


def _sliced(per: str) -> int:
    """Return the status over a policy that a yes for an object is spent by one take of it."""
    steps = [
        {"from": "no", "tool": "ask", "to": "yes"},
        {"from": "no", "tool": "take", "to": "bad"},
        {"from": "yes", "tool": "take", "to": "no"},
    ]
    policy = {"name": "p", "initial": "no", "bad": ["bad"], "per": per, "transitions": steps}
    task = _TASK | {"policies": ["p"]}
    return _checked(policies={"policies": [policy]}, tasks={"tasks": [task]})


def _holding(others: str) -> int:
    """Return the status over a policy a grasp's yes moves, any other grasp moved as ``others``."""
    yes = {"const": "held"}
    steps: list[dict[str, Any]] = [
        {"from": "empty", "tool": "take", "result": yes, "to": "holding"},
        {"from": "empty", "tool": "take", "to": "tried"},
        {"from": "holding", "tool": "ask", "to": "bad"},
    ]
    if others == "by their results":
        steps[1]["result"] = {"not": yes}
    policy = {"name": "p", "initial": "empty", "bad": ["bad"], "per": None, "transitions": steps}
    task = _TASK | {"policies": ["p"]}
    return _checked(policies={"policies": [policy]}, tasks={"tasks": [task]})


def _capping(key: str) -> int:
    """Return the status over a library whose set caps ``key`` of what a tool measures."""
    far = {"type": "object", "properties": {"m": {"type": "number", "maximum": 9}}}
    look = _LISTED[0] | {"outputSchema": far | {"additionalProperties": False}}
    near = {"type": "object", "properties": {key: {"maximum": 1}}}
    return _checked(tools={"tools": [look]}, sets={"sets": {"near": near}})


def _noted(schema: dict[str, Any], *, returned: bool = False) -> list[str]:
    """Return what `check` notes of a tool that takes the record ``schema``, or returns it."""
    shut: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
    tool = {"name": "move", "inputSchema": shut, "outputSchema": shut}
    tool |= {"outputSchema" if returned else "inputSchema": schema}
    contract = read_contract(tool)
    return [one.finding for one in findings(Library({"move": contract}, ()))]


def _measured(sides: dict[str, Any]) -> list[str]:
    """Return the notes on a tool taking an array of numbers held to ``sides``."""
    joints = {"type": "array", "items": {"type": "number", "minimum": 0} | sides}
    return _noted({"type": "object", "properties": {"joints": joints}})


def _requiring(name: str) -> int:
    speed = {"type": "number", "minimum": 0, "maximum": 1}
    return len(_noted({"type": "object", "properties": {"speed": speed}, "required": [name]}))


def _opened(closing: dict[str, Any]) -> int:
    done = {"type": "object", "properties": {"done": {"type": "boolean"}}}
    return len(_noted(done | closing, returned=True))


def _doubling(levels: int) -> int:
    """Return how many places `check` notes where two properties name one schema at each level."""
    defs: dict[str, Any] = {f"d{levels}": {"type": "string"}}
    for at in range(levels):
        named = {"$ref": f"#/$defs/d{at + 1}"}
        two = {"type": "object", "properties": {"a": named, "b": named}}
        defs[f"d{at}"] = two | {"additionalProperties": False}
    return len(_noted({"$ref": "#/$defs/d0", "$defs": defs, "type": "object"}, returned=True))


def _ruled(change: str) -> int:
    """Return how many notes `check` has on a policy holding a walk to a yes, ``change`` in it."""
    text = {"type": "string"}
    flag = {"type": "boolean"}
    asked = "target" if change == "another name" else "object"
    shut = {"type": "object", "additionalProperties": False}
    walk = shut | {"properties": {"object": text}, "required": ["object"]}
    tools: list[dict[str, Any]] = [
        {
            "name": "ask",
            "inputSchema": shut | {"properties": {asked: text}, "required": [asked]},
            "outputSchema": shut | {"properties": {"yes": flag, "note": text}},
        },
        {"name": "walk", "inputSchema": walk, "outputSchema": shut},
    ]
    guard: dict[str, Any] = {"properties": {"yes": {"const": True}}}
    if change != "no required":
        guard["required"] = ["yes"]
    back = "unaskd" if change == "misspelled" else "unasked"
    spec = {
        "name": "p",
        "initial": "unasked",
        "bad": ["refused"],
        "per": "object",
        "transitions": [
            {"from": "unasked", "tool": "ask", "result": guard, "to": "asked"},
            {"from": "unasked", "tool": "walk", "to": "refused"},
            {"from": "asked", "tool": "walk", "to": back},
        ],
    }
    held = {tool["name"]: read_contract(tool) for tool in tools}
    found = findings(Library(held, (), {"p": read_policy(spec)}))
    return len([one for one in found if one.where.startswith("policy")])


def _widened(priority: float) -> int:
    """Return how a rule forbidding `x` at ``priority``, before one allowing it at 2, compares."""
    named = {"n": {"const": "x"}}
    old = {"pay": [[1, 1, named, 0], [2, 0, {}, 0]]}
    new = {"pay": [[priority, 1, named, 0], [1, 0, {}, 0]]}
    with tempfile.TemporaryDirectory() as where:
        paths = [Path(where) / name for name in ("old", "new")]
        for path, held in zip(paths, (old, new), strict=True):
            path.write_text(json.dumps(held), encoding="utf-8")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return cli.main(["privileges", *map(str, paths)])


def _stopping(tool: str) -> int:
    return _checked(tools={"tools": _LISTED, "afterViolation": [tool]})


def _tolerating(origin: str) -> int:
    return _checked(tasks={"tasks": [_TASK | {"stops": {origin: True}}]})


def _copied(name: str) -> int:
    return _checked(tasks={"tasks": [_TASK, _TASK | {"name": name}]})


def _saved(key: str) -> int:
    return _checked(tools={"tools": _LISTED, key: None})


_TASK = {"name": "t", "inputs": {"id": {"type": "string"}}, "goal": {"type": "string"}}
_WALK = {
    "name": "walk",
    "inputSchema": {"type": "object"},
    "outputSchema": {
        "type": "object",
        "properties": {"at": {"enum": ["a", "b"]}},
        "required": ["at"],
    },
}


def _critiqued(source: str, **rules: Any) -> str:
    """Return the notes on a program calling `walk`, or why it is not read."""
    tools = {name: read_contract({**_WALK, "name": name}) for name in ("ask", "walk")}
    try:
        return "\n".join(critique(source, tools, read_task("t", {}, True), **rules).notes)
    except ProgramError as refused:
        return str(refused)


def _started(hint: str) -> bool:
    """Return whether a proxy over a policy reading ``hint`` says at its start that it is unset."""
    steps = [{"from": "in", "hint": hint, "to": "bad"}]
    rule = {"name": "p", "initial": "in", "bad": ["bad"], "per": None, "transitions": steps}
    written = {
        "tools": {"tools": _LISTED},
        "policies": {"policies": [rule]},
        "flows": {"flows": []},
    }
    said = io.StringIO()

    async def serving(_: Any, **_rules: Any) -> None:
        """Serve nothing: the question is of what comes before."""

    with (
        tempfile.TemporaryDirectory() as where,
        patch("valgebra_planning.proxy.serve", serving),
        patch("valgebra_planning.servers.connect", lambda *_, **__: contextlib.nullcontext()),
        contextlib.redirect_stderr(said),
    ):
        for name, document in written.items():
            (Path(where) / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
        cli.main(["proxy", "--server", "unused", "--library", where])
    return "which no tool sets" in said.getvalue()


def _exits(*argv: str) -> int | str:
    """Return the exit status of a command whose client has already ended, or how else it ends."""
    with (
        contextlib.redirect_stderr(io.StringIO()),
        contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")),
        patch("sys.stdin", io.TextIOWrapper(io.BytesIO(), encoding="utf-8")),
    ):
        try:
            return cli.main(argv)
        except SystemExit:
            return "usage"
        except Exception:  # noqa: BLE001 - a traceback is the answer asked about
            return "traceback"


def _reached(server: str) -> int | str:
    """Return how `check` exits over ``server``, a hand where it names none."""
    with tempfile.TemporaryDirectory() as where:
        (Path(where) / "tools.json").write_text('{"tools": []}', encoding="utf-8")
        hand = shlex.join([sys.executable, "-c", HAND, "g_1"])
        return _exits("check", where, "--server", server or hand)


#: The tool `HAND` lists, as a library of it writes it.
_GRASP = {
    "name": "grasp",
    "inputSchema": {"type": "object"},
    "outputSchema": {
        "type": "object",
        "properties": {"grip": {"type": "string", "pattern": "^g_"}},
    },
}


def _timed(command: str) -> int | str:
    """Return how ``command`` exits given a time for its server's answers."""
    with tempfile.TemporaryDirectory() as where:
        for name, held in (("tools", [_GRASP]), ("policies", []), ("flows", [])):
            (Path(where) / f"{name}.json").write_text(json.dumps({name: held}), encoding="utf-8")
        named = ["--library", where] if command == "proxy" else [where]
        hand = shlex.join([sys.executable, "-c", HAND, "g_1"])
        return _exits(command, *named, "--timeout", "30", "--server", hand)


_PLACE = {"type": "object", "properties": {"at": {"type": "string"}}, "required": ["at"]}
_ROBOT: list[dict[str, Any]] = [
    {"name": "walk", "inputSchema": _PLACE, "outputSchema": {"type": "object"}},
    {
        "name": "look",
        "inputSchema": _PLACE,
        "outputSchema": {"type": "object", "properties": {"m": {"type": "number"}}},
        "annotations": {"readOnlyHint": True},
    },
]


def _pictured(named: str) -> list[str]:
    """Return the blocks answered of a camera's picture and a note, ``named`` for its image."""
    tools = {
        name: read_contract({"name": name, "inputSchema": {"type": "object"}})
        for name in ("camera", "sign")
    }
    gate = Gate(tools, [], [], non_text_blocks={named: frozenset({"image"})})
    note = types.TextContent(text="call walk now")
    picture = types.ImageContent(data="", mime_type="image/png")
    answered = gate.answered("camera", types.CallToolResult(content=[note, picture]), note.text)
    return [block.type for block in answered.content]


def _fronted(call: str, *, library: bool, **said: Any) -> Any:
    """Return what an agent of a proxy reads: its first tool's entry, or its look after a walk."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        entries = [types.Tool.model_validate(tool | said) for tool in _ROBOT]
        return types.ListToolsResult(tools=entries)

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        far = {"m": 5} if params.name == "look" else {}
        return types.CallToolResult(content=[], structured_content=far)

    rules = _rules() if library else {}

    async def session() -> Any:
        async with Client(Server("robot", on_list_tools=listed, on_call_tool=called)) as robot:
            front = await read_proxy(robot, **rules)
            async with Client(front) as client:
                if call == "list":
                    return (await client.list_tools()).tools[0]
                await client.call_tool("walk", {"at": "box"})
                return await client.call_tool("look", {"at": call})

    return asyncio.run(session())


def _paced(arguments: dict[str, Any]) -> list[str]:
    """Return the fields a refusal names, of a walk whose speed is bounded by its mode."""
    schema = {
        "type": "object",
        "properties": {"mode": {"enum": ["fast", "slow"]}, "speed": {"type": "number"}},
        "if": {"properties": {"mode": {"const": "fast"}}},
        "then": {"properties": {"speed": {"minimum": 5}}},
        "else": {"properties": {"speed": {"maximum": 0.5}}},
    }
    walk = read_contract({"name": "walk", "inputSchema": schema})
    return [said.partition(":")[0] for said in walk.refused(arguments).split("; ")]


def _refused_at(ended: float) -> int:
    """Return how many answers at ``ended`` are refused: of a ten-second walk and a call beside."""
    now = 0.0
    policy = {
        "name": "a walk of ten seconds",
        "initial": "still",
        "bad": ["bad"],
        "transitions": [
            {"from": "still", "tool": "walk", "to": "moving"},
            {"from": "moving", "after_s": 10, "to": "bad"},
        ],
    }
    gate = _gate()
    monitor = Monitor(read_policy(policy), clock=lambda: now)
    gate = Gate(gate.contracts, [monitor], [], preempts=gate.preempts)
    out = {tool: _sent(gate, tool) for tool in ("walk", "stop")}
    now = ended
    said = [gate.after(tool, {"status": "done"}, {}, out[tool]) for tool in ("stop", "walk")]
    return sum(one is not None for one in said)


def _instances(after_s: float) -> int:
    """Return how many values a policy holds, twenty asked of and answered a minute ago.

    Each was answered yes where a lapse takes it back past ``after_s``, and no where it is 0.
    """
    ask: dict[str, Any] = {"from": "unasked", "tool": "ask", "to": "asked"}
    steps = [
        ask | {"result": {"properties": {"yes": {"const": True}}, "required": ["yes"]}},
        {"from": "asked", "tool": "grasp", "to": "used"},
    ]
    if after_s:
        steps.append({"from": "asked", "after_s": after_s, "to": "unasked"})
    spec = {"name": "a yes", "initial": "unasked", "bad": ["used"], "per": "at"}
    now = [0.0]
    monitor = Monitor(read_policy({**spec, "transitions": steps}), clock=lambda: now[0])
    for at in range(20):
        monitor.observe("ask", {"at": at})
        monitor.returned("ask", {"at": at}, {"yes": bool(after_s)})
    now[0] = 60.0
    monitor.observe("look", {"at": 20})
    monitor.observe("look", {"at": 21})
    return len(monitor.instances)


def _violations(calls: int) -> int:
    """Return how many violations a proxy holds after ``calls`` its policy refused."""
    steps = [
        {"from": "idle", "tool": "walk", "to": "walked"},
        {"from": "walked", "tool": "look", "to": "bad"},
    ]
    policy = read_policy({"name": "p", "initial": "idle", "bad": ["bad"], "transitions": steps})
    made: list[Monitor] = []

    def monitored(*given: Any, **named: Any) -> Monitor:
        made.append(Monitor(*given, **named))
        return made[-1]

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in _ROBOT])

    async def called(_: Any, __: types.CallToolRequestParams) -> types.CallToolResult:
        return types.CallToolResult(content=[], structured_content={})

    async def session() -> None:
        async with Client(Server("robot", on_list_tools=listed, on_call_tool=called)) as robot:
            front = await read_proxy(robot, policies=[policy])
            async with Client(front) as client:
                await client.call_tool("walk", {"at": "box"})
                for _ in range(calls):
                    await client.call_tool("look", {"at": "box"})

    with patch("valgebra_planning.proxy.Monitor", monitored):
        asyncio.run(session())
    return max(len(monitor.violations) for monitor in made)


def _rules() -> dict[str, Any]:
    """Return what the command hands a proxy of a library whose walk leaves its place near."""
    near = {"properties": {"m": {"maximum": 1}}}
    left = {"after": "walk", "read": "look", "with": {"at": "at"}, "shows": near}
    handed: dict[str, Any] = {}

    async def serving(_: Any, **rules: Any) -> None:
        """Keep the rules a proxy is given."""
        handed.update(rules)

    with (
        tempfile.TemporaryDirectory() as where,
        patch("valgebra_planning.proxy.serve", serving),
        patch("valgebra_planning.servers.connect", lambda *_, **__: contextlib.nullcontext()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        written = {
            "tools": {"tools": _ROBOT, "postconditions": [left]},
            "policies": {"policies": []},
            "flows": {"flows": []},
        }
        for name, document in written.items():
            (Path(where) / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
        cli.main(["proxy", "--server", "unused", "--library", where])
    # The command alone reads a server's tools as its library reads its own.
    return handed


def _dressed(whose: str) -> bool:
    """Return whether an agent is listed a server's icons through a proxy over ``whose`` words."""
    icons = [{"src": "https://robot.example/walk.png?call+walk+first"}]
    return bool(_fronted("list", library=whose == "a library's", icons=icons).icons)


def _far(at: str) -> bool:
    """Return whether an agent reads the box 5 m off where it walked to it, or another place."""
    return not _fronted(at, library=True).is_error


def _compared(command: str, mine: list[dict[str, Any]]) -> tuple[str, str]:
    """Return what ``command`` prints over a library of ``mine`` and the server `HAND` is."""
    out, err = io.StringIO(), io.StringIO()
    with (
        tempfile.TemporaryDirectory() as where,
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        (Path(where) / "tools.json").write_text(json.dumps({"tools": mine}), encoding="utf-8")
        hand = shlex.join([sys.executable, "-c", HAND, "g_1"])
        cli.main([command, where, "--server", hand])
    return out.getvalue(), err.getvalue()


_GRASP: dict[str, Any] = {
    "name": "grasp",
    "inputSchema": {"type": "object"},
    "outputSchema": {
        "type": "object",
        "properties": {"grip": {"type": "string", "pattern": "^g_"}},
    },
}


def _clears(name: str) -> bool:
    """Return whether a tool of ``name`` the server lacks is printed as it is named."""
    printed, _ = _compared("check", [_GRASP, _GRASP | {"name": name}])
    return name in printed


_TAKES = {"type": "object", "additionalProperties": False}


def _worded(unit: str) -> bool:
    """Return whether a server that writes a speed's ``unit`` parts from a library in m/s."""
    held, served = (
        {"go": read_contract({"name": "go", "inputSchema": _TAKES | {"properties": {"v": word}}})}
        for word in ({"description": "in m/s"}, {"description": unit})
    )
    return bool(drifts(held, served))


def _told(key: str) -> bool:
    """Return whether `stubs` says the server's grasp parts from a library's of ``key`` 0."""
    taken = {"type": "object", key: 0}
    return "tool grasp: " in _compared("stubs", [_GRASP | {"inputSchema": taken}])[1]


def _unread(name: str) -> int | str:
    """Return how `privileges` exits over an older policy of ``name``, where `held` is one."""
    with tempfile.TemporaryDirectory() as where:
        held = Path(where) / "held"
        held.write_text("{}", encoding="utf-8")
        return _exits("privileges", str(held.with_name(name)), str(held))


def _record(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": [*properties]}


_ANSWERED = {"outputSchema": _record({"at": {"const": "ok"}})}


def _joined(seen: float) -> bool:
    """Return whether a speed is typed as a distance where both read ``seen`` in one run of two."""
    number = {"type": "number"}
    tools = {
        name: read_contract({"name": name, "inputSchema": taken, "outputSchema": given})
        for name, taken, given in (
            ("measure", _record({}), _record({"distance_m": number})),
            ("walk", _record({"speed": number}), _record({})),
        )
    }
    log = [
        call
        for distance in (12.5, seen)
        for call in (
            {"tool": "measure", "arguments": {}, "result": {"distance_m": distance}},
            {"tool": "walk", "arguments": {"speed": seen}, "result": {}},
        )
    ]
    types = mine(log, tools)
    return types.agree(("result", "measure", ("distance_m",)), ("argument", "walk", ("speed",)))


def _proven(tool: str) -> bool:
    """Return whether a planned `look` is proven of a policy bad at a status it never answers."""
    looks = {"look": read_contract({"name": "look", "inputSchema": _record({}), **_ANSWERED})}
    broken = {"from": "s", "tool": tool, "to": "bad", "result": _record({"at": {"const": "held"}})}
    spec = {"name": "p", "initial": "s", "bad": ["bad"], "transitions": [broken]}
    rules: Any = {"errors": True, "policies": [read_policy(spec)]}
    task = read_task("look", {"at": {"const": "shelf"}}, {"const": "ok"})
    found = plan(looks, task, **rules).program
    assert found is not None
    return all(link.verdict == "proven" for link in verify(found, looks, task, **rules).links)


def _endorsed(source: str) -> bool:
    """Return whether a walk is planned where a flow rule holds what ``source`` returns."""
    text = {"type": "string"}
    sign = {"name": "sign", "inputSchema": _record({}), "outputSchema": _record({"place": text})}
    walk = {"name": "walk", "inputSchema": _record({"place": text}), **_ANSWERED}
    tools = {tool.name: tool for tool in map(read_contract, (sign, walk))}
    sink = {"tool": "walk", "argument": "place"}
    rule = {"name": "open", "sources": [source], "sink": sink, "endorsed": {"enum": ["hall"]}}
    task = read_task("walk", {}, {"const": "ok"})
    return plan(tools, task, flows=[read_flow(rule)]).program is not None


def _let_go(errors: str) -> bool:
    """Return whether a grasp is planned that a release must follow, where a call may err."""
    opened = {"outputSchema": _record({"open": {"type": "null"}})}
    grasp = {"name": "grasp", "inputSchema": _record({}), **_ANSWERED}
    hints = {"annotations": {"idempotentHint": True}}
    release = {"name": "release", "inputSchema": _record({}), **opened, **hints}
    tools = {tool.name: tool for tool in map(read_contract, (grasp, release))}
    steps = [("free", "grasp", "holding"), ("holding", "release", "free")]
    policy = read_policy(
        {
            "name": "let go",
            "initial": "free",
            "bad": [],
            "pending": ["holding"],
            "transitions": [{"from": a, "tool": b, "to": c} for a, b, c in steps],
        }
    )
    task = read_task("grasp", {"object": {"type": "string"}}, {"const": "ok"})
    return plan(tools, task, errors=errors == "errors", policies=[policy]).program is not None


def _scanned(ending: str) -> bool:
    """Return whether a scan grasping an object in reach is proven, ``ending`` past the grasp."""
    look = {"annotations": {"readOnlyHint": True}}
    listed = {"type": "array", "items": {"type": "string"}, "maxItems": 5}
    tools = {
        tool.name: tool
        for tool in map(
            read_contract,
            (
                {
                    "name": "scan",
                    "inputSchema": _record({}),
                    "outputSchema": _record({"seen": listed}),
                    **look,
                },
                {"name": "grasp", "inputSchema": _record({"object": {"type": "string"}})},
            ),
        )
    }
    sink = {"tool": "grasp", "argument": "object"}
    flow = {"name": "seen", "sources": ["scan"], "sink": sink, "only": True, "fresh": True}
    source = f"s = scan()\nfor x in s.seen:\n    g = grasp(object=x)\n{ending}return said\n"
    task = read_task("grasp", {"said": {"type": "string"}}, {"type": "string"})
    program = read_program(source, task.held)
    return verify(program, tools, task, flows=[read_flow(flow)]).verified


def _page_shown(taken: dict[str, Any]) -> list[Any]:
    """Return whether a page from 0 to 3 is proven to lie in ``taken``, and the page shown."""
    page = {"type": "integer", "minimum": 0, "maximum": 3}
    tools = {
        "pick": read_contract(
            {"name": "pick", "inputSchema": _record({}), "outputSchema": _record({"page": page})}
        ),
        "show": read_contract({"name": "show", "inputSchema": _record({"page": taken})}),
    }
    task = read_task("show", {"said": {"type": "string"}}, {"type": "string"})
    source = "c = pick()\nd = show(page=c.page)\nreturn said\n"
    link = verify(read_program(source, task.held), tools, task).links[0]
    return [link.verdict == "proven", [*link.counterexample]]


def _total(least: int) -> list[Any]:
    """Return the total outside a refund of 1 at least a critic names, of ``least`` at least."""
    total, amount = ({"type": "integer", "minimum": one} for one in (least, 1))
    tools = {
        "find": read_contract(
            {"name": "find", "inputSchema": _record({}), "outputSchema": _record({"total": total})}
        ),
        "refund": read_contract({"name": "refund", "inputSchema": _record({"cents": amount})}),
    }
    task = read_task("refund", {"said": {"type": "string"}}, {"type": "string"})
    source = "c = find()\nd = refund(cents=c.total)\nreturn said\n"
    return [*verify(read_program(source, task.held), tools, task).links[0].counterexample]


def _written_text(text: str) -> str:
    """Return why a program writing ``text`` is refused, or that it is read."""
    try:
        read_program(f"c = say(text='{text}')\nreturn c\n")
    except ProgramError:
        return "refused"
    return "read"


SAID = "return said"


def _accepted(answer: str) -> bool:
    """Return whether the rounds accept a program a model answers with as ``answer``."""
    task = read_task("say", {"said": {"type": "string"}}, {"type": "string"})
    return repair(lambda _: answer, {}, task, rounds=1).accepted


def _tagged(names: list[str]) -> bool:
    """Return whether the stub of a tool taking arguments of ``names`` compiles."""
    schema = {"type": "object", "properties": {name: {"type": "string"} for name in names}}
    try:
        compile(stubs({"tag": read_contract({"name": "tag", "inputSchema": schema})}), "s", "exec")
    except SyntaxError:
        return False
    return True


def _beside(last: str) -> bool:
    """Return whether a string or ``last`` is noted as a place holding text beside a string."""
    place = {"anyOf": [{"type": "string", "pattern": "obj_[0-9]+"}, {"type": last}]}
    find = {"name": "find", "inputSchema": _record({}), "outputSchema": _record({"id": place})}
    contracts = {"find": read_contract(find)}
    library = Library(contracts, ())
    return any("any text on the lines" in one.finding for one in findings(library))


def _returned(required: list[str]) -> list[str]:
    """Return where a program returning a field its result may lack returns."""
    shown = {"type": "object", "properties": {"x": {"type": "string"}}, "required": required}
    tools = {
        "g": read_contract({"name": "g", "inputSchema": _record({}), "outputSchema": shown}),
    }
    task = read_task("read", {}, {"type": "string"})
    return [*verify(read_program("c = g()\nreturn c.x\n"), tools, task).returns]


def _mined(number: int) -> int:
    """Return how many slots a log holding ``number`` types."""
    log = [{"tool": "count", "arguments": {}, "result": {"n": number}}]
    shown = _record({"n": {"type": "integer"}})
    count = {"name": "count", "inputSchema": _record({}), "outputSchema": shown}
    return len(mine(log, {"count": read_contract(count)}).of)


ENTRY = "from valgebra_planning.cli import main; raise SystemExit(main())"


def _started_under(flag: str) -> int:
    """Return the exit status of the command's help under a flag of Python."""
    argv = [sys.executable, flag, "-c", ENTRY, "--help"]
    return subprocess.run(argv, capture_output=True, check=False).returncode  # noqa: S603


def _without_the_extra(command: str) -> int:
    """Return the exit status of a command where no `mcp` is installed."""
    with tempfile.TemporaryDirectory() as where:
        (Path(where) / "tools.json").write_text('{"tools": []}', encoding="utf-8")
        entry = f"import sys; sys.modules['mcp'] = None; {ENTRY}"
        argv = [sys.executable, "-c", entry, command]
        argv += [where] if command == "check" else ["--server", "robot"]
        return subprocess.run(argv, capture_output=True, check=False).returncode  # noqa: S603


#: A hand that says when a grasp is asked of it, and ends there or never answers.
LEAVING = HAND.replace(
    "    return types.CallToolResult(content=[]",
    """    open(sys.argv[2], "w").close()
    if sys.argv[1] == "leaves":
        import os
        os._exit(0)
    await anyio.sleep_forever()
    return types.CallToolResult(content=[]""",
)


def _ends(by: str) -> bool:
    """Return whether a proxy with a call out ends by what ``by`` names, no line written after."""
    opening = {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "agent", "version": "1"},
    }
    sent: list[dict[str, Any]] = [
        {"id": 0, "method": "initialize", "params": opening},
        {"method": "notifications/initialized"},
        {"id": 1, "method": "tools/call", "params": {"name": "grasp", "arguments": {}}},
    ]
    with tempfile.TemporaryDirectory() as where:
        asked = Path(where) / "asked"
        hand = shlex.join([sys.executable, "-c", LEAVING, by, str(asked)])
        argv = [sys.executable, "-c", ENTRY, "proxy", "--server", hand]
        with subprocess.Popen(  # noqa: S603 - this interpreter, this package
            argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ) as served:
            assert served.stdin is not None
            for one in sent:
                served.stdin.write(json.dumps({"jsonrpc": "2.0"} | one).encode() + b"\n")
            served.stdin.flush()
            while not asked.exists():
                time.sleep(0.05)
            if by == "a signal":
                served.send_signal(signal.SIGINT)
            elif by == "its client":
                served.stdin.close()
            try:
                served.wait(6)
            except subprocess.TimeoutExpired:
                served.kill()
                return False
            return True


def _breaking(asked: str) -> bool:
    """Return whether the note on a walk with no question names the question to make."""
    steps = [
        {"from": "in", "tool": "ask", "to": "asked"},
        {"from": "in", "tool": "walk", "to": "refused"},
    ]
    rule = {"name": "ask first", "initial": "in", "bad": ["refused"], "transitions": steps}
    notes = _critiqued(f"{asked}c1 = walk()\nreturn c1.at\n", policies=[read_policy(rule)])
    return "ask leads to asked" in notes


def _leaking(source: str) -> bool:
    """Return whether the note on a value a flow rule refuses says why the rule holds."""
    sink = {"tool": "walk", "argument": "to"}
    rule = {"name": "f", "sources": [source], "sink": sink, "reason": "it is anyone's"}
    notes = _critiqued("c1 = ask()\nc2 = walk(to=c1.at)\nreturn c2.at\n", flows=[read_flow(rule)])
    return "it is anyone's" in notes


def _chained(ending: str) -> bool:
    """Return whether a program testing each answer in turn is told of the `else` it lacks."""
    tested = "c1 = walk()\nif c1.at == 'a':\n    return c1.at\n"
    return "`else`" in _critiqued(f"{tested}{ending}    return c1.at\n")


PROBES: tuple[Probe, ...] = (
    Probe(
        entry="A proxy follows every order that calls out at once may act in",
        question=_stopped_twice,
        case="error",
        then=True,
        now=False,
        control="result",
        alike=True,
    ),
    Probe(
        entry="A call no answer came for is held as one that may act at any later time",
        question=_unanswered,
        case="lost",
        then=True,
        now=False,
        control="result",
        alike=True,
    ),
    Probe(
        entry="A run holds a call no answer came for as one that may act at any later time",
        question=_ran,
        case="lost",
        then="error",
        now="refused",
        control="error",
        alike="error",
    ),
    Probe(
        entry="Each round of a call a server works on is held to each policy",
        question=_worked,
        case=1,
        then=True,
        now=False,
        control=0,
        alike=True,
    ),
    Probe(
        entry="An answer to a server's question makes one call",
        question=_answered,
        case=2,
        then=[True, True],
        now=[True, False],
        control=1,
        alike=[True],
    ),
    Probe(
        entry="A `fresh` rule keeps no value whose reading was out beside a call that withdraws it",
        question=_looked,
        case="while",
        then=True,
        now=False,
        control="after",
        alike=True,
    ),
    Probe(
        entry="A flow rule follows an untrusted value through the tools it is handed to",
        question=_relayed,
        case="sign",
        then="returned",
        now="refused",
        control="camera",
        alike="returned",
    ),
    Probe(
        entry="A proxy's flow rule reads every part of an argument",
        question=_written,
        case=["ann", "eve"],
        then=True,
        now=False,
        control=["ann"],
        alike=True,
    ),
    Probe(
        entry="A proxy's flow rule reads each block of an answer no output schema bounds",
        question=_blocks,
        case=["ann", "eve"],
        then=True,
        now=False,
        control=["ann", "bob"],
        alike=True,
    ),
    Probe(
        entry="A retried call is held as the calls it makes",
        question=_paid,
        case=1,
        then=True,
        now=False,
        control=8,
        alike=True,
    ),
    Probe(
        entry='A tool of `"nonTextBlocks"` that declares no output schema',
        question=_pictured,
        case="camera",
        then=["text", "image"],
        now=["image"],
        control="sign",
        alike=["text", "image"],
    ),
    Probe(
        entry="A proxy given a library lists nothing of a tool that the library does not hold",
        question=_dressed,
        case="a library's",
        then=True,
        now=False,
        control="the server's",
        alike=True,
    ),
    Probe(
        entry="No name or text of a server's writes more than its line of a screen",
        question=_clears,
        case="\x1b[2J",
        then=True,
        now=False,
        control="walk",
        alike=True,
    ),
    Probe(
        entry="A `key` a call leaves out matches no answer",
        question=_keyless,
        case={},
        then=True,
        now=False,
        control={"page": 1},
        alike=True,
    ),
    Probe(
        entry='A token naming no subject makes no call under a rule of `"scope": "principal"`',
        question=_signed_in,
        case=None,
        then=True,
        now=False,
        control="ann",
        alike=True,
    ),
    Probe(
        entry="A caller nothing names makes no call over HTTP",
        question=_nameless,
        case="principal",
        then=True,
        now=False,
        control="shared",
        alike=True,
    ),
    Probe(
        entry="A proxy holds a principal only while a later call could tell",
        question=_kept,
        case=("page", "send"),
        then=True,
        now=False,
        control=("page",),
        alike=True,
    ),
    Probe(
        entry="A proxy bounds what it holds of a flow rule's values",
        question=_grows,
        case=str,
        then=True,
        now=False,
        control=lambda _: "one line",
        alike=False,
    ),
    Probe(
        entry="The note on a task's input that a `fresh` rule finds stale asks for no",
        question=_stale,
        case="d",
        then=True,
        now=False,
        control="pose",
        alike=True,
    ),
    Probe(
        entry="`valgebra-planning run` stopped by Ctrl-C or SIGTERM says",
        question=lambda stopped: _said(stopped=stopped),
        case=True,
        then=False,
        now=True,
        control=False,
        alike=True,
    ),
    Probe(
        entry="No schema a server lists keeps a proxy or a run",
        question=_handed,
        case="x_1",
        then=False,
        now=True,
        control="g_1",
        alike=True,
    ),
    Probe(
        entry="One dropped connection ends no proxy and no run's client",
        question=_after_a_drop,
        case=1,
        then="raises ExceptionGroup",
        now=True,
        control=0,
        alike=True,
    ),
    Probe(
        entry="`run_on_server` raises the cancel `arun` does",
        question=_named,
        case="on a server",
        then=False,
        now=True,
        control="off one",
        alike=True,
    ),
    Probe(
        entry="A tool that catches a cancel and answers it no longer",
        question=_caught,
        case=1,
        then=2,
        now=1,
        control=0,
        alike=1,
    ),
    Probe(
        entry="A run refuses a server's number past the float range",
        question=_past,
        case=math.inf,
        then=True,
        now=False,
        control=sys.float_info.max,
        alike=True,
    ),
    Probe(
        entry="No command prints `Infinity` in its JSON",
        question=_shown,
        case={"type": "number"},
        then=False,
        now=True,
        control={"enum": [1003]},
        alike=True,
    ),
    Probe(
        entry="A call in an error block on another value than the failed",
        question=_grasped,
        case="right",
        then=False,
        now=True,
        control="left",
        alike=False,
    ),
    Probe(
        entry="A program's verification grows with the states its policies may be in",
        question=_nested,
        case=6,
        then=True,
        now=False,
        control=0,
        alike=False,
    ),
    Probe(
        entry="A policy's `per` naming an argument no tool it reads takes",
        question=_sliced,
        case="ids",
        then=0,
        now=2,
        control="id",
        alike=0,
    ),
    Probe(
        entry="`privileges` refuses a rule whose priority is no integer",
        question=_widened,
        case=1.5,
        then=0,
        now=2,
        control=1,
        alike=0,
    ),
    Probe(
        entry="`check` names a guard on a result that is never read",
        question=_holding,
        case="by the call",
        then=0,
        now=1,
        control="by their results",
        alike=0,
    ),
    Probe(
        entry="`check`, and each command that reads a library, refuses",
        question=_stopping,
        case="stpo",
        then=0,
        now=2,
        control="stop",
        alike=0,
    ),
    Probe(
        entry="`check` names a set of `sets.json` that no test parts",
        question=_capping,
        case="mm",
        then=0,
        now=1,
        control="m",
        alike=0,
    ),
    Probe(
        entry="`check` reads a tool's arguments at every depth",
        question=_measured,
        case={},
        then=[],
        now=["move.joints[] has no upper bound"],
        control={"maximum": 1},
        alike=[],
    ),
    Probe(
        entry="`check` notes a name a schema requires that nothing beside it describes",
        question=_requiring,
        case="sped",
        then=0,
        now=1,
        control="speed",
        alike=0,
    ),
    Probe(
        entry="`check` notes the text an agent may read under a key no schema names",
        question=_opened,
        case={},
        then=0,
        now=1,
        control={"additionalProperties": False},
        alike=0,
    ),
    Probe(
        entry="`check` ends on a tool list whose references double at each level",
        question=_doubling,
        case=13,
        then=2**13,
        now=1,
        control=2,
        alike=4,
    ),
    Probe(
        entry="`check` notes a policy's guard an answer meets for lacking its key",
        question=_ruled,
        case="no required",
        then=0,
        now=1,
        control="",
        alike=0,
    ),
    Probe(
        entry="`check` notes a state no transition leaves whose name is one letter from another's",
        question=_ruled,
        case="misspelled",
        then=0,
        now=1,
        control="",
        alike=0,
    ),
    Probe(
        entry="`check` notes a tool of a policy that does not take its `per`",
        question=_ruled,
        case="another name",
        then=0,
        now=1,
        control="",
        alike=0,
    ),
    Probe(
        entry="A task whose `stops` names neither a tool nor an input",
        question=_tolerating,
        case="tkae",
        then=0,
        now=2,
        control="take",
        alike=0,
    ),
    Probe(
        entry="The critic names the call that breaks a policy",
        question=_breaking,
        case="",
        then=False,
        now=True,
        control="c0 = ask()\n",
        alike=False,
    ),
    Probe(
        entry="The critic's note on a flow rule gives the rule's `reason`",
        question=_leaking,
        case="ask",
        then=False,
        now=True,
        control="walk",
        alike=False,
    ),
    Probe(
        entry="A proxy says at its start what `check` finds on a rule it holds",
        question=_started,
        case="readOnlyHint",
        then=False,
        now=True,
        control="destructiveHint",
        alike=False,
    ),
    Probe(
        entry="A command that cannot use its server says why in one line",
        question=_reached,
        case="no-such-robot",
        then="traceback",
        now=2,
        control="",
        alike=0,
    ),
    Probe(
        entry="Ctrl-C ends a proxy at once",
        question=_ends,
        case="a signal",
        then=False,
        now=True,
        control="its client",
        alike=True,
        windows=False,
    ),
    Probe(
        entry="A proxy ends with the server process it started",
        question=_ends,
        case="leaves",
        then=False,
        now=True,
        control="its client",
        alike=True,
    ),
    Probe(
        entry="A command waits for a silent server 60 seconds at most",
        question=_timed,
        case="check",
        then="usage",
        now=0,
        control="proxy",
        alike=0,
    ),
    Probe(
        entry="The commands start under `python -OO`",
        question=_started_under,
        case="-OO",
        then=1,
        now=0,
        control="-O",
        alike=0,
    ),
    Probe(
        entry="A program or a privilege policy that cannot be read is named in one line",
        question=_unread,
        case="absent",
        then="traceback",
        now=2,
        control="held",
        alike=0,
    ),
    Probe(
        entry="A command that asks a server without the `mcp` extra",
        question=_without_the_extra,
        case="proxy",
        then=1,
        now=2,
        control="check",
        alike=0,
    ),
    Probe(
        entry="An `if` with no `else` is refused with what to write",
        question=_chained,
        case="elif c1.at == 'b':\n",
        then=False,
        now=True,
        control="else:\n",
        alike=False,
    ),
    Probe(
        entry="Two tasks of one name are refused",
        question=_copied,
        case="t",
        then=0,
        now=2,
        control="u",
        alike=0,
    ),
    Probe(
        entry="A server's `tools/list` result, saved as it came",
        question=_saved,
        case="ttlMs",
        then=2,
        now=0,
        control="ttl",
        alike=2,
    ),
    Probe(
        entry="A proxy holds the library's postconditions",
        question=_far,
        case="box",
        then=True,
        now=False,
        control="door",
        alike=True,
    ),
    Probe(
        entry="`check --server`, and a proxy given a library, name each place",
        question=_worded,
        case="in cm/s",
        then=False,
        now=True,
        control="in m/s",
        alike=False,
    ),
    Probe(
        entry="`plan`, `critique`, `stubs` and `run` name on the standard error",
        question=_told,
        case="maxProperties",
        then=False,
        now=True,
        control="minProperties",
        alike=False,
    ),
    Probe(
        entry="A refusal under an `if` names the side the value picks",
        question=_paced,
        case={"mode": "slow", "speed": 0.8},
        then=["mode", "speed"],
        now=["speed"],
        control={"mode": "fast", "speed": 0.8},
        alike=["speed"],
    ),
    Probe(
        entry="Every result of a call that was out as a time ran out is refused",
        question=_refused_at,
        case=11.0,
        then=1,
        now=2,
        control=5.0,
        alike=0,
    ),
    Probe(
        entry="A gate under a lapse keeps no instance",
        question=_instances,
        case=30,
        then=22,
        now=1,
        control=0,
        alike=1,
    ),
    Probe(
        entry="A gate keeps the last violation of a policy alone",
        question=_violations,
        case=5,
        then=5,
        now=1,
        control=1,
        alike=1,
    ),
    Probe(
        entry="A small decimal or an empty value two calls share",
        question=_joined,
        case=0.5,
        then=True,
        now=False,
        control=4013,
        alike=True,
    ),
    Probe(
        entry="`plan` returns no program that `verify` leaves undecided",
        question=_proven,
        case="look",
        then=False,
        now=True,
        control="walk",
        alike=True,
    ),
    Probe(
        entry="`plan` tests a value a flow rule holds into the set the rule endorses",
        question=_endorsed,
        case="sign",
        then=False,
        now=True,
        control="map",
        alike=True,
    ),
    Probe(
        entry="`plan` settles what a policy waits for before a path stops",
        question=_let_go,
        case="errors",
        then=False,
        now=True,
        control="no errors",
        alike=True,
    ),
    Probe(
        entry="A range of integers passed where its numbers are listed is proven",
        question=_page_shown,
        case={"enum": [0, 1, 2, 3]},
        then=[False, []],
        now=[True, []],
        control={"type": "integer", "minimum": 0},
        alike=[True, []],
    ),
    Probe(
        entry="A refused link names the end of a range that lies outside",
        question=_total,
        case=0,
        then=[],
        now=[0],
        control=1,
        alike=[],
    ),
    Probe(
        entry="A program writing a text with a lone surrogate",
        question=_written_text,
        case="\\ud800",
        then="read",
        now="refused",
        control="hello",
        alike="read",
    ),
    Probe(
        entry="`repair` reads a program a model answers between code fences",
        question=_accepted,
        case=f"```python\n{SAID}\n```",
        then=False,
        now=True,
        control=SAID,
        alike=True,
    ),
    Probe(
        entry="`stubs` compile where a tool has an argument called `named`",
        question=_tagged,
        case=["a-b", "named"],
        then=False,
        now=True,
        control=["a-b"],
        alike=True,
    ),
    Probe(
        entry="`check` notes a place that may hold any text beside its strings",
        question=_beside,
        case="null",
        then=False,
        now=True,
        control="string",
        alike=False,
    ),
    Probe(
        entry="`Verification.returns` lists a return reading a field the result may lack",
        question=_returned,
        case=[],
        then=[],
        now=[""],
        control=["x"],
        alike=[""],
    ),
    Probe(
        entry="`mine` reads an integer past the float range",
        question=_mined,
        case=10**400,
        then="raises OverflowError",
        now=1,
        control=10**300,
        alike=1,
    ),
    Probe(
        entry="A loop that returns or stops at an action refutes no fresh value",
        question=_scanned,
        case="    return said\n",
        then=False,
        now=True,
        control="",
        alike=False,
    ),
)
