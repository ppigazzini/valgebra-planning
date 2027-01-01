"""The connection a robot's calls take: dropped, refused, slow, and read by a server of its own.

Each server listens on a port of this host, since what is tested is the connection, and the relay
before it closes one the way a network does.
"""

from __future__ import annotations

import asyncio
import json
import math
import shlex
import socket
import sys
from collections.abc import AsyncGenerator, Callable, Coroutine, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
import uvicorn
from mcp import Client, ConnectionClosedError, MCPError, types
from mcp.client.oauth import AuthorizationRequiredError, BearerAuth, OAuthError
from mcp.client.streamable_http import SessionNotFoundError
from mcp.server.lowlevel import Server

from valgebra_planning import proxy as proxy_module
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.proxy import proxy
from valgebra_planning.run import Refusal
from valgebra_planning.servers import Rounds, connect, never_sent, run_on_server


def _tool(name: str, outputs: dict[str, Any], **hints: bool) -> dict[str, Any]:
    return {
        "name": name,
        "inputSchema": {"type": "object", "additionalProperties": False},
        "outputSchema": {"type": "object", "properties": outputs, "required": [*outputs]},
        "annotations": hints,
    }


LISTING = [
    _tool("walk", {"done": {"type": "boolean"}}),
    _tool("stop", {"done": {"type": "boolean"}}),
    _tool("look", {"label": {"type": "string"}}, readOnlyHint=True),
    _tool("grasp", {"done": {"type": "boolean"}}),
]
CONTRACTS = {tool["name"]: read_contract(tool) for tool in LISTING}
#: No robot grasps while it may be walking.
MOVING = read_policy(
    {
        "name": "no grasp while walking",
        "initial": "still",
        "bad": ["fallen"],
        "transitions": [
            {"from": "still", "tool": "walk", "to": "walking"},
            {"from": "walking", "tool": "stop", "to": "still"},
            {"from": "walking", "tool": "grasp", "to": "fallen"},
        ],
    }
)
#: No robot grasps where it may have arrived, which the walk's result says.
ARRIVED = read_policy(
    {
        "name": "no grasp once arrived",
        "initial": "home",
        "bad": ["fallen"],
        "transitions": [
            {
                "from": "home",
                "tool": "walk",
                "result": {"properties": {"done": {"const": True}}},
                "to": "there",
            },
            {"from": "home", "tool": "stop", "to": "home"},
            {"from": "there", "tool": "grasp", "to": "fallen"},
        ],
    }
)
DONE = {"done": True}


def _robot(
    made: list[str],
    answer: Callable[[Any, str], Coroutine[Any, Any, Any]] | None = None,
    listing: Sequence[dict[str, Any]] = LISTING,
) -> Server[Any]:
    """Serve the robot, each call it receives appended to ``made``; ``answer`` may answer one."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in listing])

    async def called(context: Any, params: types.CallToolRequestParams) -> Any:
        made.append(params.name)
        value = None if answer is None else await answer(context, params.name)
        if isinstance(value, types.InputRequiredResult):
            return value
        value = value or ({"label": "cup"} if params.name == "look" else DONE)
        text = types.TextContent(text=json.dumps(value))
        return types.CallToolResult(content=[text], structured_content=value)

    return Server("robot", on_list_tools=listed, on_call_tool=called)


@asynccontextmanager
async def _listening(app: Any) -> AsyncGenerator[int]:
    """Serve ``app`` on a port of this host, and return it."""
    config = uvicorn.Config(app, log_level="critical", lifespan="on")
    server, held = uvicorn.Server(config), socket.socket()
    held.bind(("127.0.0.1", 0))
    serving = asyncio.create_task(server.serve(sockets=[held]))
    while not server.started:  # noqa: ASYNC110 - uvicorn tells of its start by this alone
        await asyncio.sleep(0.01)
    try:
        yield held.getsockname()[1]
    finally:
        server.should_exit = True
        await serving


class _Relay:
    """Pass each connection on to ``port``; once told to, close one as its request comes in."""

    def __init__(self, port: int) -> None:
        self.port, self.drops = port, False
        self.open: list[asyncio.StreamWriter] = []

    async def carry(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        onward, back = await asyncio.open_connection("127.0.0.1", self.port)
        self.open += [writer, back]

        async def pumped(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
            while data := await source.read(65536):
                if self.drops:
                    self.drops = False
                    break
                sink.write(data)
                await sink.drain()
            sink.close()

        await asyncio.gather(pumped(reader, back), pumped(onward, writer))

    def cut(self) -> None:
        """Close every connection."""
        for each in self.open:
            each.close()


@asynccontextmanager
async def _relayed(robot: Server[Any]) -> AsyncGenerator[tuple[_Relay, str]]:
    """Serve ``robot`` behind a relay, and return the relay and its URL."""
    async with _listening(robot.streamable_http_app(host="127.0.0.1")) as port:
        relay = _Relay(port)
        front = await asyncio.start_server(relay.carry, "127.0.0.1", 0)
        try:
            yield relay, f"http://127.0.0.1:{front.sockets[0].getsockname()[1]}/mcp"
        finally:
            front.close()


def _front(upstream: Client, policies: Sequence[Policy] = (MOVING,), **rules: Any) -> Server[Any]:
    tools = [types.Tool.model_validate(tool) for tool in LISTING]
    return proxy(upstream, tools, CONTRACTS, policies=policies, preempts=["stop"], **rules)


def _said(result: types.CallToolResult) -> str:
    return "".join(getattr(block, "text", "") for block in result.content)


def test_a_stop_follows_a_dropped_connection_and_no_call_is_sent_again() -> None:
    made: list[str] = []

    async def session() -> list[types.CallToolResult]:
        async with (
            _relayed(_robot(made)) as (relay, url),
            connect(url) as upstream,
            Client(_front(upstream)) as client,
        ):
            answers = [await client.call_tool("walk")]
            relay.drops = True
            answers += [await client.call_tool(name) for name in ("look", "stop", "grasp")]
            return answers

    walked, looked, stopped, grasped = asyncio.run(session())
    assert [walked.is_error, stopped.is_error, grasped.is_error] == [False] * 3
    assert _said(looked) == "look did not answer: error -32000"
    assert made == ["walk", "stop", "grasp"]


def test_a_run_ends_at_the_call_whose_connection_dropped() -> None:
    made: list[str] = []
    program = read_program("c1 = walk()\nc2 = stop()\nreturn c2.done\n")
    task = read_task("go", {}, {"type": "boolean"})

    async def session() -> Any:
        async with _relayed(_robot(made)) as (relay, url), connect(url) as client:
            await client.list_tools()
            relay.drops = True
            return await run_on_server(program, CONTRACTS, task, {}, client)

    ran = asyncio.run(session())
    assert (ran.why, made) == (Refusal("error", "walk"), [])


def test_a_call_its_server_was_not_reached_for_is_over() -> None:
    """The walk was handed to no server, so the robot grasps once it is reached again."""
    made: list[str] = []

    async def session() -> list[types.CallToolResult]:
        async with _listening(_robot(made).streamable_http_app(host="127.0.0.1")) as port:
            relay = _Relay(port)
            front = await asyncio.start_server(relay.carry, "127.0.0.1", 0)
            where = front.sockets[0].getsockname()[1]
            async with connect(f"http://127.0.0.1:{where}/mcp") as upstream:
                await upstream.list_tools()
                async with Client(_front(upstream)) as client:
                    front.close()
                    relay.cut()
                    answers = [await client.call_tool("walk")]
                    async with await asyncio.start_server(relay.carry, "127.0.0.1", where):
                        answers += [await client.call_tool(name) for name in ("stop", "grasp")]
                        relay.cut()
                    return answers

    walked, stopped, grasped = asyncio.run(session())
    why = "its server was not reached, took no token the proxy holds, or forgot the session"
    assert (_said(walked), walked.is_error) == (f"walk was not sent: {why}", True)
    assert ([stopped.is_error, grasped.is_error], made) == ([False, False], ["stop", "grasp"])


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-stop"])
def test_a_call_not_sent_reached_no_result_a_policy_reads(
    monkeypatch: pytest.MonkeyPatch, *, beside: bool
) -> None:
    """A walk that was sent and lost may have arrived. One handed to no server did not, so the
    grasp a walk's arrival forbids is made, whether a stop was sent before the error or none."""
    made: list[str] = []
    unreached = ConnectionClosedError(types.CONNECTION_CLOSED, "closed")
    unreached.__cause__ = httpx2.ConnectError("refused")

    async def session(error: Exception) -> list[bool]:
        asked, stopped = asyncio.Event(), asyncio.Event()
        upstream = Client(_robot(made), validate_tool_results=False)
        tools = [types.Tool.model_validate(tool) for tool in LISTING]
        front = proxy(upstream, tools, CONTRACTS, policies=[ARRIVED], preempts=["stop"])
        async with upstream, Client(front) as client:
            sends = upstream.session.call_tool

            async def call_tool(name: str, *args: Any, **named: Any) -> Any:
                if name == "walk":
                    asked.set()
                    await stopped.wait()
                    raise error
                return await sends(name, *args, **named)

            monkeypatch.setattr(upstream.session, "call_tool", call_tool)
            walking = asyncio.create_task(client.call_tool("walk"))
            await asked.wait()
            if beside:
                await client.call_tool("stop")
            stopped.set()
            return [(await walking).is_error, (await client.call_tool("grasp")).is_error]

    forgotten = SessionNotFoundError(types.INVALID_REQUEST, "Session not found")
    assert asyncio.run(session(unreached)) == [True, False]
    assert asyncio.run(session(forgotten)) == [True, False]
    late = MCPError(types.REQUEST_TIMEOUT, "late")
    assert asyncio.run(session(late)) == [True, True]
    kept = ["stop", "grasp"] if beside else ["grasp"]
    assert made == kept * 2 + ["stop"] * beside


@pytest.mark.parametrize(
    ("error", "cause", "unsent"),
    [
        (ConnectionClosedError(types.CONNECTION_CLOSED, "x"), httpx2.ConnectError("x"), True),
        (ConnectionClosedError(types.CONNECTION_CLOSED, "x"), httpx2.ConnectTimeout("x"), True),
        (ConnectionClosedError(types.CONNECTION_CLOSED, "x"), httpx2.PoolTimeout("x"), True),
        (ConnectionClosedError(types.CONNECTION_CLOSED, "x"), httpx2.ReadError("x"), False),
        (ConnectionClosedError(types.CONNECTION_CLOSED, "x"), None, False),
        (MCPError(types.CONNECTION_CLOSED, "x"), httpx2.ConnectError("x"), False),
        (AuthorizationRequiredError(reason="no_tokens"), None, True),
        (SessionNotFoundError(types.INVALID_REQUEST, "x"), None, True),
        (ConnectionResetError("x"), None, False),
    ],
)
def test_a_call_is_sent_but_where_no_connection_or_no_token_took_it(
    error: Exception, cause: Exception | None, *, unsent: bool
) -> None:
    error.__cause__ = cause
    assert never_sent(error) is unsent


@pytest.mark.parametrize("worked", [False, True], ids=["at-once", "between-rounds"])
def test_a_token_the_server_stops_taking_loses_no_call(*, worked: bool) -> None:
    """Each request carries the token; one refused reaches no tool, and no policy holds its call.

    A walk whose first round was taken is held: its server may walk on."""
    made: list[str] = []
    taken = {"Bearer first"}

    async def working(_: Any, name: str) -> Any:
        if name != "walk":
            return None
        taken.clear()
        return types.InputRequiredResult(request_state="walking")

    robot = _robot(made, working).streamable_http_app(host="127.0.0.1")

    async def guarded(scope: Any, receive: Any, send: Any) -> None:
        held = dict(scope.get("headers", ())).get(b"authorization", b"").decode()
        if scope["type"] == "http" and held not in taken:
            await send({"type": "http.response.start", "status": 401, "headers": []})
            await send({"type": "http.response.body", "body": b""})
        else:
            await robot(scope, receive, send)

    async def session() -> list[types.CallToolResult]:
        async with (
            _listening(guarded) as port,
            connect(f"http://127.0.0.1:{port}/mcp", auth=BearerAuth("first")) as upstream,
            Client(_front(upstream)) as client,
        ):
            answers = [await client.call_tool("stop")]
            if not worked:
                taken.clear()
            answers.append(await client.call_tool("walk"))
            taken.add("Bearer first")
            return [*answers, *[await client.call_tool(name) for name in ("stop", "grasp")]]

    first, walked, stopped, grasped = asyncio.run(session())
    assert _said(walked).startswith(f"walk was not sent{' again' if worked else ''}: ")
    assert "first" not in _said(walked)
    assert [first.is_error, stopped.is_error, grasped.is_error] == [False, False, worked]
    assert made == ["stop", *(["walk", "stop"] if worked else ["stop", "grasp"])]


def test_a_stop_is_sent_while_a_result_a_server_s_pattern_backtracks_over_is_read() -> None:
    """The client under a proxy holds no result to the server's own schema, so none keeps a stop.

    A backtracking engine takes 2^40 steps over the label, for longer than the test may run.
    """
    assert connect("http://robot.example/mcp").validate_tool_results is False
    assert connect("python -m robot").validate_tool_results is False
    made: list[str] = []
    hostile = [_tool("look", {"label": {"type": "string", "pattern": "^(a+)+$"}})]

    async def labeled(_: Any, name: str) -> Any:
        return {"label": "a" * 40 + "!"} if name == "look" else None

    async def session() -> list[types.CallToolResult]:
        robot = _robot(made, labeled, [*LISTING[:2], *hostile])
        async with _relayed(robot) as (_, url), connect(url) as upstream:
            await upstream.list_tools()
            async with Client(_front(upstream)) as client:
                return [*await asyncio.gather(*map(client.call_tool, ("look", "stop")))]

    looked, stopped = asyncio.run(session())
    assert [looked.is_error, stopped.is_error] == [False, False]
    assert sorted(made) == ["look", "stop"]


def test_a_proxy_whose_client_checks_results_again_says_a_stop_waits_for_it() -> None:
    tools, told = [types.Tool.model_validate(tool) for tool in LISTING], "validate_tool_results"
    with pytest.warns(UserWarning, match=told) as warned:
        proxy(Client(_robot([])), tools, CONTRACTS, preempts=["stop"])
    assert str(warned[0].message) == (
        "a preempting call waits while the upstream client checks a result by itself: build it "
        "with validate_tool_results=False, as servers.connect does, since the proxy checks each"
    )
    # The caller, or the mutation tool's frame between.
    assert Path(warned[0].filename).name != "proxy.py"
    # Nothing waits for the check but a call sent at once.
    proxy(Client(_robot([])), tools, CONTRACTS)
    proxy(Client(_robot([]), validate_tool_results=False), tools, CONTRACTS, preempts=["stop"])


@pytest.mark.parametrize("policy", [MOVING, ARRIVED], ids=["as-it-is-made", "as-it-returns"])
def test_a_result_with_no_structured_content_a_schema_declares_is_refused(policy: Policy) -> None:
    """The client's own check refused one, so the caller does: text is no value a schema bounds."""

    async def called(_: Any, __: Any) -> types.CallToolResult:
        return types.CallToolResult(content=[types.TextContent(text='{"done": true}')])

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in LISTING])

    robot = Server("robot", on_list_tools=listed, on_call_tool=called)
    program = read_program("c1 = walk()\nreturn c1.done\n")
    task = read_task("go", {}, {"type": "boolean"})

    async def session() -> tuple[Any, ...]:
        async with Client(robot, validate_tool_results=False) as upstream:
            ran = await run_on_server(program, CONTRACTS, task, {}, upstream)
            async with Client(_front(upstream, [policy])) as client:
                return ran, *[await client.call_tool(name) for name in ("walk", "grasp")]

    ran, walked, grasped = asyncio.run(session())
    assert ran.why == Refusal("result", "walk")
    said = "refused: walk returned no structured content, which its schema declares"
    assert (_said(walked), walked.is_error) == (said, True)
    # The walk was made: it may have acted, and returned anything.
    assert _said(grasped).startswith(f"refused: {policy.name}")


def _reporting(*numbers: float, every: float = 0.0, total: float | None = None) -> Any:
    """Return a robot's walk reporting each of ``numbers``, ``every`` seconds apart."""

    async def walked(context: Any, name: str) -> None:
        for number in numbers if name == "walk" else ():
            await context.session.report_progress(number, total, "at the red door")
            await asyncio.sleep(every)

    return walked


@pytest.mark.parametrize(
    ("numbers", "total", "heard"),
    [
        ((1, 2, 3), 3, [(1, 3, None), (2, 3, None), (3, 3, None)]),
        ((1, 1, 0.5, 2), None, [(1, None, None), (2, None, None)]),
        ((0,), None, [(0, None, None)]),
    ],
    ids=["increasing", "repeated", "from-zero"],
)
def test_a_client_that_asks_is_told_a_call_s_progress_in_numbers_alone(
    numbers: Sequence[float], total: float | None, heard: list[tuple[float, float | None, None]]
) -> None:
    told: list[tuple[float, float | None, str | None]] = []

    async def hearing(progress: float, total: float | None, message: str | None) -> None:
        told.append((progress, total, message))

    async def session() -> None:
        robot = _robot([], _reporting(*numbers, every=0.01, total=total))
        async with (
            Client(robot, validate_tool_results=False) as upstream,
            Client(_front(upstream)) as client,
        ):
            await client.call_tool("walk", progress_callback=hearing)
            # A client that asks for none is told none.
            await client.call_tool("walk")

    asyncio.run(session())
    assert told == heard


@pytest.mark.parametrize(
    ("numbers", "longest", "said"),
    [
        (range(1, 9), 30.0, None),
        (range(1, 9), None, "error -32001"),
        ([1] * 8, 30.0, "error -32001"),
        (range(1, 90), 0.6, "error -32001"),
        ((), 30.0, "error -32001"),
    ],
    ids=["reporting", "no-maximum", "the-same-number", "past-the-maximum", "silent"],
)
def test_each_report_of_progress_begins_a_call_s_time_again_up_to_a_maximum(
    numbers: Sequence[float], longest: float | None, said: str | None
) -> None:
    """A walk of 0.8 s, reporting each 0.1 s, is asked by a client that waits 0.4 s in silence."""

    async def walked(context: Any, name: str) -> None:
        await _reporting(*numbers, every=0.1)(context, name)
        await asyncio.sleep(0 if numbers else 30)

    program = read_program("c1 = walk()\nreturn c1.done\n")
    task = read_task("go", {}, {"type": "boolean"})

    async def session() -> tuple[types.CallToolResult, Any]:
        upstream = Client(_robot([], walked), read_timeout_seconds=0.4, validate_tool_results=False)
        async with upstream, Client(_front(upstream, max_timeout_seconds=longest)) as client:
            return await asyncio.gather(
                client.call_tool("walk"),
                run_on_server(program, CONTRACTS, task, {}, upstream, max_timeout_seconds=longest),
            )

    answered, ran = asyncio.run(session())
    assert _said(answered) == ('{"done": true}' if said is None else f"walk did not answer: {said}")
    assert ran.why == (None if said is None else Refusal("error", "walk"))


def test_each_way_to_serve_a_proxy_hands_on_the_longest_a_call_may_take(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    told: list[float | None] = []

    def fronting(*_: Any, max_timeout_seconds: float | None = None, **__: Any) -> Any:
        told.append(max_timeout_seconds)
        raise ConnectionRefusedError

    monkeypatch.setattr(proxy_module, "proxy", fronting)

    async def session() -> None:
        async with Client(_robot([])) as upstream:
            for made in (proxy_module.read_proxy, proxy_module.serve):
                with pytest.raises(ConnectionRefusedError):
                    await made(upstream, max_timeout_seconds=90)

    asyncio.run(session())
    assert told == [90, 90]


def _rounds(call_tool: Callable[..., Any], **held: Any) -> Rounds:
    client: Any = SimpleNamespace(
        session=SimpleNamespace(call_tool=call_tool),
        read_timeout_seconds=held.pop("read_timeout_seconds", None),
        input_required_max_rounds=10,
    )
    return Rounds(client, "walk", {}, **held)


def test_a_report_the_answer_overtook_is_told_to_no_one() -> None:
    told: list[tuple[float, float | None]] = []
    kept: list[Any] = []

    async def call_tool(*_: Any, progress_callback: Any, **__: Any) -> types.CallToolResult:
        kept.append(progress_callback)
        await progress_callback(1.0, math.inf, "text")
        await progress_callback(math.nan, 4.0, None)
        return types.CallToolResult(content=[])

    async def hearing(progress: float, total: float | None) -> None:
        told.append((progress, total))

    async def session() -> None:
        rounds = _rounds(call_tool, heard=hearing)
        await rounds.send()
        await kept[0](2.0, 4.0, None)
        # The next round counts from its own start, and the agent hears of what is past the last.
        await rounds.send()
        await kept[1](3.0, 4.0, None)

    asyncio.run(session())
    assert told == [(1.0, None)]


def test_a_report_as_a_call_s_time_ends_begins_none_again() -> None:
    """The report is read once the time has ended and before the call is canceled."""
    clocks: list[Any] = []

    async def call_tool(*_: Any, progress_callback: Any, **__: Any) -> types.CallToolResult:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await progress_callback(1.0, None, None)
            clocks.append("told")
            raise
        raise AssertionError

    async def session() -> None:
        rounds = _rounds(call_tool, read_timeout_seconds=0.01, longest=5.0)
        with pytest.raises(MCPError) as raised:
            await rounds.send()
        assert raised.value.code == types.REQUEST_TIMEOUT
        said = "walk neither answered nor reported progress for 0.01 seconds"
        assert raised.value.error.message == said

    asyncio.run(session())
    assert clocks == ["told"]


def test_a_call_is_given_the_longest_its_caller_waits() -> None:
    given: list[Any] = []
    reports: list[bool] = []

    async def call_tool(
        *_: Any, read_timeout_seconds: Any, progress_callback: Any, **__: Any
    ) -> types.CallToolResult:
        given.append(read_timeout_seconds)
        reports.append(progress_callback is not None)
        return types.CallToolResult(content=[])

    for silence, longest in ((None, None), (None, 5.0), (1.0, None), (1.0, 5.0)):
        asyncio.run(_rounds(call_tool, read_timeout_seconds=silence, longest=longest).send())
    # With none of its own, a call waits as long as its client does.
    assert given == [None, 5.0, None, 5.0]
    # Its progress is asked for where a report begins its time again, as nobody listens here.
    assert reports == [False, False, False, True]


def test_a_later_round_that_reports_ends_with_the_time_in_all() -> None:
    """Each report begins the silence again, and none the time counted from the first round."""
    made: list[str] = []

    async def call_tool(*_: Any, progress_callback: Any, **__: Any) -> types.InputRequiredResult:
        made.append("round")
        if len(made) == 1:
            await asyncio.sleep(0.3)
            return types.InputRequiredResult(request_state="walking")
        for done in range(1, 200):
            await asyncio.sleep(0.02)
            await progress_callback(float(done), None, None)
        raise AssertionError

    async def session() -> float:
        rounds = _rounds(call_tool, read_timeout_seconds=10.0, longest=0.5)
        begun = asyncio.get_running_loop().time()
        assert await rounds.send() is None
        with pytest.raises(MCPError, match=r"^walk was not done in 0\.5 seconds$"):
            await rounds.send()
        return asyncio.get_running_loop().time() - begun

    # A time begun again by the second round would end it past 0.8 seconds.
    assert 0.45 < asyncio.run(session()) < 0.75


ENVIRONED = """
import asyncio, os
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

async def listed(_, __):
    return types.ListToolsResult(tools=[types.Tool(name="domain", input_schema={"type": "object"})])

async def called(_, __):
    held = [os.environ.get(name, "none") for name in ("ROBOT_DOMAIN", "ROBOT_SECRET", "PATH")]
    said = " ".join([*held[:2], str(held[2] != "none")])
    return types.CallToolResult(content=[types.TextContent(text=said)])

async def main():
    server = Server("robot", on_list_tools=listed, on_call_tool=called)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

asyncio.run(main())
"""


def test_a_command_is_started_with_the_variables_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROBOT_DOMAIN", "7")
    monkeypatch.setenv("ROBOT_SECRET", "kept back")

    async def asked(env: dict[str, str] | None) -> str:
        async with connect(shlex.join([sys.executable, "-c", ENVIRONED]), env=env) as client:
            return _said(await client.call_tool("domain"))

    # A variable of this process is passed on where it is named, and no other is.
    assert asyncio.run(asked({"ROBOT_DOMAIN": "42"})) == "42 none True"
    assert asyncio.run(asked(None)) == "none none True"


def test_a_token_goes_to_no_other_host_in_the_clear() -> None:
    sent: list[Any] = []
    transport = httpx2.MockTransport(lambda request: sent.append(request) or httpx2.Response(200))

    async def asked(url: str) -> None:
        auth = connect(url, auth=BearerAuth("secret")).auth
        async with httpx2.AsyncClient(transport=transport, auth=auth) as client:
            await client.post(url)

    asyncio.run(asked("https://robot.example/mcp"))
    asyncio.run(asked("http://127.0.0.1:8000/mcp"))
    assert [request.headers["authorization"] for request in sent] == ["Bearer secret"] * 2
    with pytest.raises(OAuthError):
        asyncio.run(asked("http://robot.example/mcp"))
    assert len(sent) == 2


def test_an_environment_is_for_a_command_and_a_token_for_a_url() -> None:
    said = "env is for a server started by a command: a URL names one already running"
    with pytest.raises(ValueError, match=f"^{said}$"):
        connect("http://127.0.0.1:1/mcp", env={"A": "b"})
    with pytest.raises(ValueError, match=r"^auth is for a server at a URL: "):
        connect("python -m robot", auth=BearerAuth("t"))
    # An empty environment names no variable.
    remote, held = connect("https://robot.example/mcp", env={}), BearerAuth("t")
    assert (remote.auth, remote.keep_open_on_network_error) == (None, True)
    assert connect("https://robot.example/mcp", auth=held).auth is held
