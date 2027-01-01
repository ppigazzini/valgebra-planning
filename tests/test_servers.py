from __future__ import annotations

import asyncio
import inspect
import json
import math
import random
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

import pytest
from mcp import Client, MCPError, StdioServerParameters, types
from mcp.client import MCPMessage
from mcp.server import MCPServer
from mcp.server.lowlevel import Server
from pydantic import ValidationError

from valgebra_planning import servers
from valgebra_planning._valgebra import Sampler
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.library import read_library
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import Block
from valgebra_planning.run import Refusal, blame
from valgebra_planning.servers import (
    MAX_PAGES,
    UNSTRUCTURED,
    answered_value,
    connect,
    read_listing,
    read_server,
    run_on_server,
)

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
LISTING = json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
TOOLS = {contract.name: contract for contract in map(read_contract, LISTING)}
SETTLE = next(
    read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    if spec["name"] == "settle a parcel"
)


def _server(answer: Callable[[str, dict[str, Any]], Any]) -> Server[Any]:
    """Serve the parcel tools in-process, each call answered by ``answer``."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in LISTING])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        value = answer(params.name, params.arguments or {})
        if isinstance(value, Exception):
            text = types.TextContent(type="text", text=str(value))
            return types.CallToolResult(content=[text], is_error=True)
        text = types.TextContent(type="text", text=json.dumps(value))
        return types.CallToolResult(content=[text], structured_content=value)

    return Server("parcels", on_list_tools=listed, on_call_tool=called)


def _drawn(rng: random.Random) -> Callable[[str, dict[str, Any]], Any]:
    def answer(name: str, _: dict[str, Any]) -> Any:
        whole = TOOLS[name].result()
        return rng.choice(Sampler(whole.root, rng).draw(whole.schema, 8))

    return answer


async def _listed(server: Any) -> dict[str, Any]:
    async with Client(server) as client:
        return await read_server(client)


def test_a_live_listing_reads_as_the_listing_on_disk() -> None:
    live = asyncio.run(_listed(_server(_drawn(random.Random(0)))))
    assert set(live) == set(TOOLS)
    for name, contract in TOOLS.items():
        for live_slots, slots in (
            (live[name].arguments, contract.arguments),
            (live[name].results, contract.results),
        ):
            assert [(s.tool, s.path) for s in live_slots] == [(s.tool, s.path) for s in slots]
        assert live[name].idempotent == contract.idempotent


def test_a_listing_is_read_tool_by_tool_one_valgebra_refuses_left_out() -> None:
    unread = {"name": "odd", "inputSchema": {"type": "object", "$schema": "https://example.com/d"}}

    async def listed() -> dict[str, Any]:
        async with Client(_server(_drawn(random.Random(0)))) as client:
            tools = [types.Tool.model_validate(tool) for tool in (unread, *LISTING)]
            return await read_server(client, listing=tools)

    with pytest.warns(
        UserWarning, match="^odd is left out: .*this dialect is not supported"
    ) as warned:
        live = asyncio.run(listed())
    assert set(live) == set(TOOLS)
    # The warning names a frame past the reader's own, the one awaiting the reading.
    assert [Path(warning.filename).name != "servers.py" for warning in warned] == [True]


def test_a_tool_a_server_lists_with_a_number_the_wire_writes_as_null_is_left_out() -> None:
    # The client reads 1e999 as an infinity, which the listing's JSON reading writes as null.
    bounded = {"type": "object", "properties": {"x": {"type": "number", "maximum": math.inf}}}

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool(name="walk", input_schema=bounded)])

    async def read() -> dict[str, Any]:
        async with Client(Server("bounded", on_list_tools=listed)) as client:
            return await read_server(client)

    with pytest.warns(
        UserWarning,
        match="^walk is left out: tool 'walk', inputSchema: keyword 'maximum' holds None",
    ):
        assert asyncio.run(read()) == {}


#: A listing whose tool valgebra refuses, and one naming two tools alike: each is left out.
LEFT_OUT = {
    "refused": [
        {"name": "odd", "inputSchema": {"type": "object", "$schema": "https://example.com/d"}}
    ],
    "named-twice": [{"name": "odd", "inputSchema": {"type": "object"}}] * 2,
}


@pytest.mark.parametrize("listing", LEFT_OUT.values(), ids=LEFT_OUT.keys())
def test_a_tool_left_out_is_warned_of_at_the_line_awaiting_the_reading(
    listing: list[dict[str, Any]],
) -> None:
    # mutmut awaits a mutated coroutine through its trampoline's frame, which a warning's level
    # counts: the line the warning names is read where the function is its own.
    if hasattr(read_server, "__wrapped__"):
        pytest.skip("the trampoline's frame stands between the warning and its reader")
    tools = [types.Tool.model_validate(tool) for tool in listing]

    async def listed() -> dict[str, Any]:
        async with Client(_server(_drawn(random.Random(0)))) as client:
            return await read_server(client, listing=tools)

    with pytest.warns(UserWarning, match="^odd is left out: ") as warned:
        asyncio.run(listed())
    lines, start = inspect.getsourcelines(listed)
    awaiting = start + next(at for at, line in enumerate(lines) if "await read_server(" in line)
    assert [(Path(w.filename), w.lineno) for w in warned] == [(Path(__file__), awaiting)]


def test_a_name_the_listing_gives_two_tools_is_left_out_with_a_warning() -> None:
    # A call names a tool by its name alone, so which contract the server holds it to is not
    # known: both are left out, as a tool `read_contract` refuses is, and the others are read.
    strict = {"type": "object", "properties": {"id": {"pattern": "^P[0-9]+$"}}, "required": ["id"]}
    loose = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
    listing = [
        types.Tool(name="lookup", input_schema=strict),
        types.Tool(name="other", input_schema=loose),
        types.Tool(name="lookup", input_schema=loose),
    ]

    async def listed() -> dict[str, Any]:
        async with Client(_server(_drawn(random.Random(0)))) as client:
            return await read_server(client, listing=listing)

    with pytest.warns(
        UserWarning, match="^lookup is left out: the server lists 2 tools of that"
    ) as warned:
        contracts = asyncio.run(listed())
    assert sorted(contracts) == ["other"]
    # The warning names a frame past the reader's own, the one awaiting the reading.
    assert [Path(warning.filename).name != "servers.py" for warning in warned] == [True]


def test_a_tool_left_out_is_named_on_one_line_whatever_the_server_names_it() -> None:
    odd = types.Tool(name="odd\x1b[2J", input_schema={"type": "object", "minimum": None})
    twice = types.Tool(name="two\nlines", input_schema={"type": "object"})

    async def listed() -> dict[str, Any]:
        async with Client(_server(_drawn(random.Random(0)))) as client:
            return await read_server(client, listing=[odd, twice, twice])

    with pytest.warns(UserWarning, match=" is left out: ") as warned:
        assert asyncio.run(listed()) == {}
    assert [str(one.message).split(" is left out")[0] for one in warned] == [
        r"two\nlines",
        r"odd\u001b[2J",
    ]


def test_a_tool_built_in_python_is_read_as_its_json_by_default() -> None:
    """A listing a caller built holds a tuple where JSON holds an array, and is read as the JSON
    it stands for; formats are read as annotations, and each result is read open."""
    built = types.Tool(
        name="t",
        input_schema={
            "type": "object",
            "properties": {"k": {"enum": ("a", "b")}, "to": {"type": "string", "format": "email"}},
            "required": ("k", "to"),
        },
        output_schema={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        },
    )

    async def listed() -> dict[str, Any]:
        async with Client(_server(_drawn(random.Random(0)))) as client:
            return await read_server(client, listing=[built])

    contract = asyncio.run(listed())["t"]
    assert [slot.path for slot in contract.arguments] == [("k",), ("to",)]
    assert contract.accepts.is_valid({"k": "a", "to": "plain"})
    assert contract.returns is not None
    assert contract.returns.is_valid({"ok": True, "more": 1})


def test_a_strong_program_runs_against_a_live_server_breaking_nothing() -> None:
    found = plan(TOOLS, SETTLE)
    assert found.program is not None
    program = found.program
    rng = random.Random(1)

    async def runs() -> list[Any]:
        async with Client(_server(_drawn(rng))) as client:
            contracts = await read_server(client)
            inputs = {"tracking": "AB123456789IT"}
            return [
                await run_on_server(program, contracts, SETTLE, inputs, client) for _ in range(20)
            ]

    for result in asyncio.run(runs()):
        assert result.broken == ()
        assert result.refused is None
        assert result.stopped is None


def test_an_error_result_is_a_tool_error_and_an_unhandled_one_stops_the_run() -> None:
    found = plan(TOOLS, SETTLE)
    assert found.program is not None
    program = found.program

    def answer(name: str, _: dict[str, Any]) -> Any:
        if name == "find_parcel":
            return {
                "parcel": {
                    "parcel_id": "pcl_1",
                    "state": "lost",
                    "weight_g": 10,
                    "country": "IT",
                    "contact": "a@b.c",
                }
            }
        return RuntimeError(f"{name} is down")

    async def once() -> Any:
        async with Client(_server(answer)) as client:
            return await run_on_server(
                program, TOOLS, SETTLE, {"tracking": "AB123456789IT"}, client
            )

    result = asyncio.run(once())
    assert result.stopped == "an error of open_claim"
    assert result.broken == ("open_claim answered with an error nothing handles",)


@pytest.mark.parametrize(("taken", "outcome"), [(59, "refused"), (60, "returned")])
def test_a_run_against_a_server_reads_the_clock_it_is_given(taken: float, outcome: str) -> None:
    # A parcel is read once a minute: the reading lapses.
    policy = read_policy(
        {
            "name": "once a minute",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "find_parcel", "to": "read"},
                {"from": "read", "tool": "find_parcel", "to": "violated"},
                {"from": "read", "after_s": 60, "to": "start"},
            ],
        }
    )
    now = 0.0

    def answer(name: str, arguments: dict[str, Any]) -> Any:
        nonlocal now
        now += taken
        return drawn(name, arguments)

    async def once() -> Any:
        async with Client(_server(answer)) as client:
            return await run_on_server(
                read_program(
                    "c1 = find_parcel(tracking=tracking)\n"
                    "c2 = find_parcel(tracking=tracking)\nreturn c2\n"
                ),
                TOOLS,
                read_task("read", {"tracking": {"type": "string"}}, True),
                {"tracking": "AB123456789IT"},
                client,
                policies=[policy],
                clock=lambda: now,
            )

    drawn = _drawn(random.Random(0))
    assert asyncio.run(once()).outcome == outcome


class _Label(TypedDict):
    label_id: str


def test_a_server_built_from_typed_functions_is_read_with_its_derived_output_schema() -> None:
    server = MCPServer("typed")

    @server.tool()
    def book(parcel_id: str) -> _Label:
        return {"label_id": f"lbl_{parcel_id}"}

    contracts = asyncio.run(_listed(server))
    assert [slot.path for slot in contracts["book"].arguments] == [("parcel_id",)]
    assert ("label_id",) in [slot.path for slot in contracts["book"].results]


CONFIRM = {
    "name": "confirm",
    "inputSchema": {
        "type": "object",
        "properties": {"order": {"type": "integer"}},
        "required": ["order"],
    },
    "outputSchema": {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    },
}
ASK = types.ElicitRequest(
    params=types.ElicitRequestFormParams(
        message="Confirm the order?",
        requested_schema={"type": "object", "properties": {"yes": {"type": "boolean"}}},
    )
)
ASKING = [
    types.InputRequiredResult(input_requests={"confirm": ASK}),
    types.InputRequiredResult(request_state="waiting"),
]


def _asking(answer: types.InputRequiredResult) -> Server[Any]:
    """Serve one tool that answers every call by asking for input."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(CONFIRM)])

    async def called(_: Any, __: types.CallToolRequestParams) -> types.InputRequiredResult:
        return answer

    return Server("asks", on_list_tools=listed, on_call_tool=called)


@pytest.mark.parametrize("answer", ASKING, ids=["elicitation", "waiting"])
def test_a_call_asking_for_input_fails_as_a_tool_error(answer: types.InputRequiredResult) -> None:
    contracts = {"confirm": read_contract(CONFIRM)}
    task = read_task("confirm an order", {"order": {"type": "integer"}}, {"type": "boolean"})
    program = plan(contracts, task).program
    assert program is not None

    async def ran(program: Block) -> Any:
        # One round: a server that only waits is otherwise polled ten times, with backoff.
        async with Client(_asking(answer), input_required_max_rounds=1) as client:
            return await run_on_server(program, contracts, task, {"order": 1}, client)

    result = asyncio.run(ran(program))
    assert result.value is None
    assert result.why == Refusal("error", "confirm")


def test_a_server_is_read_with_no_authorization_loaded() -> None:
    """Loading it takes longer than loading the rest, and a client asking for no token needs none:
    an error is still told as what it is."""
    entry = """\
import sys
from mcp import MCPError
from valgebra_planning import servers
print("mcp.client.oauth" in sys.modules, servers.never_sent(MCPError(-32000, "gone")))
from mcp.client.oauth import OAuthError
print(servers.never_sent(OAuthError("no token")))"""
    ran = subprocess.run(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-c", entry], capture_output=True, text=True, encoding="locale", check=True
    )
    assert ran.stdout.split() == ["False", "False", "True"]


@pytest.mark.parametrize("error", [MCPError(-32000, "gone"), ValueError("no such host")])
def test_an_error_is_told_as_what_it_is_where_no_authorization_is_loaded(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.delitem(sys.modules, "mcp.client.oauth", raising=False)
    assert not servers.never_sent(error)


def test_a_call_holding_a_number_the_sdk_writes_as_null_is_never_sent() -> None:
    walk = {
        "name": "walk",
        "inputSchema": {
            "type": "object",
            "properties": {"x": {"type": "number"}},
            "required": ["x"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        },
    }
    made: list[dict[str, Any]] = []

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(walk)])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        made.append(params.arguments or {})
        return types.CallToolResult(content=[], structured_content={"ok": True})

    contracts = {"walk": read_contract(walk)}
    task = read_task("walk", {"x": {"type": "number"}}, {"type": "boolean"})
    program = read_program("c1 = walk(x=x)\nreturn c1.ok\n")

    async def ran(x: float) -> Any:
        async with Client(Server("walking", on_list_tools=listed, on_call_tool=called)) as client:
            return await run_on_server(program, contracts, task, {"x": x}, client)

    # The SDK writes inf as null, so the server would read walk(x=null), outside its set.
    written = types.CallToolRequestParams(name="walk", arguments={"x": math.inf})
    assert '"arguments":{"x":null}' in written.model_dump_json()
    refused = asyncio.run(ran(json.loads("1e999")))
    assert made == []
    assert refused.why == Refusal("arguments", "walk")
    message = "walk refuses its arguments (x: a number its server reads as null)"
    assert refused.refused == message
    assert refused.broken == (message,)
    assert asyncio.run(ran(1e308)).value is True
    assert made == [{"x": 1e308}]


@pytest.mark.parametrize(
    ("text", "place"),
    [("\ud800", "text"), (["a", "\u00e9\udfff"], "text[1]"), ({"\ud800": 1}, "text.*")],
    ids=["a text", "an item", "a key"],
)
def test_a_call_holding_a_text_no_request_carries_leaves_the_connection_open(
    text: Any, place: str
) -> None:
    """The client fails as it encodes a lone surrogate, and closes the connection: the call is
    not made, and a block for its error calls the server again."""
    made: list[Any] = []
    say = {"name": "say", "inputSchema": {"type": "object", "properties": {"text": {}}}}

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(say)])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        made.append((params.arguments or {})["text"])
        return types.CallToolResult(content=[])

    async def ran() -> Any:
        async with Client(Server("saying", on_list_tools=listed, on_call_tool=called)) as client:
            refused = await run_on_server(program, contracts, task, {"x": text}, client)
            again = await run_on_server(program, contracts, task, {"x": "\u00e9"}, client)
            return refused, again

    contracts = {"say": read_contract(say)}
    task = read_task("say", {"x": {}}, True)
    program = read_program("c1 = say(text=x)\nreturn x\n")
    refused, again = asyncio.run(ran())
    told = f"{place}: a text holding a lone surrogate, which no request carries"
    assert refused.refused == f"say refuses its arguments ({told})"
    assert (again.outcome, made) == ("returned", ["\u00e9"])


def test_a_call_no_result_answered_reaches_every_state_it_may_have() -> None:
    # A call asking for input past its rounds is answered by no result: it may have acted and
    # returned anything, so the run holds the state a result would reach, owed at the stop.
    contracts = {"confirm": read_contract(CONFIRM)}
    task = read_task("confirm an order", {"order": {"type": "integer"}}, {"type": "boolean"})
    owed = read_policy(
        {
            "name": "a confirmation is followed up",
            "initial": "idle",
            "bad": [],
            "pending": ["confirmed"],
            "transitions": [
                {"from": "idle", "tool": "confirm", "result": {"type": "object"}, "to": "confirmed"}
            ],
        }
    )
    program = read_program(
        "try:\n    c1 = confirm(order=order)\nexcept ToolError:\n    stop(order)\nreturn c1.ok\n"
    )

    async def ran() -> Any:
        async with Client(_asking(ASKING[0]), input_required_max_rounds=1) as client:
            return await run_on_server(
                program, contracts, task, {"order": 1}, client, policies=[owed]
            )

    result = asyncio.run(ran())
    assert result.why == Refusal("policy")
    assert "confirmed" in (result.refused or "")


def test_a_run_on_a_server_keeps_an_error_s_text_inside_its_set() -> None:
    contracts = {"confirm": read_contract(CONFIRM)}
    task = read_task("confirm an order", {"order": {"type": "integer"}}, {"type": "boolean"})
    program = read_program("c1 = confirm(order=order)\nreturn c1.ok\n")

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(CONFIRM)])

    async def called(_: Any, __: types.CallToolRequestParams) -> types.CallToolResult:
        text = types.TextContent(type="text", text="order 1 is closed")
        return types.CallToolResult(content=[text], is_error=True)

    async def ran(texts: dict[str, Any] | None) -> Any:
        server = Server("closed", on_list_tools=listed, on_call_tool=called)
        async with Client(server) as client:
            return await run_on_server(
                program, contracts, task, {"order": 1}, client, error_texts=texts
            )

    assert asyncio.run(ran({"confirm": {"const": "order 1 is closed"}})).error == (
        "order 1 is closed"
    )
    assert asyncio.run(ran(None)).error is None


#: A string no schema declares and no code spells: a part of a value the client refuses.
HIDDEN = "HIDDEN-41"


def test_a_result_the_client_refuses_ends_the_run_naming_the_tool_and_never_the_value(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    found = plan(TOOLS, SETTLE)
    assert found.program is not None
    program = found.program

    def answer(name: str, _: dict[str, Any]) -> Any:
        assert name == "find_parcel"
        return {"parcel": {"parcel_id": HIDDEN}}

    async def once() -> Any:
        async with Client(_server(answer)) as client:
            return await run_on_server(
                program, TOOLS, SETTLE, {"tracking": "AB123456789IT"}, client
            )

    result = asyncio.run(once())
    assert result.refused == (
        "find_parcel returned a value outside its contract, refused by its caller"
    )
    assert result.why == Refusal("result", "find_parcel")
    assert blame(result, TOOLS, proven=True) == (
        "find_parcel broke the output schema its server declares"
    )
    captured = capsys.readouterr()
    assert HIDDEN not in repr(result) + captured.out + captured.err + caplog.text


WALK = {
    "name": "walk_to",
    "inputSchema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
    "outputSchema": {
        "type": "object",
        "properties": {"arrived": {"type": "boolean"}},
        "required": ["arrived"],
    },
}
WALKING = {"walk_to": read_contract(WALK)}
THREE_WALKS = read_program(
    "c1 = walk_to(x=1)\nc2 = walk_to(x=2)\nc3 = walk_to(x=3)\nreturn c3.arrived\n"
)


def test_a_canceled_run_sends_no_call_after_the_cancel() -> None:
    made: list[int] = []
    walking = asyncio.Event()

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(WALK)])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        made.append((params.arguments or {})["x"])
        walking.set()
        await asyncio.sleep(0.2)
        arrived = {"arrived": True}
        text = types.TextContent(type="text", text=json.dumps(arrived))
        return types.CallToolResult(content=[text], structured_content=arrived)

    async def once() -> None:
        walker = Server("walker", on_list_tools=listed, on_call_tool=called)
        async with Client(walker) as client:
            task = asyncio.create_task(
                run_on_server(THREE_WALKS, WALKING, read_task("walk", {}, True), {}, client)
            )
            await walking.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # Three walks take 0.6 s: a worker going on would make the second and the third.
            await asyncio.sleep(0.8)

    asyncio.run(once())
    assert made == [1]


def test_a_client_waits_for_an_answer_as_long_as_its_read_timeout() -> None:
    assert connect("https://robot.example/mcp").read_timeout_seconds is None
    assert (
        connect("https://robot.example/mcp", read_timeout_seconds=2.5).read_timeout_seconds == 2.5
    )
    assert connect("python -m server", read_timeout_seconds=1.5).read_timeout_seconds == 1.5


def test_a_tool_the_caller_names_is_read_refusing_and_a_name_no_tool_holds_is_refused() -> None:
    async def listed(refusing: set[str]) -> dict[str, Any] | str:
        # The client's task group would wrap the error: it is read inside the session.
        async with Client(_server(_drawn(random.Random(0)))) as client:
            try:
                return await read_server(client, refuses=refusing)
            except ValueError as error:
                return str(error)

    live = asyncio.run(listed({"find_parcel"}))
    assert isinstance(live, dict)
    assert [name for name, contract in live.items() if contract.refuses] == ["find_parcel"]
    refused = asyncio.run(listed({"find_parcels"}))
    assert refused == "refuses names no tool the server lists: 'find_parcels'"
    twice = asyncio.run(listed({"find_parcels", "book_returns"}))
    assert twice == "refuses names no tool the server lists: 'book_returns', 'find_parcels'"


def test_a_field_the_caller_names_is_read_minted_and_a_name_the_listing_lacks_is_refused() -> None:
    async def listed(minting: dict[str, tuple[str, ...]]) -> dict[str, Any] | str:
        async with Client(_server(_drawn(random.Random(0)))) as client:
            try:
                return await read_server(client, mints=minting)
            except ValueError as error:
                return str(error)

    live = asyncio.run(listed({"book_return": ("label_id",)}))
    assert isinstance(live, dict)
    minted = {name: contract.mints for name, contract in live.items() if contract.mints}
    assert minted == {"book_return": (("label_id",),)}
    assert asyncio.run(listed({"book_returns": ("label_id",)})) == (
        "mints names no tool the server lists: 'book_returns'"
    )
    assert asyncio.run(listed({"book_return": ("returned",)})) == (
        "no result of book_return is shown to hold 'returned'"
    )


def test_a_listing_running_past_its_page_bound_is_refused_once_that_many_pages_are_read() -> None:
    asked: list[str | None] = []

    async def listed(_: Any, params: Any) -> types.ListToolsResult:
        # Every page names a cursor no page named before: the listing never ends.
        asked.append(getattr(params, "cursor", None))
        return types.ListToolsResult(tools=[], next_cursor=str(len(asked)))

    async def called(_: Any, __: types.CallToolRequestParams) -> types.CallToolResult:
        return types.CallToolResult(content=[])

    async def read() -> str:
        async with Client(Server("endless", on_list_tools=listed, on_call_tool=called)) as client:
            try:
                await read_listing(client)
            except ValueError as error:
                return str(error)
        return "read"

    assert asyncio.run(read()) == f"the server's listing runs past {MAX_PAGES} pages"
    assert asked == [None, *map(str, range(1, MAX_PAGES))]


def test_a_run_canceled_in_the_wait_of_a_retry_sends_no_call_after_the_cancel() -> None:
    """The first attempt is answered with an error and the next waits a minute: no call is out
    where the run is canceled, so none is sent after, and the cancel names the call."""
    made: list[int] = []

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(WALK)])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        made.append((params.arguments or {})["x"])
        text = types.TextContent(type="text", text="the floor is wet")
        return types.CallToolResult(content=[text], is_error=True)

    async def once() -> BaseException:
        waiting = asyncio.Event()

        def pause(_: int) -> float:
            waiting.set()
            return 60.0

        walker = Server("walker", on_list_tools=listed, on_call_tool=called)
        async with Client(walker) as client:
            task = asyncio.create_task(
                run_on_server(
                    read_program("c1 = retry(walk_to(x=1))\nreturn c1.arrived\n"),
                    WALKING,
                    read_task("walk", {}, True),
                    {},
                    client,
                    pause=pause,
                )
            )
            await waiting.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError) as canceled:
                await task
        return canceled.value

    cancel = asyncio.run(once())
    assert made == [1]
    says = "canceled at walk_to: no obligation left pending"
    assert says in (str(cancel), *getattr(cancel, "__notes__", ()))


def test_a_client_error_that_is_no_refusal_ends_the_run_naming_its_class_alone() -> None:
    # A client never connected raises its own `RuntimeError` at the first call: it is not the
    # client refusing a result, so the run ends on the raise, its text not passed on.
    found = plan(TOOLS, SETTLE)
    assert found.program is not None
    unconnected = Client(_server(_drawn(random.Random(0))))
    result = asyncio.run(
        run_on_server(found.program, TOOLS, SETTLE, {"tracking": "AB123456789IT"}, unconnected)
    )
    assert result.why == Refusal("raised", "find_parcel")
    assert result.broken == ("find_parcel raised RuntimeError",)
    assert result.refused == "find_parcel raised RuntimeError"


@pytest.mark.parametrize("url", ["http://robot.example/mcp", "https://robot.example/mcp"])
def test_a_url_of_either_scheme_is_a_server_reached_over_http(url: str) -> None:
    assert connect(url).server == url


def test_anything_but_a_url_is_a_stdio_command_split_as_a_shell_splits_it() -> None:
    parameters = connect("python -m 'my server'").server
    assert isinstance(parameters, StdioServerParameters)
    assert (parameters.command, parameters.args) == ("python", ["-m", "my server"])


def test_an_answer_is_read_as_its_structured_content_or_its_text_blocks_joined() -> None:
    declaring = read_contract(LISTING[0])
    plain = read_contract({key: held for key, held in LISTING[0].items() if key != "outputSchema"})
    image = types.ImageContent(type="image", data="aGVsbG8=", mime_type="image/png")
    texts = [types.TextContent(type="text", text="pcl_"), types.TextContent(type="text", text="1")]
    answered = types.CallToolResult(content=[texts[0], image, texts[1]])
    assert answered_value(answered, plain) == "pcl_1"
    # A tool that declares an output schema answers with structured content, a null among them.
    assert answered_value(answered, declaring) is UNSTRUCTURED
    for value in ({"id": "pcl_1"}, None):
        structured = types.CallToolResult(content=texts, structured_content=value)
        assert answered_value(structured, declaring) == value


def test_a_result_in_text_alone_for_an_output_schema_is_refused_by_its_caller() -> None:
    """`confirm` declares an output schema and answers in text alone, which the client refuses
    naming the tool: the run ends refused at it."""
    contracts = {"confirm": read_contract(CONFIRM)}
    task = read_task("confirm an order", {"order": {"type": "integer"}}, {"type": "boolean"})
    program = read_program("c1 = confirm(order=order)\nreturn c1.ok\n")

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(CONFIRM)])

    async def called(_: Any, __: types.CallToolRequestParams) -> types.CallToolResult:
        return types.CallToolResult(content=[types.TextContent(type="text", text="done")])

    async def ran() -> Any:
        server = Server("texted", on_list_tools=listed, on_call_tool=called)
        async with Client(server) as client:
            return await run_on_server(program, contracts, task, {"order": 1}, client)

    result = asyncio.run(ran())
    assert result.refused == "confirm returned a value outside its contract, refused by its caller"
    assert result.why == Refusal("result", "confirm")


_OPEN, _READ_ONLY = frozenset({"openWorldHint"}), frozenset({"readOnlyHint", "openWorldHint"})


@pytest.mark.parametrize(
    ("annotations", "refusal", "live"),
    [
        ({"destructiveHint": 0}, "the hint 'destructiveHint' is true or false, not int", _OPEN),
        ({"readOnlyHint": "yes"}, "the hint 'readOnlyHint' is true or false, not str", _READ_ONLY),
        (
            {"readOnlyHint": None},
            "the hint 'readOnlyHint' is true or false, not NoneType",
            frozenset({"destructiveHint", "openWorldHint"}),
        ),
        ({"readOnlyHint": True, "auditedHint": True}, None, _READ_ONLY),
        ({"readOnlyHint": True, "auditedHint": "x"}, None, _READ_ONLY),
        (["readOnlyHint"], "at tools[0].annotations: expected dict", None),
    ],
    ids=["zero", "yes", "null", "undeclared", "undeclared-of-no-kind", "no-object"],
)
def test_a_tool_s_hints_read_alike_from_a_library_and_a_live_listing(
    tmp_path: Path, annotations: object, refusal: str | None, live: frozenset[str] | None
) -> None:
    # A live listing is read as the mcp SDK validates it, which reads `0` as false and `"yes"` as
    # true and drops a key MCP does not declare; a library refuses a hint that is no boolean,
    # naming the tool and the hint, and reads an undeclared key as no hint, as the SDK does.
    spec = {"name": "f", "inputSchema": {"type": "object"}, "annotations": annotations}
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [spec]}), encoding="utf-8")
    if refusal is None:
        assert read_library(tmp_path).tools["f"].hints == live
    else:
        with pytest.raises(TypeError, match=re.escape(refusal)):
            read_library(tmp_path)
    if live is None:
        with pytest.raises(ValidationError):
            types.Tool.model_validate(spec)
        return

    async def listed() -> dict[str, Any]:
        async with Client(_server(_drawn(random.Random(0)))) as client:
            return await read_server(client, listing=[types.Tool.model_validate(spec)])

    assert asyncio.run(listed())["f"].hints == live


@pytest.mark.parametrize("server", ["https://robot.example/mcp", "python robot.py"])
def test_a_client_declares_a_call_s_elicitation_only_where_it_forwards_one(server: str) -> None:
    """The SDK keeps a listing it may answer again from, unless a client holds a middleware."""
    assert connect(server).middleware is None
    assert connect(server, forwards_elicitation=True).middleware == [servers.declaring]
    # What a server at a URL forgot, its client is told by an answer; a process ends its output.
    watched = connect(server, forwards_elicitation=True, ended=lambda: None).middleware or []
    assert watched[0] is servers.declaring
    assert len(watched) == 1 + server.startswith("https")


@pytest.mark.parametrize(
    ("modes", "declared"),
    [
        (None, {"elicitation": {"url": {}}, "roots": {}}),
        (frozenset(), {"roots": {}}),
        (frozenset({"form"}), {"elicitation": {"form": {}}, "roots": {}}),
        (frozenset({"url", "form"}), {"elicitation": {"form": {}, "url": {}}, "roots": {}}),
    ],
    ids=["none-set", "no-mode", "a-form", "both"],
)
def test_a_call_s_declaration_stands_for_the_client_s_elicitation_alone(
    modes: frozenset[str] | None, declared: dict[str, Any]
) -> None:
    stated = {types.CLIENT_CAPABILITIES_META_KEY: {"elicitation": {"url": {}}, "roots": {}}}
    sent = MCPMessage(
        method="tools/call",
        params={"name": "walk", "_meta": {**stated, "other": 1}},
        is_notification=False,
        context=None,
    )

    async def passed(message: MCPMessage[Any]) -> dict[str, Any]:
        return dict(message.params)

    held = servers.DECLARED.set(modes)
    try:
        params = asyncio.run(servers.declaring(sent, passed))
    finally:
        servers.DECLARED.reset(held)
    meta = {types.CLIENT_CAPABILITIES_META_KEY: declared, "other": 1}
    assert params == {"name": "walk", "_meta": meta}
