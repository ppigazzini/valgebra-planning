"""A call made round by round is made as the SDK's client makes it, one round at a time.

A server in this process answers with its state alone, as the client's own `call_tool` reads it
too; a stand-in for the client's session refuses a stale header or hands back a claimed result.
"""

from __future__ import annotations

import asyncio
import json
import math
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from mcp import Client, InputRequiredRoundsExceededError, MCPError, types
from mcp.client.streamable_http import SessionNotFoundError
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import ConnectionClosedError

from valgebra_planning import servers
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import proxy
from valgebra_planning.run import Refusal, RefusedResultError, Run, ToolError, UnansweredError
from valgebra_planning.servers import MAX_PAGES, Rounds, answered_by_server, run_on_server

WALK = {
    "name": "walk",
    "inputSchema": {
        "type": "object",
        "properties": {"place": {"type": "string"}},
        "required": ["place"],
    },
    "outputSchema": {
        "type": "object",
        "properties": {"arrived": {"type": "boolean"}},
        "required": ["arrived"],
    },
}
ARRIVES = WALK["outputSchema"]
WALKING = {"walk": read_contract(WALK)}
TASK = read_task("walk", {"p": {"type": "string"}}, {"type": "boolean"})
PROGRAM = read_program("c1 = walk(place=p)\nreturn c1.arrived\n")
QUESTION = types.ElicitRequest(
    params=types.ElicitRequestFormParams(
        message="Go?", requested_schema={"type": "object", "properties": {}}
    )
)


def _result(value: Any) -> types.CallToolResult:
    text = types.TextContent(text=json.dumps(value))
    return types.CallToolResult(content=[text], structured_content=value)


def _server(answers: list[Any], states: list[Any]) -> Server[Any]:
    """Serve a walk answering ``answers`` in turn, each round's state recorded in ``states``."""
    left = iter(answers)

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(WALK)])

    async def called(_: Any, params: types.CallToolRequestParams) -> Any:
        states.append(params.request_state)
        answer = next(left)
        if isinstance(answer, float):
            await asyncio.sleep(answer)
            return _result({"arrived": True})
        if isinstance(answer, Exception):
            raise answer
        return answer

    return Server("walker", on_list_tools=listed, on_call_tool=called)


def _state(name: str, **asked: Any) -> types.InputRequiredResult:
    return types.InputRequiredResult(request_state=name, input_requests=asked or None)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Return the seconds each wait between two rounds takes, none of them waited."""
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    timing = {"timeout": asyncio.timeout, "timeout_at": asyncio.timeout_at}
    monkeypatch.setattr(servers, "asyncio", SimpleNamespace(sleep=sleep, **timing))
    monkeypatch.setattr(servers, "_now", lambda: asyncio.get_running_loop().time() + sum(waited))
    return waited


async def _driven(rounds: Rounds) -> Any:
    while (result := await rounds.send()) is None:
        await rounds.pause()
    return result


def test_a_call_answered_with_a_state_alone_is_sent_again_with_it(waits: list[float]) -> None:
    states: list[Any] = []
    answers = [_state("s1"), _state("s2"), _state("s3"), _state("s4"), _result({"arrived": True})]

    async def made() -> Any:
        async with Client(_server(answers, states)) as client:
            return await _driven(Rounds(client, "walk", {"place": "a"}))

    assert asyncio.run(made()).structured_content == {"arrived": True}
    assert states == [None, "s1", "s2", "s3", "s4"]
    # Each wait is twice the last, up to the longest.
    assert waits == [0.05, 0.1, 0.2, 0.25]


def test_a_question_ends_the_rounds_and_a_state_resumed_begins_them() -> None:
    states: list[Any] = []

    async def made() -> Any:
        async with Client(_server([_state("s2", go=QUESTION)], states)) as client:
            return await Rounds(client, "walk", {"place": "a"}, None, "s1").send()

    asked = asyncio.run(made())
    assert asked.request_state == "s2"
    assert list(asked.input_requests) == ["go"]
    assert states == ["s1"]


@pytest.mark.usefixtures("waits")
@pytest.mark.parametrize("most", [0, 2])
def test_a_call_is_sent_again_as_often_as_its_client_allows(most: int) -> None:
    """The client's own `call_tool` makes as many rounds, and raises the same error past them."""

    async def ended(*, driven: bool) -> tuple[str, int]:
        states: list[Any] = []
        server = _server([_state("s")] * 9, states)
        async with Client(server, input_required_max_rounds=most) as client:
            given = {"place": "a"}
            ours, theirs = _driven(Rounds(client, "walk", given)), client.call_tool("walk", given)
            made, unmade = (ours, theirs) if driven else (theirs, ours)
            unmade.close()
            with pytest.raises(InputRequiredRoundsExceededError) as raised:
                await made
        # The server works on what its last state stands for.
        assert not answered_by_server(raised.value, "walk")
        return str(raised.value), len(states)

    ours, theirs = asyncio.run(ended(driven=True)), asyncio.run(ended(driven=False))
    assert ours == theirs
    assert ours[1] == most + 1


@pytest.mark.parametrize(("longest", "rounds"), [(0.05, 1), (0.06, 2), (2.0, 10), (10.0, 42)])
def test_a_call_given_a_time_is_sent_again_until_it_is_over(
    waits: list[float], longest: float, rounds: int
) -> None:
    """The time counts from the first round, and the client's own number of rounds no more."""
    client, did = _session([_state("s")] * 99, [])
    with pytest.raises(MCPError) as raised:
        asyncio.run(_driven(Rounds(client, "walk", {"place": "a"}, longest=longest)))
    assert raised.value.error.code == types.REQUEST_TIMEOUT
    assert raised.value.error.message == f"walk was not done in {longest:g} seconds"
    assert not answered_by_server(raised.value, "walk")
    assert did == ["call"] * rounds
    assert sum(waits) < longest


def test_a_wait_as_long_as_the_time_left_is_not_begun(
    waits: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next round would have no time. The clock moves by the waits alone."""
    monkeypatch.setattr(servers, "_now", lambda: 2.0**40 + sum(waits))
    client, did = _session([_state("s")] * 9, [])
    with pytest.raises(MCPError, match=r"^walk was not done in 0\.05 seconds$"):
        asyncio.run(_driven(Rounds(client, "walk", {"place": "a"}, longest=0.05)))
    assert (did, waits) == (["call"], [])


@pytest.mark.usefixtures("waits")
@pytest.mark.parametrize("through", ["rounds", "a run", "a proxy"])
def test_a_walk_of_more_rounds_than_the_client_makes_arrives_in_its_time(through: str) -> None:
    states: list[Any] = []
    server = _server([*[_state("s")] * 11, _result({"arrived": True})], states)

    async def made() -> Any:
        async with Client(server, validate_tool_results=False) as client:
            if through == "rounds":
                rounds = Rounds(client, "walk", {"place": "a"}, longest=60)
                return (await _driven(rounds)).structured_content
            if through == "a run":
                ran = await run_on_server(
                    PROGRAM, WALKING, TASK, {"p": "a"}, client, max_timeout_seconds=60
                )
                return {"arrived": ran.value}
            listing = (await client.list_tools()).tools
            front = proxy(client, listing, WALKING, max_timeout_seconds=60)
            async with Client(front) as agent:
                return (await agent.call_tool("walk", {"place": "a"})).structured_content

    assert asyncio.run(made()) == {"arrived": True}
    assert len(states) == 12


@pytest.mark.parametrize("silence", [None, 30.0])
def test_a_round_still_out_as_the_time_ends_is_given_up(silence: float | None) -> None:
    """A second round is silent: the time in all ends it, whatever a round alone may take."""
    answers: list[Any] = [_state("s"), 30.0]

    async def ended() -> tuple[str, float]:
        loop = asyncio.get_running_loop()
        async with Client(_server(answers, []), read_timeout_seconds=silence) as client:
            begun = loop.time()
            with pytest.raises(MCPError) as raised:
                await _driven(Rounds(client, "walk", {"place": "a"}, longest=0.3))
            return raised.value.error.message, loop.time() - begun

    said, took = asyncio.run(ended())
    assert said == "walk was not done in 0.3 seconds"
    assert 0.25 < took < 5


@pytest.mark.usefixtures("waits")
def test_a_call_that_only_reads_leaves_a_reading_fresh_past_each_of_its_rounds() -> None:
    far = {"type": "object", "properties": {"far": {"type": "number"}}, "required": ["far"]}
    listing: list[dict[str, Any]] = [
        {"name": name, "inputSchema": takes, "outputSchema": far}
        | {"annotations": {"readOnlyHint": name != "grasp"}}
        for name, takes in {"measure": {"type": "object"}, "look": far, "grasp": far}.items()
    ]
    rule = read_flow(
        {
            "name": "measured",
            "sources": ["measure"],
            "sink": {"tool": "grasp", "argument": "far"},
            "only": True,
            "fresh": True,
        }
    )
    states = [_state("s1"), _state("s2")]

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in listing])

    async def called(_: Any, params: types.CallToolRequestParams) -> Any:
        return states.pop() if params.name == "look" and states else _result({"far": 0.4})

    async def session() -> list[Any]:
        robot = Server("robot", on_list_tools=listed, on_call_tool=called)
        contracts = {tool["name"]: read_contract(tool) for tool in listing}
        async with Client(robot) as client:
            front = proxy(client, (await client.list_tools()).tools, contracts, flows=[rule])
            async with Client(front) as agent:
                calls = [("measure", {}), ("look", {"far": 1}), ("grasp", {"far": 0.4})]
                return [await agent.call_tool(*call) for call in calls]

    assert [answer.is_error for answer in asyncio.run(session())] == [False] * 3
    assert states == []


def _session(answers: list[Any], pages: list[Any], **client: Any) -> tuple[Any, list[str]]:
    """Return a client answering its calls with ``answers`` and its listings with ``pages``."""
    did: list[str] = []
    answered, listed = iter(answers), iter(pages)

    async def call_tool(*_: Any, allow_claimed: bool, **__: Any) -> Any:
        did.append("call" if allow_claimed is True else "call, no extension's result taken")
        answer = next(answered)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def list_tools(*, cursor: str | None, cache_mode: str) -> Any:
        did.append(f"list {cursor} {cache_mode}")
        page = next(listed)
        if isinstance(page, Exception):
            raise page
        names, following = page
        tools = [SimpleNamespace(name=name) for name in names]
        return SimpleNamespace(tools=tools, next_cursor=following)

    settings = {
        "protocol_version": "2026-07-28",
        "read_timeout_seconds": None,
        "input_required_max_rounds": 10,
        "extensions": None,
        "validate_tool_results": True,
    }
    session = SimpleNamespace(call_tool=call_tool)
    return SimpleNamespace(**settings | client, session=session, list_tools=list_tools), did


STALE = MCPError(types.HEADER_MISMATCH, "stale")


@pytest.mark.parametrize(
    ("pages", "listed"),
    [
        ([(["walk"], "p2")], ["list None refresh"]),
        ([(["stop"], "p2"), (["walk"], None)], ["list None refresh", "list p2 refresh"]),
        ([(["stop"], None)], ["list None refresh"]),
    ],
    ids=["first-page", "second-page", "not-listed"],
)
def test_a_call_whose_headers_are_stale_is_sent_once_more_past_a_new_listing(
    pages: list[Any], listed: list[str]
) -> None:
    client, did = _session([STALE, _result({"arrived": True})], pages)
    result = asyncio.run(_driven(Rounds(client, "walk", {})))
    assert result.structured_content == {"arrived": True}
    assert did == ["call", *listed, "call"]


def test_a_stale_listing_with_no_end_is_read_so_many_pages_and_no_more() -> None:
    client, did = _session([STALE, _result({})], [(["stop"], "p")] * 200)
    asyncio.run(_driven(Rounds(client, "walk", {})))
    assert len(did) == MAX_PAGES + 2


@pytest.mark.parametrize(
    ("answers", "pages", "version"),
    [
        ([STALE, STALE], [(["walk"], None)], "2026-07-28"),
        ([STALE], [MCPError(-32603, "down")], "2026-07-28"),
        ([STALE], [TimeoutError()], "2026-07-28"),
        ([STALE], [ValueError("no page")], "2026-07-28"),
        ([STALE], [], "2025-11-25"),
    ],
    ids=["twice", "no-listing", "slow-listing", "a-bad-listing", "an-older-server"],
)
def test_a_refusal_of_the_headers_is_raised_where_no_new_listing_answers_it(
    answers: list[Any], pages: list[Any], version: str
) -> None:
    client, _ = _session(answers, pages, protocol_version=version)
    with pytest.raises(MCPError) as raised:
        asyncio.run(_driven(Rounds(client, "walk", {})))
    assert raised.value is STALE
    assert answered_by_server(raised.value, "walk")


#: How the client refuses a result against its tool's output schema.
REFUSED = "Invalid structured content returned by tool walk: 7"


def test_a_listing_read_anew_is_waited_for_as_long_as_any_request() -> None:
    client, _ = _session([STALE], [], read_timeout_seconds=0.01)

    async def list_tools(**_: Any) -> None:
        await asyncio.sleep(60)

    client.list_tools = list_tools
    with pytest.raises(MCPError) as raised:
        asyncio.run(_driven(Rounds(client, "walk", {})))
    assert raised.value is STALE


@pytest.mark.parametrize(
    ("answer", "raises", "says", "over"),
    [
        (MCPError(-32603, "down"), UnansweredError, "walk did not answer: down", True),
        (
            MCPError(types.REQUEST_TIMEOUT, "late"),
            UnansweredError,
            "walk did not answer: late",
            False,
        ),
        (
            _state("s", go=QUESTION),
            UnansweredError,
            "walk did not answer: it asked for input, which a run gives none of",
            True,
        ),
        (RuntimeError(REFUSED), RefusedResultError, "walk", None),
        (
            types.CallToolResult(
                content=[
                    types.TextContent(text="no "),
                    types.ImageContent(data="", mime_type="image/png"),
                    types.TextContent(text="way"),
                ],
                is_error=True,
            ),
            ToolError,
            "no way",
            None,
        ),
        (types.CallToolResult(content=[]), RefusedResultError, "walk", None),
    ],
    ids=["refused", "timed-out", "a-question", "a-result-refused", "an-error", "no-structure"],
)
def test_a_call_a_run_makes_fails_by_what_its_server_said(
    answer: Any, raises: type[Exception], says: str, *, over: bool | None
) -> None:
    async def made() -> Any:
        client, did = _session([answer], [])
        listed = {"name": "walk", "inputSchema": {"type": "object"}, "outputSchema": ARRIVES}
        try:
            return await servers._tool(client, "walk", read_contract(listed))()
        finally:
            # No listing is read for a call whose headers no server refused.
            assert did == ["call"]

    with pytest.raises(raises) as raised:
        asyncio.run(made())
    assert str(raised.value) == says
    assert getattr(raised.value, "over", None) is over


def test_a_result_a_run_s_client_reads_as_another_is_refused_naming_where() -> None:
    """Python reads `1e999` as an infinity, which JSON writes as null: the proxy refuses it too."""
    listed = {
        "name": "walk",
        "inputSchema": {"type": "object"},
        "outputSchema": {"type": "object", "properties": {"at": {"type": "number"}}},
    }

    async def made(value: Any) -> Any:
        client, _ = _session([_result({"at": value})], [])
        return await servers._tool(client, "walk", read_contract(listed))()

    async def worked() -> Any:
        client, did = _session([_state("s"), _result({"at": -math.inf})], [])
        begun = await servers._tool(client, "walk", read_contract(listed))()
        try:
            return await begun.again()
        finally:
            assert did == ["call", "call"]

    assert asyncio.run(made(5e-324)) == {"at": 5e-324}
    # A later round's result is held to the same contract.
    with pytest.raises(RefusedResultError) as raised:
        asyncio.run(worked())
    assert (str(raised.value), raised.value.number) == ("walk", "at: ")
    with pytest.raises(RefusedResultError) as raised:
        asyncio.run(made(-math.inf))
    assert (str(raised.value), raised.value.number) == ("walk", "at: ")


@pytest.mark.parametrize("unopened", [True, False], ids=["not-sent", "lost"])
def test_a_call_a_run_makes_says_whether_its_server_was_handed_it(*, unopened: bool) -> None:
    error = ConnectionClosedError(types.CONNECTION_CLOSED, "closed")
    error.__cause__ = httpx2.ConnectError("refused") if unopened else httpx2.ReadError("cut")

    async def made() -> Any:
        client, _ = _session([error], [])
        return await servers._tool(client, "walk", WALKING["walk"])(place="a")

    with pytest.raises(UnansweredError) as raised:
        asyncio.run(made())
    assert (raised.value.sent, raised.value.over) == (not unopened, False)


def test_a_report_is_relayed_to_who_listens_and_a_number_past_the_floats_is_none() -> None:
    told: list[float] = []
    asked: list[Any] = []

    async def heard(progress: float, _: float | None) -> None:
        told.append(progress)

    async def call_tool(*_: Any, progress_callback: Any, **__: Any) -> Any:
        asked.append(progress_callback)
        if progress_callback is not None:
            for progress in (0.5, math.inf, math.nan, 0.5, 1.0):
                await progress_callback(progress, None, "text")
        return _result({"arrived": True})

    client, _ = _session([], [])
    client.session.call_tool = call_tool
    asyncio.run(Rounds(client, "walk", {}, heard=heard).send())
    assert told == [0.5, 1.0]
    # No one listens, so the server is asked for no report.
    asyncio.run(Rounds(client, "walk", {}).send())
    assert asked[1:] == [None]


def test_a_call_whose_headers_are_stale_again_later_reads_the_listing_again() -> None:
    answers = [STALE, _state("s"), STALE, _result({})]
    client, did = _session(answers, [(["walk"], None)] * 2)
    asyncio.run(_driven(Rounds(client, "walk", {})))
    assert [what.split()[0] for what in did] == ["call", "list", "call", "call", "list", "call"]


class Job(types.Result):
    """What a server answers a call it finishes later with."""

    job: str


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_a_result_an_extension_claims_is_finished_by_it(*, checked: bool, failed: bool) -> None:
    seen: list[Any] = []
    final = types.CallToolResult(content=[], is_error=failed)

    async def resolve(result: Any, context: Any) -> Any:
        assert context.session is client.session
        seen.append((result.job, context.tool_name, context.read_timeout_seconds))
        return final

    async def validate(name: str, result: Any) -> None:
        seen.append((name, result))

    claims = [SimpleNamespace(model=types.Result), SimpleNamespace(model=Job, resolve=resolve)]
    extensions = [SimpleNamespace(claims=lambda: ()), SimpleNamespace(claims=lambda: claims)]
    client, _ = _session([Job(job="j1")], [], extensions=extensions, validate_tool_results=checked)
    client.session.validate_tool_result = validate
    assert asyncio.run(_driven(Rounds(client, "walk", {}))) is final
    assert seen == [("j1", "walk", None), *([("walk", final)] if checked and not failed else [])]


#: How the client refuses a tool's result in text alone.
UNSTRUCTURED = "Tool {} has an output schema but did not return structured content"


@pytest.mark.parametrize(
    ("error", "ended"),
    [
        (MCPError(types.INTERNAL_ERROR, "down"), True),
        (MCPError(types.REQUEST_TIMEOUT, "no answer"), False),
        (MCPError(types.CONNECTION_CLOSED, "closed"), False),
        (InputRequiredRoundsExceededError(10), False),
        (RuntimeError(REFUSED), True),
        (RuntimeError(UNSTRUCTURED.format("walk")), True),
        (RuntimeError(UNSTRUCTURED.format("stop")), False),
        (RuntimeError("not connected"), False),
        (asyncio.CancelledError(), False),
    ],
    ids=str,
)
def test_an_error_is_an_answer_where_the_server_gave_one(
    error: BaseException, *, ended: bool
) -> None:
    assert answered_by_server(error, "walk") is ended


LAPSING = read_policy(
    {
        "name": "a walk within a minute of a yes",
        "initial": "asked",
        "bad": ["violated"],
        "transitions": [
            {"from": "asked", "after_s": 60, "to": "lapsed"},
            {"from": "lapsed", "tool": "walk", "to": "violated"},
        ],
    }
)
OWED = read_policy(
    {
        "name": "a walk is reported",
        "initial": "idle",
        "bad": [],
        "pending": ["walked"],
        "transitions": [
            {"from": "idle", "tool": "walk", "result": {"type": "object"}, "to": "walked"}
        ],
    }
)


@pytest.mark.parametrize(
    ("answers", "seconds", "sent", "why"),
    [
        ([_state("s1"), _state("s2"), _result({"arrived": True})], 1, 3, None),
        (
            [_state("s1"), _state("s2"), _result({"arrived": True})],
            40,
            2,
            Refusal("policy", "walk", lapsed=True),
        ),
        ([_state("s1", go=QUESTION)], 1, 1, Refusal("error", "walk")),
        ([MCPError(-32000 - 603, "down")], 1, 1, Refusal("error", "walk")),
        ([_state("s1"), 5.0], 1, 2, Refusal("error", "walk")),
    ],
    ids=["answered", "lapsed", "a-question", "a-protocol-error", "timed-out"],
)
def test_a_run_on_a_server_makes_each_round_where_its_policies_admit_it(
    answers: list[Any], seconds: float, sent: int, why: Refusal | None
) -> None:
    """A server working on a call answers it with its state alone and is sent it again, each time
    where the yes it was sent under still stands."""
    states: list[Any] = []

    async def ran() -> Run:
        async with Client(_server(list(answers), states), read_timeout_seconds=0.3) as client:
            return await run_on_server(
                PROGRAM,
                WALKING,
                TASK,
                {"p": "a"},
                client,
                policies=[LAPSING],
                clock=lambda: seconds * len(states),
            )

    result = asyncio.run(ran())
    assert states == [None, "s1", "s2"][:sent]
    assert result.why == why
    assert result.value is (True if why is None else None)


def test_a_round_that_ended_past_a_time_limit_is_the_last() -> None:
    """A walk is over in a minute, and the server answers its first round after 61 seconds."""
    states: list[Any] = []
    steps = [
        {"from": "idle", "tool": "walk", "to": "moving"},
        {"from": "moving", "after_s": 60, "to": "late"},
    ]
    policy = {"name": "a minute", "initial": "idle", "bad": ["late"], "transitions": steps}

    async def ran() -> Run:
        async with Client(_server([_state("s1"), _state("s2")], states)) as client:
            return await run_on_server(
                PROGRAM,
                WALKING,
                TASK,
                {"p": "a"},
                client,
                policies=[read_policy(policy)],
                clock=lambda: 61.0 * len(states),
            )

    result = asyncio.run(ran())
    assert (states, result.refused) == ([None], "a minute: a state lapsed into late")
    assert result.why == Refusal("policy", "walk", lapsed=True)


#: The server knows the client's session no more: it is handed no call.
UNKNOWN = SessionNotFoundError(types.INVALID_REQUEST, "unknown")


@pytest.mark.usefixtures("waits")
@pytest.mark.parametrize(
    ("answers", "lost"),
    [
        ([MCPError(types.INTERNAL_ERROR, "down")], None),
        ([MCPError(types.REQUEST_TIMEOUT, "no answer")], "walk"),
        ([UNKNOWN], None),
        ([_state("s1"), UNKNOWN], "walk"),
        ([_state("s1"), MCPError(types.INTERNAL_ERROR, "down")], None),
        ([_state("s1"), _state("s2", go=QUESTION)], None),
        ([_state("s")] * 3, "walk"),
    ],
    ids=[
        "over",
        "lost",
        "unsent",
        "worked-on",
        "worked-on-then-over",
        "worked-on-then-asks",
        "worked-on-past-its-rounds",
    ],
)
def test_a_run_on_a_server_tells_a_call_that_is_over_from_one_that_may_act_yet(
    answers: list[Any], lost: str | None
) -> None:
    """A server that answered with its state alone may walk on, whatever becomes of a later round
    but an answer."""
    program = read_program(
        "try:\n    c1 = walk(place=p)\nexcept ToolError:\n    stop(p)\nreturn c1.arrived\n"
    )

    client, _ = _session(answers, [], input_required_max_rounds=2)
    asked = run_on_server(program, WALKING, TASK, {"p": "a"}, client, policies=[OWED])
    unsent = answers[0] is UNKNOWN
    assert asyncio.run(asked).why == (None if unsent else Refusal("policy", lost=lost))
