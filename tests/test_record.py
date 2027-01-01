"""What a gate tells of each call it reads: how it ended, what refused it, and no value of it."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import shutil
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import httpx2
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mcp import Client, InputRequiredRoundsExceededError, MCPError, types
from mcp.client.context import ClientRequestContext
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import ConnectionClosedError
from test_gate_middleware import (
    ANSWERS,
    EACH_NO_MAIL,
    LISTING,
    NO_MAIL_AFTER_A_LOOK,
    NO_NOTE_MAILED,
    TOOLS,
    _calls,
    _gated,
    _policy,
    _said,
    _served,
    _server,
    _tool,
)

from valgebra_planning import proxy as proxy_module
from valgebra_planning.contracts import read_contract, read_postcondition
from valgebra_planning.library import digest
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import (
    Call,
    GateMiddleware,
    Record,
    Refusal,
    _answered_input,
    _Caller,
    _checked,
    _gate,
    read_proxy,
)

#: What a caller or a server writes, which no record holds.
VALUE = "v-4417"
LOG = "valgebra_planning.proxy"
YES = {
    "type": "object",
    "properties": {"yes": {"type": "boolean"}},
    "required": ["yes"],
    "additionalProperties": False,
}

#: The kinds of answer a server gives, the text of each holding the value no record may.
KINDS: dict[str, Any] = {
    "kept": None,
    "outside": {"found": VALUE},
    "bare": types.CallToolResult(content=[types.TextContent(text=VALUE)]),
    "error": types.CallToolResult(content=[types.TextContent(text=VALUE)], is_error=True),
}


def _told(calls: list[tuple[str, dict[str, Any]]], **rules: Any) -> list[Record]:
    """Return what a gate in a server records of ``calls``, made one after the other."""
    told: list[Record] = []
    answers = rules.pop("answers", {})
    _calls(_gated([], ANSWERS | answers, record=told.append, **rules), *calls)
    return told


LOOK, MAIL = ("look", {"floor": 1}), ("mail", {"body": VALUE})
ONLY_A_NOTE_MAILED = replace(NO_NOTE_MAILED, name="a mail holds a note", only=True)
#: The last of some calls, the rules they are made under, and what is recorded of it.
ENDS: dict[str, tuple[list[tuple[str, dict[str, Any]]], dict[str, Any], Record]] = {
    "answered": ([LOOK], {}, Record(None, "look", "answered")),
    "a tool unlisted": ([(VALUE, {})], {}, Record(None, None, "refused", "tools")),
    "arguments outside": (
        [("look", {"floor": 10})],
        {},
        Record(None, "look", "refused", "input schema", "floor: maximum 9"),
    ),
    "a key of the caller's": (
        [("look", {"floor": 1, VALUE: 1})],
        {},
        Record(None, "look", "refused", "input schema", "*: additionalProperties"),
    ),
    "a policy": (
        [LOOK, MAIL],
        {"policies": [NO_MAIL_AFTER_A_LOOK]},
        Record(None, "mail", "refused", "policy no mail after a look"),
    ),
    "a flow": (
        [("note", {}), MAIL],
        {"flows": [NO_NOTE_MAILED], "answers": {"note": {"text": VALUE}}},
        Record(None, "mail", "refused", "flow a mail holds no note"),
    ),
    "a flow holding one source": (
        [("mail", {"body": VALUE})],
        {"flows": [ONLY_A_NOTE_MAILED]},
        Record(None, "mail", "refused", "flow a mail holds a note"),
    ),
    "a tool not offered": (
        [LOOK],
        {"principal": lambda _: "ann", "offers": lambda _: ["mail"]},
        Record("ann", "look", "refused", "offers"),
    ),
    "a principal's call": (
        [MAIL],
        {"principal": lambda _: "ann", "offers": lambda _: ["mail"]},
        Record("ann", "mail", "answered"),
    ),
    "a result outside": (
        [LOOK],
        {"answers": {"look": {"seen": 4417}}},
        Record(None, "look", "withheld", "output schema", "seen: type string"),
    ),
    "no structured result": (
        [LOOK],
        {"answers": {"look": KINDS["bare"]}},
        Record(None, "look", "withheld", "output schema"),
    ),
    "a server's error": (
        [LOOK],
        {"answers": {"look": KINDS["error"]}},
        Record(None, "look", "error"),
    ),
}


@pytest.mark.parametrize(("calls", "rules", "last"), ENDS.values(), ids=ENDS)
def test_a_record_says_how_a_call_ended_and_what_refused_it(
    calls: list[tuple[str, dict[str, Any]]], rules: dict[str, Any], last: Record
) -> None:
    told = _told(calls, **rules)
    assert len(told) == len(calls)
    assert told[-1] == last
    assert {each.outcome for each in told[:-1]} <= {"answered"}


def test_a_call_of_a_caller_nothing_names_is_recorded_as_refused_for_it() -> None:
    told: list[Record] = []
    server = _gated([], policies=[EACH_NO_MAIL], record=told.append)

    async def session() -> None:
        async with _served(server) as client, client() as nobody:
            await nobody.call_tool(*LOOK)

    asyncio.run(session())
    assert told == [Record(None, "look", "refused", "principal")]


def test_a_call_whose_caller_was_not_read_is_recorded_as_not_made() -> None:
    def failing(_: Any) -> str:
        message = "the login's store is down"
        raise RuntimeError(message)

    told: list[Record] = []
    server = _gated([], principal=failing, record=told.append)

    async def session() -> None:
        async with Client(server) as client:
            with pytest.raises((MCPError, RuntimeError)):
                await client.call_tool(*LOOK)

    asyncio.run(session())
    assert told == [Record(None, "look", "unsent")]


def _found(listing: list[dict[str, Any]], *calls: tuple[str, Any], **rules: Any) -> list[Record]:
    """Return what is recorded of calls on ``listing``'s tools, each given a value and its answer.

    ``reads`` is what a library says of a result beside its schema, and ``claims`` are the
    postconditions the gate holds the reads of the tools to.
    """
    told: list[Record] = []
    left = iter([value for _, value in calls])

    async def answer() -> dict[str, Any]:
        return {"id": next(left)}

    reads = rules.get("reads", {})
    contracts = {tool["name"]: read_contract(tool, **reads) for tool in listing}
    claims = [read_postcondition(claim, contracts) for claim in rules.get("claims", ())]
    server = _server([], dict.fromkeys(contracts, answer), listing)
    gate = GateMiddleware(contracts, postconditions=claims, record=told.append)
    server.middleware.append(gate)
    _calls(server, *[(tool, {"id": VALUE}) for tool, _ in calls])
    return told


def test_a_record_names_the_rule_an_answer_breaks_beside_other_calls() -> None:
    text = {"type": "string"}
    find = _tool("find", {"id": text}, {"id": text}, reads=True)
    assert _found([find], ("find", "other"), reads={"echoes": {"id": "id"}}) == [
        Record(None, "find", "withheld", "echoes")
    ]
    make = _tool("make", {"id": text}, {"id": text})
    assert _found([make], *[("make", VALUE)] * 2, reads={"mints": ["id"]}) == [
        Record(None, "make", "answered"),
        Record(None, "make", "withheld", "mints"),
    ]
    claim = {
        "after": "make",
        "read": "find",
        "with": {"id": "id"},
        "shows": {"properties": {"id": {"const": "made"}}},
    }
    assert _found([find, make], ("make", VALUE), ("find", VALUE), claims=[claim]) == [
        Record(None, "make", "answered"),
        Record(None, "find", "withheld", "postcondition of make on find"),
    ]


def _question() -> types.InputRequiredResult:
    """Return what a server asks a person in place of an answer, each text of it its own."""
    form = types.ElicitRequestFormParams(message=VALUE, requested_schema=YES)
    asked = {"sure": types.ElicitRequest(params=form)}
    return types.InputRequiredResult(input_requests=asked, request_state=VALUE)


#: What a server answers a call that asks for a person's input with, and what is recorded.
ASKED = {
    "a form named": ({"ask": {"form": YES}}, True, ["asked", "answered"], [None, None]),
    "a form not named": ({}, True, ["withheld"], ["forwardsElicitation"]),
    "no form taken": ({"ask": {"form": YES}}, False, ["withheld"], ["forwardsElicitation"]),
}


@pytest.mark.parametrize(("named", "takes", "outcomes", "rules"), ASKED.values(), ids=ASKED)
def test_a_record_tells_a_question_passed_on_from_one_withheld(
    named: dict[str, Any],
    *,
    takes: bool,
    outcomes: list[str],
    rules: list[str | None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    told: list[Record] = []
    left = iter([_question(), ANSWERS["ask"]])

    async def ask() -> Any:
        return next(left)

    async def said(
        context: ClientRequestContext, params: Any
    ) -> types.ElicitResult | types.ErrorData:
        assert context is not None
        assert params.message.endswith(VALUE)
        return types.ElicitResult(action="accept", content={"yes": True})

    server = _gated([], ANSWERS | {"ask": ask}, forwards_elicitation=named, record=told.append)

    async def session() -> None:
        async with Client(server, elicitation_callback=said if takes else None) as client:
            lacking = contextlib.nullcontext() if takes or not named else pytest.raises(MCPError)
            with lacking:
                await client.call_tool("ask", {"question": VALUE})

    asyncio.run(session())
    assert not caplog.records
    assert [each.outcome for each in told] == outcomes
    assert [each.rule for each in told] == rules
    assert VALUE not in repr(told)


def test_a_question_withheld_and_an_answer_to_none_open_name_what_forwards_one() -> None:
    async def asking(*_: Any) -> Any:
        return _question()

    gate = _gate(TOOLS)
    params = types.CallToolRequestParams(name="ask", arguments={"question": VALUE})
    ended = asyncio.run(_checked(gate, asking, params, _Caller(frozenset({"form"}))))
    assert ended.refused is not None
    assert (ended.outcome, ended.refused) == ("withheld", "ask")
    assert ended.refused.rule == "forwardsElicitation"
    refused = gate.overruled(Call("ask", {}, frozenset(), []))
    assert refused is not None
    assert refused.rule == "forwardsElicitation"


def test_an_answer_outside_the_schema_it_was_asked_under_names_what_forwards_one() -> None:
    gate = _gate(TOOLS, forwards_elicitation={"ask": {"form": YES}})
    call = Call("ask", {"question": VALUE}, frozenset(), [])
    asked = gate.forwarded(call, _question(), frozenset({"form"}))
    assert isinstance(asked, types.InputRequiredResult)
    given: Any = {"sure": types.ElicitResult(action="accept", content={"yes": VALUE})}
    refused = _answered_input(
        gate,
        types.CallToolRequestParams(
            name="ask", arguments={}, input_responses=given, request_state=asked.request_state
        ),
    )
    assert isinstance(refused, Refusal)
    assert refused.rule == "forwardsElicitation"


def test_an_answer_to_no_question_is_refused_by_what_the_library_forwards() -> None:
    told: list[Record] = []
    server = _gated([], forwards_elicitation={"ask": {"form": YES}}, record=told.append)

    async def session() -> None:
        async with Client(server) as client:
            answers: types.InputResponses = {
                "sure": types.ElicitResult(action="accept", content={"yes": True})
            }
            await client.session.call_tool("ask", {"question": "?"}, input_responses=answers)

    asyncio.run(session())
    assert told == [Record(None, "ask", "refused", "forwardsElicitation")]


def _ended(answers: dict[str, Any], drive: Callable[[Client], Any], **rules: Any) -> list[Any]:
    """Return what is recorded of the calls ``drive`` makes on a gate in a server."""
    told: list[Record] = []
    server = _gated([], ANSWERS | answers, record=told.append, **rules)

    async def session() -> None:
        async with Client(server) as client:
            await drive(client)
            # A server is told of a call given up on past the client's own way on.
            for _ in range(200):
                if len(told) >= 2:
                    break
                await asyncio.sleep(0.01)

    asyncio.run(asyncio.wait_for(session(), 20))
    return told


def test_a_call_given_up_on_is_recorded_as_sent_or_not() -> None:
    """One out may act yet; one that waited its turn was never made."""
    walking = asyncio.Event()

    async def walk() -> Any:
        walking.set()
        await asyncio.Event().wait()

    async def drive(client: Client) -> None:
        out = asyncio.create_task(client.call_tool("walk", {"to": VALUE}))
        await walking.wait()
        waits = asyncio.create_task(client.call_tool("mail", {"body": VALUE}))
        await asyncio.sleep(0.05)
        for call in (waits, out):
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            await asyncio.sleep(0.05)

    told = _ended({"walk": walk}, drive, policies=[_policy("in turn", "walk", "mail")])
    assert told == [Record(None, "mail", "unsent"), Record(None, "walk", "unanswered")]


def _cut(cause: Exception) -> MCPError:
    error = ConnectionClosedError(types.CONNECTION_CLOSED, VALUE)
    error.__cause__ = cause
    return error


def _lacking(**modes: dict[str, Any]) -> MCPError:
    """Return a server's refusal of a client that declares none of ``modes`` of elicitation."""
    needed = {"requiredCapabilities": {"elicitation": modes}}
    return MCPError(types.MISSING_REQUIRED_CLIENT_CAPABILITY, VALUE, needed)


#: How a call a proxy sends on ends with no result, and what is recorded.
FAILED: dict[str, tuple[Exception, str, str | None]] = {
    "no server there": (_cut(httpx2.ConnectError(VALUE)), "unsent", None),
    "cut": (_cut(httpx2.ReadError(VALUE)), "unanswered", None),
    "too late": (MCPError(types.REQUEST_TIMEOUT, VALUE), "unanswered", None),
    "a protocol error": (MCPError(types.INVALID_PARAMS, VALUE), "error", None),
    "too many rounds": (InputRequiredRoundsExceededError(10), "unanswered", None),
    "a result its client refuses": (
        RuntimeError(f"Invalid structured content returned by tool ask: {VALUE}"),
        "withheld",
        "output schema",
    ),
    "a form its client does not take": (_lacking(form={}), "withheld", "forwardsElicitation"),
}


@pytest.mark.parametrize(("error", "outcome", "rule"), FAILED.values(), ids=FAILED)
def test_a_record_tells_a_call_that_may_act_yet_from_one_that_ended(
    error: Exception, outcome: str, rule: str | None
) -> None:
    gate = _gate(TOOLS, forwards_elicitation={"ask": {"form": YES}})

    async def failing(*_: Any) -> Any:
        raise error

    params = types.CallToolRequestParams(name="ask", arguments={"question": VALUE})
    ended = asyncio.run(_checked(gate, failing, params, _Caller(frozenset())))
    assert ended.outcome == outcome
    assert (None if ended.refused is None else ended.refused.rule) == rule
    # What is told of a question withheld is the tool that asked, and no text of its server's.
    assert rule != "forwardsElicitation" or ended.refused == "ask"


def test_a_result_no_client_reads_as_it_is_is_recorded_by_its_schema() -> None:
    """A number the wire writes as null is named by its place, and a key read closed by none."""
    number = _tool("measure", {}, {"at": {"type": "number"}})
    keyed = {**number, "outputSchema": {"type": "object", "properties": {"at": {}}}}
    ended = []
    for listed, value, closed in (
        (number, {"at": float("inf")}, False),
        (keyed, {"at": 1, VALUE: 1}, True),
    ):
        contracts = {"measure": read_contract(listed, closed_results=closed)}

        async def answering(*_: Any, value: Any = value) -> Any:
            return types.CallToolResult(content=[], structured_content=value)

        params = types.CallToolRequestParams(name="measure", arguments={})
        checking = _checked(_gate(contracts), answering, params, _Caller(frozenset()))
        ended.append(asyncio.run(checking))
    refused = [each.refused for each in ended if each.refused is not None]
    assert [each.outcome for each in ended] == ["withheld", "withheld"]
    assert [(each.rule, each.where) for each in refused] == [
        ("output schema", "at: a number read as null"),
        ("output schema", None),
    ]


def test_a_call_overtaken_by_a_stop_is_recorded_as_refused_by_what_preempts() -> None:
    walking, stopped = asyncio.Event(), asyncio.Event()

    async def walk() -> dict[str, Any]:
        walking.set()
        await stopped.wait()
        return ANSWERS["walk"]

    async def stop() -> dict[str, Any]:
        stopped.set()
        return ANSWERS["stop"]

    async def drive(client: Client) -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(client.call_tool("walk", {"to": VALUE}))
            await walking.wait()
            group.create_task(client.call_tool("walk", {"to": VALUE}))
            await asyncio.sleep(0.05)
            await client.call_tool("stop", {})

    rules = {"policies": [_policy("in turn", "walk", "mail")], "preempts": ["stop"]}
    told = _ended({"walk": walk, "stop": stop}, drive, **rules)
    assert sorted(told, key=lambda each: (each.tool or "", each.outcome)) == [
        Record(None, "stop", "answered"),
        Record(None, "walk", "answered"),
        Record(None, "walk", "refused", "preempts"),
    ]


def test_a_gate_past_a_bad_state_records_the_state_it_stops_at() -> None:
    """A result that breaks a policy is withheld, and each call after it refused."""
    bad = {"from": "clean", "tool": "ask", "to": "broken"}
    guard = {"properties": {"yes": {"const": False}}, "required": ["yes"]}
    spec = {
        "name": "a no ends it",
        "initial": "clean",
        "bad": ["broken"],
        "transitions": [bad | {"result": guard}],
    }
    calls = [("ask", {"question": VALUE}), LOOK]
    told = _told(calls, policies=[read_policy(spec)], answers={"ask": {"yes": False}})
    assert told == [
        Record(None, "ask", "withheld", "policy a no ends it"),
        Record(None, "look", "refused", "policy a no ends it", "broken"),
    ]


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from([*TOOLS, VALUE]),
            st.dictionaries(
                st.sampled_from(["floor", "body", "to", "question", VALUE]),
                st.sampled_from([1, 10, VALUE, {VALUE: VALUE}, [VALUE]]),
                max_size=2,
            ),
            st.sampled_from(list(KINDS)),
        ),
        max_size=6,
    )
)
@example([("look", {"floor": 1}, kind) for kind in KINDS])
def test_each_call_is_told_of_once_with_no_value_of_it(
    calls: list[tuple[str, dict[str, Any], str]],
) -> None:
    """The gate's answer and its record say one thing, whatever a call and its result hold."""
    told: list[Record] = []
    made: list[Any] = []
    kinds = iter([kind for *_, kind in calls])
    kind = ""

    async def answer(name: str) -> Any:
        return ANSWERS[name] if kind == "kept" else KINDS[kind]

    answers = {name: partial(answer, name) for name in TOOLS}
    rules = {"policies": [NO_MAIL_AFTER_A_LOOK], "flows": [NO_NOTE_MAILED]}
    server = _gated(made, answers, record=told.append, **rules)

    async def session() -> None:
        nonlocal kind
        async with Client(server) as client:
            for tool, arguments, _ in calls:
                kind, reached = next(kinds), len(made)
                answered = await client.call_tool(tool, arguments)
                each = told[-1]
                assert (each.outcome == "refused") == (len(made) == reached)
                assert (each.outcome == "answered") == (not answered.is_error)
                assert (each.rule is None) == (each.outcome in ("answered", "error"))
                assert each.tool == (tool if tool in TOOLS else None)

    asyncio.run(session())
    assert len(told) == len(calls)
    assert VALUE not in repr(told)
    assert VALUE not in "".join(each.line for each in told)


def test_a_record_that_raises_is_logged_and_the_call_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def raising(_: Record) -> None:
        message = "the disk is full"
        raise OSError(message)

    with caplog.at_level(logging.DEBUG, LOG):
        [looked] = _calls(_gated([], record=raising), LOOK)
    assert looked.structured_content == ANSWERS["look"]
    line, whole = (each for each in caplog.records if each.name == LOG)
    assert (line.levelno, line.getMessage()) == (logging.ERROR, "record raised OSError")
    assert line.exc_info is None
    assert whole.levelno == logging.DEBUG
    assert whole.exc_info
    assert isinstance(whole.exc_info[1], OSError)


async def _once(left: Iterator[Any]) -> Any:
    """Return the next of ``left``, what a tool answers one round after another."""
    return next(left)


def test_the_log_has_each_call_not_answered_where_nothing_records_them(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A line names no principal, whom the server alone may write down, and no caller's text."""
    question = types.InputRequiredResult(request_state=VALUE)
    rules: dict[str, Any] = {
        "policies": [NO_MAIL_AFTER_A_LOOK],
        "principal": lambda _: "ann",
        "answers": ANSWERS | {"walk": lambda: _once(left)},
    }
    left = iter([question, ANSWERS["walk"]])
    # A question passed on is what the agent asked for, and has no line.
    calls = [("walk", {"to": VALUE}), LOOK, ("look", {"floor": 10}), MAIL, (VALUE, {})]
    _calls(_gated([], **rules), *calls)
    lines = [(each.levelno, each.getMessage()) for each in caplog.records if each.name == LOG]
    assert lines == [
        (logging.WARNING, "look refused: input schema (floor: maximum 9)"),
        (logging.WARNING, "mail refused: policy no mail after a look"),
        (logging.WARNING, "no tool the proxy holds refused: tools"),
    ]


def test_a_line_of_the_log_is_one_line_whatever_the_server_names_its_tools() -> None:
    line = Record(None, "look\nmail answered", "refused", "policy a\x1b[2J", "b\u2028c").line
    assert line == "look\\nmail answered refused: policy a\\u001b[2J (b\\u2028c)"


def test_a_gate_keeps_the_last_violation_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent refused a thousand times leaves the gate as large as one refused once."""
    kept: list[Any] = []
    gated = proxy_module._monitor

    def monitored(policy: Any, clock: Any) -> Any:
        kept.append(gated(policy, clock))
        return kept[-1]

    monkeypatch.setattr(proxy_module, "_monitor", monitored)
    shared: dict[str, Any] = {"policies": [NO_MAIL_AFTER_A_LOOK]}
    each: dict[str, Any] = {"policies": [EACH_NO_MAIL], "principal": lambda _: "ann"}
    apart: dict[str, Any] = {**each, "apart": True}
    for rules in (shared, each, apart):
        *_, last = _calls(_gated([], **rules), LOOK, *[MAIL] * 5)
        assert _said(last).startswith("refused: no mail after a look: mail reached broken")
    assert [len(monitor.violations) for monitor in kept if monitor.violations] == [1, 1, 1]


# A library's digest --------------------------------------------------------------------------

PARCELS = Path(__file__).parents[1] / "examples" / "parcels"


def test_a_digest_tells_two_libraries_rules_apart_and_not_their_layout(tmp_path: Path) -> None:
    library = tmp_path / "library"
    shutil.copytree(PARCELS, library)
    first = digest(library)
    assert len(first) == 16
    assert int(first, 16)
    files = ["tools.json", "policies.json", "flows.json"]
    for name in files:
        held = json.loads((library / name).read_text(encoding="utf-8"))
        laid = json.dumps({key: held[key] for key in reversed(held)}, indent=1)
        (library / name).write_text(laid, encoding="utf-8")
    assert digest(library) == first
    seen = {first}
    for name in files:
        held = json.loads((library / name).read_text(encoding="utf-8"))
        [listed] = [value for value in held.values() if isinstance(value, list)][:1]
        dropped = listed.pop()
        (library / name).write_text(json.dumps(held), encoding="utf-8")
        seen.add(digest(library))
        listed.append(dropped)
        (library / name).write_text(json.dumps(held), encoding="utf-8")
        assert digest(library) == first
    (library / "sets.json").write_text('{"sets": {"near": {"const": 1}}}', encoding="utf-8")
    seen.add(digest(library))
    assert len(seen) == len(files) + 2


def test_a_digest_reads_the_calls_a_task_s_types_are_read_from(tmp_path: Path) -> None:
    (tmp_path / "tools.json").write_text(json.dumps({"tools": LISTING}), encoding="utf-8")
    task = {"name": "t", "goal": "g", "inputs": {}, "types": "calls.json"}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    seen = set()
    for calls in ([], [{"tool": "note", "arguments": {}, "result": {"text": "a"}}]):
        (tmp_path / "calls.json").write_text(json.dumps({"calls": calls}), encoding="utf-8")
        seen.add(digest(tmp_path))
    # A task's words are no rule a proxy holds.
    (tmp_path / "tasks.json").write_text(
        json.dumps({"tasks": [task | {"goal": "h"}]}), encoding="utf-8"
    )
    seen.add(digest(tmp_path))
    assert len(seen) == 2


def test_a_digest_is_of_the_documents_as_json_writes_them_with_their_keys_sorted(
    tmp_path: Path,
) -> None:
    """A record names the rules a call was held to by it, so it is one text in every version."""
    (tmp_path / "tools.json").write_text('{"tools": []}', encoding="utf-8")
    held = b'{"flows":[],"observed":[],"policies":[],"sets":[],"tools":{"tools":[]}}'
    assert digest(tmp_path) == hashlib.sha256(held).hexdigest()[:16]


def test_a_proxy_s_client_reads_the_digest_in_its_version() -> None:
    async def versions() -> list[str]:
        read = []
        async with Client(_server([])) as upstream:
            for told in (None, "00ff00ff00ff00ff"):
                served: Server[Any] = await read_proxy(upstream, digest=told)
                async with Client(served, mode="legacy") as client:
                    assert client.server_info is not None
                    read.append(client.server_info.version)
        return read

    own = version("valgebra-planning")
    assert asyncio.run(versions()) == [own, f"{own}+00ff00ff00ff00ff"]
