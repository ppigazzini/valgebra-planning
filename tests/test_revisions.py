"""What a client of each MCP revision reads of a proxy, and what its caller's refusals name."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mcp import Client, types
from mcp.server import MCPServer
from mcp.server.lowlevel import Server
from pydantic import BaseModel, RootModel

from valgebra_planning.contracts import Contract, read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import (
    _OFFERED,
    Gate,
    GateMiddleware,
    Refusal,
    _as_an_object,
    _as_held,
    _disclosed,
    _enclosed,
    _gate,
    _json,
    proxy,
)

NO_INPUT: dict[str, Any] = {"type": "object", "properties": {}}
TEXT = {"type": "string"}
#: A tree of names, whose reference is read from its own root.
TREE = {"anyOf": [TEXT, {"type": "array", "items": {"$ref": "#"}}]}
#: A list of cups, each by a definition.
CUPS = {
    "$defs": {"cup": {"type": "object", "properties": {"id": TEXT}, "required": ["id"]}},
    "type": "array",
    "items": {"$ref": "#/$defs/cup"},
}


def _tool(name: str, gives: object, **takes: Any) -> dict[str, Any]:
    inputs = {"type": "object", "properties": takes, "required": [*takes]}
    listed = {"name": name, "inputSchema": inputs}
    return listed if gives is None else {**listed, "outputSchema": gives}


def _contracts(*tools: dict[str, Any]) -> dict[str, Contract]:
    return {tool["name"]: read_contract(tool) for tool in tools}


def _texts(answer: types.CallToolResult) -> list[str]:
    return [block.text for block in answer.content if isinstance(block, types.TextContent)]


def _asked_of(
    contracts: dict[str, Contract], answer: types.CallToolResult, mode: Any, tool: str = "look"
) -> tuple[dict[str, Any], types.CallToolResult, list[str]]:
    """Return what a client of ``mode`` lists through a proxy and is answered, and the record.

    The client checks each result by the schema it was listed, and raises on one outside it.
    """
    told: list[str] = []

    async def lists(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[_as_held(one) for one in contracts.values()])

    async def calls(_: Any, __: Any) -> types.CallToolResult:
        return answer

    async def asked() -> tuple[dict[str, Any], types.CallToolResult]:
        robot: Server[Any] = Server("robot", on_list_tools=lists, on_call_tool=calls)
        async with Client(robot, validate_tool_results=False) as upstream:
            listing = (await upstream.list_tools()).tools
            front = proxy(upstream, listing, contracts, record=lambda one: told.append(one.outcome))
            async with Client(front, mode=mode) as client:
                listed = {one.name: one.output_schema for one in (await client.list_tools()).tools}
                return listed, await client.call_tool(tool, {})

    listed, result = asyncio.run(asked())
    return listed, result, told


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({"type": "array", "items": TEXT}, ["mug", "glass"]),
        ({"properties": {"done": {"type": "boolean"}}, "required": ["done"]}, {"done": True}),
        ({"type": ["object", "null"]}, {"cup": "mug"}),
        (TREE, ["shelf", ["mug", ["saucer"]]]),
        (CUPS, [{"id": "mug"}]),
        ({"description": "any value"}, 5),
        (TEXT, "mug"),
    ],
    ids=["array", "no-type", "or-null", "its-own-root", "definitions", "any", "text"],
)
def test_a_client_of_each_revision_reads_a_result_that_is_no_object(
    schema: object, value: object
) -> None:
    """An earlier revision's client reads it at one property, as the SDK's own server writes it."""
    contracts = _contracts(_tool("look", schema), _tool("stop", {"type": "object"}))
    answer = types.CallToolResult(content=[], structured_content=value)
    listed, result, told = _asked_of(contracts, answer, "2026-07-28")
    assert listed == {"look": contracts["look"].schemas[1], "stop": {"type": "object"}}
    assert result.structured_content == value
    enclosed, older, told_older = _asked_of(contracts, answer, "legacy")
    assert enclosed["stop"] == {"type": "object"}
    assert [*enclosed["look"]["properties"]] == ["result"] == enclosed["look"]["required"]
    assert older.structured_content == {"result": value}
    assert not older.is_error
    for one in (result, older):
        assert [json.loads(text) for text in _texts(one)] == [value]
    assert told == told_older == ["answered"]


def test_an_enclosed_schema_keeps_the_id_its_author_gave_it() -> None:
    held = _enclosed({"$id": "https://example.com/tree", **TREE})["properties"]["result"]
    assert held == {"$id": "https://example.com/tree", **TREE}


def test_an_enclosed_schema_of_no_id_is_given_one_to_be_the_root_its_references_read() -> None:
    held = _enclosed(TREE)["properties"]["result"]
    assert held == {"$id": "urn:valgebra-planning:result", **TREE}


@pytest.mark.parametrize("error", [False, True])
def test_an_earlier_client_reads_by_its_text_what_no_schema_declares(*, error: bool) -> None:
    """Structured content that is no object, of an error or of no output schema, is left out."""
    contracts = _contracts(_tool("look", None))
    block = types.TextContent(text="two cups")
    answer = types.CallToolResult(content=[block], structured_content=["mug"], is_error=error)
    _, older, _ = _asked_of(contracts, answer, "legacy")
    assert older.structured_content is None
    assert older.is_error is error
    _, newer, _ = _asked_of(contracts, answer, "2026-07-28")
    assert newer.structured_content == (None if error else ["mug"])
    assert older.content == newer.content


def test_what_an_earlier_client_reads_as_it_is_written_is_passed_as_it_is() -> None:
    contract = read_contract(_tool("look", {"type": "array"}))
    texts = types.CallToolResult(content=[types.TextContent(text="a cup")])
    asks = types.InputRequiredResult(request_state="a walk")
    assert _as_an_object(texts, contract) is texts
    assert _as_an_object(asks, contract) is asks
    fields = types.CallToolResult(content=[], structured_content={"done": True})
    assert _as_an_object(fields, None) == fields
    wrong = types.CallToolResult(content=[], structured_content={"why": "lost"}, is_error=True)
    assert _as_an_object(wrong, contract) == wrong


def test_a_null_the_output_schema_admits_is_answered_by_its_json() -> None:
    gate = _gate(_contracts(_tool("held", {"type": ["object", "null"]})))
    result = types.CallToolResult(content=[], structured_content=None)
    answered = gate.answered("held", result, None)
    assert _texts(answered) == ["null"]
    assert "structured_content" in answered.model_fields_set


class _Cups(RootModel[list[str]]):
    pass


class _Cup(BaseModel):
    id: str


class _Shelf(RootModel[list[_Cup]]):
    """A result whose schema holds a definition."""


class _Seen(RootModel[dict[str, str] | None]):
    pass


def _gated(made: Callable[[], Any], returns: Any, **rules: Any) -> tuple[Any, dict[str, Contract]]:
    """Return an SDK server whose one tool ``made`` answers, behind the gate, and its contract."""

    def server(*middleware: Any) -> MCPServer:
        held = MCPServer("robot", middleware=middleware)
        made.__annotations__["return"] = returns
        held.add_tool(made, name="look")
        return held

    async def read() -> dict[str, Contract]:
        async with Client(server(), mode="2026-07-28") as client:
            entry = (await client.list_tools()).tools[0]
            return _contracts(entry.model_dump(by_alias=True, exclude_none=True))

    contracts = asyncio.run(read())
    return server(GateMiddleware(contracts, **rules)), contracts


@pytest.mark.parametrize(
    ("returns", "value"),
    [(_Cups, ["mug"]), (_Shelf, [{"id": "mug"}]), (_Seen, {"cup": "mug"}), (_Seen, None)],
)
def test_a_gate_in_an_sdk_server_reads_a_result_its_server_encloses(
    returns: Any, value: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Its server writes an earlier client the value at one property: the gate reads the value."""
    server, _ = _gated(lambda: value, returns)

    async def asked() -> tuple[Any, types.CallToolResult]:
        async with Client(server, mode="legacy") as client:
            return (await client.list_tools()).tools, await client.call_tool("look", {})

    with caplog.at_level(logging.WARNING, "valgebra_planning.proxy"):
        [tool], result = asyncio.run(asked())
    assert [*tool.output_schema["properties"]] == ["result"]
    assert result.structured_content == {"result": value}
    assert [json.loads(text) for text in _texts(result)] == [value]
    # The server's listing is the library's: nothing is said of its form.
    assert not caplog.records


def test_a_policy_in_an_sdk_server_steps_on_the_value_whichever_revision_its_client_speaks() -> (
    None
):
    """A cup seen leads to a bad state, and a value read a level too high would not."""
    seen = {"properties": {"cup": {"const": "mug"}}, "required": ["cup"]}
    spec = {
        "name": "no mug is looked at twice",
        "initial": "start",
        "bad": ["seen"],
        "transitions": [{"from": "start", "tool": "look", "result": seen, "to": "seen"}],
    }
    for mode in ("2026-07-28", "legacy"):
        server, _ = _gated(lambda: {"cup": "mug"}, _Seen, policies=[read_policy(spec)])

        async def asked(server: Any = server, mode: Any = mode) -> types.CallToolResult:
            async with Client(server, mode=mode) as client:
                return await client.call_tool("look", {})

        result = asyncio.run(asked())
        assert result.is_error
        assert "seen" in _texts(result)[0]


@pytest.mark.parametrize(
    ("schema", "content", "error", "read"),
    [
        ({"type": "array"}, {"result": ["mug"]}, False, ["mug"]),
        ({"type": "array"}, {"result": ["mug"]}, True, {"result": ["mug"]}),
        ({"type": "array"}, {"result": ["mug"], "more": 1}, False, {"result": ["mug"], "more": 1}),
        ({"type": "object"}, {"result": 5}, False, {"result": 5}),
        ({"properties": {"result": TEXT}}, {"result": 5}, False, {"result": 5}),
        ({"properties": {"cup": TEXT}}, {"cup": "mug"}, False, {"cup": "mug"}),
        ({"title": "any"}, {"result": 5}, False, 5),
    ],
    ids=["enclosed", "an-error", "two-fields", "an-object", "declared", "another-field", "any"],
)
def test_the_value_read_is_the_one_the_tool_returned(
    schema: object, content: dict[str, Any], *, error: bool, read: object
) -> None:
    answer = types.CallToolResult(content=[], structured_content=content, is_error=error)
    held = _disclosed(answer, read_contract(_tool("look", schema)))
    assert held.structured_content == read


@given(
    st.recursive(
        st.text() | st.none() | st.integers(),
        lambda one: st.lists(one) | st.dictionaries(st.text(), one),
    )
)
def test_the_text_of_a_value_is_its_json_with_each_letter_as_itself(value: object) -> None:
    text = _json(value)
    assert json.loads(text) == value
    assert text.encode().decode() == text
    assert "\\u" not in _json("più, è così, お茶")


@pytest.mark.parametrize(
    "half", [chr(0xD83D), chr(0xDFFF), f"a {chr(0xD800)} b", chr(0xDC00) + chr(0xD800)]
)
def test_half_a_surrogate_pair_is_written_as_an_escape(half: str) -> None:
    """No UTF-8 writes one, and a tool in the proxy's own process may return it."""
    text = _json({half: f"è {half}"})
    assert json.loads(text) == {half: f"è {half}"}
    assert "è" in text
    text.encode()


CUP = {"type": "string"}
HOLDING: list[dict[str, Any]] = [
    _tool("ask", {"type": "object"}),
    _tool("approve", {"type": "object"}),
    _tool("scan", {"type": "object", "properties": {"cup": CUP}, "required": ["cup"]}),
    _tool("find", {"type": "object", "properties": {"cup": CUP}, "required": ["cup"]}),
    _tool("grasp", {"type": "object"}, cup=CUP),
    {**_tool("stop", {"type": "object"}), "annotations": {"destructiveHint": True}},
    _tool("halt", {"type": "object"}),
]
ALL: frozenset[str] = frozenset(tool["name"] for tool in HOLDING)


def _said(gate: Gate, tool: str, arguments: dict[str, Any], *left_out: str) -> str:
    """Return why ``gate`` refuses a call, its caller offered every tool but ``left_out``."""
    _OFFERED.set(ALL - {*left_out})
    try:
        refused = gate.before(tool, arguments)
    finally:
        _OFFERED.set(None)
    assert isinstance(refused, Refusal)
    return refused


def _consent(*ways: dict[str, Any]) -> Gate:
    spec = {"name": "consent", "initial": "start", "bad": ["bad"], "transitions": [*ways]}
    return _gate(_contracts(*HOLDING), policies=[read_policy(spec)])


REFUSED = {"from": "start", "tool": "grasp", "to": "bad"}
ASKED = {"from": "start", "tool": "ask", "to": "yes"}
APPROVED = {"from": "start", "tool": "approve", "to": "yes"}


def test_a_refusal_names_no_way_on_by_a_tool_its_caller_is_not_offered() -> None:
    both = _consent(REFUSED, ASKED, APPROVED)
    ask, approve = "from start, ask leads to yes", "from start, approve leads to yes"
    assert _said(both, "grasp", {"cup": "mug"}).endswith(f"; {ask}; {approve}")
    assert _said(both, "grasp", {"cup": "mug"}, "approve").endswith(f"bad; {ask}")
    unnamed = "a call to a tool you are not offered leads on"
    assert _said(both, "grasp", {"cup": "mug"}, "approve", "ask").endswith(f"bad; {unnamed}")
    # Where nothing leads on, nothing is said of it, whoever asks.
    alone = _consent(REFUSED)
    assert _said(alone, "grasp", {"cup": "mug"}) == _said(alone, "grasp", {"cup": "mug"}, "ask")


def test_a_way_on_told_to_a_caller_offered_less_is_read_for_the_call_it_made() -> None:
    """`ask` and `scan` lead where a grasp, the one as a destructive call, is refused still, and a
    grasp of the glass leads on where one of the mug is refused. Each is told whoever asks."""
    glass = {"properties": {"cup": {"const": "glass"}}, "required": ["cup"]}
    gate = _consent(
        {"from": "start", "tool": "grasp", "arguments": glass, "to": "yes"},
        REFUSED,
        {"from": "start", "tool": "ask", "to": "half"},
        {"from": "half", "hint": "destructiveHint", "to": "bad"},
        {"from": "start", "tool": "scan", "to": "near"},
        {"from": "near", "tool": "grasp", "to": "bad"},
        APPROVED,
    )
    told = "bad; from start, grasp(cup='glass') leads to yes; from start, approve leads to yes"
    for left_out in ((), ("halt",)):
        assert _said(gate, "grasp", {"cup": "mug"}, *left_out).endswith(told)


def test_a_proxy_names_to_each_caller_the_tools_it_offers_them() -> None:
    offered: set[str] = {"grasp", "ask"}
    contracts = _contracts(*HOLDING)
    spec = {"name": "consent", "initial": "start", "bad": ["bad"], "transitions": [REFUSED, ASKED]}

    async def asked() -> list[str]:
        async with Client(Server("robot")) as upstream:
            rules: Any = {"policies": [read_policy(spec)], "offers": lambda _: offered}
            front = proxy(
                upstream, [_as_held(one) for one in contracts.values()], contracts, **rules
            )
            said = []
            async with Client(front) as client:
                for left_out in ((), ("ask",)):
                    offered.difference_update(left_out)
                    said += _texts(await client.call_tool("grasp", {"cup": "mug"}))
            return said

    first, second = asyncio.run(asked())
    assert first.endswith("; from start, ask leads to yes")
    assert second.endswith("; a call to a tool you are not offered leads on")


def test_a_refusal_names_a_way_by_a_hint_as_the_policy_writes_it() -> None:
    by_hint = {"from": "start", "hint": "destructiveHint", "to": "yes"}
    gate = _consent(REFUSED, by_hint)
    assert _said(gate, "grasp", {"cup": "mug"}) == _said(gate, "grasp", {"cup": "mug"}, "stop")


HIDDEN = "a tool you are not offered"


@pytest.mark.parametrize(
    ("left_out", "named"),
    [((), "find, scan"), (("scan",), f"find, {HIDDEN}"), (("scan", "find"), HIDDEN)],
)
def test_a_flow_rule_s_refusal_names_the_sources_its_caller_is_offered(
    left_out: tuple[str, ...], named: str
) -> None:
    spec = {
        "name": "a cup is a seen one",
        "sources": ["scan", "find"],
        "sink": {"tool": "grasp", "argument": "cup"},
        "only": True,
        "fresh": ["ask", "destructiveHint"],
    }
    gate = _gate(_contracts(*HOLDING), flows=[read_flow(spec)])
    said = _said(gate, "grasp", {"cup": "mug"}, *left_out)
    since = "since the last call to ask, destructiveHint"
    assert (
        said
        == f"flow a cup is a seen one: grasp.cup holds a value none of {named} returned {since}"
    )
    assert f"since the last call to destructiveHint, {HIDDEN}" in _said(
        gate, "grasp", {"cup": "mug"}, "ask"
    )


@pytest.mark.parametrize(("left_out", "named"), [((), "scan"), (("scan",), HIDDEN)])
def test_a_flow_rule_s_refusal_names_where_a_value_was_read_to_whom_may_read_it(
    left_out: tuple[str, ...], named: str
) -> None:
    spec = {
        "name": "no scanned cup",
        "sources": ["scan"],
        "sink": {"tool": "grasp", "argument": "cup"},
    }
    gate = _gate(_contracts(*HOLDING), flows=[read_flow(spec)])
    assert gate.before("scan", {}) is None
    assert gate.after("scan", {"cup": "mug"}) is None
    said = _said(gate, "grasp", {"cup": "mug"}, *left_out)
    assert said == f"flow no scanned cup: grasp.cup holds a value read from {named}"


def test_a_refusal_names_a_lost_call_and_what_ends_it_to_whom_is_offered_them() -> None:
    gate = _gate(_contracts(*HOLDING), settles={"stop": ["approve"], "halt": ["approve"]})
    lost = gate.made("approve")
    for left_out, called, ends in (
        ((), "approve", "halt or stop"),
        (("halt",), "approve", f"stop or {HIDDEN}"),
        (("approve", "stop", "halt"), HIDDEN, HIDDEN),
    ):
        _OFFERED.set(ALL - {*left_out})
        [said] = gate.unsettled([lost])
        _OFFERED.set(None)
        assert said == f"a call to {called} no answer came for may act yet: {ends} ends it"


def test_a_refusal_past_a_stop_names_the_stop_to_whom_is_offered_it() -> None:
    gate = _gate(_contracts(*HOLDING), preempts=["stop"])
    arrived = gate.arrived()
    gate.made("stop")
    for left_out, named in (((), "stop"), (("stop",), HIDDEN)):
        _OFFERED.set(ALL - {*left_out})
        refused = gate.superseded("grasp", arrived)
        _OFFERED.set(None)
        assert refused is not None
        assert refused.startswith(f"grasp was sent before {named}, which was made while")
