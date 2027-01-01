"""What a proxy holds of the values each flow rule's sources returned, and for how long.

It sees values and no references, so a rule is read off equal values: what is held decides what is
refused, and what is dropped must be refused too.
"""

from __future__ import annotations

import asyncio
import itertools
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mcp import types
from mcp.client import Client
from mcp.server import Server

from valgebra_planning import _provenance
from valgebra_planning._provenance import MARKS, SET, read_out
from valgebra_planning.contracts import Contract, read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.mining import LARGE
from valgebra_planning.proxy import Call, Gate, proxy

TEXT = {"type": "string"}
HOLDING = {"type": "object", "properties": {"at": TEXT}, "required": ["at"]}


def _tool(
    name: str, takes: dict[str, Any], gives: dict[str, Any] | None, required: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Return the declaration of a read-only tool, ``gives`` its result's fields."""
    listed: dict[str, Any] = {
        "name": name,
        "inputSchema": {"type": "object", "properties": takes, "required": [*required]},
        "annotations": {"readOnlyHint": True},
    }
    if gives is not None:
        listed["outputSchema"] = {"type": "object", "properties": gives}
    return listed


def _tools(*listed: dict[str, Any]) -> dict[str, Contract]:
    """Return the contracts of tools declared."""
    return {tool["name"]: read_contract(tool) for tool in listed}


def _gate(sends: dict[str, Any], **rule: Any) -> Gate:
    """Return a gate over a page read, a note taken of it and a letter sent, under one rule."""
    tools = _tools(
        _tool("read_page", {"page": {}}, {"said": {}}),
        _tool("note", {"text": {}}, {"kept": {}, "read": {}}),
        _tool("check", {"text": {}}, {"checked": {}}),
        _tool("send", {"to": sends, "page": {}}, {"sent": {"type": "boolean"}}),
    )
    spec = {"name": "r", "sources": ["read_page"], "sink": {"tool": "send", "argument": "to"}}
    return Gate(tools, [], [read_flow(spec | rule)])


def _sent(gate: Gate, to: object, **more: Any) -> bool:
    """Return whether the gate lets a letter through."""
    return gate.before("send", {"to": to, **more}) is None


def _store(gate: Gate) -> Any:
    """Return the one store the gate's rules hold values in."""
    [stores] = gate._provenance.stores.values()
    [store] = stores.values()
    return store


@pytest.mark.parametrize("asked", [{}, {"page": None}], ids=["left-out", "null"])
def test_a_key_a_call_leaves_out_matches_none(asked: dict[str, Any]) -> None:
    """An answer to a call naming no page is of a page the server chose, so no letter naming none
    is written on it; one asked of the page null is of that page."""
    gate = _gate(TEXT, only=True, key="page")
    assert gate.after("read_page", {"said": "ann"}, asked) is None
    assert _sent(gate, "ann", **asked) is bool(asked)
    assert not _sent(gate, "ann", page=1)
    assert _sent(gate, "ann", page=None) is bool(asked)


@pytest.mark.parametrize(
    ("to", "refused"),
    [
        (["bob", "eve"], True),
        ([{"at": ["eve"]}], True),
        ({"eve": 1}, True),
        ({"by": "eve"}, True),
        ({"at": 0.25}, True),
        ({"at": 7}, False),
        ({"by": "bob", "ok": True, "said": None, "as": ""}, False),
    ],
    ids=["item", "nested", "key", "field", "number", "another-number", "nothing-of-it"],
)
def test_every_part_of_an_argument_is_read(to: object, *, refused: bool) -> None:
    """A letter's text may lie in a list, a record or a key of one; a yes, a null or an empty text
    in it says nothing of where it was read."""
    gate = _gate({})
    page = {"said": ["eve", 0.25, True, None, ""]}
    assert gate.after("read_page", page, {}) is None
    assert _sent(gate, to) is not refused


def test_a_key_a_schema_declares_is_no_value_its_server_chose() -> None:
    """The name `by` stands in both schemas, so a record holding it holds nothing the page said,
    and one no schema declares does."""
    record = {"type": "object", "properties": {"by": TEXT}}
    gate = Gate(
        _tools(
            _tool("read_page", {}, {"said": record}),
            _tool("send", {"to": record}, {"sent": {"type": "boolean"}}),
        ),
        [],
        [
            read_flow(
                {"name": "r", "sources": ["read_page"], "sink": {"tool": "send", "argument": "to"}}
            )
        ],
    )
    assert gate.after("read_page", {"said": {"by": "ann", "eve": "by the way"}}, {}) is None
    assert _sent(gate, {"by": "bob"})
    assert not _sent(gate, {"by": "eve"})
    assert not _sent(gate, {"by": "bob", "eve": "bob"})


def test_a_list_passes_a_rule_with_only_where_each_item_was_returned() -> None:
    gate = _gate({"type": "array", "items": TEXT}, only=True)
    assert gate.after("read_page", {"said": ["ann", "bob"]}, {}) is None
    assert _sent(gate, ["bob"])
    assert _sent(gate, ["bob", "ann", "bob"])
    assert not _sent(gate, ["bob", "eve"])
    # An empty list no source returned names no value one did.
    assert not _sent(gate, [])


def test_a_rule_holds_only_the_values_it_may_be_asked_of() -> None:
    """A rule with `only` is asked of what its sink takes. Any other is asked of what another tool
    is handed too: a text and a large integer, as a small number two values share by chance."""
    page = {"said": {"at": 3, "id": 40_001, "text": "eve", "far": 0.5, "ok": True}}
    kept = {}
    for only in (True, False):
        gate = _gate({"type": "integer"}, only=only)
        assert gate.after("read_page", page, {}) is None
        store = _store(gate)
        kept[only] = set(store.held[None])
    assert kept[True] == {3, 40_001}
    assert kept[False] == {3, 40_001, "eve", "at", "id", "text", "far", "ok"}


@pytest.mark.parametrize(
    ("sends", "kept"),
    [
        ({"type": "array", "items": TEXT}, {"eve", "ann"}),
        ({"type": "array", "prefixItems": [TEXT, {"type": "integer"}]}, {"eve", "ann", 0.5, 7}),
        ({"type": ["array", "null"]}, {"eve", "ann", 0.5, 7}),
        ({"type": "array", "items": HOLDING}, set()),
    ],
    ids=["items-of-a-text", "no-one-set-of-items", "any-items", "items-holding-a-text"],
)
def test_a_rule_with_only_holds_what_an_item_of_its_sink_may_be(
    sends: dict[str, Any], kept: set[object]
) -> None:
    gate = _gate(sends, only=True)
    assert gate.after("read_page", {"said": ["eve", ["ann", 0.5, 7]]}, {}) is None
    # A list is held by its JSON text, as one key for every list JSON holds equal.
    found = _store(gate).held[None] if kept else ()
    assert {held for held in found if held in {"eve", "ann", 0.5, 7}} == kept


def test_a_number_in_a_record_the_sink_takes_is_read() -> None:
    """A sink taking a record is asked of its parts, and one taking a text of the text alone."""
    for sends, held in (({"type": "object"}, True), (TEXT, False)):
        gate = _gate(sends)
        assert gate.after("read_page", {"said": 0.25}, {}) is None
        assert gate._provenance.stores["r"].keys() == ({None} if held else set())
        assert not held or 0.25 in _store(gate).held[None]
        assert _sent(gate, {"at": 0.25}) is False


def test_a_page_the_rule_holds_nothing_of_refuses_nothing() -> None:
    gate = _gate(TEXT)
    assert gate.after("read_page", {"said": 3}, {}) is None
    # A store holding nothing reads as none does, and is dropped.
    assert gate._provenance.stores == {"r": {}}
    assert _sent(gate, "eve")


def test_a_rule_of_each_principal_reads_what_its_own_calls_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What one principal read, handed on and had cleaned is held for it, and for no other."""
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    gate = _gate({}, scope="principal", cleanedBy=["check"])
    assert gate.after("read_page", {"said": ["eve", "bob"]}, {}) is None
    assert gate.after("note", {"kept": "a note"}, {"text": "eve"}) is None
    assert gate.after("check", {"checked": "bob"}, {"text": "bob"}) is None
    assert [_sent(gate, to) for to in ("eve", "a note", "bob")] == [False, False, True]
    who[0] = "ben"
    assert gate.after("note", {"kept": "another"}, {"text": "eve"}) is None
    assert [_sent(gate, to) for to in ("eve", "a note", "another")] == [True] * 3


@pytest.mark.parametrize(
    ("read", "passes"),
    [({}, True), ({"page": 2}, True), ({"page": 1}, False)],
    ids=["none", "another-page", "the-page-again"],
)
def test_a_value_sent_in_the_first_round_passes_the_next_but_past_a_later_answer(
    monkeypatch: pytest.MonkeyPatch, read: dict[str, Any], *, passes: bool
) -> None:
    """The letter itself withdraws what it was sent with, so its next round finds no answer for its
    page; one read since says who the page names now."""
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: "ann")
    gate = _gate(TEXT, only=True, fresh=["send"], key="page", scope="principal")
    letter = {"to": "eve", "page": 1}
    assert gate.after("read_page", {"said": "eve"}, {"page": 1}) is None
    assert gate.before("send", letter) is None
    call = gate.made("send")
    gate.waits(call)
    if read:
        assert gate.after("read_page", {"said": "bob"}, read) is None
    assert (gate.before("send", letter, resumed=call) is None) is passes


def _orders(calls: int) -> set[tuple[int, ...]]:
    """Return each order of the sends and answers of ``calls``, the first time of each its send."""
    return set(itertools.permutations([call for call in range(calls) for _ in range(2)]))


def _read(gate: Gate, order: tuple[int, ...], said: tuple[str, ...], page: Any = 1) -> None:
    """Send and answer a read of ``page`` for each of ``said``, in ``order``."""
    out: dict[int, Call] = {}
    for call in order:
        if call in out:
            given, answer = out[call].arguments, {"said": said[call]}
            assert gate.after("read_page", answer, given, out[call]) is None
        else:
            assert gate.before("read_page", {"page": page}) is None
            out[call] = gate.made("read_page")


@pytest.mark.parametrize("fresh", [{}, {"fresh": True}], ids=["keyed", "keyed-and-fresh"])
@pytest.mark.parametrize("calls", [1, 2, 3])
def test_a_keyed_rule_holds_what_each_answer_that_may_be_the_latest_returned(
    calls: int, fresh: dict[str, Any]
) -> None:
    """A page is read at a moment between a call's send and its answer, so a call may have read it
    last where each other was sent before its answer. A name all of those returned passes."""
    for order, said in itertools.product(_orders(calls), itertools.product("ab", repeat=calls)):
        gate = _gate(TEXT, only=True, key="page", **fresh)
        _read(gate, order, said)
        ends = [len(order) - 1 - order[::-1].index(call) for call in range(calls)]
        last = max(order.index(call) for call in range(calls))
        latest = {said[call] for call in range(calls) if ends[call] > last}
        for name in "ab":
            passes = gate.before("send", {"to": name, "page": 1}) is None
            assert passes <= (latest == {name}), (order, said, name)
            # Of three the rule may hold less: an answer a later reading replaced still counts.
            assert passes == (latest == {name}) or calls == 3, (order, said, name)


@pytest.mark.parametrize(
    ("page", "caller", "apart"),
    [(1, "ann", False), (1.0, "ann", False), (2, "ann", True), (1, "bob", True)],
    ids=["the-page", "as-json-writes-it", "another-page", "another-principal"],
)
def test_two_answers_read_at_once_are_held_apart_by_page_and_principal(
    monkeypatch: pytest.MonkeyPatch, page: float, caller: str, *, apart: bool
) -> None:
    who = "ann"
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who)
    gate = _gate(TEXT, only=True, key="page", scope="principal")
    assert gate.before("read_page", {"page": 1}) is None
    first = gate.made("read_page")
    who = caller
    _read(gate, (0, 0), ("bob",), page)
    who = "ann"
    assert gate.after("read_page", {"said": "ann"}, {"page": 1}, first) is None
    assert (gate.before("send", {"to": "ann", "page": 1}) is None) is apart


def test_an_answer_of_no_source_reads_nothing_of_the_page() -> None:
    """A letter answered as the page is read again is no reading beside it."""
    gate = _gate(TEXT, only=True, key="page")
    _read(gate, (0, 0), ("eve",))
    letter = {"to": "eve", "page": 1}
    assert gate.before("read_page", {"page": 1}) is None
    reading = gate.made("read_page")
    assert gate.before("send", letter) is None
    assert gate.after("send", {"sent": True}, letter, gate.made("send")) is None
    assert gate.after("read_page", {"said": "ann"}, {"page": 1}, reading) is None
    assert gate.before("send", letter | {"to": "ann"}) is None


@pytest.mark.parametrize("names", [("bob",), ("bob", "eva")], ids=["one", "two-at-once"])
def test_a_value_sent_in_the_first_round_is_replaced_by_answers_that_do_not_hold_it(
    names: tuple[str, ...],
) -> None:
    gate = _gate(TEXT, only=True, key="page")
    _read(gate, (0, 0), ("eve",))
    letter = {"to": "eve", "page": 1}
    assert gate.before("send", letter) is None
    call = gate.made("send")
    gate.waits(call)
    _read(gate, (0, 1, 1, 0) if len(names) > 1 else (0, 0), names)
    assert gate.before("send", letter, resumed=call) is not None


@pytest.mark.parametrize(
    ("said", "note", "refused"),
    [
        ("eve", {"kept": "a note"}, True),
        (40_001, {"kept": "a note"}, True),
        (float(LARGE + 1), {"kept": "a note"}, True),
        (LARGE, {"kept": "a note"}, False),
        (7, {"kept": "a note"}, False),
        (40_001.5, {"kept": "a note"}, True),
        (0.413, {"kept": "a note"}, False),
        (True, {"kept": "a note"}, False),
    ],
    ids=[
        "a-text",
        "a-large-integer",
        "a-large-one",
        "the-bound",
        "a-small-one",
        "a-measure",
        "a-short-one",
        "a-yes",
    ],
)
def test_what_a_tool_returns_of_an_untrusted_value_is_untrusted(
    said: object, note: dict[str, Any], *, refused: bool
) -> None:
    """A tool handed a page's text returns what may be read from it, and the refusal names the
    page. Two equal numbers of few digits are two values as often as one, so one links nothing."""
    gate = _gate({})
    assert gate.after("read_page", {"said": said}, {}) is None
    assert gate.after("note", note, {"text": [{"of": said}]}) is None
    why = gate.before("send", {"to": "a note"})
    if refused:
        assert why == "flow r: send.to holds a value read from read_page"
    else:
        assert why is None


def test_what_a_tool_returns_carries_through_each_tool_after_it() -> None:
    gate = _gate({})
    assert gate.after("read_page", {"said": "eve"}, {}) is None
    assert gate.after("note", {"kept": "one"}, {"text": "eve"}) is None
    assert gate.after("note", {"kept": "two"}, {"text": "one"}) is None
    assert gate.after("note", {"kept": "three"}, {"text": "of the task"}) is None
    assert [_sent(gate, to) for to in ("one", "two", "three")] == [False, False, True]


def test_a_yes_a_tool_answers_passes_but_for_an_implicit_rule() -> None:
    for more, passes in (({}, True), ({"implicit": True}, False)):
        gate = _gate({}, **more)
        assert gate.after("read_page", {"said": "eve"}, {}) is None
        assert gate.after("note", {"kept": True, "read": "text"}, {"text": "eve"}) is None
        assert _sent(gate, to=True) is passes
        assert not _sent(gate, "text")


def test_a_value_the_tool_that_cleans_it_returned_last_passes() -> None:
    """A page's value passes once the tool that cleans it returns it, until the page says it
    again; a value the page never said is held by neither."""
    gate = _gate({}, cleanedBy=["check"])
    for _ in range(2):
        assert gate.after("read_page", {"said": ["ann", "eve"]}, {}) is None
        assert not _sent(gate, "ann")
        assert gate.after("check", {"checked": ["ann", "bob"]}, {"text": "ann"}) is None
        assert [_sent(gate, to) for to in ("ann", "bob", "eve")] == [True, True, False]
    store = _store(gate)
    assert store.held == {
        None: {"eve": {"read_page"}, "ann": frozenset(), "said": {"read_page"}}
    } or ("bob" not in store.held[None])


def test_a_tool_cleans_nothing_before_a_source_answers() -> None:
    gate = _gate({}, cleanedBy=["check"])
    assert gate.after("check", {"checked": "ann"}, {"text": "ann"}) is None
    assert not gate._provenance.stores


def test_a_long_text_is_held_as_its_digest() -> None:
    gate = _gate(TEXT)
    long = "x" * 100_000 + "\ud800"
    assert gate.after("read_page", {"said": long}, {}) is None
    assert not _sent(gate, long)
    assert _sent(gate, "x" * 100_000)
    store = _store(gate)
    assert max(len(str(held)) for held in store.held[None]) < 2 * _provenance.LONG


@pytest.fixture
def _few(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold sixteen values a store."""
    monkeypatch.setattr(_provenance, "KEPT", 16)


@pytest.mark.usefixtures("_few")
def test_no_flood_of_values_makes_a_rule_forget_one() -> None:
    """A page of filler returned after an address pushes it out of the store, not past the rule."""
    gate = _gate(TEXT, cleanedBy=["check"])
    assert gate.after("read_page", {"said": ["eve", "ann"]}, {}) is None
    for page in range(20):
        filler = [f"filler {page} {line}" for line in range(9)]
        assert gate.after("read_page", {"said": filler}, {}) is None
    store = _store(gate)
    assert store.size == len(store.held[None]) <= 16
    assert "eve" not in store.held[None]
    why = gate.before("send", {"to": "eve"})
    assert why == "flow r: send.to holds a value read from read_page"
    assert _sent(gate, "bob")
    # What the store dropped is handed on, and cleaned, as what it holds is.
    assert gate.after("note", {"kept": "a note"}, {"text": "eve"}) is None
    assert not _sent(gate, "a note")
    assert gate.after("check", {"checked": "ann"}, {"text": "ann"}) is None
    assert _sent(gate, "ann")


@pytest.mark.usefixtures("_few")
def test_a_value_dropped_passes_no_rule_with_only() -> None:
    """The latest values stand, one returned again among them, and one dropped is one no source
    returned: the agent reads it again."""
    gate = _gate(TEXT, only=True)
    assert gate.after("read_page", {"said": [f"line {n}" for n in range(16)]}, {}) is None
    assert gate.after("read_page", {"said": "line 0"}, {}) is None
    assert gate.after("read_page", {"said": "the last"}, {}) is None
    passed = [n for n in range(16) if _sent(gate, f"line {n}")]
    assert passed == [0, *range(10, 16)]
    assert _sent(gate, "the last")
    store = _store(gate)
    assert (store.size, store.marks) == (8, bytearray())


@pytest.mark.usefixtures("_few")
def test_a_keyed_rule_drops_the_answers_given_longest_ago() -> None:
    gate = _gate(TEXT, only=True, key="page")
    for page in range(17):
        assert gate.after("read_page", {"said": f"line {page}"}, {"page": page}) is None
    assert [n for n in range(17) if _sent(gate, f"line {n}", page=n)] == [*range(9, 17)]
    # The latest answer for a page stands for it alone.
    assert gate.after("read_page", {"said": "anew"}, {"page": 12}) is None
    assert (_sent(gate, "line 12", page=12), _sent(gate, "anew", page=12)) == (False, True)
    # An answer the sink takes nothing of leaves none for its page.
    assert gate.after("read_page", {"said": 3}, {"page": 12}) is None
    assert not _sent(gate, "anew", page=12)
    store = _store(gate)
    assert store.size == sum(map(len, store.held.values())) == 7


def test_a_value_no_source_returned_is_refused_as_seldom_as_the_page_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One in about 2,300 past a million values dropped (Bloom 1970, Eq. 17)."""
    assert 1 / 2_400 < (1 - (1 - SET / MARKS) ** 1_000_000) ** SET < 1 / 2_300
    monkeypatch.setattr(_provenance, "KEPT", 2)
    monkeypatch.setattr(_provenance, "MARKS", 1 << 12)
    # Two numbers JSON holds equal set the same bits, whichever type each has.
    assert [*_provenance._bits(40_001)] == [*_provenance._bits(40_001.0)]
    for write in (str, int):
        store = _provenance._Store(frozenset({"read_page"}))
        for n in range(500):
            store.add(None, [write(n)], frozenset({"read_page"}))
        assert len(store.marks) * 8 == _provenance.MARKS
        assert all(store.of(write(n)) for n in range(500))
        taken = sum(bool(store.of(write(n))) for n in range(1_000, 21_000))
        # The formula gives 2.2%, and a process draws the hash of a text anew.
        assert 0.01 < taken / 20_000 < 0.05


@given(st.lists(st.tuples(st.sampled_from("abc"), st.integers(0, 40)), max_size=60))
def test_a_store_holds_what_was_returned_last_however_it_was_returned(
    calls: list[tuple[str, int]],
) -> None:
    """Against one that never drops: a value its sources returned last is always one of theirs."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_provenance, "KEPT", 8)
        store = _provenance._Store(frozenset("ab"))
        for who, n in calls:
            store.add(None, [n], frozenset(who) - {"c"})
        for n, who in {n: who for who, n in calls}.items():
            assert who == "c" or who in store.of(n)
        assert store.size == sum(map(len, store.held.values())) <= 8


BLOCKS = [
    types.TextContent(text="ann@shop.example"),
    types.TextContent(text='{"desk": ["bob@shop.example", 40001]}'),
    types.TextContent(text="[NaN]"),
    types.TextContent(text="[" * 200_000),
    types.EmbeddedResource(
        resource=types.TextResourceContents(uri="page://1", text="cid@shop.example")
    ),
    types.ResourceLink(
        uri="page://2",
        name="dan@shop.example",
        title="fay@shop.example",
        description="eve@shop.example",
    ),
    types.ImageContent(data="AAAA", mime_type="image/png"),
]
READ = (
    "ann@shop.example",
    "bob@shop.example",
    40_001,
    "page://1",
    "cid@shop.example",
    "page://2",
    "dan@shop.example",
    "eve@shop.example",
    "fay@shop.example",
)


def test_each_block_an_agent_reads_is_read_out() -> None:
    read = [*read_out(BLOCKS)]
    assert {"desk": ["bob@shop.example", 40_001]} in read
    assert {held for held in read if isinstance(held, str)} >= {*READ} - {READ[1], READ[2]}
    assert not any(isinstance(held, list) for held in read)


@pytest.mark.parametrize("typed", [False, True], ids=["no-output-schema", "blocks-passed"])
def test_a_value_in_a_block_an_agent_reads_does_not_reach_the_sink(*, typed: bool) -> None:
    """An SDK writes each item of a list as a block of its own, and a tool with no output schema
    has each passed on; one with a schema has the blocks named for it passed."""
    listed = [
        _tool("read_page", {}, {} if typed else None),
        _tool("send", {"to": {}}, {"sent": {"type": "boolean"}}),
    ]
    rule = {"name": "r", "sources": ["read_page"], "sink": {"tool": "send", "argument": "to"}}

    async def tools(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in listed])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        if params.name == "send":
            return types.CallToolResult(content=[], structured_content={"sent": True})
        return types.CallToolResult(content=BLOCKS, structured_content={} if typed else None)

    async def session() -> list[bool]:
        async with Client(Server("s", on_list_tools=tools, on_call_tool=called)) as upstream:
            front = proxy(
                upstream,
                (await upstream.list_tools()).tools,
                _tools(*listed),
                flows=[read_flow(rule)],
                non_text_blocks={"read_page": ["resource", "resource_link"]} if typed else {},
            )
            async with Client(front) as client:
                await client.call_tool("read_page", {})
                sent = [await client.call_tool("send", {"to": to}) for to in (*READ, "of the task")]
                return [not answer.is_error for answer in sent]

    passed = asyncio.run(session())
    # A typed tool's own text is written from its checked value, so its text blocks reach no one.
    assert passed == [*([typed] * 3), *([False] * 6), True]
