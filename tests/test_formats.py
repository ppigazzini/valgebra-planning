"""What a program rests on where a `format` is an annotation: that no validator asserts it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import planner
from valgebra_planning.contracts import Contract, Task, formatted, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.planner import plan
from valgebra_planning.verify import Link, verify

TEXT = {"type": "string"}
UUID = {"type": "string", "format": "uuid"}
DATE = {"type": "string", "format": "date"}
BOOLEAN = {"type": "boolean"}
ONE = "1b4e28ba-2fa1-11d2-883f-0016d3cca427"
STATE = {"type": "string", "enum": ["open", "closed"]}


def _tool(
    name: str, takes: Mapping[str, Any], gives: Mapping[str, Any], *, asserted: bool = False
) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
        },
        assert_format=asserted,
    )


def _library(*, asserted: bool = False) -> dict[str, Contract]:
    ask = {
        "loan": UUID,
        "state": STATE,
        "note": TEXT,
        "day": DATE,
        "loans": {"type": "array", "items": UUID},
    }
    return {
        "ask": _tool("ask", {"item": UUID}, ask, asserted=asserted),
        "grant": _tool("grant", {"loan": UUID, "why": TEXT}, {"ok": BOOLEAN}, asserted=asserted),
    }


TASK = read_task("a loan", {"item": UUID, "word": TEXT}, BOOLEAN)


def _assumed(
    source: str, contracts: Mapping[str, Contract] | None = None, task: Task = TASK
) -> list[str]:
    checked = critique(source, contracts or _library(), task)
    assert checked.accepted
    return [note for note in checked.notes if note.startswith("assumed: ")]


def _grant(value: str, why: str = "word") -> str:
    return f"c1 = ask(item=item)\nc2 = grant(loan={value}, why={why})\nreturn c2.ok\n"


@pytest.mark.parametrize(
    ("value", "holds"),
    [
        ("c1.state", "does"),
        ("c1.day", "does"),
        ("c1.note", "may"),
        ("word", "may"),
        ('"open"', "does"),
    ],
)
def test_a_value_not_shown_to_hold_its_argument_s_format_is_named(value: str, holds: str) -> None:
    shown = value.replace('"', "'")
    assert _assumed(_grant(value)) == [
        f"assumed: no validator asserts the `format` of grant.loan, which {shown} {holds} not hold"
    ]
    asserting = critique(
        _grant(value),
        _library(asserted=True),
        read_task("a loan", {"item": UUID, "word": TEXT}, BOOLEAN, assert_format=True),
    )
    assert not asserting.accepted
    assert not any(note.startswith("assumed") for note in asserting.notes)


@pytest.mark.parametrize("value", ["c1.loan", "item", f'"{ONE}"'])
def test_a_value_of_its_argument_s_format_rests_on_nothing(value: str) -> None:
    assert _assumed(_grant(value, why="c1.state")) == []


def test_an_item_is_read_with_its_array_s_format() -> None:
    source = (
        "c1 = ask(item=item)\nfor x in c1.loans:\n    c2 = grant(loan=x, why=c1.note)\n"
        "c3 = grant(loan=c1.loan, why=word)\nreturn c3.ok\n"
    )
    assert _assumed(source) == []


def test_a_goal_s_format_is_read_as_an_argument_s() -> None:
    task = read_task("a loan's id", {"item": UUID, "word": TEXT}, UUID)
    assert _assumed("c1 = ask(item=item)\nreturn c1.loan\n", task=task) == []
    assert _assumed("c1 = ask(item=item)\nreturn c1.state\n", task=task) == [
        "assumed: no validator asserts the `format` of the goal, which c1.state does not hold"
    ]


@pytest.mark.parametrize(
    ("goal", "fallbacks", "named"),
    [
        (UUID, [DATE], True),
        (UUID, [STATE], False),
        (STATE, [UUID], False),
        (BOOLEAN, [UUID], True),
        (TEXT, [BOOLEAN], False),
    ],
)
def test_each_goal_a_task_names_is_read_with_its_own_format(
    goal: object, fallbacks: Sequence[object], *, named: bool
) -> None:
    task = read_task("one of two", {"item": UUID}, goal, fallbacks=fallbacks)
    assert bool(_assumed("c1 = ask(item=item)\nreturn c1.state\n", task=task)) is named
    asserted = read_task(
        "one of two", {"item": UUID}, goal, fallbacks=fallbacks, assert_format=True
    )
    assert asserted.formatted() is None


def test_a_link_not_proven_names_no_format() -> None:
    checked = critique(_grant("c2.missing"), _library(), TASK)
    assert not any(note.startswith("assumed") for note in checked.notes)
    checked = critique(_grant("3"), _library(), TASK)
    assert not checked.accepted
    assert not any(note.startswith("assumed") for note in checked.notes)


@pytest.mark.parametrize(
    ("takes", "why"),
    [
        ({"loan": TEXT, "why": UUID}, "c1.loan"),
        ({"loan": {"anyOf": [UUID, TEXT]}, "why": TEXT}, "word"),
        ({"loan": {"type": "string", "format": "made-up"}, "why": DATE}, '"2026-12-27"'),
        ({"loan": {"type": "string", "format": "int32"}, "why": TEXT}, "word"),
        ({"loan": {"type": "string", "default": "format"}, "why": TEXT}, "word"),
    ],
    ids=["another argument's", "beside any text", "one no set asserts", "a number's", "no keyword"],
)
def test_an_argument_no_asserted_format_narrows_names_none(
    takes: Mapping[str, Any], why: str
) -> None:
    contracts = {**_library(), "grant": _tool("grant", takes, {"ok": BOOLEAN})}
    assert _assumed(_grant("c1.note", why=why), contracts) == []


@pytest.mark.parametrize("asserted", [False, True])
def test_a_contract_gives_the_sets_its_formats_would_make_where_it_does_not_read_them(
    *, asserted: bool
) -> None:
    formats = _library(asserted=asserted)["grant"].formats()
    assert [*formats] == ([] if asserted else ["loan"])
    assert all(values.is_valid(ONE) and not values.is_valid("open") for values in formats.values())


@pytest.mark.parametrize("kind", [TEXT, UUID])
def test_a_link_its_whole_result_proves_is_asked_of_the_whole_result(kind: object) -> None:
    """The field's own set is any text, and another keyword of the result holds it to one word."""
    result = read_contract(
        {
            "name": "read",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"kind": kind},
                "required": ["kind"],
                "anyOf": [
                    {"properties": {"kind": {"enum": [ONE] if kind is TEXT else ["b", ONE]}}}
                ],
            },
        }
    )
    takes = {"kind": {"enum": [ONE, "b"], "format": "uuid"}}
    contracts = {"read": result, "take": _tool("take", takes, {"ok": BOOLEAN})}
    source = "c1 = read()\nc2 = take(kind=c1.kind)\nreturn c2.ok\n"
    assert _assumed(source, contracts) == []


def test_a_format_a_definition_states_is_read_as_the_argument_s() -> None:
    takes = {
        "type": "object",
        "properties": {"loan": {"$ref": "#/$defs/id"}, "why": TEXT},
        "required": ["loan", "why"],
        "$defs": {"id": UUID},
    }
    gives = {"type": "object", "properties": {"ok": BOOLEAN}, "required": ["ok"]}
    listing = {"name": "grant", "inputSchema": takes, "outputSchema": gives}
    contracts = {**_library(), "grant": read_contract(listing)}
    assert _assumed(_grant("c1.loan"), contracts) == []
    assert _assumed(_grant("c1.note"), contracts) == [
        "assumed: no validator asserts the `format` of grant.loan, which c1.note may not hold"
    ]


def test_a_value_a_test_narrowed_is_read_in_what_the_test_leaves() -> None:
    either = _tool("ask", {"item": UUID}, {"at": {"anyOf": [UUID, DATE]}})
    contracts = {**_library(), "ask": either}
    source = "c1 = ask(item=item)\n{}c2 = grant(loan=c1.at, why=word)\nreturn c2.ok\n"
    said = "assumed: no validator asserts the `format` of grant.loan, which c1.at {} not hold"
    assert _assumed(source.format(""), contracts) == [said.format("may")]
    tested = "if c1.at not in ('2026-12-27',):\n    return word\n"
    task = read_task("a loan", {"item": UUID, "word": TEXT}, {})
    assert _assumed(source.format(tested), contracts, task) == [said.format("does")]


@pytest.mark.left_open
def test_a_format_valgebra_leaves_open_is_named() -> None:
    at = {"at": {"format": "uri-template"}}
    contracts = {**_library(), "grant": _tool("grant", at, {"ok": BOOLEAN})}
    task = read_task("a loan", {"word": {"type": "string", "format": "iri-reference"}}, BOOLEAN)
    assert _assumed("c1 = grant(at=word)\nreturn c1.ok\n", contracts, task) == [
        "assumed: no validator asserts the `format` of grant.at, which word may not hold"
    ]


def test_a_link_names_a_format_beside_all_else_it_rests_on() -> None:
    contracts = _library()
    contracts["ask"] = read_contract(contracts["ask"].listing, closed_results=True)
    held = "the output of ask read closed"
    unread = "no validator asserts the `format` of grant.loan, which c1.note may not hold"
    checked = verify(read_program(_grant("c1.note")), contracts, TASK)
    assert [link.assumed for link in checked.links if "c1.note" in link.claim] == [(held, unread)]


@pytest.mark.parametrize("asserted", [False, True])
def test_a_slot_reads_its_formats_once_and_only_where_its_library_does_not(
    *, asserted: bool
) -> None:
    slot = _library(asserted=asserted)["grant"].argument("loan")
    found = formatted(slot)
    assert found is formatted(slot)
    assert (found is None) is asserted
    assert read_task("any text", {}, TEXT).formatted() is None


def test_a_plan_names_the_value_whose_format_it_rests_on() -> None:
    contracts = _library()
    found = plan(contracts, read_task("a loan", {"word": TEXT}, BOOLEAN))
    assert found.program is not None
    assert found.assumed == (
        "no validator asserts the `format` of grant.loan, which word may not hold",
    )
    found = plan(contracts, read_task("a loan's id", {"word": TEXT}, UUID))
    assert found.assumed == (
        "no validator asserts the `format` of the goal, which word may not hold",
    )
    held = read_task("a loan", {"item": UUID}, BOOLEAN, assert_format=True)
    assert plan(_library(asserted=True), held).assumed == ()


def test_a_plan_names_each_format_a_call_on_either_side_rests_on() -> None:
    contracts = {
        "look": _tool("look", {"at": TEXT}, {"state": STATE}),
        "lend": _tool("lend", {"state": {"const": "open"}, "loan": UUID}, {"ok": {"const": 1}}),
        "renew": _tool("renew", {"state": {"const": "closed"}, "on": DATE}, {"ok": {"const": 1}}),
    }
    found = plan(contracts, read_task("one", {"word": TEXT}, {"const": 1}))
    assert found.strong
    assert {*found.assumed} == {
        "no validator asserts the `format` of lend.loan, which word may not hold",
        "no validator asserts the `format` of renew.on, which word may not hold",
    }


def test_a_plan_names_a_format_a_call_after_an_error_rests_on_among_its_assumptions() -> None:
    contracts = {
        "first": _tool("first", {"at": TEXT}, {"ok": {"const": 1}}),
        "second": _tool("second", {"loan": UUID}, {"ok": {"const": 1}}),
    }
    contracts["first"] = read_contract(contracts["first"].listing, closed_results=True)
    found = plan(contracts, read_task("one", {"word": TEXT}, {"const": 1}), errors=True)
    assert found.program is not None
    assert [call.on_error is not None for call in found.program.calls] == [True]
    assert found.assumed == (
        "no validator asserts the `format` of second.loan, which word may not hold",
    )


def test_the_tools_a_program_calls_are_read_on_every_path_of_it() -> None:
    program = read_program(
        "try:\n    a = one()\nexcept ToolError:\n    b = two()\n    return b\n"
        'if a.v in ("x",):\n    c = three()\n    return c\nd = four()\nreturn d\n'
    )
    assert {call.tool for call in planner._calls(program)} == {"one", "two", "three", "four"}


#: Sets a value is given and taken in, a format in some.
SCHEMAS = (
    TEXT,
    UUID,
    DATE,
    STATE,
    {"type": ["string", "integer"]},
    {"type": "string", "pattern": "^[0-9a-f-]{36}$"},
    {"type": "string", "enum": [ONE, "open"]},
    {"type": "string", "enum": [ONE], "format": "uuid"},
    {"anyOf": [UUID, {"type": "null"}]},
    {"type": "object", "properties": {"id": UUID}, "required": ["id"]},
    {"type": "array", "items": DATE},
)


@settings(max_examples=120, deadline=None)
@given(
    given_=st.sampled_from(SCHEMAS),
    taken=st.sampled_from(SCHEMAS),
    goal=st.sampled_from(SCHEMAS),
    constant=st.sampled_from([None, "open", ONE, "2026-12-27"]),
)
def test_a_link_names_a_format_exactly_where_asserting_it_leaves_the_link_unproven(
    given_: object, taken: object, goal: object, constant: str | None
) -> None:
    value = "c1.v" if constant is None else f'"{constant}"'
    program = read_program(f"c1 = give()\nc2 = take(v={value})\nreturn c1.v\n")

    def links(*, asserted: bool) -> list[Link]:
        contracts = {
            "give": _tool("give", {}, {"v": given_}, asserted=asserted),
            "take": _tool("take", {"v": taken}, {"ok": BOOLEAN}, asserted=asserted),
        }
        task = read_task("a value", {}, goal, assert_format=asserted)
        return [*verify(program, contracts, task).links]

    read, held = links(asserted=False), links(asserted=True)
    assert [link.claim for link in read] == [link.claim for link in held]
    for link, asserting in zip(read, held, strict=True):
        assert bool(link.assumed) is (link.verdict == "proven" != asserting.verdict)
        assert not asserting.assumed
