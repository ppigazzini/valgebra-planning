"""An array that may hold an item twice is refuted by one that does, where none may repeat."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import verify as verifier
from valgebra_planning._valgebra import compile_schema
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.verify import Link, verify

BOOLEAN = {"type": "boolean"}
UNIQUE = {"type": "array", "uniqueItems": True}
IDENTIFIER = {"type": "string", "pattern": "^obj_[0-9]+$"}
RECORD = {
    "type": "object",
    "properties": {"id": IDENTIFIER, "at": {"type": "number"}},
    "required": ["id", "at"],
}


def _tool(name: str, takes: Mapping[str, Any], gives: Mapping[str, Any]) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
        }
    )


def _link(gives: Any, takes: Any, **whole: Any) -> Link:
    """Return the link of a value of ``gives`` passed where ``takes`` is read.

    ``whole`` holds the keywords the result giving the value has beside its fields.
    """
    get = _tool("get", {}, {"v": gives}).listing
    get = read_contract({**get, "outputSchema": {**get["outputSchema"], **whole}})
    contracts = {"get": get, "put": _tool("put", {"v": takes}, {})}
    program = read_program("c1 = get()\nc2 = put(v=c1.v)\nreturn c2\n")
    task = read_task("put a value", {}, {"type": "object"})
    (link,) = [one for one in verify(program, contracts, task).links if "put.v" in one.claim]
    return link


def _array(items: Any, **keywords: Any) -> dict[str, Any]:
    return {"type": "array", "items": items, **keywords}


def _held(schema: Any) -> dict[str, Any]:
    return {"type": "object", "properties": {"xs": schema}, "required": ["xs"]}


#: What a tool gives and the next takes, where an item may be repeated and none may be.
REPEATING = {
    "ids": (_array(IDENTIFIER), UNIQUE),
    "integers": (_array({"type": "integer", "minimum": 1}), UNIQUE),
    "records": (_array(RECORD), UNIQUE),
    "one at least": (_array(IDENTIFIER, minItems=1), UNIQUE),
    "two at most": (_array(IDENTIFIER, maxItems=2), UNIQUE),
    "four at least": (_array(IDENTIFIER, minItems=4), UNIQUE),
    "in a record": (_held(_array(IDENTIFIER)), _held(UNIQUE)),
    "in an array": (_array(_array(IDENTIFIER, minItems=1), minItems=1), _array(UNIQUE)),
    "two places of three": (
        _array(False, prefixItems=[IDENTIFIER, {"type": "integer"}, IDENTIFIER], minItems=3),
        UNIQUE,
    ),
    "the last two places of five": (
        _array(
            False,
            prefixItems=[BOOLEAN, RECORD, {"type": "null"}, IDENTIFIER, IDENTIFIER],
            minItems=5,
        ),
        UNIQUE,
    ),
}


@pytest.mark.left_open
@pytest.mark.parametrize(("gives", "takes"), REPEATING.values(), ids=[*REPEATING])
def test_an_array_that_may_repeat_an_item_is_refuted_by_one_that_does(
    gives: Any, takes: Any
) -> None:
    link = _link(gives, takes)
    assert link.verdict == "refuted"
    (found,) = link.counterexample
    assert compile_schema(gives).is_valid(found)
    assert not compile_schema(takes).is_valid(found)


@pytest.mark.left_open
def test_a_goal_no_item_of_which_repeats_is_refuted_so_too() -> None:
    contracts = {"get": _tool("get", {}, {"v": _array(IDENTIFIER)})}
    checked = critique(
        "c1 = get()\nreturn c1.v\n", contracts, read_task("ids that differ", {}, UNIQUE)
    )
    assert not checked.accepted
    (link,) = [one for one in checked.verification.links if one.verdict != "proven"]
    ((one, other),) = link.counterexample
    assert one == other


@pytest.mark.left_open
def test_an_array_that_repeats_no_item_is_left_open_with_no_value() -> None:
    """valgebra reads no two places apart in a predicate, and no value tried repeats an item."""
    apart = _array(False, prefixItems=[{"const": 1}, {"const": 2}], minItems=2)
    link = _link(apart, UNIQUE)
    assert (link.verdict, link.counterexample) == ("undecided", ())


@pytest.mark.left_open
def test_an_array_its_whole_result_holds_to_repeat_none_is_shown_repeating_none() -> None:
    """The field takes any integers, and another keyword of the result two that differ."""
    differ = _array(False, prefixItems=[{"const": 1}, {"const": 2}], minItems=2)
    link = _link(_array({"type": "integer"}), UNIQUE, anyOf=[{"properties": {"v": differ}}])
    assert (link.verdict, link.counterexample) == ("undecided", ())


def test_an_array_whose_schema_repeats_none_is_proven() -> None:
    assert _link(_array(IDENTIFIER, uniqueItems=True), UNIQUE).verdict == "proven"
    assert _link(_array(IDENTIFIER, maxItems=1), UNIQUE).verdict == "proven"


def test_a_value_is_tried_with_each_item_at_each_other_place_of_its_array() -> None:
    def of(value: Any) -> list[Any]:
        return list(verifier._repeated(value))

    assert of([]) == of("ab") == of(3) == of(None) == of({"a": 1}) == []
    assert of(["a"]) == [["a", "a"]]
    assert of(["a", "b"]) == [["a", "a"], ["b", "b"]]
    assert of([1, 2, 3]) == [[1, 1, 3], [1, 2, 1], [2, 2, 3], [1, 2, 2], [3, 2, 3], [1, 3, 3]]
    assert of({"a": 1, "b": [2], "c": [3]}) == [
        {"a": 1, "b": [2, 2], "c": [3]},
        {"a": 1, "b": [2], "c": [3, 3]},
    ]
    assert of([0, [1], {"d": [2]}])[-2:] == [[0, [1, 1], {"d": [2]}], [0, [1], {"d": [2, 2]}]]


@pytest.mark.left_open
def test_a_link_left_open_tries_a_bounded_number_of_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    def counted(value: Any) -> Any:
        for repeated in original(value):
            asked.append(repeated)
            yield repeated

    original = verifier._repeated
    monkeypatch.setattr(verifier, "_repeated", counted)
    assert _link(_array(IDENTIFIER, uniqueItems=True), UNIQUE).verdict == "proven"
    assert _link({"type": "integer"}, {"type": "string"}).verdict == "refuted"
    held = {"anyOf": [{"properties": {"v": UNIQUE}}]}
    assert _link(_array(IDENTIFIER), UNIQUE, **held).verdict == "proven"
    assert asked == []
    # Every array drawn is the one there is, whose five places repeat an item in 20 ways.
    apart = _array(False, prefixItems=[{"const": at} for at in range(5)], minItems=5)
    assert _link(apart, UNIQUE).verdict == "undecided"
    assert len(asked) == 20
    asked.clear()
    monkeypatch.setattr(verifier, "_REPEATS", 7)
    assert _link(apart, UNIQUE).verdict == "undecided"
    assert len(asked) == 7


ITEMS = [
    IDENTIFIER,
    BOOLEAN,
    RECORD,
    {"type": "integer"},
    {"enum": ["a", "b"]},
    {"const": 1},
    _array({"type": "null"}),
]


@pytest.mark.left_open
@settings(max_examples=120, deadline=None)
@given(
    items=st.sampled_from(ITEMS),
    least=st.integers(0, 3),
    more=st.none() | st.integers(0, 2),
    unique=st.booleans(),
    kept=st.booleans(),
)
def test_a_drawn_array_is_refuted_exactly_where_it_may_repeat_an_item(
    items: Any,
    least: int,
    more: int | None,
    unique: bool,  # noqa: FBT001 - what a drawn schema says
    kept: bool,  # noqa: FBT001 - whether the target declares the items
) -> None:
    # Two booleans alone differ, so an array of three that all do holds no value.
    least = min(least, 1) if unique else least
    gives = _array(items, minItems=least, **({} if more is None else {"maxItems": least + more}))
    if unique:
        gives["uniqueItems"] = True
    link = _link(gives, {**UNIQUE, "items": items} if kept else UNIQUE)
    may = not unique and (more is None or least + more >= 2)
    assert (link.verdict == "refuted") is may
    if may:
        (found,) = link.counterexample
        assert compile_schema(gives).is_valid(found)
        assert not compile_schema(UNIQUE).is_valid(found)
