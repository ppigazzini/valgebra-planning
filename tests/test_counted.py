"""A range of integers is read as the JSON numbers it holds, and no other value Python has.

valgebra's integers hold each instance of a subclass of `int`, which no JSON text writes. A bound
reads the number such an instance holds and a listed number does not equal it, so the integers from
1 to 3 are proven to lie outside 1, 2 and 3. Each answer here is held to the numbers themselves,
tried one by one.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning._valgebra import compile_schema, union
from valgebra_planning.cells import Predicate, abstract, gather
from valgebra_planning.contracts import Contract, counted, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.planner import plan
from valgebra_planning.program import render
from valgebra_planning.verify import verify

BOOLEAN = {"type": "boolean"}
RANGE = {"type": "integer", "minimum": 1, "maximum": 3}
LISTED = {"enum": [1, 2, 3]}
TASK = read_task("t", {}, BOOLEAN)
PASSED = "c1 = pick()\nc2 = show(page=c1.page)\nreturn c2.ok"


def _record(**fields: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": fields,
        "required": sorted(fields),
        "additionalProperties": False,
    }


def _tools(given: Any, taken: Any, **document: Any) -> dict[str, Contract]:
    shown = {**_record(page=given), **document}
    return {
        "pick": read_contract(
            {
                "name": "pick",
                "inputSchema": _record(),
                "outputSchema": shown,
                "annotations": {"readOnlyHint": True},
            }
        ),
        "show": read_contract(
            {
                "name": "show",
                "inputSchema": _record(page=taken),
                "outputSchema": _record(ok=BOOLEAN),
            }
        ),
    }


@pytest.mark.parametrize(
    ("given", "taken"),
    [
        (RANGE, LISTED),
        ({"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 4}, LISTED),
        ({"type": "integer", "minimum": 0.5, "maximum": 3.5}, LISTED),
        ({"type": "integer", "minimum": 0, "maximum": 10, "multipleOf": 5}, {"enum": [0, 5, 10]}),
        ({"type": "integer", "minimum": 1, "maximum": 1}, {"const": 1}),
        ({"type": ["integer", "null"], "minimum": 1, "maximum": 2}, {"enum": [1, 2, None]}),
        ({"anyOf": [RANGE, {"type": "null"}]}, {"enum": [1, 2, 3, None]}),
        ({"oneOf": [RANGE, {"type": "null"}]}, {"enum": [1, 2, 3, None]}),
        ({"allOf": [RANGE, {"minimum": 2}]}, {"enum": [1, 2, 3]}),
        ({"$ref": "#/$defs/page"}, LISTED),
    ],
    ids=[
        *("closed", "open", "between", "steps", "one", "nullable", "a union", "one of two"),
        *("a meet", "a reference"),
    ],
)
def test_a_range_of_integers_lies_in_a_list_of_them(given: Any, taken: Any) -> None:
    """The planner tests nothing either: no number the first holds is outside the second."""
    tools = _tools(given, taken, **{"$defs": {"page": RANGE}})
    checked = critique(PASSED, tools, TASK)
    assert (checked.accepted, checked.notes) == (True, ())
    found = plan(tools, TASK)
    assert found.program is not None
    assert (render(found.program), found.strong) == (PASSED, True)


@pytest.mark.parametrize(
    ("given", "taken", "outside"),
    [
        (RANGE, {"enum": [1, 3]}, 2),
        ({"type": "integer", "minimum": 0, "maximum": 1000}, {"type": "integer", "minimum": 1}, 0),
        ({"type": "integer", "minimum": 0}, {"type": "integer", "minimum": 1}, 0),
        (
            {"type": "integer", "minimum": 0, "maximum": 600, "multipleOf": 5},
            {"enum": [one for one in range(0, 601, 5) if one != 385]},
            385,
        ),
        (
            {"type": "integer", "minimum": 0, "maximum": 99},
            {"enum": [one for one in range(100) if one != 57]},
            57,
        ),
    ],
    ids=["one listed too few", "one below", "one below no end", "one step", "one of many"],
)
def test_a_range_reaching_past_its_argument_names_a_number_outside(
    given: Any, taken: Any, outside: int
) -> None:
    checked = critique(PASSED, _tools(given, taken), TASK)
    assert checked.verification.links[0].counterexample == (outside,)
    assert f"; {outside} lies outside; " in checked.notes[0]


@pytest.mark.left_open
@pytest.mark.parametrize("last", [799, 800])
def test_a_range_valgebra_leaves_open_is_decided_by_its_numbers(last: int) -> None:
    """A function reads a step that is no binary fraction, and no proof sees what it takes."""
    given = {"type": "integer", "minimum": 0, "maximum": last}
    taken = {"anyOf": [{"enum": [*range(800)]}, {"type": "integer", "multipleOf": 0.7}]}
    sets = [(at, compile_schema(one), one, one) for at, one in enumerate((given, taken))]
    ranged = [cell for cell in abstract(gather(sets)).cells if 0 in cell.inside]
    assert [cell.status for cell in ranged] == ["inhabited"] * (last - 798)
    tools = _tools(given, taken)
    checked = critique(PASSED, tools, TASK)
    assert checked.accepted == (last == 799)
    assert checked.verification.links[0].counterexample == (() if last == 799 else (800,))
    found = plan(tools, TASK)
    assert found.program is not None
    assert (render(found.program) == PASSED) == found.strong == (last == 799)
    assert [gap.examples for gap in found.uncovered] == [(800,)] * (last == 800)


@pytest.mark.parametrize("most", [3, 40])
def test_a_number_a_record_carries_in_no_run_is_outside_no_argument(most: int) -> None:
    """The record bounds its page below what the page's own range says."""
    page = {"type": "integer", "minimum": 1, "maximum": most}
    below = {"properties": {"page": {"maximum": most // 2}}}
    found = {**_record(page=page), "oneOf": [below]}
    tools = _tools(RANGE, {"enum": [*range(1, most // 2 + 1)]}) | {
        "pick": read_contract({"name": "pick", "inputSchema": _record(), "outputSchema": found})
    }
    assert critique(PASSED, tools, TASK).accepted


def test_a_number_a_record_carries_past_the_first_eight_outside_refutes_the_link() -> None:
    page = {"type": "integer", "minimum": 1, "maximum": 40}
    found = {**_record(page=page), "oneOf": [{"properties": {"page": {"enum": [1, 30]}}}]}
    tools = _tools(RANGE, {"const": 1}) | {
        "pick": read_contract({"name": "pick", "inputSchema": _record(), "outputSchema": found})
    }
    assert critique(PASSED, tools, TASK).verification.links[0].verdict == "refuted"


@pytest.mark.parametrize(
    ("tested", "end", "accepted"),
    [
        ("1, 2, 3", "return c1", True),
        ("1, 2, 3", "stop(c1)", True),
        ("1, 3", "return c1", False),
        ("1, 3", "stop(c1)", False),
    ],
)
def test_no_run_takes_the_other_side_of_a_test_of_each_number(
    tested: str, end: str, *, accepted: bool
) -> None:
    source = f"c1 = pick()\nif c1.page in ({tested}):\n    c2 = show(page=c1.page)\n"
    source += f"    return c2.ok\n{end}\n"
    assert critique(source, _tools(RANGE, LISTED), TASK).accepted == accepted


def test_the_cells_of_a_goal_spelled_as_its_first_range_hold_the_fallback_s_numbers() -> None:
    low, high = ({"type": "integer", "minimum": least, "maximum": least + 1} for least in (1, 50))
    whole = {"type": "integer", "minimum": 0}
    either = union(compile_schema(low), compile_schema(high))
    named = [("goal", either, low, low), ("whole", compile_schema(whole), whole, whole)]
    first = {"enum": [1, 2]}
    named.append(("first", compile_schema(first), first, first))
    found = abstract(gather(named))
    assert {frozenset({0, 1}), frozenset({0, 1, 2})} <= {cell.inside for cell in found.cells}


@pytest.mark.parametrize("wide", [True, False], ids=["the wider first", "the range first"])
def test_a_range_among_wider_sets_leaves_no_cell_past_the_numbers_listed(*, wide: bool) -> None:
    sets = [{"type": "integer", "minimum": 0}, RANGE, LISTED][:: 1 if wide else -1]
    found = abstract(gather((at, compile_schema(one), one, one) for at, one in enumerate(sets)))
    whole = {cell.inside for cell in found.cells if 1 in cell.inside}
    assert whole == {frozenset({0, 1, 2})}


@pytest.mark.parametrize(
    "among",
    [lambda one: {"type": "array", "items": one}, lambda one: _record(at=one)],
    ids=["an array", "a record"],
)
def test_a_range_inside_an_array_or_a_record_is_refuted_with_no_value(among: Any) -> None:
    """The limit `docs/method.md` states: valgebra decides these, over the values Python holds."""
    checked = critique(PASSED, _tools(among(RANGE), among(LISTED)), TASK)
    (link, *_) = checked.verification.links
    assert (link.verdict, link.counterexample) == ("refuted", ())
    assert "; no JSON value tried lies outside; " in checked.notes[0]


@pytest.mark.parametrize(
    ("schema", "root", "found"),
    [
        (RANGE, True, [1, 2, 3, 1.0, 2.0, 3.0]),
        ({"type": "integer", "minimum": 0.5, "maximum": 2.5}, True, [1, 2, 1.0, 2.0]),
        ({**RANGE, "exclusiveMinimum": 1, "exclusiveMaximum": 3}, True, [2, 2.0]),
        ({"type": "integer", "minimum": 0, "maximum": 1023}, True, 2048),
        ({"type": "integer", "minimum": 0, "maximum": 1024}, True, None),
        ({"type": "integer", "minimum": 2**53, "maximum": 2**53}, True, [2**53, 2.0**53]),
        ({"type": "integer", "minimum": 2**53 + 1, "maximum": 2**53 + 1}, True, None),
        ({"type": "integer", "minimum": -(10**400), "maximum": 10**400}, True, None),
        ({"type": "integer", "minimum": 1}, True, None),
        ({"type": "integer", "maximum": 1}, True, None),
        ({"type": "number", "minimum": 1, "maximum": 1}, True, None),
        (LISTED, True, None),
        ({"anyOf": [RANGE, {"type": "string"}]}, True, None),
        ({"anyOf": [RANGE, {"const": "a"}]}, True, [1, 2, 3, 1.0, 2.0, 3.0, "a"]),
        (True, True, None),
    ],
)
def test_a_range_is_listed_where_its_bounds_leave_few_integers(
    schema: Any, root: Any, found: list[Any] | int | None
) -> None:
    kept = counted(schema, root)
    if isinstance(found, int):
        assert kept is not None
        assert len(kept) == found
    else:
        assert (kept and [*map(repr, kept)]) == (found and [*map(repr, found)])


NUMBERS = st.integers(-3, 6)
BOUNDED = st.tuples(NUMBERS, st.integers(0, 4)).map(
    lambda drawn: {"type": "integer", "minimum": drawn[0], "maximum": sum(drawn)}
)
NAMED = st.lists(NUMBERS, min_size=1, max_size=6, unique=True).map(lambda drawn: {"enum": drawn})
WIDE = st.builds(lambda least: {"type": "integer", "minimum": least}, NUMBERS)
SETS = BOUNDED | NAMED | WIDE


def _holds(schema: dict[str, Any], number: int) -> bool:
    if "enum" in schema:
        return number in schema["enum"]
    return schema["minimum"] <= number <= schema.get("maximum", math.inf)


@settings(deadline=None)
@given(given=BOUNDED, taken=SETS, tested=st.lists(NUMBERS, min_size=1, max_size=4, unique=True))
def test_a_drawn_range_passed_under_a_test_is_refuted_exactly_where_a_number_breaks_it(
    given: dict[str, Any], taken: dict[str, Any], tested: list[int]
) -> None:
    """Each side of the test passes what it leaves, and no side no number takes is refuted."""
    numbers = [one for one in range(-3, 11) if _holds(given, one)]
    written = ", ".join(map(str, tested))
    source = (
        f"c1 = pick()\nif c1.page in ({written},):\n    c2 = show(page=c1.page)\n"
        "    return c2.ok\nc3 = show(page=c1.page)\nreturn c3.ok\n"
    )
    checked = verify(read_program(source, TASK.held), _tools(given, taken), TASK)
    for line, within in ((3, True), (5, False)):
        broken = [one for one in numbers if (one in tested) == within and not _holds(taken, one)]
        for link in checked.links:
            if link.line == line and link.claim.startswith("c1.page <= "):
                assert (link.verdict == "refuted") == bool(broken), (line, link)
                assert not link.counterexample or link.counterexample[0] in broken


@settings(deadline=None)
@given(drawn=st.lists(SETS, min_size=1, max_size=4))
def test_a_cell_of_drawn_ranges_stands_exactly_where_a_number_lies_in_it(
    drawn: list[dict[str, Any]],
) -> None:
    predicates = gather(
        (place, compile_schema(schema), schema, schema) for place, schema in enumerate(drawn)
    )
    found = abstract(predicates)
    ranged = [cell for cell in found.cells if any(_ranges(predicates[i]) for i in cell.inside)]
    held = {cell.inside for cell in ranged}
    assert all(cell.witness and cell.status == "inhabited" for cell in ranged)
    numbers = {
        frozenset(i for i, one in enumerate(predicates) if one.values.is_valid(number))
        for number in range(-20, 30)
    }
    assert held == {inside for inside in numbers if any(_ranges(predicates[i]) for i in inside)}


def _ranges(predicate: Predicate) -> bool:
    return isinstance(predicate.schema, dict) and "maximum" in predicate.schema
