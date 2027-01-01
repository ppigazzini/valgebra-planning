"""A goal written as a record is planned toward by a test of the fields that tell it.

A policy's guard says that a walk arrived with ``{"properties": {"status": {"const": "arrived"}},
"required": ["status"]}``. As a goal the same set is met by part of a result, which a test of
`status` tells: a program returns the whole result past it.
"""

from __future__ import annotations

import itertools
import random
from typing import Any

import pytest

from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.planner import plan, predicates
from valgebra_planning.policy import read_policy
from valgebra_planning.program import render
from valgebra_planning.run import run

PLACE = {"enum": ["hall", "kitchen"]}
STATUS = {"enum": ["arrived", "blocked"]}
SIDE = {"enum": ["left", "right"]}


SHUT: dict[str, Any] = {"closed": {"additionalProperties": False}}


def _record(closed: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """Return the schema of a record requiring each of ``fields``, and ``closed`` beside them."""
    return {"type": "object", "properties": fields, "required": sorted(fields), **(closed or {})}


def _tool(name: str, returned: Any, **hints: bool) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": _record(place=PLACE),
            "outputSchema": returned,
            "annotations": hints,
        }
    )


def _walks(returned: Any) -> dict[str, Contract]:
    return {"walk_to": _tool("walk_to", returned)}


def _const(**fields: Any) -> dict[str, Any]:
    return _record(**{name: {"const": value} for name, value in fields.items()})


ARRIVED = (
    "c1 = walk_to(place=place)\nif c1.status in ('arrived',):\n    return c1\nelse:\n"
    "    stop(c1.status)"
)
BOTH = (
    "c1 = walk_to(place=place)\nif c1.place in ('hall',):\n    if c1.status in ('arrived',):\n"
    "        return c1\n    else:\n        stop(c1.status)\nelse:\n    stop(c1.place)"
)


@pytest.mark.parametrize(
    ("returned", "goal", "program"),
    [
        (_record(status=STATUS), _const(status="arrived"), ARRIVED),
        # Of a record of more, and one whose other field is no list.
        (_record(status=STATUS, place=PLACE), _const(status="arrived"), ARRIVED),
        (_record(status=STATUS, note={"type": "string"}), _const(status="arrived"), ARRIVED),
        # Two fields are two tests, and one every result passes is none.
        (_record(status=STATUS, place=PLACE), _const(status="arrived", place="hall"), BOTH),
        (
            _record(status=STATUS, place=PLACE),
            _record(status={"const": "arrived"}, place=PLACE),
            ARRIVED,
        ),
        # A closed goal is met by a closed result.
        (
            _record(status=STATUS, **SHUT),
            _record(status={"const": "arrived"}, **SHUT),
            ARRIVED,
        ),
        # The goal a spelling no listing is read off.
        (
            _record(status=STATUS),
            _record(status={"not": {"const": "blocked"}}),
            ARRIVED,
        ),
        # A field that lists some members beside a set of texts is tested on those.
        (
            _record(status={"anyOf": [STATUS, {"type": "string", "pattern": "^x"}]}),
            _const(status="arrived"),
            ARRIVED,
        ),
        # A record inside the result, beside a field that lists members of its own.
        (
            _record(walk=_record(status=STATUS), mode={"enum": ["near", "far"]}),
            _const(status="arrived"),
            ARRIVED.replace("c1.status", "c1.walk.status").replace("return c1", "return c1.walk"),
        ),
        # A record a key opens: its test comes first.
        (
            {"type": "object", "properties": {"walk": _record(status=STATUS)}},
            _const(status="arrived"),
            (
                'c1 = walk_to(place=place)\nif "walk" in c1:\n'
                "    if c1.walk.status in ('arrived',):\n"
                "        return c1.walk\n    else:\n        stop(c1.walk.status)\n"
                "else:\n    stop(c1)"
            ),
        ),
        # Each field is tested on what a result in the goal carries there, and the side a result
        # names arrived at says its status.
        (
            {
                **_record(status=STATUS, side=SIDE),
                "anyOf": [
                    _const(status="arrived", side="left"),
                    _const(status="blocked", side="right"),
                ],
            },
            _const(side="left"),
            ARRIVED,
        ),
    ],
    ids=[
        "one",
        "more",
        "free",
        "two",
        "every",
        "closed",
        "not",
        "some",
        "inside",
        "opened",
        "tied",
    ],
)
def test_a_goal_written_as_a_record_is_returned_past_a_test_of_the_fields_that_tell_it(
    returned: Any, goal: Any, program: str
) -> None:
    found = plan(_walks(returned), read_task("go", {"place": PLACE}, goal))
    assert (found.program and render(found.program), found.strong) == (program, False)


VALUES = {"a": ["x", "y", "z"], "b": [True, False], "c": [1, 2]}


def _drawn(draw: random.Random, kept: dict[str, list[Any]]) -> dict[str, Any]:
    """Return a goal asking each field for the values ``kept`` of it, in one of its spellings."""
    fields = {
        name: draw.choice(
            [
                {"enum": values},
                {"anyOf": [{"const": one} for one in values]},
                {"not": {"enum": [one for one in VALUES[name] if one not in values]}},
            ]
        )
        for name, values in kept.items()
    }
    goals = [_record(**fields), {"allOf": [_record(**{n: f}) for n, f in fields.items()]}]
    return draw.choice(goals)


def test_a_program_returns_a_record_exactly_where_the_goal_holds_it() -> None:
    """Of each result a tool may return: a goal listing the values of each field is told whole, and
    one that asks two fields to agree by no program but one that is right."""
    draw = random.Random(0)
    told = 0
    for _ in range(150):
        names = sorted(draw.sample(sorted(VALUES), draw.choice([1, 2, 3])))
        returned = _record(**{name: {"enum": VALUES[name]} for name in names})
        kept = {
            name: sorted(draw.sample(VALUES[name], draw.randint(1, len(VALUES[name]) - 1)))
            for name in draw.sample(names, draw.randint(1, len(names)))
        }
        other = {name: [one for one in VALUES[name] if one not in kept[name]] for name in kept}
        each = draw.random() < 0.7
        goal = _drawn(draw, kept)
        if not each:
            goal = {"anyOf": [goal, _drawn(draw, other)]}
        tools, task = _walks(returned), read_task("go", {"place": PLACE}, goal)
        program = plan(tools, task).program
        assert program is not None or not each, goal
        if program is None:
            continue
        told += 1
        for values in itertools.product(*(VALUES[name] for name in names)):
            result = dict(zip(names, values, strict=True))
            ran = run(
                program, tools, task, {"place": "hall"}, {"walk_to": lambda _=result, **__: _}
            )
            assert (ran.value == result) is task.goal.is_valid(result), (goal, result)
            assert (ran.stopped is not None) is not task.goal.is_valid(result)
    assert told > 100


def test_a_strong_program_goes_on_where_the_record_is_not_the_goal_s() -> None:
    taken = {"name": "carry", "inputSchema": _record(status={"const": "blocked"})}
    carry = read_contract({**taken, "outputSchema": _const(status="arrived")})
    tools = {**_walks(_record(status=STATUS)), "carry": carry}
    found = plan(tools, read_task("go", {"place": PLACE}, _const(status="arrived")), weak=False)
    assert found.program is not None
    assert (found.strong, render(found.program)) == (
        True,
        (
            "c1 = walk_to(place=place)\nif c1.status in ('arrived',):\n    return c1\nelse:\n"
            "    c2 = carry(status=c1.status)\n    return c2"
        ),
    )


def test_each_field_tested_is_read_by_its_own_cells_past_the_test_it_fails() -> None:
    """`turn` takes the side no goal holds and `lift` the status, each where its test fails."""
    goal = _const(status="arrived", side="left")
    other = {"lift": _record(status={"const": "blocked"}), "turn": _record(side={"const": "right"})}
    tools = _walks(_record(status=STATUS, side=SIDE)) | {
        name: read_contract({"name": name, "inputSchema": takes, "outputSchema": goal})
        for name, takes in other.items()
    }
    found = plan(tools, read_task("go", {"place": PLACE}, goal), weak=False)
    assert found.program is not None
    assert (found.strong, render(found.program)) == (
        True,
        (
            "c1 = walk_to(place=place)\nif c1.side in ('left',):\n"
            "    if c1.status in ('arrived',):\n        return c1\n    else:\n"
            "        c2 = lift(status=c1.status)\n        return c2\nelse:\n"
            "    c2 = turn(side=c1.side)\n    return c2"
        ),
    )


def test_the_members_a_test_of_a_record_reads_are_each_a_predicate_of_its_field() -> None:
    goal = read_task("go", {"place": PLACE}, _const(status="arrived", side="left"))
    asked = predicates(_walks(_record(status=STATUS, side=SIDE)), goal)
    names = [name for one in asked for name in one.names if isinstance(name, tuple)]
    assert sorted(name for name in names if name[0] == "telling") == [
        ("telling", "walk_to", "0"),
        ("telling", "walk_to", "1"),
    ]


def test_a_strong_program_for_the_first_goal_is_sought_by_its_own_tests() -> None:
    """The two goals' union is searched first, whose test takes `blocked` too, and the plan is the
    one that returns in the first goal on every path."""
    taken = {"name": "carry", "inputSchema": _record(status={"enum": ["blocked", "lost"]})}
    carry = read_contract({**taken, "outputSchema": _const(status="arrived")})
    tools = {**_walks(_record(status={"enum": ["arrived", "blocked", "lost"]})), "carry": carry}
    goals = _const(status="arrived"), [_const(status="blocked")]
    task = read_task("go", {"place": PLACE}, goals[0], fallbacks=goals[1])
    found = plan(tools, task, weak=False)
    assert found.program is not None
    assert (found.strong, render(found.program)) == (
        True,
        (
            "c1 = walk_to(place=place)\nif c1.status in ('arrived',):\n    return c1\nelse:\n"
            "    c2 = carry(status=c1.status)\n    return c2"
        ),
    )


def test_a_stop_beside_a_record_settles_what_a_policy_holds_open() -> None:
    owed = read_policy(
        {
            "name": "a walk is reported",
            "initial": "still",
            "bad": [],
            "pending": ["walked"],
            "transitions": [
                {"from": "still", "tool": "walk_to", "to": "walked"},
                {"from": "walked", "tool": "report", "to": "still"},
            ],
        }
    )
    tools = {**_walks(_record(status=STATUS)), "report": _tool("report", _const(done=True))}
    task = read_task("go", {"place": PLACE}, _const(status="arrived"))
    found = plan(tools, task, policies=[owed])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = walk_to(place=place)\nif c1.status in ('arrived',):\n    c2 = report(place=place)\n"
        "    return c1\nelse:\n    c2 = report(place=place)\n    stop(c1.status)"
    )


def test_the_tests_of_a_record_s_fields_each_take_a_step() -> None:
    """A bound one step short of them cuts the path, and the reason says that it did, though no
    call past the first may be made, a read asked again."""
    returned = _record(status=STATUS, side=SIDE)
    tools = {"walk_to": _tool("walk_to", returned, readOnlyHint=True)}
    task = read_task("go", {"place": PLACE}, _const(status="arrived", side="left"))
    for depth in (1, 2):
        short = plan(tools, task, depth=depth)
        assert (short.program, short.cut > 0) == (None, True)
        assert short.reason is not None
        assert "cut paths short of the goal" in short.reason
        assert WHOLE not in short.reason
        # Each tool whose tests the bound leaves no step for is one path cut.
        both = {name: _tool(name, returned, readOnlyHint=True) for name in ("drive_to", "walk_to")}
        assert plan(both, task, depth=depth).cut == 2
    found = plan(tools, task, depth=3)
    assert found.program is not None
    assert render(found.program) == BOTH.replace("place in ('hall'", "side in ('left'").replace(
        "stop(c1.place)", "stop(c1.side)"
    )


WHOLE = (
    "; the whole result of walk_to meets the goal and lies outside it, and no test of the members "
    "its fields list puts it there"
)


@pytest.mark.parametrize(
    ("returned", "goal"),
    [
        (_record(status={"type": "string"}), _const(status="arrived")),
        (_record(status=STATUS), _const(status="arrived", place="hall")),
        (_record(status=STATUS), _record(status={"const": "arrived"}, **SHUT)),
        (
            _record(status=STATUS, place=PLACE),
            {
                "anyOf": [
                    _const(status="arrived", place="hall"),
                    _const(status="blocked", place="kitchen"),
                ]
            },
        ),
        # No program writes an infinity, which `1e999` is read as, nor tells `1` from `true`.
        (_record(far={"enum": [0, float("inf")]}), _record(far={"minimum": 1})),
    ],
    ids=["free", "a-field-it-may-lack", "open", "two-that-agree", "infinite"],
)
def test_a_reason_names_a_whole_result_no_test_of_its_fields_puts_in_the_goal(
    returned: Any, goal: Any
) -> None:
    found = plan(_walks(returned), read_task("go", {"place": PLACE}, goal))
    assert found.program is None
    assert found.reason is not None
    assert WHOLE in found.reason


def test_a_member_a_run_s_equality_parts_otherwise_puts_no_record_in_the_goal() -> None:
    """Python holds ``True`` equal to ``1``, and a goal of ``1`` does not hold ``true``."""
    tools = _walks(_record(seen={"enum": [1, True]}))
    assert plan(tools, read_task("go", {"place": PLACE}, _const(seen=1))).program is None


def test_a_record_returned_past_its_tests_counts_in_the_first_goal_it_lies_in() -> None:
    """With goals in an order, the plan is the one returning in the first more often, and it names
    that return; without the tests read, one returning in the second would rank with it."""
    tools = {
        "ask": _tool("ask", _record(status={"enum": ["blocked", "lost"]})),
        "walk_to": _tool("walk_to", _record(status={"enum": ["arrived", "blocked", "lost"]})),
    }
    goals = _const(status="arrived"), [_const(status="blocked")]
    found = plan(tools, read_task("go", {"place": PLACE}, goals[0], fallbacks=goals[1]))
    assert found.program is not None
    assert render(found.program).startswith(ARRIVED.partition("else")[0])
    assert found.preferred == ("then",)


def test_a_reason_names_each_whole_result_no_test_puts_in_the_goal() -> None:
    free = _record(status={"type": "string"})
    tools = {name: _tool(name, free) for name in ("drive_to", "walk_to")}
    found = plan(tools, read_task("go", {"place": PLACE}, _const(status="arrived")))
    assert WHOLE.replace("walk_to", "drive_to or walk_to") in str(found.reason)
