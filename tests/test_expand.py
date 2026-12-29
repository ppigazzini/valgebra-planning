"""A plan bounded by the states its search expands: the same on every machine, and honest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from valgebra_planning.contracts import Contract, Task, read_contract, read_task
from valgebra_planning.library import Library, Problem, read_library
from valgebra_planning.planner import Plan, plan
from valgebra_planning.verify import verify

EXAMPLES = Path(__file__).parent.parent / "examples"
PARCELS = read_library(EXAMPLES / "parcels")


def _planned(library: Library, problem: Problem, expand: int | None) -> Plan:
    return plan(
        library.tools,
        problem.task,
        depth=problem.depth or 6,
        expand=expand,
        errors=problem.errors,
        policies=problem.policies,
        flows=problem.flows,
        types=problem.types,
        postconditions=problem.postconditions,
        sets=library.sets,
    )


@pytest.mark.parametrize("problem", PARCELS.problems, ids=lambda problem: problem.task.name)
def test_a_plan_expands_no_more_states_than_it_may_and_returns_what_it_proves(
    problem: Problem,
) -> None:
    whole = _planned(PARCELS, problem, None)
    found = 0
    for expand in range(1, whole.expanded + 2):
        bounded = _planned(PARCELS, problem, expand)
        assert bounded.expanded <= expand
        if bounded.program is None:
            assert not found
            assert bounded.reason is not None
            assert bounded.reason.startswith(f"no program found in the {expand} states")
            continue
        found += 1
        checked = verify(
            bounded.program,
            PARCELS.tools,
            problem.task,
            errors=problem.errors,
            policies=problem.policies,
            flows=problem.flows,
            postconditions=problem.postconditions,
            sets=PARCELS.sets,
        )
        assert checked.verified
        assert bounded.strong == whole.strong
    assert found
    assert _planned(PARCELS, problem, whole.expanded + 5_000) == whole


def test_the_reason_names_the_search_the_states_were_spent_in() -> None:
    (problem, *_) = PARCELS.problems
    whole = _planned(PARCELS, problem, None)
    assert not whole.strong
    reasons = [_planned(PARCELS, problem, n).reason for n in range(1, whole.expanded + 1)]
    sought = [
        reason.partition("seeking ")[2].partition(" calls")[0] for reason in reasons if reason
    ]
    # Under two calls and tests this task's search expands no state: the bound cuts each at once.
    assert list(dict.fromkeys(sought)) == [
        *(f"a strong program of at most {bound}" for bound in range(2, 7)),
        "a weak program of at most 6",
    ]


def _named(name: str, inputs: dict[str, Any], results: dict[str, Any]) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
            "outputSchema": {"type": "object", "properties": results, "required": [*results]},
        }
    )


TEXT = {"type": "string"}
TOOLS = {
    "find": _named("find", {"q": TEXT}, {"at": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}),
    "ask": _named("ask", {"q": TEXT}, {"said": {"enum": ["yes", "no"]}}),
    "beg": _named("beg", {"q": TEXT}, {"said": {"enum": ["yes", "no"]}, "why": TEXT}),
    "note": _named("note", {"said": {"const": "yes"}}, {"noted": {"const": "noted"}}),
    "poll": _named("poll", {"q": TEXT}, {"seen": {"const": "yes"}}),
    "read": _named("read", {"q": TEXT}, {"seen": {"const": "yes"}}),
}
NOTED = {"const": "noted"}


@pytest.mark.parametrize(
    ("tools", "task", "first"),
    [
        pytest.param(
            ("find", "ask", "note"),
            read_task("t", {"q": TEXT}, {"type": "integer"}, fallbacks=[NOTED]),
            56,
            id="a stop filled toward the next goal",
        ),
        pytest.param(
            ("ask", "beg", "note"), read_task("t", {"q": TEXT}, NOTED), 47, id="two weak programs"
        ),
        pytest.param(
            ("poll", "read", "note"), read_task("t", {"q": TEXT}, NOTED), 4, id="two that tie"
        ),
        pytest.param(
            ("ask", "note"),
            read_task("t", {"q": TEXT}, {"const": "never"}, fallbacks=[NOTED]),
            26,
            id="a first goal no tool reaches",
        ),
    ],
)
def test_a_program_found_is_kept_when_the_states_are_spent_weighing_others(
    tools: tuple[str, ...], task: Task, first: int
) -> None:
    """``first`` is how many states find one: those spent weighing others after it lose none."""
    held = {name: TOOLS[name] for name in tools}
    whole = plan(held, task)
    plans = [plan(held, task, expand=expand) for expand in range(1, 200)]
    assert [one.program is not None for one in plans] == [n >= first for n in range(1, 200)]
    assert plans[-1] == whole
    assert whole.program is not None
    # A search toward a later goal is told by what the one before it was sought as.
    assert all("seeking a " in one.reason for one in plans if one.reason is not None)


def test_a_smaller_depth_finds_a_weak_program_in_the_states_a_larger_one_spends_on_a_strong() -> (
    None
):
    held = {name: TOOLS[name] for name in ("ask", "note")}
    task = read_task("t", {"q": TEXT}, NOTED)
    shallow, deep = (plan(held, task, depth=depth, expand=20) for depth in (3, 8))
    assert shallow.program is not None
    assert not shallow.strong
    assert deep.program is None
    assert deep.reason == (
        "no program found in the 20 states the search may expand, spent seeking a strong program "
        "of at most 5 calls and tests a path: whether one exists is not known; a larger `expand`, "
        "a smaller `depth` or fewer tools may find one"
    )


@pytest.mark.parametrize("expand", [0, -1])
def test_a_plan_that_may_expand_no_state_is_refused(expand: int) -> None:
    (problem, *_) = PARCELS.problems
    with pytest.raises(ValueError, match=rf"^expand is the states .*, 1 or more, not {expand}$"):
        plan(PARCELS.tools, problem.task, expand=expand)
