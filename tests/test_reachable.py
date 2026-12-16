from __future__ import annotations

from typing import Any

import pytest
import synthetic

from valgebra_planning import planner
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.planner import _reachable, plan
from valgebra_planning.policy import read_policy

TASK = read_task(
    "reach the end",
    {"start": synthetic.identifier("k0")},
    synthetic.identifier(f"k{synthetic.CHAIN}"),
)


def _library(size: int) -> dict[str, Contract]:
    return {c.name: c for c in map(read_contract, synthetic.library(size, 0))}


def test_a_tool_no_held_value_can_call_and_one_reaching_nothing_are_dropped() -> None:
    tools = _library(12)
    kept, mattering = _reachable(tools, TASK, frozenset())
    assert sorted(kept) == sorted(mattering) == [f"step{i}" for i in range(synthetic.CHAIN)]
    # The search tries the tools in the order the contracts are given.
    assert list(kept) == [name for name in tools if name in kept]
    assert any(name.startswith("stray") for name in tools)
    assert any(name.startswith("dead") for name in tools)


def test_a_tool_a_policy_reads_is_kept_when_it_can_be_called() -> None:
    tools = _library(12)
    dead = next(name for name in tools if name.startswith("dead"))
    stray = next(name for name in tools if name.startswith("stray"))
    kept, mattering = _reachable(tools, TASK, frozenset({dead, stray}))
    assert dead in kept
    assert dead not in mattering
    assert stray not in kept


def test_the_cells_stay_fixed_as_distractors_are_added() -> None:
    sizes = {len(plan(_library(size), TASK).abstraction.cells) for size in (8, 32)}
    assert sizes == {12}


def test_a_policy_reading_a_dead_tool_still_plans() -> None:
    tools = _library(8)
    dead = next(name for name in tools if name.startswith("dead"))
    harmless = read_policy(
        {
            "name": "watch",
            "initial": "a",
            "bad": [],
            "transitions": [{"from": "a", "tool": dead, "to": "a"}],
        }
    )
    found = plan(tools, TASK, policies=[harmless])
    assert found.strong


def _spec(name: str, takes: str, gives: str) -> dict[str, Any]:
    return {
        "name": name,
        "inputSchema": {
            "type": "object",
            "properties": {"id": synthetic.identifier(takes)},
            "required": ["id"],
        },
        "outputSchema": synthetic.identifier(gives),
    }


def test_a_tool_a_policy_reads_is_called_on_a_result_that_feeds_no_goal() -> None:
    # `find` returns what `audit` alone takes, and neither reaches the goal.
    specs = [
        _spec("reach", "k0", f"k{synthetic.CHAIN}"),
        _spec("find", "k0", "found"),
        _spec("audit", "found", "done"),
        _spec("lone", "unheld", "found"),
    ]
    tools = {contract.name: contract for contract in map(read_contract, specs)}
    kept, mattering = _reachable(tools, TASK, frozenset({"audit", "lone", "unlisted"}))
    assert list(kept) == ["reach", "audit"]
    assert mattering == {"reach"}


def test_a_tool_feeding_the_goal_through_one_nothing_can_call_is_dropped() -> None:
    # `last` takes what `first` returns beside an identifier nothing held matches.
    last = _spec("last", "k1", f"k{synthetic.CHAIN}")
    last["inputSchema"]["properties"]["other"] = synthetic.identifier("unheld")
    last["inputSchema"]["required"] = ["id", "other"]
    specs = [_spec("first", "k0", "k1"), last]
    tools = {contract.name: contract for contract in map(read_contract, specs)}
    assert _reachable(tools, TASK, frozenset()) == ({}, frozenset())


@pytest.mark.parametrize("size", [16, 32])
def test_a_library_s_reach_asks_each_pair_of_sets_once_and_none_the_goal_is_not_fed_by(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    """Every tool but the chain's takes what feeds no goal, so no argument of theirs is asked of
    the values held, and the pairs asked grow with the tools and not with their square."""
    asked = []
    apart = planner.apart

    def counted(one: Any, other: Any) -> bool:
        asked.append((one, other))
        return apart(one, other)

    monkeypatch.setattr(planner, "apart", counted)
    tools = _library(size)
    _reachable(tools, TASK, frozenset())
    assert len(asked) == len(set(asked))
    chain = [f"step{at}" for at in range(synthetic.CHAIN)]
    wanted = {TASK.goal, *(tools[name].arguments[0].values for name in chain)}
    assert {other for _, other in asked} == wanted
    beside = {slot.values for name in tools.keys() - chain for slot in tools[name].results}
    assert len(beside) == 2 * (size - synthetic.CHAIN)
    assert sum(one in beside for one, _ in asked) == len(beside) * len(wanted)
    # Asked of the same library again, valgebra is asked nothing.
    asked.clear()
    _reachable(tools, TASK, frozenset())
    assert asked == []


def test_a_set_found_again_by_a_later_pass_is_asked_of_no_tool_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`turn` takes and returns one set, so the pass after it is found finds that set again, which
    the tools still out of reach are not asked of a second time."""
    asked: list[tuple[int, int]] = []
    apart = planner.apart

    def counted(one: Any, other: Any) -> bool:
        # Each slot holds a set object of its own, and a set wanted or held is read by value.
        asked.append((id(one), hash(other)) if backward else (hash(one), id(other)))
        return not apart(one, other)

    monkeypatch.setattr(planner, "_meets", counted)
    specs = [
        _spec("end", "k1", f"k{synthetic.CHAIN}"),
        _spec("turn", "k1", "k1"),
        _spec("open", "k0", "k1"),
        _spec("idle", "k0", "nothing"),
        _spec("lone", "unheld", "nothing"),
    ]
    tools = {contract.name: contract for contract in map(read_contract, specs)}
    backward = True
    goals = [TASK.goal, TASK.goal]
    assert planner._feeding(tools, TASK, goals) == {"end", "turn", "open"}
    assert len(asked) == len(set(asked))
    # A tool found feeding is asked no more: five of the goal, four of `k1`, two of `k0`.
    assert len(asked) == 5 + 4 + 2
    monkeypatch.setattr(planner, "_feeding", lambda *_: frozenset(tools))
    backward = False
    asked.clear()
    assert planner._callable(tools, TASK, frozenset()) == {"end", "turn", "open", "idle"}
    assert len(asked) == len(set(asked))
