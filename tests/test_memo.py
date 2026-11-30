"""The search's failure memo against a search that reads no failure again."""

from __future__ import annotations

import itertools
from typing import Any
from unittest import mock

from valgebra_planning import planner
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy

STARTS_A = {"type": "string", "pattern": "^a"}
STARTS_B = {"type": "string", "pattern": "^b"}
GOAL = {"type": "string", "pattern": "^g"}

#: One tool taking any string, which may act: a call made is not made again.
TOOLS = {
    "t": read_contract(
        {
            "name": "t",
            "inputSchema": {
                "type": "object",
                "properties": {"v": {"type": "string"}},
                "required": ["v"],
            },
            "outputSchema": {"type": "object", "properties": {"r": GOAL}, "required": ["r"]},
            "annotations": {"readOnlyHint": False, "idempotentHint": False},
        }
    )
}


def _transitions() -> list[dict[str, Any]]:
    """Return each transition on `t` between three states and a bad one, guarded or not."""
    found = []
    for source, target, guarded in itertools.product(["s0", "s1"], ["s1", "s2", "bad"], [0, 1]):
        transition: dict[str, Any] = {"from": source, "tool": "t", "to": target}
        if guarded:
            transition["arguments"] = {"properties": {"v": STARTS_A}}
        found.append(transition)
    return found


def _forgetting(_: object, *, stale: bool) -> object:
    """Return a key no other state has, whatever ``stale`` says: no failure is read again."""
    del stale
    return object()


def test_the_memo_finds_a_program_where_a_search_reading_no_failure_again_does() -> None:
    """Every policy of two transitions on `t`, pending or not, over two inputs of two sets named
    in either order: the memo reads a failure for a state only where no program leaves it, so
    each library plans a program, strong or weak, where the search keeping no failure does.
    Two states holding one set's cells after `t` on one value and on the other are two states
    where the policy reads which value `t` took last."""
    planned: list[bool] = []
    disagreeing = []
    for (first, second), pending, named in itertools.product(
        itertools.product(_transitions(), repeat=2), [(), ("s1",)], [("p", "q"), ("q", "p")]
    ):
        spec: dict[str, Any] = {
            "name": "two steps",
            "initial": "s0",
            "bad": ["bad"],
            "transitions": [first, second],
            "pending": list(pending),
        }
        sets = {"p": STARTS_A, "q": STARTS_B}
        task = read_task("a goal", {name: sets[name] for name in named}, GOAL)
        policies = [read_policy(spec)]
        found = plan(TOOLS, task, depth=2, policies=policies)
        with mock.patch.object(planner._State, "signature", _forgetting):
            every = plan(TOOLS, task, depth=2, policies=policies)
        planned.append(found.program is not None)
        if (found.program is None, found.strong) != (every.program is None, every.strong):
            disagreeing.append((first, second, pending, named))
    assert disagreeing == []
    assert any(planned)
    assert not all(planned)
