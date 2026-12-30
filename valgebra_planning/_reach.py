"""The tools a program for a task may call to some end, read before the search.

A tool is called to some end where every required argument meets a value the agent may hold and
its result feeds the goal through tools that can be called (`_reachable`): one failing either is
never part of a program, so its slots are never cut into cells.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from valgebra_planning._valgebra import (
    Validator,
)
from valgebra_planning.contracts import (
    Contract,
    Slot,
    Task,
    apart,
    listed,
)
from valgebra_planning.policy import Policy

#: How many pairs of a library's sets keep whether they may share a value (`_meets`).
_MEETING = 16_384


@lru_cache(maxsize=_MEETING)
def _meets(one: Validator[Any], other: Validator[Any]) -> bool:
    """Return whether two sets may share a value: not proven disjoint.

    It is asked of the sets a library's slots hold and a task's, by every plan over the library,
    so an answer is kept apart from those `meet` keeps of the sets a program's tests leave.
    """
    return not apart(one, other)


def _reachable(
    contracts: Mapping[str, Contract],
    task: Task,
    kept: frozenset[str],
    policies: Sequence[Policy] = (),
) -> tuple[dict[str, Contract], frozenset[str]]:
    """Return the tools a program for ``task`` may call to some end and those in ``kept``.

    The first are named beside them. A tool is called to some end where it can be called and
    feeds the goal through tools that can be (`_callable`, `_feeding`). One failing either is
    never part of a program, so its slots are never cut into cells: the graph-reachability
    pruning of component synthesis, which SyPet takes backward from the goal alone (Feng et al.
    2017, §6.3), with valgebra deciding each overlap. A call one of ``policies`` goes
    on by is an end too, so the tools feeding what it requires are returned with them.
    """
    callable_ = _callable(contracts, task, _feeding(contracts, [task.goal]) | kept)
    held = {name: contract for name, contract in contracts.items() if name in callable_}
    mattering = _feeding(held, [task.goal])
    # What feeds a tool that feeds the goal feeds the goal too.
    beside = (held.keys() & kept) - mattering
    found = mattering | beside
    needed = [
        slot.values
        for name in (_awaited(policies, beside) if beside else ())
        for slot in contracts[name].arguments
        if slot.required
    ]
    if needed:
        found |= _feeding(held, needed)
    return {name: contract for name, contract in held.items() if name in found}, mattering


def _awaited(policies: Sequence[Policy], among: Iterable[str]) -> list[str]:
    """Return the tools of ``among`` a policy names to go on: into another state, no bad one."""
    named = {
        step.tool
        for policy in policies
        for step in policy.transitions
        if step.target != step.source and step.target not in policy.bad
    }
    return [name for name in among if name in named]


def _feeding(contracts: Mapping[str, Contract], wanted: Iterable[Validator[Any]]) -> frozenset[str]:
    """Return the tools a result of which meets a set of ``wanted`` or an argument of one of them.

    A field a key test opens is a result too.
    """
    given = {
        name: [
            *(slot.values for slot in contract.results),
            *(slot.values for slot in _opening(contract)),
        ]
        for name, contract in contracts.items()
    }
    feeding: set[str] = set()
    asked: set[Validator[Any]] = set()
    while fresh := _unasked(wanted, asked):
        found = [
            name
            for name, results in given.items()
            if name not in feeding and any(_meets(one, want) for one in results for want in fresh)
        ]
        feeding.update(found)
        wanted = [slot.values for name in found for slot in contracts[name].arguments]
    return frozenset(feeding)


def _callable(
    contracts: Mapping[str, Contract], task: Task, among: frozenset[str]
) -> frozenset[str]:
    """Return the tools of ``among``, and of those feeding them, a program for ``task`` may call.

    A tool can be called once every required argument meets a value the agent may hold: the
    task's inputs, then the results of each tool found callable. A tool that feeds none of
    ``among`` returns nothing a tool asked of takes, so it is left out: most sets of a large
    library share no value, and valgebra proves each pair of them apart.
    """
    wanted = [
        slot.values
        for name, contract in contracts.items()
        if name in among
        for slot in contract.arguments
    ]
    near = among | _feeding(contracts, wanted)
    unmet = {
        name: [slot.values for slot in contract.arguments if slot.required]
        for name, contract in contracts.items()
        if name in near
    }
    held = [slot.values for slots in task.held.values() for slot in slots]
    held += [listed([value]) for _, _, value in task.constants]
    callable_: set[str] = set()
    asked: set[Validator[Any]] = set()
    while True:
        fresh = _unasked(held, asked)
        unmet = {
            name: [values for values in left if not any(_meets(one, values) for one in fresh)]
            for name, left in unmet.items()
        }
        found = [name for name, left in unmet.items() if not left and name not in callable_]
        if not found:
            return frozenset(callable_)
        callable_.update(found)
        held = [
            slot.values
            for name in found
            for slot in (*contracts[name].results, *_opening(contracts[name]))
        ]


def _unasked(found: Iterable[Validator[Any]], asked: set[Validator[Any]]) -> list[Validator[Any]]:
    """Return each set of ``found`` equal to none of ``asked``, once, and hold it there.

    A reach is read in passes, each asking the sets found by the one before, so a set found again
    is asked of no argument and no result a second time.
    """
    fresh = [values for values in dict.fromkeys(found) if values not in asked]
    asked.update(fresh)
    return fresh


def _opening(contract: Contract) -> list[Slot]:
    """Return each field a test of a tool's result opens."""
    return [slot for opening in contract.optional() for slot in opening.opened]
