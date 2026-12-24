"""The fewest steps a search has left to a return, read no higher than any path takes.

A search of at most some number of calls and tests gains nothing from a call past which no path
returns within the steps left. What a path must hold is read here as bits: a value inside the goal,
one inside each argument a call must be given, and each state a policy may be in. A call then adds
bits to those held and takes none away, whatever the flow rules, the bindings and the policies
refuse, so the steps it takes to hold a return's bits are an admissible heuristic, and the search
leaves out a call past which they are more than its bound leaves (Canonaco et al. 2026, §5.4).

The path counted is the one each call returns on and each test leaves a side of: a search writes a
call only before a program its return goes on to, and a test only before one a side of it goes on
to, and both end in a return. A stop, and the block an error runs, are on no such path.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from valgebra_planning.contracts import Contract
from valgebra_planning.policy import Policy

#: Cells of an abstraction, by their place in it.
Cells = frozenset[int]

#: What a path holds, a bit each: what it holds now, and what it may hold a test later.
Held = tuple[int, int]

#: The steps to a return where no path takes one, more than any bound.
NEVER = sys.maxsize

#: The bit of a value inside the goal, the first.
_GOAL = 1


class Tool(NamedTuple):
    """The cells a search reads of a tool's arguments and result."""

    contract: Contract
    #: The cells each argument takes, and those of each one a call must be given a value for.
    takes: Sequence[Cells]
    needs: Sequence[Cells]
    #: The cells of each field of the result, with whether a test of its members may be written.
    fields: Sequence[tuple[Cells, bool]]
    #: The cells of each field a test of a key opens, with whether one of its members may follow.
    opened: Sequence[tuple[Cells, bool]] = ()


class _Move(NamedTuple):
    """What a call needs held, what its result holds, and where it takes each policy reading it."""

    needs: int
    gives: Held
    #: For each such policy, what is held after the call, by the bit of the state it is made in.
    steps: Sequence[Mapping[int, Held]]


class Distances:
    """The fewest steps to a return from what a search toward one goal holds.

    An abstraction whose steps simulate every step of the search at no greater cost, so its count
    is admissible (Canonaco et al. 2026, §5.4).

    ``loose`` counts the steps of every path a search may take, those past a test's other side and
    an error among them: what a test or a result may leave is held at once, and a value meeting the
    goal may come to lie in it.
    """

    def __init__(
        self,
        goal: Cells,
        tools: Mapping[str, Tool],
        policies: Sequence[Policy] = (),
        *,
        loose: bool = False,
    ) -> None:
        self.goal = goal
        self.loose = loose
        self.policies = policies
        self.takes = {*(cells for tool in tools.values() for cells in tool.takes)}
        self.taking: dict[int, int] = {}
        needs = dict.fromkeys(cells for tool in tools.values() for cells in tool.needs)
        states = [(at, one) for at, policy in enumerate(policies) for one in _states(policy)]
        self.needs = {cells: _GOAL << at for at, cells in enumerate(needs, start=1)}
        self.states = {one: _GOAL << at for at, one in enumerate(states, start=len(needs) + 1)}
        #: For each policy, the states a path may end in.
        self.ends = [
            sum(
                bit
                for (one, state), bit in self.states.items()
                if one == at and state not in policy.pending
            )
            for at, policy in enumerate(policies)
        ]
        self.values: dict[Cells, Held] = {}
        self.fewest: dict[Held, int] = {}
        self.allowed: dict[tuple[Held, int], frozenset[str]] = {}
        self.called: dict[tuple[Held, int], frozenset[str]] = {}
        self.moves = {name: self._move(tool) for name, tool in tools.items()}

    def value(self, cells: Cells) -> Held:
        """Return what a value in ``cells`` holds: the sets it lies in, and those it only meets.

        A test for an argument narrows a value to the cells the argument takes, and no other test
        narrows one held before it, so a value only meeting the goal comes to lie in it where such
        tests leave it there (`narrows`).
        """
        if cells not in self.values:
            now = later = 0
            for taken, bit in self.needs.items():
                if cells & taken:
                    now, later = (now | bit, later) if cells <= taken else (now, later | bit)
            if cells and cells <= self.goal:
                now |= _GOAL
            elif self.narrows(cells):
                later |= _GOAL
            self.values[cells] = now, later
        return self.values[cells]

    def narrows(self, cells: Cells) -> bool:
        """Return whether tests for arguments may leave a value in ``cells`` in the goal alone.

        Tests every one of which holds leave a cell with each other cell every argument taking it
        takes too. One that fails leaves the cells outside its argument, so past the other side of
        some, which ``loose`` reads, a cell is left with those the same arguments take.
        """
        inside = {self.takers(cell) for cell in cells & self.goal}
        outside = {self.takers(cell) for cell in cells - self.goal}
        if self.loose:
            return not inside <= outside
        return any(all(one & ~other for other in outside) for one in inside)

    def takers(self, cell: int) -> int:
        """Return the arguments' sets taking ``cell``, a bit each."""
        if cell not in self.taking:
            self.taking[cell] = sum(1 << at for at, one in enumerate(self.takes) if cell in one)
        return self.taking[cell]

    def held(
        self, values: Iterable[tuple[Cells, bool]], policed: Iterable[Iterable[str]] = ()
    ) -> Held:
        """Return what a path holds: the cells of each value, and each policy's states.

        A value comes with whether a path may return it, as it may not where it was read from no
        input the task requires: it then fills arguments alone.
        """
        now = later = 0
        for cells, returned in values:
            inside, meets = self.values.get(cells) or self.value(cells)
            if not returned:
                inside, meets = inside & ~_GOAL, meets & ~_GOAL
            now, later = now | inside, later | meets
        for at, states in enumerate(policed):
            for state in states:
                now |= self.states[at, state]
        return now, later

    def tools(self, held: Held, steps: int) -> frozenset[str]:
        """Return the tools past whose call from ``held`` a path may return, in ``steps`` in all."""
        key = held, steps
        if key not in self.allowed:
            met = held[0] | held[1]
            self.allowed[key] = frozenset(
                name
                for name, move in self.moves.items()
                if not move.needs & ~met
                and (called := _called(held, move))
                and self.least(called) < steps
            )
        return self.allowed[key]

    def along(self, held: Held, steps: int) -> frozenset[str]:
        """Return the tools some path from ``held`` to a return calls, in ``steps`` in all."""
        key = held, steps
        if key not in self.called:
            found = frozenset[str]()
            for left in range(steps, 0, -1):
                found |= self.tools(held, left)
                held = self.stepped(held)
            self.called[key] = found
        return self.called[key]

    def least(self, held: Held) -> int:
        """Return the fewest steps to a return from ``held``, or `NEVER`."""
        if held not in self.fewest:
            at, steps = held, 0
            while not (at[0] & _GOAL and all(at[0] & end for end in self.ends)):
                at, before = self.stepped(at), at
                steps += 1
                if at == before:
                    steps = NEVER
                    break
            self.fewest[held] = steps
        return self.fewest[held]

    def stepped(self, held: Held) -> Held:
        """Return what a path may hold a step past ``held``, every call and test taken at once.

        So no path of as many steps holds more.
        """
        now, later = held
        then, after = now | later, later
        for move in self.moves.values():
            if not move.needs & ~now and (called := _called(held, move)):
                then, after = then | called[0], after | called[1]
        return then, after

    def _move(self, tool: Tool) -> _Move:
        """Return what a call of a tool needs held and leaves held."""
        needs = now = later = 0
        for cells in tool.needs:
            needs |= self.needs[cells]
        for cells, tested in tool.fields:
            inside, meets = self.value(cells)
            now, later = now | inside, later | meets
            if tested and cells & self.goal:
                later |= _GOAL
        for cells, tested in tool.opened:
            inside, meets = self.value(cells)
            later |= inside | meets
            if tested and cells & self.goal:
                later |= _GOAL
        steps = [
            self._steps(tool, at, policy)
            for at, policy in enumerate(self.policies)
            if any(t.reads(tool.contract.name, tool.contract.hints) for t in policy.transitions)
        ]
        return _Move(needs, (now, later), steps)

    def _steps(self, tool: Tool, at: int, policy: Policy) -> dict[int, Held]:
        """Return what a call leaves a policy in, by the state it was made in.

        A state a transition on the result leads to is held a test of the result later, the result
        until then being any its tool returns, unless every result takes one of the transitions.
        """
        called = tool.contract.name, tool.contract.accepts, tool.contract.hints
        steps = {}
        for state in _states(policy):
            now, later = set[str](), set[str]()
            # A policy with ``per`` steps the instance of the value the call carries, its own event.
            for sent in policy.sent(frozenset({state}), *called, instance=True):
                past = policy.answered(
                    frozenset({sent}), *called, tool.contract.returns, instance=True
                )
                later |= past
                now |= past if self.loose or sent not in past else {sent}
            if later - policy.bad:
                steps[self.states[at, state]] = self._bits(at, now), self._bits(at, later)
        return steps

    def _bits(self, at: int, states: set[str]) -> int:
        """Return the bits of the states of a policy that are not bad."""
        return sum(self.states[at, state] for state in states - self.policies[at].bad)


def _called(held: Held, move: _Move) -> Held | None:
    """Return what a call leaves held, or None where it takes a policy to a bad state from each."""
    now, later = held
    after, meets = now | move.gives[0], later | move.gives[1]
    for steps in move.steps:
        stepped = False
        for state, (first, second) in steps.items():
            if state & now:
                stepped, after, meets = True, after | first, meets | second
        if not stepped:
            return None
    return after, meets


def _states(policy: Policy) -> frozenset[str]:
    """Return every state a call may leave a policy in."""
    return frozenset({policy.initial, *(move.target for move in policy.transitions)})
