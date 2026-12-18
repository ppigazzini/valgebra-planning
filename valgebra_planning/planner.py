"""Programs of calls and type tests, searched over the cells.

A state maps every reference the agent holds to the cells of the set it lies in. A call is
enabled when each required argument can be bound to a reference whose cells all lie inside
the argument's cells, and, where the input schema relates its arguments, valgebra proves the
whole record inside it. A guarded call handles a reference that only overlaps an argument:
it branches on the reference lying in the argument, calls the tool on the narrowed value,
and goes on with the rest in the other branch. A program is strong when every path returns
a reference whose cells lie inside the goal's: strong planning under nondeterministic
outcomes (Cimatti et al. 2003, Def. 2.10), the outcomes partitioned by the cells rather
than listed, and a branch on a runtime type test as an observation (Bertoli et al. 2006,
Def. 2.8).

The search deepens on the calls and tests along a path, so the first strong program found is a
shallowest one: a state that fails is remembered by what every rule reads of it, so a failure
through one origin is never taken for a state another reaches. Where none exists within the
bound, one search at the full bound lets a branch stop once its sibling returns and no
continuation exists within the depth its path has left, and each stop names the cells it leaves
uncovered. Where a policy names a tool, a call to it that nothing reads is left out wherever
`valgebra_planning.verify.verify`, which reads neither the cells nor the search, reads the
program the same without it; the command line verifies every program it prints.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cache, lru_cache, partial
from typing import Any, NamedTuple, cast

from valgebra_planning import _instances as instances
from valgebra_planning._distance import NEVER, Distances, Tool
from valgebra_planning._instances import Instances
from valgebra_planning._valgebra import (
    ANNOTATIONS,
    Validator,
    anything,
    complement,
    intersection,
    union,
)
from valgebra_planning.cells import Abstraction, Predicate, abstract, gather
from valgebra_planning.contracts import (
    RESULT_DEPTH,
    Contract,
    Opening,
    Postcondition,
    Slot,
    Task,
    apart,
    declared_slot,
    field_slot,
    fixes,
    is_record,
    item_slots,
    listed,
    parting,
    record_of,
    relates,
    retry_assumptions,
    written,
)
from valgebra_planning.flows import Flow
from valgebra_planning.mining import SlotKey, Types
from valgebra_planning.policy import Policy, Transition
from valgebra_planning.policy import listings as _listings
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Const,
    For,
    Next,
    Ref,
    Return,
    Stop,
    aliases,
    member,
    place,
    render,
    renumber,
    sided,
    steps,
)
from valgebra_planning.verify import Verification, verify

__all__ = ["DEPTH", "Plan", "Uncovered", "plan", "predicates"]

#: The calls and tests a path may take.
DEPTH = 6

#: How many bindings of one call are tried, a search bound as the depth is. A result's cells do
#: not depend on the binding, but a check may read it, as a policy's guard on an argument does,
#: so a call whose first 16 bindings each fail such a check is not made with a 17th that passes,
#: and the plan's reason names the bound.
MAX_BINDINGS = 16

#: How a plan names a predicate: its kind, then for a slot's set the tool or the input and each
#: step of the path apart, as `predicates` names them. A text joining a tool and a path would
#: spell the argument ``c`` of ``a.b`` and the argument ``b.c`` of ``a`` alike.
_Name = tuple[str, ...]

_GOAL: _Name = ("goal",)
#: What the reference a task's constant is held under starts with, which no program names.
_CONSTANT = "constant:"
#: A name a result may be written under, `valgebra_planning.program.renumber`'s ``c1``, ``c2`` ...
_RESULT = re.compile(r"c([1-9][0-9]*)")


@dataclass(frozen=True, slots=True)
class _Guard:
    """A policy's guard on a tool's result that the planner can test: fields and their members.

    ``whole`` is the guard over the whole result, which a policy reads; ``tests`` holds the path
    of each field it reads and the members it lists there, which a test writes.
    """

    tests: tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...]
    whole: Validator[Any]


class _Told(NamedTuple):
    """A test of a result's field on the members a guard lists: its cells, and those inside."""

    ref: Ref
    cells: frozenset[int]
    inside: frozenset[int]
    values: tuple[Any, ...]

    @property
    def sure(self) -> bool:
        """Return whether every value the field may hold is one listed, so no test is written."""
        return self.inside == self.cells


def _telling(slot: Slot, goal: Validator[Any]) -> tuple[tuple[Any, ...], bool] | None:
    """Return the members a test of ``slot`` into ``goal`` names, and whether they lie outside it.

    A slot listing its members is told by those the goal holds. One listing some beside a set the
    goal holds whole, as an identifier or a ``null``, is told by those the goal does not hold: past
    them every value it holds lies in the goal. None is named where no such test leaves the goal. It
    is asked of a slot meeting the goal.
    """
    named, every = slot.alternatives()
    members = written(named)
    if every:
        inside = tuple(value for value in members if goal.is_valid(value))
        return (inside, False) if inside else None
    outside = tuple(value for value in members if not goal.is_valid(value))
    if not outside:
        return None
    beside = union(goal, listed(list(outside)))
    return (outside, True) if slot.values.relation_to(beside) == "subset" else None


def _guards(policies: Sequence[Policy]) -> dict[str, tuple[_Guard, ...]]:
    """Return, by tool, each guard a policy's transition reads off its result and a test can."""
    found: dict[str, list[_Guard]] = {}
    for policy in policies:
        for transition in policy.transitions:
            tests = _guard_tests(transition)
            if transition.result is not None and transition.tool and tests is not None:
                # Several transitions may read one guard, whose sides are then searched once.
                guard, held = (
                    _Guard(tests, transition.result),
                    found.setdefault(transition.tool, []),
                )
                held += [guard] if guard not in held else []
    return {tool: tuple(guards) for tool, guards in found.items()}


def _guard_tests(
    transition: Transition,
) -> tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...] | None:
    """Return the tests a program writes for a transition's guard on a result, or None.

    A guard listing members a property at a time (`listings`) is a test of each, written where
    every list holds a literal a program writes (`written`).
    """
    read = _listings(transition.result_schema)
    if read is None:
        return None
    tests = tuple((path, written(members)) for path, members in read)
    return tests if all(values for _, values in tests) else None


#: A guard on a result a search tests: the results inside it and outside it, and its tests.
_Cut = tuple[tuple[Validator[Any], Validator[Any]], Sequence[_Told]]

#: The expansions spent trying the other first calls once a weak program is found, so the weak
#: program stopping on the smallest share of its outcomes among them is the one returned.
RANKING = 2_000

#: The part of the odds of a stop each call more of a weak program is to take off. The share a
#: program stops on counts each cell as any other, so two a few cells apart are one estimate.
_WORTH = Fraction(1, 100)

#: A guarded call takes a test and a call on its path.
_GUARD = 2

#: How many pairs of a library's sets keep whether they may share a value (`_meets`).
_MEETING = 16_384

#: The types of the JSON values a key of `_Search.parted` holds: each is hashable, and its type
#: tells `True` from `1`, which Python holds equal.
_SCALARS = frozenset({str, int, float, bool, type(None)})


def _argument_name(slot: Slot) -> _Name:
    return ("argument", slot.tool, *slot.path)


def _result_name(slot: Slot) -> _Name:
    return ("result", slot.tool, *slot.path)


def _held_name(slot: Slot) -> _Name:
    return ("held", slot.tool, *slot.path)


@dataclass(frozen=True, slots=True)
class Uncovered:
    """A stop of a weak program: where, the reference, and the values it leaves uncovered.

    ``examples`` holds a member of each uncovered cell that has one; ``undecided`` counts
    the uncovered cells that may be empty. Where the side of a key test lacking the key stops,
    ``lacks`` names the key, and ``examples`` holds a value of the record without it, which no
    cell tells apart from one holding it.
    """

    where: str
    ref: str
    examples: tuple[Any, ...]
    undecided: int
    lacks: str | None = None


@dataclass(frozen=True, slots=True)
class Plan:
    """A program for a task, whether it is strong, and what its stops leave uncovered.

    ``assumed`` names each binding that rests on a mined semantic type or on an output schema
    inferred from observed calls, and each retry, which rests on its tool's errors being
    transient and, unless its server is trusted, on its annotations. ``timing`` names when the
    run must reach each call for the policies whose states lapse to hold, a time no search reads.
    """

    program: Block | None
    strong: bool
    uncovered: tuple[Uncovered, ...]
    abstraction: Abstraction
    expanded: int
    assumed: tuple[str, ...] = ()
    #: Why no program was found, where none was: whether the depth bound cut a path or none
    #: reached it, and each argument only a task input fills, under a test.
    reason: str | None = None
    #: For a task naming goals in an order, where each return the verifier proves inside the
    #: first lies: the rest return in a goal the task accepts after it.
    preferred: tuple[str, ...] = ()
    timing: tuple[str, ...] = ()
    #: For a strong program, each other tool a strong program within the same bound calls
    #: first, in their names' order: the program returned makes the fewest calls that may act of
    #: them all, and is the earliest by name of those that make as few.
    ties: tuple[str, ...] = ()
    #: Where no program was found, the paths the depth bound cut short of the goal, none where no
    #: path reached it. The count follows the calls the search tries and what its memo keys on, so
    #: it moves with the search's speed and never with the verdict: the reason says whether the
    #: bound cut a path.
    cut: int = 0


#: The references a program holds values by, each with the cells its value may lie in.
_Held = tuple[tuple[Ref, frozenset[int]], ...]
#: Which keys of a result a weak search tests (`_Search.asks`).
_ONE, _EVERY = 1, 2
#: Some fields of a tool's result, each with the cells it holds.
_Fields = Sequence[tuple[Slot, frozenset[int]]]
#: A program past a test of another key of a result, toward the goal of the search given.
_Beside = Callable[["_Search"], "Block | None"]
#: Each policy's states and instances after a call.
_Policed = tuple[tuple[frozenset[str], ...], tuple[Instances | None, ...]]
#: What a call reads of a value (`_State.kinds`).
_Kind = tuple[frozenset[int], Ref | None]
#: A tool a policy reads, the place of its first argument in `_Search.flat_slots`, and each argument
#: a call of it fills: its name, the constant the task fixes it at, and the cells it takes.
_Slots = tuple[str, int, list[tuple[str, Ref | None, frozenset[int]]]]


class _State(NamedTuple):
    #: The constants the task fixes first, then every value held (`_Search.held`).
    refs: _Held
    made: frozenset[tuple[str, tuple[tuple[str, Ref], ...]]]
    fresh: int
    #: The states each policy may be in, one set per policy.
    policed: tuple[frozenset[str], ...] = ()
    #: Where each variable came from: a task input's name, or the tool whose result it is.
    origins: tuple[tuple[str, str], ...] = ()
    #: The sources of every value tested on the path so far.
    tested: frozenset[str] = frozenset()
    #: The variables held before the last call on the path that may act.
    stale: frozenset[str] = frozenset()
    #: The arguments each call was given, by the variable its result is bound to.
    given: tuple[tuple[str, tuple[tuple[str, Ref], ...]], ...] = ()
    #: The calls on the path that answered with an error and may have acted: each tool, and the
    #: cells each argument it was given held.
    failed: tuple[tuple[str, tuple[tuple[str, frozenset[int]], ...]], ...] = ()
    #: For each fresh rule naming the calls that withdraw it, the variables held before the last
    #: of those on the path, by the rule's name.
    withdrawn: tuple[tuple[str, frozenset[str]], ...] = ()
    #: The inputs the task requires a program to read, and those of them a call or a test on
    #: the path read.
    reading: frozenset[str] = frozenset()
    read: frozenset[str] = frozenset()
    #: The instances of each policy with ``per``, by the references holding each value, None for
    #: any other policy, and none where no policy has one (`valgebra_planning._instances`).
    instances: tuple[Instances | None, ...] = ()
    #: The inputs the task requires that each result was read from, by its variable, and none
    #: where the task requires none.
    sources: tuple[tuple[str, frozenset[str]], ...] = ()

    def cells(self, ref: Ref) -> frozenset[int]:
        for held, cells in self.refs:
            if held is ref:
                return cells
        return dict(self.refs)[ref]

    def origin(self, ref: Ref) -> str:
        return dict(self.origins).get(ref.variable, ref.variable)

    def stepped(self, policed: _Policed) -> _State:
        """Return the state with each policy's states and instances a call left."""
        states, ones = policed
        return self._replace(policed=states, instances=ones)

    def narrowed(self, ref: Ref, cells: frozenset[int]) -> _State:
        # The reference narrowed is the state's own wherever the search reads it off the state.
        own = [r for r, _ in self.refs if r is ref]
        refs = tuple(
            [(r, cells if (r is ref if own else r == ref) else held) for r, held in self.refs]
        )
        read = self.read | ({ref.variable} & self.reading)
        return self._replace(refs=refs, tested=self.tested | {self.origin(ref)}, read=read)

    def signature(self, held: _Held, *, stale: bool) -> object:
        """Return what the failure memo keys this state on: every value a reader tells apart.

        ``held`` is the values the program holds (`_Search.held`), the constants the task fixes
        left out: only its own argument takes a constant, so a value returned in a constant's cells
        fills what the constant does not, and a state holding it is another state.
        The cells of the values not stale are a component only where ``stale`` says the search
        reads staleness, through a fresh argument or a fresh flow rule naming no call that
        withdraws it (`_Search.reads_staleness`): those values alone fill a fresh argument, and
        the cells of the stale ones would read a set held both stale and not as one held stale
        alone. Elsewhere two states apart only in what is stale admit the same calls, and a
        failure of one is a failure of the other. Which required inputs each value was read from is
        what `_Search.read` keys beside this.
        """
        new = (
            frozenset(cells for ref, cells in held if ref.variable not in self.stale)
            if stale
            else frozenset()
        )
        listed = tuple(
            frozenset(cells for ref, cells in held if ref.variable in names)
            for _, names in self.withdrawn
        )
        every = frozenset([cells for _, cells in held])
        # The keys a call carried are read by a refutation alone, which the search makes none of.
        ones = tuple([None if i is None else (i.base, i.held, i.weak) for i in self.instances])
        return every, self.policed, ones, self.tested, new, listed, self.read

    def kinds(self) -> dict[Ref, _Kind]:
        """Return what a call reads of each value held: its cells, and which it is where that tells.

        A call carrying the argument a policy names in ``per`` steps the instance of that value,
        so a value an instance is told apart by is a kind of its own, and any two others of one
        set of cells are one kind, a call on either stepping alike.
        """
        told = {key for ones in self.instances if ones is not None for key in ones.resolved}
        return {ref: (cells, ref if ref in told else None) for ref, cells in self.refs}

    def calls_made(
        self, tools: frozenset[str], kinds: Mapping[Ref, _Kind]
    ) -> Counter[tuple[str, tuple[tuple[str, _Kind], ...]]]:
        """Return each call made to one of ``tools``, by its tool and each value's kind (`kinds`).

        A call made is not made again (`_Search.direct`), so the calls a state may still make
        (`_Search.available`) are the bindings its values allow less those made, each by its
        tool and its values' kinds, as many times as each was made.
        """
        return Counter(
            (tool, tuple((name, kinds[ref]) for name, ref in given))
            for tool, given in self.made
            if tool in tools
        )

    def fed(self, variable: str) -> bool:
        """Return whether the value ``variable`` holds was read from every input required."""
        return not self.reading or variable in self.feeding()

    def feeding(self) -> set[str]:
        """Return each variable whose value was read from every input required, where one is."""
        found = {result for result, inputs in self.sources if self.reading <= inputs}
        # An input was read from itself alone.
        return found | self.reading if len(self.reading) == 1 else found

    def lineage(self, variable: str) -> frozenset[str]:
        """Return the inputs the task requires that the value ``variable`` holds was read from.

        An input was read from itself, and a call's result from every input its arguments were
        (`_Search.after`).
        """
        for result, inputs in self.sources:
            if result == variable:
                return inputs
        return self.reading & {variable}


@dataclass(slots=True)
class _Search:
    contracts: Mapping[str, Contract]
    abstraction: Abstraction
    goal: frozenset[int]
    errors: bool = False
    policies: tuple[Policy, ...] = ()
    flows: tuple[Flow, ...] = ()
    types: Types | None = None
    #: Each failure under its key: the calls of each tool a policy reads its state could still
    #: make, read at its first comparison, and the state.
    failed: dict[tuple[object, object, int, int | None], list[list[Any]]] = field(
        default_factory=dict
    )
    expanded: int = 0
    #: How many paths the depth bound cut in the search last run, short of the goal.
    cut: int = 0
    #: The verification of the last program the weak search wrote and left out, no return of
    #: which valgebra proves reached (`_returning`), which the reason names.
    unreturned: Verification | None = None
    #: The task's first input by name, which a stop after an error past no call names, or None.
    given_input: Ref | None = None
    #: Whether the pass running is the last the search makes (`unhandled`).
    final: bool = True
    #: The cells each stop leaves uncovered, by the stop's identity: a stop is made once
    #: and read back only from the program returned, which keeps it alive.
    stops: dict[int, frozenset[int]] = field(default_factory=dict)
    #: The search toward the goal the task accepts after this one's, which a weak program's
    #: stop is filled from where it finds a program.
    fallback: _Search | None = None
    #: The reference each constant the task fixes is held under, by its tool and argument, and
    #: the value each such reference holds: only its argument takes it (`call`).
    fixed: dict[tuple[str, str], Ref] = field(default_factory=dict)
    literals: dict[Ref, Any] = field(default_factory=dict)
    #: The guards a policy reads off each tool's result that a test can split on (`split`).
    guards: Mapping[str, tuple[_Guard, ...]] = field(default_factory=dict)
    #: The arguments the task reads fresh, as ``(tool, argument)``: no value held before the
    #: last call that may act fills one.
    fresh: frozenset[tuple[str, str]] = frozenset()
    #: The library's postconditions: an acted one gets the block verifying before a retry.
    postconditions: tuple[Postcondition, ...] = ()
    #: The goal's set, which a member a result field lists is read against (`observed`).
    goal_values: Validator[Any] = anything
    #: The cells each argument takes, and the references each tool's result is read by with
    #: theirs, by the tool: read off the abstraction once a search.
    takes: dict[tuple[str, str], frozenset[int]] = field(default_factory=dict)
    #: The states a `per` policy's instance steps to from one state on a call, by the policy's
    #: index, the tool, each binding's cells or constant and the state: the call's record is
    #: theirs alone, so the search asks valgebra its guards once for each (`_Search.policed`).
    instance_steps: dict[tuple[Any, ...], frozenset[str]] = field(default_factory=dict)
    #: Whether each flow rule holds a value to it, by the value's origin (`_Search.ruled`).
    rulings: dict[str, tuple[bool, ...]] = field(default_factory=dict)
    #: Whether Python's equality and a run's may part on a test of some cells against listed
    #: scalars, by the cells, the values and each value's type, since Python holds `True` equal
    #: to `1` and a key of the values alone would read a test of one as a test of the other
    #: (`_Search.parts`).
    parted: dict[tuple[frozenset[int], tuple[Any, ...], tuple[type, ...]], bool] = field(
        default_factory=dict
    )
    gives: dict[str, tuple[tuple[tuple[str, ...], frozenset[int]], ...]] = field(
        default_factory=dict
    )
    #: The fields each tool's result guarantees (`slots`), and the tests of a key of it
    #: (`openings`), by the tool.
    guaranteed: dict[str, _Fields] = field(default_factory=dict)
    opens: dict[str, Sequence[_KeyTest]] = field(default_factory=dict)
    #: The fields the side lacking a key holds (`absent`), by the tool and the key's path.
    absents: dict[tuple[str, tuple[tuple[str, ...], ...]], _Fields] = field(default_factory=dict)
    #: Which keys of a call's result the search tests: none where it is strong, else `_ONE` of a
    #: record the result guarantees (`present`), or every one its program needs (`shown`).
    asks: int = 0
    #: The fewest steps to a return from what a state holds (`reaching`), and the same over every
    #: path the search may take from it (`leading`), by which keys it tests, once asked.
    distances: dict[tuple[int, bool], Distances] = field(default_factory=dict)
    #: Whether the search reads staleness (`reads_staleness`), once it is asked.
    staleness: bool | None = None
    #: The tools whose calls made the failure memo keys a state on (`reads_calls`), once read.
    recalled: frozenset[str] | None = None
    #: Each policy's states and instances after a call, by what the step reads (`policed`).
    steps: dict[Any, Any] = field(default_factory=dict)
    #: One copy of each step `steps` holds, and of each part of a key it is held under.
    shared: dict[Any, Any] = field(default_factory=dict)
    #: The references and cells of each tool's result fields, by the name the result takes.
    results: dict[tuple[str, str], tuple[tuple[Ref, frozenset[int]], ...]] = field(
        default_factory=dict
    )
    #: Each reference `ref` made, by its variable and path.
    refs_made: dict[tuple[str, tuple[str, ...]], Ref] = field(default_factory=dict)
    #: The last state `keyed` was asked of, and its keys' cells.
    last_keyed: tuple[Any, frozenset[Any]] = (None, frozenset())
    #: Each tool a policy reads, with the arguments a call of it fills (`recalled_slots`).
    slots_read: list[_Slots] | None = None
    #: The cells each of those arguments takes, in their order, and the ones each set of cells
    #: meets, read once a search (`fitting`).
    flat_slots: list[frozenset[int]] = field(default_factory=list)
    fits: dict[frozenset[int], tuple[int, ...]] = field(default_factory=dict)
    #: The cells of each field of a tool's result inside the members a test of it names, by the
    #: tool and the test's place among its guards, or the field's path (`inside_of`).
    insides: dict[tuple[str, tuple[int, int] | tuple[str, ...]], frozenset[int]] = field(
        default_factory=dict
    )
    #: Each guard a policy reads off a tool's result with a test of each field it reads, by the
    #: tool and the name of the result (`_Search.cuts`).
    told: dict[tuple[str, str], Sequence[_Cut]] = field(default_factory=dict)
    #: The members a test of a result field into the goal names, by the tool and the field's path
    #: (`_Search.telling`).
    tellings: dict[tuple[str, tuple[str, ...]], tuple[tuple[Any, ...], bool] | None] = field(
        default_factory=dict
    )
    #: The optional arguments an input was written into among others its set lies in alike, by
    #: the tool and the input: the one written first, then the others (`reading`).
    alike: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)

    def reads_staleness(self) -> bool:
        """Return whether a value held before a call that may act is read apart.

        A fresh argument refuses one (`filling`), and so does a fresh flow rule that names no
        call withdrawing it (`current`); a rule naming its withdrawing calls reads its own list
        (`_State.withdrawn`). Read once a search, on its first expansion, when the task's
        fresh arguments and the flows are set.
        """
        if self.staleness is None:
            self.staleness = bool(self.fresh) or any(
                flow.fresh and not flow.withdrawn_by for flow in self.flows
            )
        return self.staleness

    def reads_calls(self) -> frozenset[str]:
        """Return the tools a call to which, made again, two states may tell apart.

        A call made is not made again (`direct`), and made again it returns cells the state
        holds, so it tells two states apart by the states a policy reading its tool steps to:
        one state may make the call a policy needs, and one holding the same cells after the
        same call on that value may not. Read once a search.
        """
        if self.recalled is None:
            self.recalled = frozenset(
                name
                for name, contract in self.contracts.items()
                if any(
                    transition.reads(name, contract.hints)
                    for policy in self.policies
                    for transition in policy.transitions
                )
            )
        return self.recalled

    def bound(self, state: _State, ref: Ref) -> Validator[Any]:
        """Return the values a binding passes: a constant's own, or its reference's cells'."""
        if ref in self.literals:
            return listed([self.literals[ref]])
        return self.values(state.cells(ref))

    def cells_of(self, name: _Name) -> frozenset[int]:
        return self.abstraction.cells_of(self.abstraction.index(name))

    def taken(self, contract: Contract, slot: Slot) -> frozenset[int]:
        """Return the cells an argument of a tool takes."""
        key = (contract.name, slot.path[0])
        if key not in self.takes:
            self.takes[key] = self.cells_of(_argument_name(slot))
        return self.takes[key]

    def given(self, contract: Contract) -> tuple[tuple[tuple[str, ...], frozenset[int]], ...]:
        """Return the path of each field of a tool's result a search reads, with its cells."""
        if contract.name not in self.gives:
            self.gives[contract.name] = tuple(
                (slot.path, cells) for slot, cells in self.slots(contract)
            )
        return self.gives[contract.name]

    def slots(self, contract: Contract) -> _Fields:
        """Return each field a tool's result guarantees that a search reads, with its cells."""
        if contract.name not in self.guaranteed:
            self.guaranteed[contract.name] = self.read_of(contract.results)
        return self.guaranteed[contract.name]

    def read_of(self, slots: Iterable[Slot]) -> _Fields:
        """Return each of ``slots`` the cells were cut by, with its cells."""
        names = [(slot, _result_name(slot)) for slot in slots]
        return [(slot, self.cells_of(name)) for slot, name in names if self.holds(name)]

    def holds(self, name: _Name) -> bool:
        """Return whether a named set is one the cells were cut by."""
        try:
            self.abstraction.index(name)
        except KeyError:
            return False
        return True

    def calling(self, state: _State, goal: Ref | None, depth: int) -> Iterator[Contract]:
        """Yield the tools a search tries from ``state``, which holds ``goal`` to return or None.

        Past the goal a path goes on only to settle an obligation, so the calls that may settle
        one are tried first, and no call another branch needed pads this one. Once the bound cut
        a path, a tool past whose call no path returns within ``depth`` (`reaching`) is left out:
        searching it says only that the bound cuts a path, which is known.
        """
        tools = None
        for contract in self.contracts.values() if goal is None else self.settling(state):
            if tools is None and self.cut:
                tools = self.reaching(state, depth)
            if tools is None or contract.name in tools:
                yield contract

    def reaching(self, state: _State, depth: int) -> frozenset[str]:
        """Return the tools past whose call from ``state`` a path may return within ``depth``."""
        left = self.left(loose=False)
        return left.tools(left.held(self.fed(state), state.policed), depth)

    def leading(self, state: _State, depth: int) -> Collection[str]:
        """Return the tools a program from ``state`` may call on a path of at most ``depth`` steps.

        Every tool until the bound cut a path, which a call to any other then says again.
        """
        if not self.cut:
            return self.contracts.keys()
        left = self.left(loose=True)
        return left.along(left.held(self.fed(state), state.policed), depth)

    def left(self, *, loose: bool) -> Distances:
        """Return the fewest steps to a return past the key tests the search writes, read once."""
        key = self.asks, loose
        if key not in self.distances:
            self.distances[key] = Distances(self.goal, self.tools(), self.policies, loose=loose)
        return self.distances[key]

    def fed(self, state: _State) -> list[tuple[frozenset[int], bool]]:
        """Return the cells of each value held, and whether it was read from each input required."""
        if not state.reading:
            return [(cells, True) for _, cells in self.held(state)]
        feeding = state.feeding()
        return [(cells, ref.variable in feeding) for ref, cells in self.held(state)]

    def tools(self) -> dict[str, Tool]:
        """Return the cells of every tool, by its name (`tool`)."""
        return {name: self.tool(contract) for name, contract in self.contracts.items()}

    def tool(self, contract: Contract) -> Tool:
        """Return the cells of a tool's arguments and fields, with the fields a search tests.

        The fields a key test opens are those the search holds past the tests it writes (`asks`).
        """
        guards = self.guards.get(contract.name, ())
        tested = {path for guard in guards for path, _ in guard.tests}
        tested |= {
            slot.path for slot, cells in self.slots(contract) if self.narrows(contract, slot, cells)
        }
        opened = [
            test
            for test in self.openings(contract)
            if test.after < self.asks or (not test.after and relates(test.record))
        ]
        return Tool(
            contract,
            takes=[self.taken(contract, slot) for slot in contract.arguments],
            needs=[
                self.taken(contract, slot)
                for slot in contract.arguments
                if slot.required and (contract.name, slot.path[0]) not in self.fixed
            ],
            fields=[(cells, path in tested) for path, cells in self.given(contract)],
            opened=[
                (cells, self.asks > _ONE and self.narrows(contract, slot, cells))
                for test in opened
                for slot, cells in test.fields
            ],
            sure=any(all(test.sure for test in tests) for _, tests in self.cuts(contract, "")),
        )

    def values(self, cells: frozenset[int]) -> Validator[Any]:
        return union(*(self.abstraction.cells[i].values for i in sorted(cells)))

    def settled(self, state: _State) -> bool:
        """Return whether a path may end here: no policy holds an obligation open."""
        return all(
            policy.reach(held, ended=True) == "never"
            for policy, held in zip(self.policies, state.policed, strict=True)
        )

    def acting(self, block: Block) -> int:
        """Return the most calls that may act a path of ``block`` makes where no tool errs.

        It is a policy's worst case, the cost of its dearest run (Aineto and Scala 2025, Def. 6),
        each call to a tool that may act costing one. A read costs nothing, where the work gives
        each action a positive cost: it leaves the world as it was.
        """
        own = sum("readOnlyHint" not in self.contracts[call.tool].hints for call in block.calls)
        if isinstance(block.end, Branch):
            own += max(self.acting(block.end.then), self.acting(block.end.otherwise))
        return own

    def settling(self, state: _State) -> list[Contract]:
        """Return the tools, first those a transition out of a held pending state reads."""
        leaving = [
            transition
            for policy, held in zip(self.policies, state.policed, strict=True)
            for transition in policy.transitions
            if transition.source in held & policy.pending
        ]
        return sorted(
            self.contracts.values(),
            key=lambda contract: not any(t.reads(contract.name, contract.hints) for t in leaving),
        )

    def read(self, state: _State, held: _Held) -> object:
        """Return what the rules read of each value ``held`` beside its cells, for the failure memo.

        A flow rule admits a binding by the value's origin, and with a ``key`` by the argument
        its source call took there, and a mined type by the slot `agree` reads, its type or,
        where no observation typed it, whether it is a task input or a result, so two states
        holding the same cells through origins a rule tells apart are two states: a failure of
        one is no failure of the other. A task requiring inputs read returns only a value read
        from each, so each value's required inputs it was read from tell two states apart too. A
        search with none of these reads nothing more, and its key is the signature alone.
        """
        if not self.flows and self.types is None and not state.reading:
            return None
        # Every value of one result has one origin, read once for them all.
        origins, given, mined = dict(state.origins), dict(state.given), self.types
        read = {
            variable: (
                self.ruled(origins.get(variable, variable)),
                self.keys(given.get(variable, ())),
                state.lineage(variable) if state.reading else None,
            )
            for variable in {ref.variable for ref, _ in held}
        }
        return frozenset(
            [
                (cells, read[ref.variable], None if mined is None else _mined(mined, state, ref))
                for ref, cells in held
            ]
        )

    def ruled(self, origin: str) -> tuple[bool, ...]:
        """Return whether each flow rule holds a value from ``origin`` to it, kept by the origin."""
        if origin not in self.rulings:
            self.rulings[origin] = tuple([flow.holds(origin) for flow in self.flows])
        return self.rulings[origin]

    def keys(self, given: Iterable[tuple[str, Ref]]) -> tuple[Ref | None, ...]:
        """Return what a call was given at each key a flow rule names, or None where nothing."""
        taken = dict(given)
        return tuple([taken.get(flow.key) for flow in self.flows if flow.key])

    def returnable(self, state: _State) -> Ref | None:
        """Return the first value ``state`` holds that a return may name inside the goal, or None.

        A value meeting the goal is returned only where it was read from each input required,
        one held under no cells, which no predicate reads, is shown inside no set, and a
        constant the task fixes is written into a call's argument, never returned.
        """
        return next(
            (
                r
                for r, cells in self.held(state)
                if cells and cells <= self.goal and state.fed(r.variable)
            ),
            None,
        )

    def solve(self, state: _State, depth: int, *, weak: bool) -> Block | None:
        goal = self.returnable(state)
        if goal is not None and (not self.policies or self.settled(state)):
            return Block((), Return(goal))
        held = self.held(state)
        signed = state.signature(held, stale=self.reads_staleness())
        key = (signed, self.read(state, held), depth, self.asks if weak else None)
        failed, left = self.answered(key, state, depth)
        if failed:
            return None
        if depth == 0:
            self.cut += 1
            return None
        self.expanded += 1
        for contract in self.calling(state, goal, depth):
            found = self.call(state, contract, depth, weak=weak)
            if found is not None:
                return found
        self.failed.setdefault(key, []).append([left, state])
        return None

    def answered(
        self, key: tuple[object, object, int, int | None], state: _State, depth: int
    ) -> tuple[bool, dict[Any, int] | None]:
        """Return whether a failure under ``key`` answers ``state``, and its calls left where read.

        It does where the state can make no call the failed one could not. A call that answered
        with an error is not made again (`repeats`) and left no result the key reads, so every
        one of the failure's is one of the state's. Beside the key, the rest is read off the calls
        of each tool a policy reads the two may still make, by kind (`available`), a call made
        being made no more: the state may make no more of any class of call than the failure
        could. A search no policy reads keeps none.
        """
        left: dict[Any, int] | None = None
        failures = self.failed.get(key, ())
        if not self.reads_calls() and not any(failed.failed for _, failed in failures):
            return bool(failures), None
        leading = self.leading(state, depth) if failures else ()
        for failure in failures:
            had, failed = failure
            if any(one[0] in leading and one not in state.failed for one in failed.failed):
                continue
            if not self.reads_calls():
                return True, None
            if left is None:
                left = self.available(state, depth, leading)
            if had is None:
                # A failure's calls left are read at its first comparison: most are never
                # compared.
                had = failure[0] = self.available(failed, depth, leading)
            if left.keys() <= had.keys() and all(many <= had[call] for call, many in left.items()):
                return True, left
        return False, left

    def available(self, state: _State, depth: int, leading: Collection[str]) -> dict[Any, int]:
        """Return how many calls of each tool a policy reads the state may still make, by kind.

        Each tool is one of ``leading``, the tools a program from here may call, and each count is
        one of calls on at most ``depth`` steps.
        """
        kinds = state.kinds()
        made = state.calls_made(self.reads_calls(), kinds)
        recalled = self.recalled_slots()
        counts = self.fitting(state, kinds)
        left: dict[Any, int] = {}
        for name, first, slots in recalled:
            if name not in leading:
                continue
            choices = [
                [(arg, kinds[constant], 1)]
                if constant is not None
                else [(arg, kind, many) for kind, many in counts[at].items()]
                for at, (arg, constant, _) in enumerate(slots, first)
            ]
            for picked in itertools.product(*choices):
                given = tuple((arg, kind) for arg, kind, _ in picked)
                count = math.prod(many for _, _, many in picked) - made.get((name, given), 0)
                if count > 0:
                    left[name, given] = min(count, depth)
        return left

    def fitting(self, state: _State, kinds: Mapping[Ref, _Kind]) -> list[dict[_Kind, int]]:
        """Return how many values of each kind meet each argument of `recalled_slots`, in turn."""
        counts: list[dict[_Kind, int]] = [{} for _ in self.flat_slots]
        for kind, many in Counter([kinds[ref] for ref, _ in self.held(state)]).items():
            cells = kind[0]
            # Which slots a value's cells meet is read once a search for each set of cells.
            if cells not in self.fits:
                self.fits[cells] = tuple(
                    at for at, taken in enumerate(self.flat_slots) if cells & taken
                )
            for at in self.fits[cells]:
                counts[at][kind] = many
        return counts

    def recalled_slots(self) -> list[_Slots]:
        """Return each tool a policy reads with the arguments a call of it fills, read once."""
        if self.slots_read is None:
            self.slots_read = []
            for name in sorted(self.reads_calls()):
                contract = self.contracts[name]
                slots = []
                for slot in contract.arguments:
                    constant = self.fixed.get((name, slot.path[0]))
                    if constant is not None or slot.required:
                        slots.append((slot.path[0], constant, self.taken(contract, slot)))
                self.slots_read.append((name, len(self.flat_slots), slots))
                self.flat_slots += [taken for _, _, taken in slots]
        return self.slots_read

    def call(self, state: _State, contract: Contract, depth: int, *, weak: bool) -> Block | None:
        """Return a call of ``contract``'s tool on values the state holds, and a program past it.

        A tool valgebra proves returns no value (`Contract.empty`) is executable where its error
        is read and nowhere else (Cimatti et al. 2003, Def. 2.3), and that error reaches nothing
        a program does not reach from the state without the call, a policy the call may have
        stepped held unstepped too: it is called on no path, and a test of a value for one of its
        arguments goes on without it (`guarded`).
        """
        # An argument the task fixes is written whether the tool requires it or not: left out,
        # the tool reads its own default, which no task fixed.
        unread = state.reading - state.read
        reading = self.reading(state, contract, unread) if unread else frozenset()
        required = [
            slot
            for slot in contract.arguments
            if slot.required
            or (contract.name, slot.path[0]) in self.fixed
            or slot.path[0] in reading
        ]
        held = self.held(state)
        full: dict[str, list[Ref]] = {}
        partial: dict[str, list[Ref]] = {}
        for slot in required:
            constant = self.fixed.get((contract.name, slot.path[0]))
            if constant is not None:
                # The task fixes this argument: its constant fills it, and nothing else does.
                full[slot.path[0]], partial[slot.path[0]] = [constant], []
                continue
            arg = self.taken(contract, slot)
            fresh = (contract.name, slot.path[0]) in self.fresh
            refs = self.filling(state, slot, held, fresh=fresh)
            full[slot.path[0]] = [r for r, c in refs if c and c <= arg]
            partial[slot.path[0]] = [r for r, c in refs if c & arg and not c <= arg]
        if any(not full[name] and not partial[name] for name in full):
            return None
        if all(full.values()) and not contract.empty():
            block = self.direct(state, contract, full, depth, weak=weak)
            if block is not None:
                return block
        return self.tested(state, contract, partial, depth, weak=weak)

    def tested(
        self,
        state: _State,
        contract: Contract,
        partial: dict[str, list[Ref]],
        depth: int,
        *,
        weak: bool,
    ) -> Block | None:
        """Return the call made under a test of a value meeting its argument, or None.

        The test and the call each take a step, so where one is left the bound cuts the path,
        which is counted where such a value is held: a reason reading no cut says no deeper
        search finds a program, and the call under the test is one it may find.
        """
        if depth < _GUARD:
            if any(partial.values()):
                self.cut += 1
            return None
        for name, refs in partial.items():
            for ref in refs:
                block = self.guarded(state, contract, name, ref, depth, weak=weak)
                if block is not None:
                    return block
        return None

    def filling(
        self,
        state: _State,
        slot: Slot,
        held: Sequence[tuple[Ref, frozenset[int]]],
        *,
        fresh: bool,
    ) -> Sequence[tuple[Ref, frozenset[int]]]:
        """Return the values of ``held`` the mined types, and a fresh argument, let fill one."""
        if not fresh and self.types is None:
            return held
        return [
            (ref, cells)
            for ref, cells in held
            if self.agree(state, ref, slot) and not (fresh and ref.variable in state.stale)
        ]

    def held(self, state: _State) -> _Held:
        """Return each value the program holds, the constants the task fixes left out."""
        return state.refs[len(self.literals) :]

    def reading(self, state: _State, contract: Contract, unread: frozenset[str]) -> set[str]:
        """Return the optional arguments a call writes an input the task requires into.

        An input no call has read yet is written into one optional argument: the value the program
        returns must be read from it, and this call can read it. Of the arguments whose cells its
        own meet, where the mined types agree, it takes one its set lies inside before one it only
        meets, as a value of a type is one of each type containing it (Castagna and Frisch 2005,
        §2.5), and of those the narrowest, the argument whose set is the input's nearest; one it
        only meets is taken in the order the tool lists them, which JSON gives no meaning (RFC 8259,
        §4). Arguments its set lies inside alike are recorded (`alike`), and a plan writing one
        names the choice. One its set misses would leave the argument to no binding, and the call
        unmade.
        """
        reading: set[str] = set()
        for var in sorted(unread):
            ranked: list[tuple[bool, int, int, str, frozenset[int]]] = []
            for order, slot in enumerate(contract.arguments):
                if slot.required or slot.path[0] in reading:
                    continue
                taken = self.taken(contract, slot)
                fits = [
                    cells
                    for r, cells in state.refs
                    if r.variable == var and cells & taken and self.agree(state, r, slot)
                ]
                if fits:
                    inside = any(cells <= taken for cells in fits)
                    ranked.append(
                        (not inside, len(taken) if inside else 0, order, slot.path[0], taken)
                    )
            if not ranked:
                continue
            ranked.sort(key=lambda row: row[:3])
            outside, _, _, name, taken = ranked[0]
            reading.add(name)
            others = tuple(row[3] for row in ranked[1:] if not row[0] and row[4] == taken)
            if not outside and others:
                self.alike[contract.name, var] = (name, *others)
        return reading

    def direct(
        self,
        state: _State,
        contract: Contract,
        choices: dict[str, list[Ref]],
        depth: int,
        *,
        weak: bool,
    ) -> Block | None:
        names = list(choices)
        for picked in itertools.islice(itertools.product(*choices.values()), MAX_BINDINGS):
            bindings = tuple(zip(names, picked, strict=True))
            if (contract.name, bindings) in state.made:
                continue
            if self.repeats(state, contract, bindings) or not self.record(
                state, contract, bindings
            ):
                continue
            policed = self.policed(state, contract, bindings)
            if policed is None or not self.flowing(state, contract, bindings):
                continue
            result = f"c{state.fresh}"
            call = self.failure(state, policed, contract, bindings, result, depth, weak=weak)
            if call is None:
                continue
            after = self.after(state, contract, bindings, result, policed)
            rest = self.rest(state, after, contract, bindings, result, depth, weak=weak)
            if rest is not None:
                return Block((call, *rest.calls), rest.end)
        return None

    def rest(
        self,
        state: _State,
        after: _State,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
        result: str,
        depth: int,
        *,
        weak: bool,
    ) -> Block | None:
        """Return the program after a call: a test of its result, or a search past it.

        A weak search tests the result into the goal first, on its members or on a key it may
        lack: searching on past the call reaches the same test deeper, after calls no path
        needs, as a `note` made before a booking is read again. A strong search tests its members
        where nothing past the call reaches the goal on every path, and no key: the side lacking
        one holds no more than the path did before the test, so a program strong past it is one
        the search finds with no test.
        """
        if weak:
            keyed = self.present if self.asks <= _ONE else self.shown
            tested = self.observed(
                after, contract, result, depth, self.slots(contract), weak=True
            ) or keyed(after, contract, result, depth)
            if tested is not None:
                return tested
        rest = self.solve(after, depth - 1, weak=weak)
        if rest is None:
            rest = self.split(state, after, contract, bindings, result, depth, weak=weak)
        if rest is None and not weak:
            rest = self.observed(
                after, contract, result, depth, self.slots(contract), weak=False
            ) or self.shows(after, contract, result, depth)
        return rest

    def split(
        self,
        before: _State,
        after: _State,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
        result: str,
        depth: int,
        *,
        weak: bool,
    ) -> Block | None:
        """Return a test on a guard a policy reads off the call's result, and a program each side.

        Read without its result, a transition on the result is taken possibly, so a call it
        alone allows is never made after it. Tested, each side of the guard is a case, as an
        observation splits a belief execution tree (Bertoli et al. 2006, Def. 3.6): the result is
        held inside the guard on one side and outside it on the other, and each policy is stepped
        on that side's set, so the transition is taken surely or never there. A guard of several
        fields is a test of each in turn, the next on the side the last one holds on, and outside
        it wherever one fails. Where every value a field may hold lies inside the guard, no result
        lies on the other side: no test is written of it, and the path goes on a step deeper.
        """
        for sets, tests in self.cuts(contract, result):
            written = [test for test in tests if not test.sure]
            # Where no value of some field lies inside, the side the guard holds on is no path.
            if (
                not all(test.inside for test in tests)
                or any(self.parts(test.cells, test.values) for test in written)
                or self.untestable(after, written, depth)
            ):
                continue
            met, missed = (self.policed(before, contract, bindings, side) for side in sets)
            program = (
                None
                if met is None or missed is None
                else self.sides(
                    after.stepped(met), after.stepped(missed), written, depth, weak=weak
                )
            )
            if program is not None:
                return program
        return None

    def sides(
        self, met: _State, missed: _State, written: Sequence[_Told], depth: int, *, weak: bool
    ) -> Block | None:
        """Return the tests of a guard on a call's result, and a program on each side, or None.

        ``met`` is the state after the call with its result inside the guard, where every test
        holds, and ``missed`` the one with it outside, where one fails and those before it hold.
        The call and each test written take a step.
        """
        for test in written:
            met = met.narrowed(test.ref, test.inside)
        program = self.solve(met, depth - 1 - len(written), weak=weak)
        if program is None:
            return None
        for at, test in reversed([*enumerate(written)]):
            side, left = missed.narrowed(test.ref, test.cells - test.inside), depth - 2 - at
            for passed in written[:at]:
                side = side.narrowed(passed.ref, passed.inside)
            otherwise = self.solve(side, left, weak=weak)
            if otherwise is None and weak and self.settled(side):
                otherwise = self.stopping(side, test.ref, left)
            if otherwise is None:
                return None
            program = Block((), Branch(test.ref, "", "", program, otherwise, test.values))
        return program

    def untestable(self, after: _State, written: Sequence[_Told], depth: int) -> bool:
        """Return whether the tests ``written`` of a guard take more steps than ``depth`` leaves.

        The call and each test take a step. With none past them, the side every test holds on only
        returns: where it holds no value a return names inside the goal, the bound cuts that path,
        which is counted before any policy is stepped for it, as `solve` counts it at the bound.
        """
        steps = 1 + len(written)
        if depth > steps:
            return False
        if depth < steps:
            return True
        for test in written:
            after = after.narrowed(test.ref, test.inside)
        if self.returnable(after):
            return False
        self.cut += 1
        return True

    def cuts(self, contract: Contract, result: str) -> Sequence[_Cut]:
        """Return each guard a policy reads off a result, by its sides and its fields' tests.

        The sides are the results inside the guard and those outside it. A tool's fields hold the
        same cells after every call to it, so a guard's are kept by the tool and the name of the
        result.
        """
        key = contract.name, result
        if key not in self.told:
            held = dict(self.given(contract))
            whole = contract.returns if contract.returns is not None else anything
            self.told[key] = [
                (
                    (
                        intersection(whole, guard.whole),
                        intersection(whole, complement(guard.whole)),
                    ),
                    [
                        _Told(
                            self.ref(result, path),
                            held[path],
                            self.inside_of((contract.name, (at, nth)), held[path], values),
                            values,
                        )
                        for nth, (path, values) in enumerate(guard.tests)
                    ],
                )
                for at, guard in enumerate(self.guards.get(contract.name, ()))
                if all(path in held for path, _ in guard.tests)
            ]
        return self.told[key]

    def inside_of(
        self,
        test: tuple[str, tuple[int, int] | tuple[str, ...]],
        cells: frozenset[int],
        values: tuple[Any, ...],
    ) -> frozenset[int]:
        """Return the ``cells`` valgebra proves inside the members ``test`` names, asked once.

        ``test`` is a tool with the place of a test of a policy's guard on its result, or with the
        path of a field tested into the goal. A tool's field holds the same cells after every call
        to it, so which of them lie inside holds for every test of it a search writes, and no other
        cell is asked.
        """
        if test not in self.insides:
            self.insides[test] = frozenset(i for i in cells if self._inside(i, values))
        return self.insides[test]

    def observed(
        self,
        after: _State,
        contract: Contract,
        result: str,
        depth: int,
        fields: _Fields,
        *,
        weak: bool,
    ) -> Block | None:
        """Return a test of a field of the call's result into the goal, and a program each side.

        A field whose declared set lists its members, an ``enum`` or a ``const``, and meets the
        goal without lying inside it, is tested on the members it lists that the goal holds, an
        observation splitting the belief (Bertoli et al. 2006, Def. 3.6): its ``then`` side
        returns the field, and its other side takes a program reaching the goal on every path,
        or, in a weak search, stops, the case a weak plan leaves uncovered (Cimatti et al.
        2003, Def. 2.10). A weak program there would call on only to test again, so it is
        searched only where a policy holds an obligation the stop may not leave open. The
        members are the tool's own, so the test narrows what the tool returned and writes none
        the goal holds of itself; a task input, a constant and a field listing no members are
        never tested into the goal. ``fields`` are those ``after`` holds of the result: the ones
        it guarantees, or past a test of a key (`present`) the ones that opens.
        """
        if depth < _GUARD:
            return None
        for slot, cells in fields:
            if not cells & self.goal or cells <= self.goal:
                continue
            told = self.telling(contract, slot)
            if told is None:
                continue
            values, negated = told
            named = self.inside_of((contract.name, slot.path), cells, values)
            ref = self.ref(result, slot.path)
            tested = cells - named if negated else named
            if not tested or not tested <= self.goal or self.parts(cells, values):
                continue
            then = self.solve(after.narrowed(ref, tested), depth - 2, weak=weak)
            if then is None:
                continue
            outside = after.narrowed(ref, cells - tested)
            otherwise = self.solve(outside, depth - 2, weak=False)
            if otherwise is None and weak:
                otherwise = (
                    self.stopping(outside, ref, depth - 2)
                    if self.settled(outside)
                    else self.solve(outside, depth - 2, weak=True)
                )
            if otherwise is not None:
                sides = (otherwise, then) if negated else (then, otherwise)
                return Block((), Branch(ref, "", "", *sides, values, negated=negated))
        return None

    def narrows(self, contract: Contract, slot: Slot, cells: frozenset[int]) -> bool:
        """Return whether a test of a field's members may part what meets the goal from the rest."""
        meets = bool(cells & self.goal) and not cells <= self.goal
        return meets and self.telling(contract, slot) is not None

    def telling(self, contract: Contract, slot: Slot) -> tuple[tuple[Any, ...], bool] | None:
        """Return the members a test of a result field into the goal names, as `_telling` does."""
        key = contract.name, slot.path
        if key not in self.tellings:
            self.tellings[key] = _telling(slot, self.goal_values)
        return self.tellings[key]

    def present(
        self,
        after: _State,
        contract: Contract,
        result: str,
        depth: int,
        passed: Sequence[_KeyTest] = (),
        failed: Sequence[_KeyTest] = (),
    ) -> Block | None:
        """Return a test of a key of the call's result into the goal, and a program each side.

        A field a record declares and does not guarantee is held under a test of its key, an
        observation splitting the belief (Bertoli et al. 2006, Def. 3.6). The record is the result
        or a field it guarantees. The ``then`` side holds the field and each field below it every
        value of it carries, and returns one inside the goal or calls on. Past ``passed`` and
        ``failed``, the tests the path made of the result, a key it has not tested is tested where
        valgebra leaves open that a value past them all carries it.
        """
        if depth < _GUARD:
            return None
        # A field that meets no goal is read into an argument only by `shown`, in a later pass.
        # A test of a key below another reads a record past that test (`_KeyTest.after`).
        tested = {one.path for one in (*passed, *failed)}
        meeting = [
            test._replace(fields=toward)
            for test in self.openings(contract)
            if not test.after
            and test.path not in tested
            and (toward := [one for one in test.fields if one[1] & self.goal])
        ]
        # A path returns a value inside the goal there, and takes a step more past any other.
        meeting.sort(key=lambda test: not any(cells <= self.goal for _, cells in test.fields))
        for test in meeting:
            if self.clashing(contract, [*passed, test], failed):
                continue
            after = self.testing(after, contract.name)
            then = self.solve(self.opened_by([test], after, result), depth - _GUARD, weak=True)
            program = (
                None if then is None else self.under([test], then, after, result, depth, failed)
            )
            if program is not None:
                return program
        return None

    def shown(
        self,
        after: _State,
        contract: Contract,
        result: str,
        depth: int,
        tests: Sequence[_KeyTest] | None = None,
    ) -> Block | None:
        """Return a program reading fields of the call's result under a test of each key it needs.

        What a path knows stays known (Bonet and Geffner 2011, Prop. 3), so a program past some
        tests of a result is one past all of them: one search with the fields of every test shown
        answers for each choice among them, and the keys tested are those of the fields its program
        reads. A field under fewer tests is read first. Each test is a step, so where a program
        needs more than were counted, one more is, and a program is searched for again with the
        steps left. ``tests`` are those shown, each of the result's where None is given.
        """
        tests = self.openings(contract) if tests is None else tests
        fields = [one for test in tests for one in test.fields]
        if not fields:
            return None
        marked = self.testing(after, contract.name)
        past, many = self.opened_by(tests, marked, result), 1
        while many < depth:
            found = None
            if self.returnable(past) is None:
                found = self.observed(past, contract, result, depth - many, fields, weak=True)
            found = found or self.solve(past, depth - 1 - many, weak=True)
            if found is None:
                return None
            read = {ref.path for ref in _refs(found) if ref.variable == result}
            needed = [
                test for test in tests if any(path[: len(test.path)] == test.path for path in read)
            ]
            if self.clashing(contract, needed):
                return self.without(needed, after, contract, result, depth, tests)
            if len(needed) <= many:
                return self.under(needed, found, marked, result, depth)
            # A search with fewer steps left may find one under fewer tests.
            many += 1
        # A deeper bound holds the tests that this one cut.
        self.cut += 1
        return None

    def without(
        self,
        needed: Sequence[_KeyTest],
        after: _State,
        contract: Contract,
        result: str,
        depth: int,
        tests: Sequence[_KeyTest],
    ) -> Block | None:
        """Return the program `shown` finds with one of ``needed`` left out, the first in turn.

        A test past one left out is left out with it: a field below a key is held only on the side
        of a test showing the key (Bertoli et al. 2006, Def. 3.4).
        """
        for left in needed:
            kept = [test for test in tests if test.path[: len(left.path)] != left.path]
            found = self.shown(after, contract, result, depth, kept)
            if found is not None:
                return found
        return None

    def shows(
        self,
        after: _State,
        contract: Contract,
        result: str,
        depth: int,
        failed: Sequence[_KeyTest] = (),
    ) -> Block | None:
        """Return a strong program past a test whose other side holds more than the path did.

        Where the schema relates two keys, as an `anyOf` requiring one or the other, a value
        lacking one carries the other (Muise et al. 2014, Def. 2), so the side lacking the key
        holds a field it did not hold before the test, and a program strong on both sides is
        strong past it (Cimatti et al. 2003, Def. 2.10). A member test narrows the value it tests
        on each side (Castagna et al. 2022, §1), so where the path holds that value, its side among
        the members holds it narrowed. Past any other test that side holds what the path held
        before, and a program strong there is strong without the test, which is not written; past
        a key test, a test of a further key may show a field there that neither absence did alone,
        as two absent keys of a `oneOf` requiring one of three show the third.
        """
        if depth < _GUARD:
            return None
        openings = self.openings(contract)
        # A chain of tests is written in the order the record lists its keys, as each order holds
        # the same knowledge at its end: past the last key it failed.
        if failed:
            openings = openings[openings.index(failed[-1]) + 1 :]
        for test in openings:
            if test.after or not (test.members or relates(test.record)):
                continue
            marked = self.testing(after, contract.name)
            then = self.solve(self.opened_by([test], marked, result), depth - _GUARD, weak=False)
            if then is None or self.clashing(contract, [test], failed):
                continue
            lacking = self.lacked(test, marked, result, failed)
            otherwise = (
                self.solve(lacking, depth - _GUARD, weak=False)
                if self.absent(test, failed)
                else None
            )
            if otherwise is None and not test.members:
                otherwise = self.shows(lacking, contract, result, depth - _GUARD, (*failed, test))
            if otherwise is not None:
                ref = self.ref(result, test.record.path)
                return Block((), _branch(test, ref, then, otherwise))
        return None

    def lacked(
        self, test: _KeyTest, state: _State, result: str, failed: Sequence[_KeyTest] = ()
    ) -> _State:
        """Return ``state`` holding what the absence of a key ``test`` reads shows (`absent`).

        Past a member test it is the value tested, held where it lies among the members.
        """
        held = [(self.ref(result, slot.path), cells) for slot, cells in self.absent(test, failed)]
        return _holding(state, held)

    def absent(self, test: _KeyTest, failed: Sequence[_KeyTest] = ()) -> _Fields:
        """Return the fields the side lacking the key ``test`` reads holds, each asked once.

        They are the first field each other test of the record shows, where valgebra proves every
        value lacking the key, and each key of the record ``failed`` tests the path made before,
        carries it (`Contract.absence`), and only a search past that side asks. Outside a member
        test the value tested lies among the members, where it is held.
        """
        if test.members:
            return test.missed
        lacked = [one for one in failed if one.record.path == test.record.path and not one.members]
        kept = (test.record.tool, tuple(one.path for one in (*lacked, test)))
        if kept not in self.absents:
            contract = self.contracts[test.record.tool]
            heads = [
                other.fields[0]
                for other in self.openings(contract)
                if other.record.path == test.record.path
                and other.path not in kept[1]
                and other.fields
                and not other.members
            ]
            keys = [one.path[-1] for one in (*lacked, test)]
            shown = contract.absence(test.record, keys, [slot for slot, _ in heads])
            self.absents[kept] = [one for one in heads if one[0] in shown]
        return self.absents[kept]

    def opened_by(self, tests: Sequence[_KeyTest], state: _State, result: str) -> _State:
        """Return ``state`` holding the fields of a call's result each of ``tests`` opens.

        A member test narrows a value the state may hold already, which is held narrowed
        (`_holding`).
        """
        held = [(self.ref(result, slot.path), c) for test in tests for slot, c in test.fields]
        return _holding(state, held)

    def under(
        self,
        tests: Sequence[_KeyTest],
        then: Block,
        after: _State,
        result: str,
        depth: int,
        failed: Sequence[_KeyTest] = (),
    ) -> Block | None:
        """Return ``then`` under each of ``tests`` in turn, a program on the side lacking each key.

        That side holds what the key's absence shows (`lacked`), and takes a program reaching the
        goal on every path, or one past a test of another key, or stops on the record tested, the
        case a weak program leaves uncovered (Cimatti et al. 2003, Def. 2.10). ``failed`` are the
        tests of the result the path failed before these.
        """
        for nth, test in reversed([*enumerate(tests, start=1)]):
            passed, lacked = tests[: nth - 1], (*failed, test)
            held = self.lacked(test, self.opened_by(passed, after, result), result, failed)
            ref, left = self.ref(result, test.record.path), depth - 1 - nth
            contract = self.contracts[test.record.tool]
            beside = partial(
                _Search.present,
                after=held,
                contract=contract,
                result=result,
                depth=left,
                passed=passed,
                failed=lacked,
            )
            otherwise = self.lacking(held, ref, left, beside)
            if otherwise is None:
                return None
            then = Block((), _branch(test, ref, then, otherwise))
        return then

    def lacking(
        self, state: _State, record: Ref, depth: int, beside: _Beside | None = None
    ) -> Block | None:
        """Return a program from a side lacking a key of ``record``: strong, testing, or a stop.

        Where no program is strong, a test of another key the result may hold is ``beside``: a
        policy that stops where some outcome reaches the goal is dominated by one that goes on,
        which reaches it wherever the first does and more (Aminof et al. 2026, §2.2), so that
        test comes before the stop, toward this goal or a later one. Each stop the test leads to
        is filled toward a later goal as this one is (`stopping`), from a state that knows more,
        so the test reaches less only where the steps it takes leave the bound too short. Where
        neither finds one and the side holds an obligation open, the program is weak.
        """
        program = self.solve(state, depth, weak=False)
        if program is None and beside is not None:
            program = beside(self)
        if program is None and self.settled(state):
            # A record no argument and no goal reads is held under no cells: the stop names it.
            unread = () if record in dict(state.refs) else ((record, frozenset[int]()),)
            stopped = state._replace(refs=(*state.refs, *unread))
            return self.stopping(stopped, record, depth, beside)
        return program or self.solve(state, depth, weak=True)

    def openings(self, contract: Contract) -> Sequence[_KeyTest]:
        """Return each test of a tool's result that opens fields, the outer first.

        A key test opens a field a record may lack, and a member test the fields of a value that
        may be no object, past a test of the members it lists that are none
        (`valgebra_planning.contracts.Opening`): the value itself, held, is held outside them.
        """
        if contract.name not in self.opens:
            found: list[_KeyTest] = []
            for opening in contract.optional():
                path, fields = opening.path, self.read_of(opening.opened)
                outside, inside = self.tested_on(opening)
                after = sum(path[: len(test.path)] == test.path for test in found)
                test = _KeyTest(opening.record, path, [*outside, *fields], after, opening.members)
                found.append(test._replace(missed=inside))
            self.opens[contract.name] = found
        return self.opens[contract.name]

    def tested_on(self, opening: Opening) -> tuple[_Fields, _Fields]:
        """Return the value a member test reads with its cells outside the members, and inside.

        A cell valgebra does not prove inside the members lies outside them, as some value of it
        may. Outside, the value is the test's narrowed one. None is held where the cells hold no
        value the value tested may be, as where no argument and no goal reads it.
        """
        name = _result_name(opening.record)
        if opening.narrowed is None or not self.holds(name):
            return [], []
        cells = self.cells_of(name)
        inside = frozenset(cell for cell in cells if self._inside(cell, opening.members))
        return [(opening.narrowed, cells - inside)], [(opening.record, inside)]

    def clashing(
        self, contract: Contract, tests: Sequence[_KeyTest], failed: Sequence[_KeyTest] = ()
    ) -> bool:
        """Return whether valgebra proves that no value of a tool's result carries every key tested.

        A sensing action is applicable only where what it senses is not known (Muise et al.
        2014, Def. 2), and a value of a result may be known to lack a key its record declares, as
        under a `not` requiring it, or to lack one where it carries another: past the tests no
        value is held, and no program the path leads to runs. It is asked only of tests a program
        is about to be written under.
        """
        passed = tuple((test.path, test.members) for test in tests)
        return not contract.carries(passed, tuple((test.path, test.members) for test in failed))

    def testing(self, state: _State, tool: str) -> _State:
        """Return the state past a test of a key of ``tool``'s result, on either side of it.

        The side that runs carries the result's influence (Debenedetti et al. 2025, §5.4), so an
        implicit rule naming the tool refuses its sink there. A test no such rule reads leaves the
        state as it was: a program not found from it is not found from the state before the test.
        """
        if any(flow.implicit and flow.holds(tool) for flow in self.flows):
            return state._replace(tested=state.tested | {tool})
        return state

    def parts(self, cells: frozenset[int], values: tuple[Any, ...]) -> bool:
        """Return whether Python's equality and a run's may part on a test of ``cells``.

        A test narrows the cells it reads on each side (Bertoli et al. 2006, Def. 3.4) by a run's
        equality, and a value of a cell may hold a boolean where one of ``values`` holds the
        number it behaves as, or the number where it holds the boolean
        (`valgebra_planning.contracts.parting`): the critic refuses such a test, so the search
        writes none.
        """
        types = tuple(map(type, values))
        # A list or an object among the values takes no key, and its test is asked each time.
        key = (cells, values, types) if _SCALARS.issuperset(types) else None
        if key is not None and (known := self.parted.get(key)) is not None:
            return known
        parted = parting(values)
        known = parted is not None and not all(
            apart(self.abstraction.cells[cell].values, parted) for cell in cells
        )
        if key is not None:
            self.parted[key] = known
        return known

    def _inside(self, cell: int, values: tuple[Any, ...]) -> bool:
        """Return whether valgebra proves a cell inside the members a guard lists."""
        return self.abstraction.cells[cell].values.relation_to(listed(list(values))) == "subset"

    def failure(
        self,
        state: _State,
        policed: tuple[tuple[frozenset[str], ...], tuple[Instances | None, ...]],
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
        result: str,
        depth: int,
        *,
        weak: bool,
    ) -> Call | None:
        """Return the call with what it does on an error, or None where nothing covers one.

        A tool that is read-only or idempotent is retried. Any other gets a block searched
        from the state before the call, the call itself excluded, and a weak program may stop
        there on the value the call was given, or, given none, on another the path holds or at
        the error itself (`unhandled`). A tool whose contract `refuses` errs whatever ``errors``
        says and is never retried, a strong solution being strong of the outcomes the model
        holds (Cimatti et al. 2003, Def. 2.1, Def. 2.10). ``state`` is the state the call is
        made from and ``policed`` the policy states its result leaves.
        """
        if not self.errors and not contract.refuses:
            return Call(contract.name, bindings, result)
        if contract.idempotent and not contract.refuses:
            return Call(contract.name, bindings, result, retry=True)
        # A tool that answered with an error may still have acted, so the block run then starts
        # from either set of policy states, built here, where a block reads it.
        without = self.failing(self.either(state, policed), contract, bindings)
        if weak and (checked := self.checked(without, contract, bindings, depth)) is not None:
            return Call(contract.name, bindings, result, on_error=checked)
        fallback = self.solve(without, depth - 1, weak=weak)
        if fallback is None and weak:
            fallback = self.stopped(without, bindings, depth - 1)
            if fallback is None:
                return self.unhandled(without, Call(contract.name, bindings, result), depth - 1)
        if fallback is None:
            return None
        return Call(contract.name, bindings, result, on_error=fallback)

    def ending(self, call: Call) -> bool:
        """Return whether ``call``, written with no error block, may end the run in an error.

        A retried call ends in its attempts' last answer, which the retry takes to be no error.
        """
        return not call.retry and (self.errors or self.contracts[call.tool].refuses)

    def failing(
        self, state: _State, contract: Contract, bindings: tuple[tuple[str, Ref], ...]
    ) -> _State:
        """Return the state an error of a call leaves, as the verifier reads its block.

        The call may have acted before it answered, so every value held is one read before an
        action, and a read made before it may be made again (Mansoor et al. 2026, §4.1); a later
        call to its tool on values that may be the ones it was given is a retry of it, which a
        tool neither read-only nor idempotent is not given (`_Search.repeats`).
        """
        record = tuple((name, state.cells(ref)) for name, ref in bindings)
        made, stale = state.made | {(contract.name, bindings)}, state.stale
        if "readOnlyHint" not in contract.hints:
            # As after a call that returned (`_Search.after`): a read made before it reads
            # something new when made again.
            stale |= {ref.variable for ref, _ in self.held(state)}
            made = frozenset(
                (tool, given)
                for tool, given in made
                if "readOnlyHint" not in self.contracts[tool].hints
            )
        return state._replace(
            made=made,
            failed=(*state.failed, (contract.name, record)),
            stale=stale,
            withdrawn=self.withdrawn(state, contract),
        )

    def withdrawn(
        self, state: _State, contract: Contract
    ) -> tuple[tuple[str, frozenset[str]], ...]:
        """Return what each fresh rule naming its withdrawing calls holds stale after a call.

        A call the rule names makes every variable held before it stale for that rule.
        """
        if not any(flow.withdrawn_by for flow in self.flows):
            return ()
        held = dict(state.withdrawn)
        names = frozenset(ref.variable for ref, _ in self.held(state))
        return tuple(
            (
                flow.name,
                held.get(flow.name, frozenset())
                | (names if flow.withdraws(contract.name, contract.hints) else frozenset()),
            )
            for flow in self.flows
            if flow.withdrawn_by
        )

    def repeats(
        self, state: _State, contract: Contract, bindings: tuple[tuple[str, Ref], ...]
    ) -> bool:
        """Return whether a call may repeat one that answered with an error on the path.

        It may unless, at some argument both take, the cells the two values lie in are
        disjoint: the cells partition the JSON values, so no value lies in both.
        """
        if not state.failed:
            return False
        given = dict(bindings)
        return any(
            tool == contract.name
            and all(name not in given or cells & state.cells(given[name]) for name, cells in record)
            for tool, record in state.failed
        )

    def stopped(
        self, state: _State, bindings: tuple[tuple[str, Ref], ...], depth: int
    ) -> Block | None:
        """Return a stop on a value a call was given, after its error, or None.

        A path ends only where no policy holds an obligation open, and a stop names a value the
        program holds, never a constant the task fixes.
        """
        held = [ref for _, ref in bindings if ref not in self.literals]
        if not held or not self.settled(state):
            return None
        return self.stopping(state, held[0], depth)

    def unhandled(self, state: _State, call: Call, depth: int) -> Call | None:
        """Return ``call`` ending, where it errs, in a stop on a value the path holds, or None.

        The stop names the last result the path holds, else the task's first input by name, each
        a value the program holds, where a constant the call was given is not. Where the path
        holds neither, the error ends the run, a terminal state outside the goal, which a weak
        solution may leave (Cimatti et al. 2003, Def. 2.7, Def. 2.10), unless a program toward a
        later goal takes its place. Neither is written where a policy holds an obligation open,
        and both only in the last pass a search makes, so a block a later pass finds stands
        before them.
        """
        if not self.final or not self.settled(state):
            return None
        ref = Ref(state.origins[-1][0]) if state.origins else self.given_input
        if ref is None:
            return replace(call, on_error=self.filled(state, depth))
        if ref not in dict(state.refs):
            # A value no argument and no goal reads is held under no cells: the stop names it.
            state = state._replace(refs=(*state.refs, (ref, frozenset())))
        return replace(call, on_error=self.stopping(state, ref, depth))

    def checked(
        self,
        state: _State,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
        depth: int,
    ) -> Block | None:
        """Return the block verifying a call's effect before it is made again, or None.

        No retry is issued before a verifier reads the effect absent (Mansoor et al. 2026,
        §4.1). Where an acted postcondition of the call requires one key in what its read
        shows, the block reads it on the values the call was given, tests the key, and, where
        the read lacks it, makes the call once more, a stop on its error, and plans the rest as
        after a first success; where the read holds it, the field it opens is held, and a
        program is searched from there. A read that may act gets no block, and neither does one
        that takes no such values (`_Search.admits`). ``state`` is the one the call's error leaves
        (`_Search.failing`), where a call made again on those values is a retry. ``depth`` is the
        one the call was made at, and the block is searched within what its own step leaves, as
        `_Search.failure` searches one.
        """
        left = depth - 1
        if left <= _GUARD:
            return None
        for key, reader, reading in self.readings(contract, bindings):
            policed = self.policed(state, reader, reading)
            if policed is None or not self.admits(state, reader, reading):
                continue
            read = f"c{state.fresh}"
            made = self.failure(state, policed, reader, reading, read, left, weak=True)
            if made is None:
                continue
            seen = self.testing(self.after(state, reader, reading, read, policed), reader.name)
            name = _result_name(field_slot(reader.result(), key))
            then = None
            if self.holds(name):
                # The key test makes the field it opens a value the program holds.
                opened = (self.ref(read, (key,)), self.cells_of(name))
                then = self.solve(seen._replace(refs=(*seen.refs, opened)), left - 2, weak=True)
            if then is None:
                then = self.stopped(seen, bindings, left - 2)
            again = self.again(seen, contract, bindings, left - 2)
            if then is not None and again is not None:
                return Block((made,), Branch(Ref(read), "", "", then, again, key=key))
        return None

    def readings(
        self, contract: Contract, bindings: tuple[tuple[str, Ref], ...]
    ) -> Iterator[tuple[str, Contract, tuple[tuple[str, Ref], ...]]]:
        """Yield each read that may show a call did not act: the key to test, the tool, its values.

        An acted postcondition of the call names it, on the values the call was given. A read that
        may act shows nothing of the world before it, a key every result holds is lacking on no
        path, and a key is tested of an object alone (`valgebra_planning.contracts.is_record`), so
        none of them is one.
        """
        given = dict(bindings)
        for post in self.postconditions:
            key = _checked_key(post) if post.after == contract.name else None
            reader = self.contracts.get(post.read)
            if key is None or reader is None or any(t not in given for _, t in post.given):
                continue
            tested = "readOnlyHint" in reader.hints and all(
                s.path != (key,) for s in reader.results
            )
            if tested and reader.results and is_record(reader.result()) and not reader.empty():
                yield key, reader, tuple((mine, given[theirs]) for mine, theirs in post.given)

    def admits(
        self, state: _State, contract: Contract, bindings: tuple[tuple[str, Ref], ...]
    ) -> bool:
        """Return whether a tool takes values the search did not choose for its arguments.

        It asks what `call` and `direct` ask of a value they choose: each argument the tool
        requires or the task fixes is written, each value lies inside its argument and, where the
        task fixes one, is its constant, the record they form is one the tool takes, and every
        flow rule lets them reach it.
        """
        given = dict(bindings)
        for slot in contract.arguments:
            name = slot.path[0]
            ref, constant = given.get(name), self.fixed.get((contract.name, name))
            if ref is None:
                if slot.required or constant is not None:
                    return False
                continue
            if not state.cells(ref) <= self.taken(contract, slot):
                return False
            if constant is not None:
                fixed = listed([self.literals[constant]])
                if self.bound(state, ref).relation_to(fixed) != "subset":
                    return False
        return self.record(state, contract, bindings) and self.flowing(state, contract, bindings)

    def again(
        self,
        state: _State,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
        depth: int,
    ) -> Block | None:
        """Return the call made once more on its values, a stop on its error, then the rest.

        The values lie inside the call's arguments, as when it was first made; a flow rule may
        refuse one the first call left stale.
        """
        policed = self.policed(state, contract, bindings)
        if policed is None or not self.flowing(state, contract, bindings):
            return None
        result = f"c{state.fresh}"
        stop = self.stopped(self.either(state, policed), bindings, depth - 1)
        if stop is None:
            return None
        after = self.after(state, contract, bindings, result, policed)
        rest = self.solve(after, depth - 1, weak=True)
        if rest is None:
            return None
        return Block((Call(contract.name, bindings, result, on_error=stop), *rest.calls), rest.end)

    def stopping(self, state: _State, ref: Ref, depth: int, beside: _Beside | None = None) -> Block:
        """Return what a weak program does where it would stop on ``ref``.

        Where the task accepts a goal after this search's, a program toward it from here takes
        the stop's place, a strong one first; otherwise the path stops, naming its cells. Any set
        of states is a goal (Cimatti et al. 2003, Def. 2.9), so a program each path of which
        returns in one of the task's goals is a strong solution for their union (Cimatti et al.
        2003, Def. 2.10), as one table is strong for one goal and weak for a part of it (Cimatti
        et al. 2003, Ex. 2.12).
        """
        filled = self.filled(state, depth, beside)
        if filled is not None:
            return filled
        stop = Stop(ref)
        self.stops[id(stop)] = state.cells(ref)
        return Block((), stop)

    def filled(self, state: _State, depth: int, beside: _Beside | None = None) -> Block | None:
        """Return a program from ``state`` toward a goal the task accepts after this search's."""
        return None if self.fallback is None else self.fallback.toward(state, depth, beside)

    def toward(self, state: _State, depth: int, beside: _Beside | None = None) -> Block | None:
        """Return a program from ``state`` toward this search's goal: strong, else weak.

        A weak one past a test of a key the path has not tested, ``beside``, comes last. Where
        there is none, the one returned is toward the goal after it.
        """
        passes = self.passes()
        for asks in (0, *passes):
            self.asks, self.final = asks, asks == passes[-1]
            found = self.solve(state, depth, weak=asks > 0)
            if found is not None:
                return found
        found = None if beside is None else beside(self)
        if found is not None:
            return found
        return None if self.fallback is None else self.fallback.toward(state, depth, beside)

    def passes(self) -> Sequence[int]:
        """Return which keys each weak search tests (`asks`), in turn.

        Each test parts the outcomes that came to it, and a search returns the first program it
        finds, so one under two tests of a result would stand before one that calls on and stops on
        fewer: it is searched for where there is no other, as is one reading a field a test opens
        into an argument, or one past a test of its members.
        """
        taken = frozenset[int]().union(
            *(
                self.taken(contract, slot)
                for contract in self.contracts.values()
                for slot in contract.arguments
            )
        )
        further = any(
            test.after or cells & taken or self.narrows(contract, slot, cells)
            for contract in self.contracts.values()
            for test in self.openings(contract)
            for slot, cells in test.fields
        )
        return (_ONE, _EVERY) if further else (_ONE,)

    def guarded(
        self,
        state: _State,
        contract: Contract,
        name: str,
        ref: Ref,
        depth: int,
        *,
        weak: bool,
    ) -> Block | None:
        arg = self.cells_of(_argument_name(contract.argument(name)))
        cells = state.cells(ref)
        inside, outside = state.narrowed(ref, cells & arg), state.narrowed(ref, cells - arg)
        if self.cut and contract.name not in self.reaching(inside, depth - 1):
            return None
        # The narrowed value now fills `name`; another argument still overlapping is guarded
        # in turn, inside this branch. A tool no value is a result of is not called there.
        if contract.empty():
            then = self.solve(inside, depth - 1, weak=weak)
        else:
            then = self.call(inside, contract, depth - 1, weak=weak)
        if then is None:
            return None
        otherwise = self.solve(outside, depth - 1, weak=weak)
        if otherwise is None and weak and self.settled(outside):
            otherwise = self.stopping(outside, ref, depth - 1)
        if otherwise is None:
            return None
        return Block((), Branch(ref, contract.name, name, then, otherwise))

    def splits(self, state: _State) -> Iterator[tuple[Contract, str, Ref]]:
        """Yield each test of a value for an argument, the first of those leaving the same cells."""
        seen: set[tuple[Ref, frozenset[int]]] = set()
        for contract in self.contracts.values():
            for slot in contract.arguments:
                if (contract.name, slot.path[0]) in self.fixed:
                    continue
                for ref, cells in self.held(state):
                    inside = cells & self.taken(contract, slot)
                    if inside and inside != cells and (ref, inside) not in seen:
                        seen.add((ref, inside))
                        yield contract, slot.path[0], ref

    def opened(
        self, state: _State, contract: Contract, name: str, ref: Ref, depth: int
    ) -> Block | None:
        """Return a weak program opening with a test of a value for an argument, or None.

        An observation splits the belief, and a program goes on from each side for itself (Bertoli
        et al. 2006, Def. 3.6): where `guarded` calls the argument's tool on the side the test
        holds on, each side here calls what reaches the goal from it, and one stops where nothing
        does. No path returns a value the state holds: none is in the goal, so one returned would
        be tested into it (`observed`). A test and the call past it take a step each.
        """
        if depth < _GUARD:
            return None
        arg, cells = self.taken(contract, contract.argument(name)), state.cells(ref)
        sides = [state.narrowed(ref, cells & arg), state.narrowed(ref, cells - arg)]
        found = [(side, self.solve(side, depth - 1, weak=True)) for side in sides]
        if not any(block for _, block in found):
            return None
        then, otherwise = (
            self.stopping(side, ref, depth - 1) if block is None and self.settled(side) else block
            for side, block in found
        )
        if then is None or otherwise is None:
            return None
        program = Block((), Branch(ref, contract.name, name, then, otherwise))
        given = {held.variable for held, _ in self.held(state)}
        return program if given.isdisjoint(_returned(program)) else None

    def record(
        self, state: _State, contract: Contract, bindings: tuple[tuple[str, Ref], ...]
    ) -> bool:
        if contract.plain:
            return True
        record = record_of({name: self.bound(state, ref) for name, ref in bindings}, closed=True)
        return record.relation_to(contract.accepts) == "subset"

    def argued(
        self, state: _State, bindings: tuple[tuple[str, Ref], ...]
    ) -> Callable[[], Validator[Any]]:
        """Return the record of a call's arguments, built at its first asking.

        A step an instance took before on the same call is kept (`policed`), so most calls ask
        no step of the record, and it is built for the first that does.
        """
        built: list[Validator[Any]] = []

        def record() -> Validator[Any]:
            if not built:
                values = {name: self.bound(state, ref) for name, ref in bindings}
                built.append(record_of(values, closed=True))
            return built[0]

        return record

    def policed(
        self,
        state: _State,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
        result: Validator[Any] | None = None,
    ) -> _Policed | None:
        """Return each policy's states and instances after the call, or None if one may turn bad.

        A policy with ``per`` steps its instances as the walk does, each by the references
        holding its value (`valgebra_planning._instances`): two references hold one value only
        where their cells meet, the cells partitioning every value.
        """
        if not self.policies:
            return state.policed, state.instances
        # A result set narrows a step to one side of a split, and is no key of the cache.
        call = result is None and (
            contract.name,
            tuple(
                [
                    (name, ref if ref in self.literals else state.cells(ref))
                    for name, ref in bindings
                ]
            ),
        )
        # The steps read the state through the policies' states and instances, the call and the
        # cells of each key an instance is told apart by, so a step asked again is read back.
        kept = call and (state.policed, state.instances, call, bindings, self.keyed(state))
        if kept and kept in self.steps:
            return self.steps[kept]
        argued = self.argued(state, bindings)
        apart = _apart(state)
        given = dict(bindings)
        after, moved = [], []
        for at, (policy, held) in enumerate(zip(self.policies, state.policed, strict=True)):
            ones = state.instances[at] if state.instances else None
            if ones is None:
                after.append(policy.step(held, contract.name, argued(), contract.hints, result))
                moved.append(None)
                continue

            def step(
                states: frozenset[str], policy: Policy = policy, at: int = at
            ) -> frozenset[str]:
                cached = (at, call, states, True) if call else None
                found = self.instance_steps.get(cached) if cached else None
                if found is None:
                    found = policy.step(
                        states, contract.name, argued(), contract.hints, result, instance=True
                    )
                    if cached:
                        self.instance_steps[cached] = found
                return found

            def loose(states: frozenset[str], policy: Policy = policy) -> frozenset[str]:
                return policy.step(states, contract.name, argued(), contract.hints, result)

            key = given.get(policy.per, instances.NO_VALUE)
            ones = instances.stepped(ones, key, step, loose, apart)
            after.append(ones.every())
            moved.append(ones)
        found = (
            None
            if any(
                policy.reach(held) != "never"
                for policy, held in zip(self.policies, after, strict=True)
            )
            else (tuple(after), tuple(moved) if state.instances else ())
        )
        if kept:
            # Most steps stored equal one stored before, and each is kept for the rest of the
            # search: one copy of each, and of each call, binding and key cells it is stored
            # under, keeps no more for the collector to walk than the steps that differ.
            shared = self.shared.setdefault
            found = shared(found, found)
            keyed = kept[4]
            self.steps[
                state.policed,
                state.instances,
                shared(call, call),
                shared(bindings, bindings),
                shared(keyed, keyed),
            ] = found
        return found

    def ref(self, variable: str, path: tuple[str, ...]) -> Ref:
        """Return the reference to ``path`` below ``variable``, made once a search.

        A search names a call's result by its place on a path, so it reads the same field of the
        same name again in each state it reaches, and a reference made once keeps its hash.
        """
        found = self.refs_made.get((variable, path))
        if found is None:
            found = self.refs_made[variable, path] = Ref(variable, path)
        return found

    def keyed(self, state: _State) -> frozenset[Any]:
        """Return `_keyed` of ``state``, kept for the last state asked.

        A search asks it of each binding of a call from one state in turn.
        """
        if state is not self.last_keyed[0]:
            self.last_keyed = (state, _keyed(state))
        return self.last_keyed[1]

    def either(
        self,
        state: _State,
        policed: tuple[tuple[frozenset[str], ...], tuple[Instances | None, ...]],
    ) -> _State:
        """Return the state a call's error leaves: before the call or after it, either."""
        states, ones = policed
        either = tuple(a | b for a, b in zip(state.policed, states, strict=True))
        if not state.instances:
            return state._replace(policed=either)
        apart = _apart(state)
        joined = tuple(
            instances.joined(a, b, apart) for a, b in zip(state.instances, ones, strict=True)
        )
        return state._replace(policed=either, instances=joined)

    def after(
        self,
        state: _State,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
        result: str,
        policed: tuple[tuple[frozenset[str], ...], tuple[Instances | None, ...]] | None = None,
    ) -> _State:
        """Return the state a call returning leaves, its policies stepped to ``policed``.

        It is built whole: a search builds one for each call it tries.
        """
        states, ones = (state.policed, state.instances) if policed is None else policed
        # A tool's fields and their cells are the same each call, and so is the name the call's
        # result takes at one place on a path: each reference is made once a search.
        results = self.results.get((contract.name, result))
        if results is None:
            results = self.results[contract.name, result] = tuple(
                (Ref(result, path), cells) for path, cells in self.given(contract)
            )
        made = state.made | {(contract.name, bindings)}
        stale = state.stale
        if "readOnlyHint" not in contract.hints:
            # A call that may act may change what every value held so far read, so a read-only
            # call made before it reads something new when made again (Mansoor et al. 2026, §4.1).
            stale |= {ref.variable for ref, _ in self.held(state)}
            made = frozenset(
                (tool, given)
                for tool, given in made
                if "readOnlyHint" not in self.contracts[tool].hints
            )
        sources = state.sources
        if state.reading:
            inputs = frozenset[str]().union(*(state.lineage(ref.variable) for _, ref in bindings))
            sources = (*sources, (result, inputs))
        return _State(
            state.refs + results,
            made,
            state.fresh + 1,
            states,
            (*state.origins, (result, contract.name)),
            state.tested,
            stale,
            (*state.given, (result, bindings)),
            state.failed,
            self.withdrawn(state, contract),
            state.reading,
            state.read | ({ref.variable for _, ref in bindings} & state.reading),
            ones,
            sources,
        )

    def agree(self, state: _State, ref: Ref, slot: Slot) -> bool:
        """Return whether the mined types let ``ref`` fill ``slot``; always, with none mined."""
        if self.types is None:
            return True
        return self.types.agree(_source(state, ref), ("argument", slot.tool, slot.path))

    @staticmethod
    def current(
        state: _State,
        flow: Flow,
        bindings: tuple[tuple[str, Ref], ...],
        ref: Ref,
        origin: str | None,
    ) -> bool:
        """Return whether a source's value was returned when a rule reading that requires.

        With ``fresh``, after the last call on the path that may act, or that the rule names
        where it names the calls that withdraw it; with ``key``, by a call
        that took at the key the reference this call takes there. A value from elsewhere is the
        rest of the rule's.
        """
        if not (flow.fresh or flow.key) or origin not in flow.sources:
            return True
        stale = dict(state.withdrawn).get(flow.name, ()) if flow.withdrawn_by else state.stale
        if flow.fresh and ref.variable in stale:
            return False
        source = dict(dict(state.given).get(ref.variable, ())).get(flow.key)
        return not flow.key or (source is not None and source == dict(bindings).get(flow.key))

    def flowing(
        self, state: _State, contract: Contract, bindings: tuple[tuple[str, Ref], ...]
    ) -> bool:
        """Return whether every flow rule lets this call's arguments reach it."""
        for flow in self.flows:
            if flow.tool != contract.name:
                continue
            if flow.implicit and any(map(flow.holds, state.tested)):
                return False
            for name, ref in bindings:
                if name != flow.argument:
                    continue
                # A constant the task fixes comes from no tool and no input, whatever a source is
                # named: its reference, `constant:N`, is no origin.
                origin = None if ref in self.literals else state.origin(ref)
                if not flow.holds(origin) and self.current(state, flow, bindings, ref, origin):
                    continue
                if flow.endorsed is None:
                    return False
                if self.bound(state, ref).relation_to(flow.endorsed) != "subset":
                    return False
        return True


@lru_cache(maxsize=_MEETING)
def _meets(one: Validator[Any], other: Validator[Any]) -> bool:
    """Return whether two sets may share a value: not proven disjoint.

    It is asked of the sets a library's slots hold and a task's, by every plan over the library,
    so an answer is kept apart from those `meet` keeps of the sets a program's tests leave.
    """
    return not apart(one, other)


def _unreturned(verification: Verification) -> str:
    """Return what the reason says of a program no return of which valgebra proves reached.

    Its first return valgebra proves no value reaches is named, else its first it proves
    neither of, with the references a test on the way narrowed.
    """
    notes = [
        *((note, "valgebra proves no value meets") for note in verification.unreached),
        *(
            (note, "valgebra proves neither some value meets nor none does")
            for note in verification.unproven
        ),
    ]
    note, proves = notes[0]
    return (
        f"; one it writes returns {note.returned} past the tests of "
        f"{', '.join(note.tested)}, which {proves}"
    )


def _reason(
    cut: int,
    depth: int,
    contracts: Mapping[str, Contract],
    task: Task,
    mattering: frozenset[str],
    listed: Mapping[str, Contract],
    *,
    weak: bool,
    never: bool,
    policies: Sequence[Policy],
    unreturned: Verification | None = None,
) -> str:
    """Return why a search found no program: the bound, and what keeps the goal out of reach.

    It claims no program only of those the search writes, and no strong one where ``weak`` is
    not asked: a planner may say no weak solution exists where its search is complete (Cimatti
    et al. 2003, Thm. 3.8), and this one writes no loop, no constant the task does not fix and
    no read past the levels it reads, so a program the critic proves may lie outside it.

    Beside the bound, it names each required argument of a tool of ``listed`` the goal needs
    (`_needed`), callable or not, that only a tested input fills, then those of a tool only a
    policy names, and each result field that meets the goal and lies outside it and lists no
    members, which the search tests into the goal on none (`_Search.observed`). A field that
    meets the goal past the levels of a result the search reads, or in a value that may be no
    object, is one a program may read and the search does not (`_beyond`): a program reaching the
    goal through it exists past what the search writes, so the reason names it and says so.

    Where the weak search wrote a program no return of which valgebra proves reached
    (``unreturned``), it claims none of those it writes returns on an execution valgebra
    proves, and names one's return and whether valgebra proves no value meets the tests on the
    way to it or leaves that open. A tool whose result feeds the goal and valgebra proves
    empty is named last (`Contract.empty`).

    Where the count of steps to a return is none from the start on every pass (``never``,
    `_never`), no path the search writes returns at any bound, so the reason says no deeper
    search finds one whether the bound cut a path or not, and reads no binding.
    """
    none = f"no {'' if weak else 'strong '}program the search writes"
    if unreturned is not None:
        none += " returns on an execution valgebra proves"
    if never:
        reason = f"{none}: no path it writes returns at any bound, so no deeper search finds one"
    elif cut:
        reason = (
            f"{none} within the bound of {depth} calls and tests, which cut paths short of the "
            "goal: whether a deeper search finds one is not known"
        )
    else:
        reason = (
            f"{none}: no path reached the bound of {depth}, so no deeper search finds one from "
            f"the first {MAX_BINDINGS} bindings of each call the search tries"
        )
    if unreturned is not None:
        reason += _unreturned(unreturned)
    needed = _needed(listed, task)
    sourceless = _sourceless(listed, task, needed)
    if tested := [name for name, met in sourceless if met]:
        reason += (
            f"; no tool's result guarantees a value for {', '.join(tested)}, which a task "
            "input fills only under a test"
        )
    if unmet := [name for name, met in sourceless if not met]:
        opening = "nor for" if tested else "no tool's result guarantees a value for"
        reason += f"; {opening} {', '.join(unmet)}, which no value the task holds meets"
    beside = [
        name for name, _ in _sourceless(listed, task, frozenset(contracts) - mattering - needed)
    ]
    if beside:
        opening = "nor for" if sourceless else "no tool's result guarantees a value for"
        reason += (
            f"; {opening} {', '.join(beside)}, of tools only a policy names, whose results "
            "lead to no goal"
        )
    return reason + _past_the_search(contracts, task, mattering, listed, policies)


def _never(searches: Sequence[_Search], start: _State) -> bool:
    """Return whether no path any pass of any search writes from ``start`` returns, at any bound.

    The loose count of each pass is admissible, as the bound's is (`Distances`): a count of none
    holds only where no path of any length reaches a return (Canonaco et al. 2026, §5.4), so no
    program the search writes exists at any bound, cut or not. It reads the count every path is
    held to, past a test's other side too, on each weak pass of the search toward each goal the
    task accepts, a later goal's among them, and no binding: the strong pass opens no field a
    weak one does not, so its count is no lower.
    """
    for one in searches:
        for asks in one.passes():
            one.asks = asks
            left = one.left(loose=True)
            if left.least(left.held(one.fed(start), start.policed)) != NEVER:
                return False
    return True


def _past_the_search(
    contracts: Mapping[str, Contract],
    task: Task,
    mattering: frozenset[str],
    listed: Mapping[str, Contract],
    policies: Sequence[Policy],
) -> str:
    """Return the clauses of a reason naming what meets the goal and the search does not read.

    They are the fields `_reason` names past the search's tests and levels, then those in an
    item of an array (`_in_items`), the guards a policy allows a tool the goal needs past and
    the search does not test (`_untested_guards`), and the optional arguments only an input the
    task does not read fills (`_unread_inputs`): each a form a program written elsewhere may take
    and the search does not write, true of the library at every bound. Last, each tool whose
    result feeds the goal and valgebra proves empty (`Contract.empty`).
    """
    beyond, untold = _beyond(listed, task)
    found: list[str] = []
    if near := _near_the_goal(contracts, task, mattering):
        meets = near[0] if len(near) == 1 else f"each of {', '.join(near)}"
        found.append(
            f"; {meets} meets the goal and lies outside it, and lists no members a test into "
            "the goal could name"
        )
    if beyond:
        meets = beyond[0] if len(beyond) == 1 else f"each of {', '.join(beyond)}"
        found.append(
            f"; {meets} meets the goal and lies past the {RESULT_DEPTH} levels of a result the "
            "search reads, where a program written elsewhere may read it"
        )
    if untold:
        meets = untold[0] if len(untold) == 1 else f"each of {', '.join(untold)}"
        found.append(
            f"; {meets} meets the goal where present, in a value that may be no object: a key is "
            "tested of an object alone, and the search writes no test that tells one apart"
        )
    if items := _in_items(listed, task):
        meets = items[0] if len(items) == 1 else f"each of {', '.join(items)}"
        found.append(
            f"; {meets} meets the goal in an item of an array, and the search writes no loop, "
            "where a program written elsewhere may read it"
        )
    needed = _needed(listed, task)
    found += _untested_guards(listed, needed, policies)
    found += _unread_inputs(listed, task, needed)
    if empty := sorted(name for name in _feeding(listed, [task.goal]) if listed[name].empty()):
        found.append(
            f"; valgebra proves no value is a result of {', '.join(empty)}, which no program calls"
        )
    return "".join(found)


def _beyond(listed: Mapping[str, Contract], task: Task) -> tuple[list[str], list[str]]:
    """Return each field of a callable tool's result that meets the goal and no search reads.

    First those past `RESULT_DEPTH`, below a field a result guarantees or a test of a key opens,
    then those a value that may be no object declares, which no key is tested of
    (`valgebra_planning.contracts.is_record`) and no test of its members tells from one.
    """
    found: dict[str, list[tuple[str, bool]]] = {}
    for name, contract in listed.items():
        guaranteed = {slot.path for slot in contract.results}
        openings = contract.optional()
        opened = [slot for opening in openings for slot in opening.opened]
        told = {opening.path for opening in openings if opening.members}
        fields = [
            (place(field.tool, field.path), deep)
            for slot in (*contract.results, *opened)
            if (deep := len(slot.path) == RESULT_DEPTH)
            or not (is_record(slot) or slot.path in told)
            for key in slot.declared()
            if (*slot.path, key) not in guaranteed
            and (field := declared_slot(slot, key)) is not None
            and _meets(field.values, task.goal)
        ]
        if fields:
            found[name] = fields
    callable_ = _callable(listed, task, frozenset(found))
    named = sorted(one for name, fields in found.items() if name in callable_ for one in fields)
    return [name for name, deep in named if deep], [name for name, deep in named if not deep]


def _in_items(listed: Mapping[str, Contract], task: Task) -> list[str]:
    """Return each place in an item of an array a callable tool's result holds that meets the goal.

    The search writes no loop, so a program returning a value an item holds, as `for item in
    c1.items: return item.label`, is one written elsewhere. The places are the item and the fields
    it guarantees (`item_slots`) and those its record declares, of an array a result guarantees or
    a test of a key opens, each written as a note writes it, the array's place, ``[]`` for its
    item and the steps below (`valgebra_planning.meaning`).
    """
    found: dict[str, set[str]] = {}
    for name, contract in listed.items():
        opened = (slot for opening in contract.optional() for slot in opening.opened)
        places: set[str] = set()
        for array in (*contract.results, *opened):
            items = item_slots(array)
            declared = (
                field
                for item in items
                for key in item.declared()
                if (field := declared_slot(item, key)) is not None
            )
            places.update(
                place(name, array.path)
                + "[]"
                + "".join(map(member, slot.path[len(array.path) + 1 :]))
                for slot in (*items, *declared)
                if _meets(slot.values, task.goal)
            )
        if places:
            found[name] = places
    callable_ = _callable(listed, task, frozenset(found))
    return sorted(one for name, places in found.items() if name in callable_ for one in places)


def _untested_guards(
    listed: Mapping[str, Contract], needed: frozenset[str], policies: Sequence[Policy]
) -> list[str]:
    """Return a clause for each guard on a result past which a policy allows a tool the goal needs.

    A guard on a result the search writes a test of lists members, a `const` or an `enum` a
    property at a time (`valgebra_planning.policy.listings`); any other it takes possibly at
    most, so a call the policy refuses before the guard and allows past it is one the search
    makes on no path, and a program testing the guard, as `if "approved" in c1:`, is written
    elsewhere. A guard is named where its transition starts in a state the policy may reach and
    leads to one it does not refuse in.
    """
    found: list[str] = []
    for policy in policies:
        reached = {policy.initial}
        pending = [policy.initial]
        while pending:
            state = pending.pop()
            for transition in policy.transitions:
                if transition.source == state and transition.target not in reached:
                    reached.add(transition.target)
                    pending.append(transition.target)
        untested = (
            transition
            for transition in policy.transitions
            if transition.result is not None
            and transition.tool
            and transition.source in reached
            and transition.target not in policy.bad
            and _guard_tests(transition) is None
        )
        for transition in untested:
            allowed = [
                name
                for name in sorted(needed)
                if _refused(policy, transition.source, listed[name])
                and not _refused(policy, transition.target, listed[name])
            ]
            if allowed:
                found.append(
                    f"; policy {policy.name} refuses {', '.join(allowed)} in "
                    f"{transition.source} and allows {'it' if len(allowed) == 1 else 'them'} "
                    f"past a guard on a result of {transition.tool} that lists no members, which "
                    "the search takes possibly at most, where a program written elsewhere may "
                    "test it"
                )
    return found


def _refused(policy: Policy, state: str, contract: Contract) -> bool:
    """Return whether a call of the tool in ``state`` may take ``policy`` to a bad state."""
    stepped = policy.step(frozenset({state}), contract.name, contract.accepts, contract.hints)
    return bool(stepped & policy.bad)


def _unread_inputs(listed: Mapping[str, Contract], task: Task, needed: frozenset[str]) -> list[str]:
    """Return a clause for each tool the goal needs that only an input the task does not read fills.

    The search writes an optional argument where the task fixes it or an input the task reads
    fills it, and a tool valgebra proves to take no record of its required arguments alone is
    called on no path without one. An input the task holds and does not read that lies inside
    such an argument is named, as the program written elsewhere may pass it.
    """
    found: list[str] = []
    for name in sorted(one for one in needed if _takes_no_bare_call(listed[one])):
        for argument in listed[name].arguments:
            filling = [
                variable
                for variable, slots in sorted(task.held.items())
                if any(one.values.relation_to(argument.values) == "subset" for one in slots)
            ]
            if not argument.required and filling and not set(filling) & task.reads:
                fill = "fills" if len(filling) == 1 else "fill"
                found.append(
                    f"; {name} takes no call without an optional argument, and only "
                    f"{', '.join(filling)}, which the task does not read, {fill} "
                    f"{place(name, argument.path)}: the search writes an optional argument from "
                    "an input the task reads alone"
                )
    return found


def _takes_no_bare_call(contract: Contract) -> bool:
    """Return whether valgebra proves a tool takes no record of its required arguments alone."""
    required = {one.path[0]: one.values for one in contract.arguments if one.required}
    return not contract.plain and apart(record_of(required, closed=True), contract.accepts)


def _needed(contracts: Mapping[str, Contract], task: Task) -> frozenset[str]:
    """Return the tools the goal needs: those whose results meet it, and those feeding them.

    A tool feeds one the goal needs where its result meets a required argument of it that no
    task input fills whole; an argument an input fills needs no tool, so a tool whose result
    could fill it keeps no goal out, as a walk's status could fill a say's text.
    """
    held = [slot.values for slots in task.held.values() for slot in slots]
    pending = [
        name
        for name, contract in contracts.items()
        if any(_meets(slot.values, task.goal) for slot in contract.results)
    ]
    needed: set[str] = set()
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        needed.add(name)
        for argument in contracts[name].arguments:
            if not argument.required or any(
                value.relation_to(argument.values) == "subset" for value in held
            ):
                continue
            pending += [
                other
                for other, contract in contracts.items()
                if any(_meets(slot.values, argument.values) for slot in contract.results)
            ]
    return frozenset(needed)


def _near_the_goal(
    contracts: Mapping[str, Contract], task: Task, mattering: frozenset[str]
) -> list[str]:
    """Return each result field listing no members that meets the goal and lies outside it."""
    return sorted(
        place(slot.tool, slot.path)
        for name, contract in contracts.items()
        if name in mattering
        for slot in contract.results
        if slot.path
        and _meets(slot.values, task.goal)
        and slot.values.relation_to(task.goal) != "subset"
        and _telling(slot, task.goal) is None
    )


def _literal(block: Block, literals: Mapping[Ref, Any]) -> Block:
    """Return ``block`` with each reference a constant is held under written as its literal."""
    if not literals:
        return block
    calls = tuple(
        Call(
            call.tool,
            tuple(
                (name, Const.of(literals[ref]) if isinstance(ref, Ref) and ref in literals else ref)
                for name, ref in call.bindings
            ),
            call.result,
            call.retry,
            None if call.on_error is None else _literal(call.on_error, literals),
        )
        for call in block.calls
    )
    end = block.end
    if isinstance(end, Branch):
        end = sided(end, _literal(end.then, literals), _literal(end.otherwise, literals))
    elif isinstance(end, For):
        end = For(end.ref, end.item, _literal(end.body, literals), _literal(end.after, literals))
    return Block(calls, end)


def _sourceless(
    contracts: Mapping[str, Contract], task: Task, among: frozenset[str]
) -> list[tuple[str, bool]]:
    """Return each required argument of a tool of ``among`` only a tested task input may reach.

    The search fills an argument from a value the program holds, never a constant (`call`). An
    argument no result a tool guarantees meets, and no value held fills whole, is filled only by
    testing a task input into it: a free-text name tested into `left|right`, which names a
    constant the task does not give. Each is returned with whether a value the task holds meets
    it, so a test can narrow one into it; where none does, nothing the task holds fills it. A
    field a result declares and does not guarantee is a value a program holds under a test of
    its key (`_Search.shown`).
    """
    held = [slot.values for slots in task.held.values() for slot in slots]
    results = [
        slot.values
        for contract in contracts.values()
        for slot in (*contract.results, *_opening(contract))
    ]
    fixed = {(tool, (argument,)) for tool, argument, _ in task.constants}
    return sorted(
        (place(slot.tool, slot.path), any(_meets(value, slot.values) for value in held))
        for name, contract in contracts.items()
        if name in among
        for slot in contract.arguments
        if slot.required
        and (slot.tool, slot.path) not in fixed
        and not any(_meets(value, slot.values) for value in results)
        and not any(value.relation_to(slot.values) == "subset" for value in held)
    )


def _reachable(
    contracts: Mapping[str, Contract], task: Task, kept: frozenset[str]
) -> tuple[dict[str, Contract], frozenset[str]]:
    """Return the tools a program for ``task`` may call to some end and those in ``kept``.

    The first are named beside them. A tool is called to some end where it can be called and
    feeds the goal through tools that can be (`_callable`, `_feeding`). One failing either is
    never part of a program, so its slots are never cut into cells: the graph-reachability
    pruning of component synthesis, which SyPet takes backward from the goal alone (Feng et al.
    2017, §6.3), with valgebra deciding each overlap.
    """
    callable_ = _callable(contracts, task, _feeding(contracts, [task.goal]) | kept)
    held = {name: contract for name, contract in contracts.items() if name in callable_}
    mattering = _feeding(held, [task.goal])
    return {
        name: contract for name, contract in held.items() if name in mattering or name in kept
    }, mattering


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


def _keyed(state: _State) -> frozenset[Any]:
    """Return the cells of each key a policy's instances are told apart by."""
    keys = [key for ones in state.instances if ones is not None for key in ones.resolved]
    if not keys:
        return frozenset()
    held = dict(state.refs)
    return frozenset((key, held.get(key)) for key in keys)


def _apart(state: _State) -> instances.Apart:
    """Return whether two references a state holds hold two values: their cells meet in none.

    What the state holds is read at the first asking, since most steps tell no key apart.
    """
    held: dict[Ref, frozenset[int]] = {}

    def apart(one: Hashable, other: Hashable) -> bool:
        if not held:
            held.update(state.refs)
        mine, theirs = held.get(cast("Ref", one)), held.get(cast("Ref", other))
        return mine is not None and theirs is not None and not mine & theirs

    return apart


def _result_key(origin: str, ref: Ref) -> SlotKey:
    """Return the slot a reference reads, as the miner names it."""
    return ("result", origin, ref.path)


def _input_key(ref: Ref) -> SlotKey:
    """Return the slot a reference to a task input reads, as the miner names it."""
    return ("input", ref.variable, ref.path)


def _united(search: _Search, goals: Iterable[frozenset[int]], task: Task) -> _Search:
    """Return a search toward the union of a task's goals, sharing what no goal moves.

    Any set of states is a goal (Cimatti et al. 2003, Def. 2.9). The cells, the fields and the
    policies' steps either search reads are the other's too, so each is read once; a failure, the
    steps left to a return, and a test of a field or a key into the goal, are the goal's own.
    """
    return replace(
        search,
        goal=frozenset[int]().union(*goals),
        goal_values=task.goal,
        failed={},
        insides={},
        tellings={},
        distances={},
    )


def _strongly(search: _Search, start: _State, bounds: range) -> tuple[Block, int] | None:
    """Return a strong program toward the search's goal, and the first of ``bounds`` it is in."""
    for bound in bounds:
        search.cut = 0
        found = search.solve(start, bound, weak=False)
        if found is not None:
            return found, bound
    return None


def _sought(
    searches: list[_Search],
    start: _State,
    task: Task,
    bounds: range,
    *,
    weak: bool,
    tidied: Callable[[Block], Block],
    planned: Callable[..., Plan],
    checked: Callable[[Block], Verification],
) -> Plan | None:
    """Return the plan the searches toward a task's goals find, or None, the first's `cut` set.

    A strong program toward the first goal comes first, then one toward it whose stops are each
    filled toward the next. Both are strong for the union of the goals (Cimatti et al. 2003, Def.
    2.9), so where a strong program alone is asked for, the union is searched first. Where it has
    none there is none, and neither is in a bound below the one its own is in. Its own is returned
    where both leave a stop, as a strategy wins the goal it can be sure of before it keeps a better
    one open (De Giacomo et al. 2025, Def. 4). A block verifying an effect before a retry, which a
    weak search alone writes (`_Search.checked`), is no exception: an error leaves each policy in
    the states it was in among others, so what fills the stop after the second error is a program
    after the first.

    Of the strong programs within the bound one is found in, one for each tool the start may call
    first (`_ties`), the one returned makes the fewest calls that may act on its worst path
    (`_Search.acting`).
    """

    def strong(one: _Search, found: tuple[Block, int]) -> Plan:
        program, bound = found
        spent = sum(each.expanded for each in searches)
        tied = _ties(one, start, bound, program)
        # The search's own comes first among them, so the names' order decides between two that act
        # as much.
        program = min(tied.values(), key=one.acting, default=program)
        others = tuple(tool for tool, other in tied.items() if other is not program)
        plan = planned(one, tidied(program), strong=True)
        return replace(plan, expanded=spent, ties=others)

    search, sure = searches[0], None
    if task.preferred and not weak:
        union = _united(search, [one.goal for one in searches], task)
        searches.append(union)
        whole = _strongly(union, start, bounds)
        if whole is None:
            search.cut = union.cut
            return None
        sure = partial(strong, union, whole)
        bounds = bounds[whole[1] :]
    found = _strongly(search, start, bounds)
    if found is not None:
        return strong(search, found)
    if not (weak or task.preferred):
        return None
    program = _weakly(search, start, bounds[-1], tidied, checked)
    if program is not None:
        gaps = tuple(_uncovered(program, search))
        if weak or not gaps:
            return planned(search, program, strong=bool(task.preferred) and not gaps, gaps=gaps)
    return None if sure is None else sure()


def _weakly(
    search: _Search,
    start: _State,
    depth: int,
    tidied: Callable[[Block], Block],
    checked: Callable[[Block], Verification],
) -> Block | None:
    """Return the weak program toward the search's goal, each stop filled toward a later goal.

    One search at the full bound: a branch stops only where no continuation exists within the
    depth its path has left, not where a shallower bound ran out. Where it finds none, a
    program toward the next goal is the one returned. Each is kept only where valgebra proves
    some return reached (`_returning`).
    """
    search.failed.clear()
    search.cut = 0
    passes = search.passes()
    for asks in passes:
        search.asks, search.final = asks, asks == passes[-1]
        program = _ranked(search, start, depth, tidied, checked)
        if program is not None:
            return program
    found = None if search.fallback is None else search.fallback.toward(start, depth)
    if found is None:
        return None
    program = tidied(found)
    return program if _returning(search, program, checked) else None


def _returning(search: _Search, program: Block, checked: Callable[[Block], Verification]) -> bool:
    """Return whether valgebra proves some return of a program the weak search wrote reached.

    A weak program reaches the goal on some execution (Cimatti et al. 2003, Def. 2.10). The
    search finds one over the cells, which keep each part of a set valgebra does not prove
    empty, so they hold more values than any run, and a path through them to a return
    establishes no execution: such an abstraction proves what holds on every path and nothing
    of some path (Godefroid 2014, §7). The program counts only where its verification proves a
    value reaches a return (`Verification.returns`); the last left out is kept for the reason.
    """
    verification = checked(program)
    if verification.returns:
        return True
    search.unreturned = verification
    return False


def _source(state: _State, ref: Ref) -> SlotKey:
    """Return the slot a held value reads, as the miner names it: a result's, or an input's."""
    origins = dict(state.origins)
    return _result_key(origins[ref.variable], ref) if ref.variable in origins else _input_key(ref)


def _mined(types: Types, state: _State, ref: Ref) -> object:
    """Return what `_Search.agree` reads of a held value: its mined type, else its slot's kind.

    `valgebra_planning.mining.Types.agree` lets a value no observation typed fill an argument by
    whether it is a task input or a result, so that kind tells two untyped values apart.
    """
    source = _source(state, ref)
    return types.of.get(source, source[0])


def _timing(
    program: Block, policies: Sequence[Policy], checked: Callable[[Block], Verification]
) -> tuple[str, ...]:
    """Return when the run must reach each call, as the program's policy links name it."""
    if not any(policy.lapses for policy in policies):
        return ()
    links = checked(program).links
    found = (named for link in links for named in link.assumed if named.startswith("the run "))
    return tuple(dict.fromkeys(found))


def _assumed(
    block: Block,
    types: Types | None,
    contracts: Mapping[str, Contract],
    made: Mapping[str, str] | None = None,
) -> list[str]:
    """Return every binding and retry resting on an assumption, as `Plan.assumed` names them."""
    made = dict(made or {})
    found = []
    for call in block.calls:
        for name, ref in call.bindings:
            if isinstance(ref, Ref):
                found += _resting(ref, (call.tool, name), made.get(ref.variable), types, contracts)
        if call.retry:
            found += [f"retry {call.tool}: {a}" for a in retry_assumptions(contracts[call.tool])]
        if call.on_error is not None:
            found += _assumed(call.on_error, types, contracts, made)
        made[call.result] = call.tool
    end = block.end
    if isinstance(end, Branch):
        found += _assumed(end.then, types, contracts, made)
        found += _assumed(end.otherwise, types, contracts, made)
    return found


def _alike(
    block: Block,
    alike: Mapping[tuple[str, str], tuple[str, ...]],
    made: frozenset[str] = frozenset(),
) -> list[str]:
    """Return each input a call writes into one of several optional arguments its set fills alike.

    The planner writes such an input into the first the tool lists (`_Search.reading`), a choice
    no set makes, so the plan names it with the arguments it chose among.
    """
    found = []
    for call in block.calls:
        for name, ref in call.bindings:
            if not isinstance(ref, Ref) or ref.variable in made:
                continue
            choice = alike.get((call.tool, ref.variable))
            if choice is not None and choice[0] == name:
                found.append(
                    f"{ref} -> {place(call.tool, (name,))}, of {' and '.join(choice)}, sets alike"
                )
        if call.on_error is not None:
            found += _alike(call.on_error, alike, made | {call.result})
        made |= {call.result}
    end = block.end
    if isinstance(end, Branch):
        found += _alike(end.then, alike, made)
        found += _alike(end.otherwise, alike, made)
    return found


def _resting(
    ref: Ref,
    argument: tuple[str, str],
    source: str | None,
    types: Types | None,
    contracts: Mapping[str, Contract],
) -> list[str]:
    """Return what a binding of ``ref`` into ``argument``, a tool and its argument, rests on.

    It rests on a mined type or on an output seen.

    ``source`` is the tool whose result ``ref`` reads, None for a task input. Under mined types
    a slot no observation typed agrees with every argument (`valgebra_planning.mining.Types`),
    so a binding into or out of one rests on the absence of an observation, and is named so: a
    location no call shows keeps no type a merge could refute (Guo et al. 2022, §7.4).
    """
    key = _input_key(ref) if source is None else _result_key(source, ref)
    tool, name = argument
    into = place(tool, (name,))
    found = []
    if types is not None and types.typed(key, ("argument", tool, (name,))):
        found.append(f"{ref} -> {into}")
    elif types is not None:
        found.append(f"{ref} -> {into}, resting on no observation")
    if source is not None and contracts[source].inferred:
        found.append(f"{ref} -> {into}, from the output of {source} as observed")
    if source is not None and contracts[source].declared is not None:
        found.append(f"{ref} -> {into}, from the output of {source} read closed")
    return found


def _readable(values: Validator[Any], consumers: Sequence[Validator[Any]]) -> bool:
    """Return whether some argument or the goal may hold a value of ``values``."""
    return any(_meets(values, consumer) for consumer in consumers)


def predicates(
    contracts: Mapping[str, Contract],
    task: Task,
    policies: Sequence[Policy] = (),
    postconditions: Sequence[Postcondition] = (),
) -> list[Predicate]:
    """Return every argument and the goal, and each result or input some of them may read.

    Each set is named by its kind, then a slot's by its tool or input and each step of its path
    apart, so each place is read under a predicate of its own: one abstract variable stands for
    one concrete predicate (Graf and Saidi 1997, §2.2), and a text joining a tool and a path
    would spell the argument ``c`` of ``a.b`` and the argument ``b.c`` of ``a`` alike, reading
    the second under the first's set. A value no argument and no goal can hold is never passed
    on, so its cells cost the search and decide nothing; it is left out, with its reference. The
    sets are gathered in the order of their names, which fixes the cut: valgebra leaves some
    meets undecided, and which ones depends on the order the cut splits by and draws its members
    in, so a listing order of its own would make a library's count that order's. The members a
    policy's guard on a result lists cut the cells too, so the field it reads is held and a test
    can split on it, and so does the field a key test on an acted postcondition's read opens.
    """
    listings = [
        (("guard", tool, str(index)), values)
        for tool, held in sorted(_guards(policies).items())
        for index, (_, values) in enumerate(test for guard in held for test in guard.tests)
    ]
    arguments = [slot for contract in contracts.values() for slot in contract.arguments]
    consumers = [slot.values for slot in arguments] + [task.goal]
    consumers += [listed(list(values)) for _, values in listings]
    entries = [(_argument_name(slot), slot.values, slot.schema, slot.root) for slot in arguments]
    entries += [
        (_result_name(slot), slot.values, slot.schema, slot.root)
        for contract in contracts.values()
        for slot in (
            *contract.results,
            *_opened({contract.name: contract}, postconditions),
            *_opening(contract),
        )
        if _readable(slot.values, consumers)
    ]
    entries += [
        (_held_name(slot), slot.values, slot.schema, slot.root)
        for slots in task.held.values()
        for slot in slots
        if _readable(slot.values, consumers)
    ]
    entries.append((_GOAL, task.goal, task.goal_schema, task.goal_schema))
    entries += [
        ((*_GOAL, str(index)), values, schema, schema)
        for index, (values, schema) in enumerate(task.preferred)
    ]
    entries += [
        (name, listed(list(values)), {"enum": list(values)}, {"enum": list(values)})
        for name, values in listings
    ]
    return gather(sorted(entries, key=lambda entry: entry[0]))


def _refs(block: Block) -> set[Ref]:
    """Return every reference a block reads, in its calls, its ending and below."""
    read = {ref for call in block.calls for _, ref in call.bindings if isinstance(ref, Ref)}
    for call in block.calls:
        if call.on_error is not None:
            read |= _refs(call.on_error)
    end = block.end
    if not isinstance(end, Next):
        read.add(end.ref)
    if isinstance(end, Branch):
        read |= _refs(end.then) | _refs(end.otherwise)
    elif isinstance(end, For):
        read |= _refs(end.body) | _refs(end.after)
    return read


def _reads(block: Block) -> set[str]:
    """Return every variable a block reads, in its calls, its ending and below."""
    return {ref.variable for ref in _refs(block)}


def _pair_stops(first: Block, second: Block, stops: dict[int, frozenset[int]]) -> None:
    """Give each stop of ``first`` the uncovered cells of the stop beside it in ``second``."""
    for one, other in zip(first.calls, second.calls, strict=False):
        if one.on_error is not None and other.on_error is not None:
            _pair_stops(one.on_error, other.on_error, stops)
    if isinstance(first.end, Stop) and isinstance(second.end, Stop):
        held = stops.get(id(first.end), frozenset())
        stops[id(first.end)] = held | stops.get(id(second.end), frozenset())
    elif isinstance(first.end, Branch) and isinstance(second.end, Branch):
        _pair_stops(first.end.then, second.end.then, stops)
        _pair_stops(first.end.otherwise, second.end.otherwise, stops)


def _prune(block: Block, stops: dict[int, frozenset[int]], kept: frozenset[str]) -> Block:
    """Drop calls nothing reads, then collapse a branch whose two sides read the same.

    A call can act on the world, so one whose result no later step reads is not made. A
    branch whose sides are one program holds on the union of the two narrowed values, since
    each link held on each side; its test is dropped and its stops cover both sides.
    """
    end = block.end
    if isinstance(end, Branch):
        then, otherwise = _prune(end.then, stops, kept), _prune(end.otherwise, stops, kept)
        if render(then) == render(otherwise):
            _pair_stops(then, otherwise, stops)
            block = Block((*block.calls, *then.calls), then.end)
        else:
            block = Block(block.calls, sided(end, then, otherwise))
    calls = [
        call
        if call.on_error is None
        else Call(
            call.tool, call.bindings, call.result, call.retry, _prune(call.on_error, stops, kept)
        )
        for call in block.calls
    ]
    for at in range(len(calls) - 1, -1, -1):
        later = Block(tuple(calls[at + 1 :]), block.end)
        if calls[at].tool not in kept and calls[at].result not in _reads(later):
            del calls[at]
    return Block(tuple(calls), block.end)


#: What a verification says of a program (`_reading`): its links not proven, and where it stops.
_Read = tuple[Sequence[tuple[str, str]], Sequence[str]]
#: Where a call stands in a program: each step a block index, a branch side, an error block or a
#: loop's body or what follows it.
_Address = tuple[tuple[str, int], ...]


def _unread(block: Block, at: _Address = ()) -> list[_Address]:
    """Return where each call whose result nothing after it reads stands, below ``block``."""
    found: list[_Address] = []
    for index, call in enumerate(block.calls):
        if call.result not in _reads(Block(block.calls[index + 1 :], block.end)):
            found.append((*at, ("call", index)))
        if call.on_error is not None:
            found += _unread(call.on_error, (*at, ("error", index)))
    end = block.end
    if isinstance(end, Branch):
        found += _unread(end.then, (*at, ("then", 0))) + _unread(end.otherwise, (*at, ("else", 0)))
    elif isinstance(end, For):
        found += _unread(end.body, (*at, ("body", 0))) + _unread(end.after, (*at, ("after", 0)))
    return found


def _changed(block: Block, at: _Address, change: Callable[[Block, int], Block]) -> Block:
    """Return ``block`` with ``change`` applied to the block holding the call ``at`` names.

    ``change`` takes that block and the call's index in it; every other part is kept as it is.
    """
    (kind, index), *rest = at
    calls, end = list(block.calls), block.end
    if kind == "call":
        return change(block, index)
    if kind == "error" and (call := calls[index]).on_error is not None:
        kept = _changed(call.on_error, tuple(rest), change)
        calls[index] = Call(call.tool, call.bindings, call.result, call.retry, kept)
    elif isinstance(end, Branch):
        then = _changed(end.then, tuple(rest), change) if kind == "then" else end.then
        otherwise = (
            _changed(end.otherwise, tuple(rest), change) if kind == "else" else end.otherwise
        )
        end = sided(end, then, otherwise)
    elif isinstance(end, For):
        body = _changed(end.body, tuple(rest), change) if kind == "body" else end.body
        after = _changed(end.after, tuple(rest), change) if kind == "after" else end.after
        end = For(end.ref, end.item, body, after)
    return Block(tuple(calls), end)


def _without(block: Block, at: _Address) -> Block:
    """Return ``block`` with the call ``at`` names left out; every other part is kept as it is."""

    def left_out(holder: Block, index: int) -> Block:
        return Block(holder.calls[:index] + holder.calls[index + 1 :], holder.end)

    return _changed(block, at, left_out)


def _sinkable(block: Block, at: _Address = ()) -> list[tuple[_Address, str]]:
    """Return each call before a test that may move into one of its branches, and which.

    A call may move where neither the test nor a call after it reads its result, into the one
    branch reading it, or, where neither does, as a call a policy keeps, into either.
    """
    found: list[tuple[_Address, str]] = []
    end = block.end
    if isinstance(end, Branch):
        for index, call in enumerate(block.calls):
            if call.result == end.ref.variable or call.result in _reads(
                Block(block.calls[index + 1 :], Next())
            ):
                continue
            read = {
                side: call.result in _reads(branch)
                for side, branch in (("then", end.then), ("else", end.otherwise))
            }
            if all(read.values()):
                continue
            sides = [side for side, reads in read.items() if reads] or list(read)
            found += [((*at, ("call", index)), side) for side in sides]
    for index, call in enumerate(block.calls):
        if call.on_error is not None:
            found += _sinkable(call.on_error, (*at, ("error", index)))
    if isinstance(end, Branch):
        found += _sinkable(end.then, (*at, ("then", 0)))
        found += _sinkable(end.otherwise, (*at, ("else", 0)))
    elif isinstance(end, For):
        found += _sinkable(end.body, (*at, ("body", 0))) + _sinkable(end.after, (*at, ("after", 0)))
    return found


def _sunk(side: str) -> Callable[[Block, int], Block]:
    """Return the change moving a block's call into the ``side`` branch of its test."""

    def sink(holder: Block, index: int) -> Block:
        call, end = holder.calls[index], holder.end
        if not isinstance(end, Branch):
            return holder
        then, otherwise = end.then, end.otherwise
        if side == "then":
            then = Block((call, *then.calls), then.end)
        else:
            otherwise = Block((call, *otherwise.calls), otherwise.end)
        branch = sided(end, then, otherwise)
        return Block(holder.calls[:index] + holder.calls[index + 1 :], branch)

    return sink


def _test_first(program: Block, reading: Callable[[Block], object]) -> Block:
    """Move each call the next test does not read into the branch reading it, if nothing else moves.

    The search makes a call where it first may, so a call whose result one branch alone reads
    stands before the test, made on the path that never reads it: a confirmation asked before
    the distance test that decides whether the grasp it confirms is made at all. Observing first
    is the order to prefer, since an action can always be postponed to observing, while
    information may be lost after acting (Bertoli et al. 2006, §6.2). Moving a call may move an
    implicit flow, an obligation or an error block, so the program is verified again and the move
    kept only where every link and every stop read as before.
    """
    while True:
        for at, side in _sinkable(program):
            moved = _changed(program, at, _sunk(side))
            if reading(moved) == reading(program):
                program = moved
                break
        else:
            return program


def _untested(
    program: Block,
    reading: Callable[[Block], _Read],
    left: Callable[[Block], _Shares],
    fits: Callable[[Block], bool],
    *,
    preferring: bool,
) -> Block:
    """Leave out each test one side of which does for both.

    The search tests a result for a key, or a value for an argument, before a call it then finds no
    use for, and a side that reads nothing of the test answers for the other. The test goes where
    that side stands alone with each link not proven as it was, and stops on no larger a share of
    the outcomes (`_left`), so the program reaches the goal wherever it did. Most sides rest on
    their test, and the cells tell so (`_fits`) with no verification. An observation splits a
    belief, and a program good from the whole of it needs none (Bertoli et al. 2006, Def. 3.6).
    Where the task prefers one goal to another, ``preferring``, no side that returns goes: it may
    return in the one preferred.
    """
    while tests := _testing(program):
        share = left(program).left
        for at, then in itertools.product(tests, (True, False)):
            smaller = _changed(program, at, partial(_alone, then=then, preferring=preferring))
            if (
                smaller != program
                and left(smaller).left <= share
                and fits(smaller)
                and reading(smaller)[0] == reading(program)[0]
            ):
                program = smaller
                break
        else:
            break
    return program


def _testing(block: Block, at: _Address = ()) -> list[_Address]:
    """Return where each test below ``block`` stands, an outer one first."""
    found: list[_Address] = []
    for index, call in enumerate(block.calls):
        if call.on_error is not None:
            found += _testing(call.on_error, (*at, ("error", index)))
    end = block.end
    if isinstance(end, Branch):
        found.append((*at, ("call", 0)))
        found += _testing(end.then, (*at, ("then", 0)))
        found += _testing(end.otherwise, (*at, ("else", 0)))
    return found


def _alone(holder: Block, _: int, *, then: bool, preferring: bool) -> Block:
    """Return a block ending as one side of its test does, or the block where that side may not.

    It may not where it stops on the value tested, since the stop names what the test left of it,
    where it gives the value to the argument tested or reads the key tested, which the test proves,
    and where it calls more than the other side, which returns on less.
    """
    end = holder.end
    if not isinstance(end, Branch):
        return holder
    side, other = (end.then, end.otherwise) if then else (end.otherwise, end.then)
    if (
        any(isinstance(ending, Stop) and ending.ref == end.ref for ending in _endings(side))
        or (end.tool, end.argument) in _taking(side, end.ref)
        or (then and end.key and Ref(end.ref.variable, (*end.ref.path, end.key)) in _refs(side))
        or ((preferring or _called(side) > _called(other)) and any(_returned(other)))
    ):
        return holder
    return Block((*holder.calls, *side.calls), side.end)


def _endings(block: Block) -> Iterator[Return | Stop | For | Next]:
    """Yield how each path of ``block`` ends, its error blocks' paths first."""
    for call in block.calls:
        if call.on_error is not None:
            yield from _endings(call.on_error)
    if isinstance(block.end, Branch):
        yield from _endings(block.end.then)
        yield from _endings(block.end.otherwise)
    else:
        yield block.end


def _taking(block: Block, ref: Ref) -> list[tuple[str, str]]:
    """Return each tool and argument ``block`` gives ``ref`` to, in the order it makes the calls."""
    found: list[tuple[str, str]] = []
    for call in block.calls:
        found += [(call.tool, name) for name, given in call.bindings if given == ref]
        if call.on_error is not None:
            found += _taking(call.on_error, ref)
    end = block.end
    if isinstance(end, Branch):
        found += _taking(end.then, ref) + _taking(end.otherwise, ref)
    return found


def _aimed(program: Block, contracts: Mapping[str, Contract]) -> Block:
    """Name each test of an argument for a call its ``then`` side gives the value to.

    The search tests a value for the argument of one tool, and may then give it to another tool
    whose argument takes the same set: where the first call is left out, the test is named for the
    other, the one the program makes.
    """
    for at in _testing(program):
        program = _changed(program, at, partial(_named, contracts=contracts))
    return program


def _named(holder: Block, _: int, *, contracts: Mapping[str, Contract]) -> Block:
    """Return the block with its test naming an argument of the same set its value is given to."""
    end = holder.end
    if not isinstance(end, Branch) or not end.tool:
        return holder
    given = _taking(end.then, end.ref)
    if (end.tool, end.argument) in given:
        return holder
    mine = contracts[end.tool].argument(end.argument).values
    for tool, argument in given:
        theirs = contracts[tool].argument(argument).values
        if mine.relation_to(theirs) == theirs.relation_to(mine) == "subset":
            return Block(holder.calls, Branch(end.ref, tool, argument, end.then, end.otherwise))
    return holder


def _once(checked: Callable[[Block], Verification]) -> Callable[[Block], Verification]:
    """Return ``checked`` asking once of each program, told apart by its text.

    A weak program is weighed, tidied and read for its timing. Its text stands for it, since a test
    may list an array, which Python hashes by no value, and Python holds ``True == 1``.
    """
    kept: dict[str, Verification] = {}

    def asked(program: Block) -> Verification:
        text = render(program)
        if text not in kept:
            kept[text] = checked(program)
        return kept[text]

    return asked


def _reading(checked: Verification) -> _Read:
    """Return what a verification says of a program: its links not proven, and where it stops.

    Each is read once: a walk split into cases at a call a result guard reads meets one stop
    once a case, and a call nothing needs makes more cases, not another stop.
    """
    unproven = sorted(
        {(link.claim, link.verdict) for link in checked.links if link.verdict != "proven"}
    )
    return unproven, sorted({gap.ref for gap in checked.gaps})


def _unpadded(program: Block, reading: Callable[[Block], _Read]) -> Block:
    """Leave out each call nothing reads wherever the program's links read the same without it.

    A call a policy names is kept by the search even where nothing reads its result, since it
    may move the policy, and the search holds no policy state to tell. The verifier does: a
    call the program needs leaves a policy's link refuted, undecided or pending without it, and
    one it does not need leaves every link as it was. Its error block goes with it, so a program
    stops where it did, and no more on an error of a call it does not need.
    """
    while True:
        for at in _unread(program):
            smaller = _without(program, at)
            if reading(smaller)[0] == reading(program)[0]:
                program = smaller
                break
        else:
            return program


class _Known(NamedTuple):
    """What a path of a program knows: what it read, and what each value may still hold."""

    #: The cells each value lies in past the tests on the path.
    held: Mapping[Ref, frozenset[int]]
    #: The result of each read-only call no call that may act came after, by the call.
    read: Mapping[tuple[str, tuple[tuple[str, Ref | Const], ...]], str]
    #: The side taken by each test its value's cells do not tell, as one of a key, by the test.
    told: Mapping[tuple[object, ...], bool]
    #: The result that stands for each read left out.
    same: Mapping[str, str]

    def ref(self, given: Ref) -> Ref:
        """Return a reference to a read left out as one to the read it repeats."""
        return Ref(self.same.get(given.variable, given.variable), given.path)


def _unrepeated(
    program: Block, reading: Callable[[Block], _Read], search: _Search, start: _State
) -> Block:
    """Leave out each read made again where no call that may act stands between the two.

    The search makes a read again past a call that may act, which may change what it reads (Mansoor
    et al. 2026, §4.1), and where the program then needs no such call (`_unpadded`) the second read
    is the first one's: its result stands for both, and a test the path decided already has one
    side. So a program that looks an order up, finds none and looks it up again stops where it
    found none. The change is kept where each link not proven is as it was.
    """
    once = _read_once(program, _Known(dict(search.held(start)), {}, {}, {}), search)
    if once == program or reading(once)[0] != reading(program)[0]:
        return program
    return once


def _read_once(block: Block, known: _Known, search: _Search) -> Block:
    """Return ``block`` with each read ``known`` holds left out, each stop's cells kept."""
    calls: list[Call] = []
    for call in block.calls:
        bindings = tuple(
            (name, given if isinstance(given, Const) else known.ref(given))
            for name, given in call.bindings
        )
        asked, contract = (call.tool, bindings), search.contracts[call.tool]
        if asked in known.read:
            known = known._replace(same={**known.same, call.result: known.read[asked]})
            continue
        acts = "readOnlyHint" not in contract.hints
        known = known._replace(read={}) if acts else known
        failed = call.on_error and _read_once(call.on_error, known, search)
        calls.append(replace(call, bindings=bindings, on_error=failed))
        fields = {Ref(call.result, path): cells for path, cells in search.given(contract)}
        read = known.read if acts else {**known.read, asked: call.result}
        known = known._replace(held={**known.held, **fields}, read=read)
    end = block.end
    if not isinstance(end, Branch):
        ended = end if isinstance(end, For | Next) else type(end)(known.ref(end.ref))
        search.stops[id(ended)] = search.stops.get(id(end), frozenset())
        return Block((*calls,), ended)
    sides = [_read_once(side, past, search) for side, past in _sides(end, known, search)]
    if len(sides) == 1:
        return Block((*calls, *sides[0].calls), sides[0].end)
    return Block((*calls,), sided(end, *sides, known.ref(end.ref)))


def _sides(end: Branch, known: _Known, search: _Search) -> list[tuple[Block, _Known]]:
    """Return each side of a test a path may take, with what it knows there."""
    ref = known.ref(end.ref)
    cells = known.held.get(ref)
    if not end.tool or not cells:
        test = ref, end.tool, end.argument, json.dumps(end.values), end.key
        return [
            (side, known._replace(told={**known.told, test: holds}))
            for side, holds in ((end.then, True), (end.otherwise, False))
            if known.told.get(test, holds) == holds
        ]
    contract = search.contracts[end.tool]
    taken = search.taken(contract, contract.argument(end.argument))
    return [
        (side, known._replace(held={**known.held, ref: left}))
        for side, left in ((end.then, cells & taken), (end.otherwise, cells - taken))
        if left
    ]


def _carry(old: Block, new: Block, stops: dict[int, frozenset[int]]) -> None:
    """Move each stop's uncovered cells to the stop beside it in a renumbered copy."""
    for one, other in zip(old.calls, new.calls, strict=True):
        if one.on_error is not None and other.on_error is not None:
            _carry(one.on_error, other.on_error, stops)
    if isinstance(old.end, Stop) and isinstance(new.end, Stop):
        stops[id(new.end)] = stops.get(id(old.end), frozenset())
    elif isinstance(old.end, Branch) and isinstance(new.end, Branch):
        _carry(old.end.then, new.end.then, stops)
        _carry(old.end.otherwise, new.end.otherwise, stops)


def _numbered(block: Block, stops: dict[int, frozenset[int]], first: int) -> Block:
    numbered = renumber(block, first)
    _carry(block, numbered, stops)
    return numbered


def _tidy(
    block: Block, stops: dict[int, frozenset[int]], kept: frozenset[str], first: int
) -> Block:
    """Prune and renumber from ``first`` until the program no longer changes."""
    block = _numbered(block, stops, first)
    while True:
        tidied = _numbered(_prune(block, stops, kept), stops, first)
        if render(tidied) == render(block):
            return tidied
        block = tidied


def _improved(
    program: Block,
    reading: Callable[[Block], _Read],
    changes: Iterable[Callable[[Block, Callable[[Block], _Read]], Block]],
    tidy: Callable[[Block], Block],
) -> Block:
    """Make each change in turn, tidying the program again after one that changed it."""
    for change in changes:
        changed = change(program, reading)
        if changed is not program:
            program = tidy(changed)
    return program


def _preferred(program: Block, contracts: Mapping[str, Contract], task: Task) -> tuple[str, ...]:
    """Return where each return the verifier proves inside a task's first goal lies."""
    if not task.preferred:
        return ()
    first = replace(task, goal=task.preferred[0][0], preferred=())
    return tuple(
        link.where
        for link in verify(program, contracts, first).links
        if link.claim.startswith("return ") and link.verdict == "proven"
    )


class _Shares(NamedTuple):
    """What the outcomes of a weak program come to, as `_left` counts them."""

    #: The share stopping, by the errors on the way: none first.
    left: tuple[Fraction, ...]
    #: By the errors on the way, none first, and for each goal of a task naming them in an order
    #: but the last, the share returning in none of the goals up to it: none for a task naming
    #: one goal.
    past: tuple[tuple[Fraction, ...], ...] = ()


def _left(search: _Search, start: _State, program: Block) -> _Shares:
    """Return the shares of its outcomes ``program`` stops on and returns past each goal on.

    A test for an argument parts a value's cells, and its sides take the outcomes in the shares of
    the cells each holds, a cell counted as any other. A test of a result's key or of its members
    parts them in half. A stop ends a leaf of the program's belief execution tree (Bertoli et al.
    2006, Def. 3.6) and takes the share of the outcomes that come to it, so a program that stops on
    part of what another stops on, and on nothing else, leaves a smaller share than it, where a
    count of the cells each stop names reads a second test as a second stop's worth. Stopped
    shares are counted by the errors on the way, none first.

    A return lies in the first goal, in the task's order, that holds it, as the search writes it
    (`_Search.returnable`): a value past a test of its members in the goal holding each member
    (`_Search.observed`), any other in the goal its cells lie inside. A value tested for a key, or
    against members, whose sides no cells of it tell apart, is read as lying in the first, as
    `_fits` reads it fitting.
    """
    goals, one = [search], search.fallback
    while one is not None:
        goals.append(one)
        one = one.fallback
    left, past = [Fraction(0)], list[list[Fraction]]()

    def count(
        block: Block,
        held: dict[Ref, frozenset[int]],
        told: dict[Ref, tuple[Any, ...]],
        share: Fraction,
        errors: int,
    ) -> None:
        for call in block.calls:
            if call.on_error is not None:
                count(call.on_error, held, told, share, errors + 1)
            elif search.ending(call):
                left.extend([Fraction(0)] * (errors + 2 - len(left)))
                left[errors + 1] += share
            given = search.given(search.contracts[call.tool])
            held = held | {Ref(call.result, path): cells for path, cells in given}
        end = block.end
        if isinstance(end, Stop):
            left.extend([Fraction(0)] * (errors + 1 - len(left)))
            left[errors] += share
        elif isinstance(end, Return) and len(goals) > 1:
            past.extend([Fraction(0)] * (len(goals) - 1) for _ in range(errors + 1 - len(past)))
            for at in range(_lying(goals, end.ref, held, told)):
                past[errors][at] += share
        elif isinstance(end, Branch):
            cells, (inside, part) = held.get(end.ref, frozenset()), _parted(search, end, held)
            members = told | {end.ref: end.values} if end.values else told
            count(end.then, held | {end.ref: inside}, members, share * part, errors)
            count(end.otherwise, held | {end.ref: cells - inside}, told, share * (1 - part), errors)

    count(program, dict(search.held(start)), {}, Fraction(1), 0)
    return _Shares(tuple(left), tuple(map(tuple, past)))


def _parted(
    search: _Search, end: Branch, held: Mapping[Ref, frozenset[int]]
) -> tuple[frozenset[int], Fraction]:
    """Return the cells of the value a test reads that its ``then`` side holds, and its share.

    A test for an argument parts the value's cells, and a test of a key or of members, whose
    sides no cells tell apart, parts the outcomes in half and holds no cell on its ``then`` side.
    """
    cells = held.get(end.ref)
    if not (cells and end.tool):
        return frozenset(), Fraction(1, 2)
    contract = search.contracts[end.tool]
    inside = cells & search.taken(contract, contract.argument(end.argument))
    return inside, Fraction(len(inside), len(cells))


def _lying(
    goals: Sequence[_Search],
    ref: Ref,
    held: Mapping[Ref, frozenset[int]],
    told: Mapping[Ref, tuple[Any, ...]],
) -> int:
    """Return the first of ``goals`` a return of ``ref`` lies in, as `_left` reads it.

    It is the last where no goal before it holds the return, as a stop filled toward it returns
    there.
    """
    listed = told.get(ref)
    for at, goal in enumerate(goals[:-1]):
        if listed is None:
            if held.get(ref, frozenset()) <= goal.goal:
                return at
        elif all(goal.goal_values.is_valid(value) for value in listed):
            return at
    return len(goals) - 1


def _fits(search: _Search, start: _State, program: Block) -> bool:
    """Return whether each value ``program`` uses lies in the cells its use takes, as they tell.

    A call takes the cells of its argument's set and a return those of the goal, or of a goal a
    stop is filled toward. A value the cells hold outside it leaves a link the verifier does not
    prove, so a program that does not fit is not asked of it. A value tested for a key or against
    members, whose sides no cells of it tell apart, is read as fitting past the test.
    """
    goal, after = search.goal, search.fallback
    while after is not None:
        goal, after = goal | after.goal, after.fallback

    def fits(block: Block, held: dict[Ref, frozenset[int]]) -> bool:
        for call in block.calls:
            contract = search.contracts[call.tool]
            for name, given in call.bindings:
                if isinstance(given, Ref) and not held.get(given, frozenset()) <= search.taken(
                    contract, contract.argument(name)
                ):
                    return False
            if call.on_error is not None and not fits(call.on_error, held):
                return False
            held = held | {Ref(call.result, path): cells for path, cells in search.given(contract)}
        end = block.end
        if isinstance(end, Return):
            return held.get(end.ref, frozenset()) <= goal
        if not isinstance(end, Branch):
            return True
        inside = outside = frozenset[int]()
        if end.tool:
            contract, cells = search.contracts[end.tool], held.get(end.ref, frozenset())
            taken = search.taken(contract, contract.argument(end.argument))
            inside, outside = cells & taken, cells - taken
        then, otherwise = held | {end.ref: inside}, held | {end.ref: outside}
        return fits(end.then, then) and fits(end.otherwise, otherwise)

    return fits(program, dict(search.held(start)))


def _returned(block: Block) -> Iterator[str]:
    """Yield the variable each path of ``block`` returns a value of, its error blocks' too."""
    for call in block.calls:
        if call.on_error is not None:
            yield from _returned(call.on_error)
    if isinstance(block.end, Return):
        yield block.end.ref.variable
    elif isinstance(block.end, Branch):
        yield from _returned(block.end.then)
        yield from _returned(block.end.otherwise)


def _called(block: Block) -> int:
    """Return the most calls a path of ``block`` makes where no tool errs."""
    sides = (block.end.then, block.end.otherwise) if isinstance(block.end, Branch) else ()
    return len(block.calls) + max(map(_called, sides), default=0)


#: What ranks a weak program, the least first (`_rank`).
_Rank = tuple[
    Fraction | float,
    tuple[Fraction | float, ...],
    int,
    tuple[tuple[Fraction, tuple[Fraction, ...]], ...],
]


def _rank(shares: _Shares, called: int) -> _Rank:
    """Return what ranks a weak program whose outcomes come to ``shares`` past ``called`` calls.

    The odds of a stop where no tool errs, each call weighed as `_WORTH` of them; then, where the
    task names goals in an order, for each goal but the last the odds of a stop or of a value
    returned in none of the goals up to it, weighed alike; then the calls; then for each count of
    errors the share stopping and the share returned past each goal.
    """
    left, past = shares.left, shares.past
    width = len(past[0]) if past else 0
    sides = [
        (
            left[at] if at < len(left) else Fraction(0),
            past[at] if at < len(past) else (Fraction(0),) * width,
        )
        for at in range(max(len(left), len(past)))
    ]
    stops, beyond = sides[0]
    later = tuple(_odds(stops + share, called) for share in beyond)
    return _odds(stops, called), later, called, tuple(sides[1:])


def _odds(share: Fraction, called: int) -> Fraction | float:
    """Return the odds of the outcomes ``share`` of them against the rest, past ``called`` calls.

    Each call is weighed as `_WORTH` of them: a count of cells is an estimate, so a call more is
    to take a hundredth off the odds.
    """
    rest = 1 - share
    return share / rest / _weight(called) if rest else math.inf


@cache
def _weight(called: int) -> Fraction:
    """Return what ``called`` calls leave of the odds they weigh, each `_WORTH` of them."""
    return (1 - _WORTH) ** called


def _ranked(
    search: _Search,
    start: _State,
    depth: int,
    tidied: Callable[[Block], Block],
    checked: Callable[[Block], Verification],
) -> Block | None:
    """Return the weak program stopping on the smallest share of outcomes among the openings tried.

    The search returns the first weak program it finds, which the tools' order decides, so each tool
    the start may call first is tried for its own, then each test of a value it holds
    (`_Search.opened`), each searched again within fewer steps where its program takes every step of
    the bound, while the shorter ranks no worse (`_shortest`); once one is found, the others are
    tried until `RANKING` more expansions are spent. A weak plan for a goal is one some execution
    reaches it on (Cimatti et al. 2003, Def. 2.10), and of two such, the one stopping on less of
    what its values may hold (`_left`) covers more of it. What no tool's error leads to is counted
    first: a program stopping only in error blocks reaches the goal on every outcome of the calls
    that answer, strong over the domain with no error (Cimatti et al. 2003, Def. 2.1), where one
    stopping on a path no error took leaves inputs uncovered whatever the tools do, as a read of a
    booking that may not exist does in place of the booking. A run makes the calls of that path
    whether or not one errs, so a call more is to lower the odds of a stop there by a hundredth
    (`_rank`), and of two leaving as much the one making fewer ranks first: none is made for a
    second value to try again with. Then what one error leads to is counted before what two lead to,
    and so on: a program that calls another tool where the first errs stops only where both do.
    Where the task names goals in an order, each share stopping is followed by the share returned
    past each goal, as a strategy wins the goal it can be sure of before it keeps a better one open
    (De Giacomo et al. 2025, Def. 4): a stop filled toward a later goal leaves no stop, and a return
    in an earlier goal keeps the better one. A tie goes to the earlier opening, a call before a test
    and an earlier tool by name before a later one. The first in that order whose verification
    proves a return reached is returned (`_returning`).
    """
    if not depth:
        # A call takes a step of the bound, so none is made at the bound of none: the start, where
        # the strong search returned no value, is the one path, and the bound cuts it.
        search.cut = 1
        return None
    search.expanded += 1
    ranked: dict[tuple[Any, ...], Block] = {}
    budget: int | None = None
    openings = itertools.chain(
        (partial(search.call, start, it, weak=True) for it in search.contracts.values()),
        (partial(search.opened, start, *test) for test in search.splits(start)),
    )
    for order, opening in enumerate(openings):
        if budget is not None and search.expanded >= budget:
            break
        found = opening(depth)
        if found is None:
            continue
        program, rank = _shortest(search, start, opening, (depth, found), tidied)
        ranked[*rank, order] = program
        if budget is None:
            budget = search.expanded + RANKING
    # Verify in the ranking's order, so a plan whose first program counts verifies one.
    kept = (ranked[key] for key in sorted(ranked) if _returning(search, ranked[key], checked))
    return next(kept, None)


def _shortest(
    search: _Search,
    start: _State,
    opening: Callable[[int], Block | None],
    reached: tuple[int, Block],
    tidied: Callable[[Block], Block],
) -> tuple[Block, _Rank]:
    """Return the shortest program ``opening`` reaches that ranks no worse than the one ``reached``.

    ``reached`` is the bound and the program the search found within it. The search returns the
    first program it finds, and past a call it searches on before it tests the guard a policy
    reads off the result (`_Search.rest`), so it reaches the test only where no further call fits:
    a question is asked again on the answer before it, once for each step of the bound, and the
    program found takes every step of it. A weak plan has no length (Cimatti et al. 2003, Def.
    2.10), and a call more is to lower the odds of a stop by a hundredth (`_rank`), so where the
    program found takes every step of its bound, the opening is searched again within the steps
    of the program kept less one, and the shorter kept where it ranks no worse, until none is
    found, one ranks worse or one takes fewer steps than its bound. The paths those searches cut
    are no paths the plan's bound cut, so the count of those stays the first search's. The rank
    is returned beside it.
    """
    bound, found = reached
    program = tidied(found)
    rank = _rank(_left(search, start, program), _called(program))
    cut = search.cut
    while steps(found) == bound and (bound := min(bound, steps(program)) - 1) > 0:
        again = opening(bound)
        if again is None:
            break
        found, shorter = again, tidied(again)
        ranked = _rank(_left(search, start, shorter), _called(shorter))
        if ranked > rank:
            break
        program, rank = shorter, ranked
    search.cut = cut
    return program, rank


def _ties(search: _Search, start: _State, bound: int, program: Block) -> dict[str, Block]:
    """Return the strong programs within ``bound``, each by the tool it calls first.

    The search returns the first strong program it finds, which the tools' order decides, so
    each other tool the start may call first is tried for its own at the bound the program was
    found within (Cimatti et al. 2003, Def. 2.10), until `RANKING` expansions are spent. The
    search's own leads them, and the others follow in their tools' order. The
    program is the search's own, before it is tidied, and the tool it calls first is read below
    its opening tests, on the side each holds, where a guarded call makes it. A program calling
    nothing there, a return of what the task holds, has no tie.
    """
    opening = program
    while not opening.calls and isinstance(opening.end, Branch):
        opening = opening.end.then
    if not opening.calls:
        return {}
    chosen = opening.calls[0].tool
    budget = search.expanded + RANKING
    tied = {chosen: program}
    for name, contract in search.contracts.items():
        if search.expanded >= budget:
            break
        if name == chosen:
            continue
        search.cut = 0
        found = search.call(start, contract, bound, weak=False)
        if found is not None:
            tied[name] = found
    return tied


def _uncovered(
    block: Block,
    search: _Search,
    where: str = "",
    made: Mapping[str, str] | None = None,
    lacked: tuple[tuple[Ref, str], ...] = (),
) -> list[Uncovered]:
    """Return every stop of a program with the values it leaves uncovered.

    ``lacked`` holds each record and the key a test on the way found it lacking.
    """
    made = dict(made or {})
    found = []
    for call in block.calls:
        if call.on_error is not None:
            at = f"{where}.error:{call.tool}" if where else f"error:{call.tool}"
            found += _uncovered(call.on_error, search, at, made, lacked)
        elif search.ending(call):
            found.append(Uncovered(where, f"an error of {call.tool}", (), 0))
        made[call.result] = call.tool
    return found + _ending_uncovered(block, search, where, made, lacked)


def _ending_uncovered(
    block: Block,
    search: _Search,
    where: str,
    made: Mapping[str, str],
    lacked: tuple[tuple[Ref, str], ...],
) -> list[Uncovered]:
    end = block.end
    if isinstance(end, Branch):
        # A place names each side as the program writes it: a negated test writes `then` last.
        named = {inside: name for _, inside, name in end.written}
        then = f"{where}.{named[True]}" if where else named[True]
        otherwise = f"{where}.{named[False]}" if where else named[False]
        past = (*lacked, (end.ref, end.key)) if end.key else lacked
        lacking = _lacking(end, search, made, otherwise, lacked)
        rest = [lacking] if lacking else _uncovered(end.otherwise, search, otherwise, made, past)
        among = _among(end, then)
        first = [among] if among else _uncovered(end.then, search, then, made, lacked)
        # The stops come in the order the program writes the sides.
        return [*rest, *first] if end.negated else [*first, *rest]
    if not isinstance(end, Stop):
        return []
    cells = search.stops.get(id(end), frozenset())
    examples = tuple(v for i in sorted(cells) for v in search.abstraction.members(i))
    return [Uncovered(where, str(end.ref), examples, search.abstraction.undecided(cells))]


def _lacking(
    end: Branch,
    search: _Search,
    made: Mapping[str, str],
    where: str,
    lacked: tuple[tuple[Ref, str], ...] = (),
) -> Uncovered | None:
    """Return the stop of a key test's side lacking the key, named by the key, or None.

    The stop names the record whole, which no cell holds apart from one carrying the key, so its
    example is a value of the record in a result the contract shows, carrying neither the key nor
    any other a test on the way found the record lacking (``lacked``).
    """
    side, path = end.otherwise, end.ref.path
    if not end.key or side.calls or not isinstance(side.end, Stop) or side.end.ref != end.ref:
        return None
    # A key test the search writes tests a result of a call the path made (`_Search.present`,
    # `_Search.checked`), or a field of one.
    contract = search.contracts[made[end.ref.variable]]
    values = contract.result().values
    wholes = (one for one in (contract.carrying(path), *contract.shown()) if values.is_valid(one))
    lacking = (one for one in (_at(whole, path) for whole in wholes) if isinstance(one, dict))
    keys = {end.key, *(key for ref, key in lacked if ref == end.ref)}
    examples = tuple(itertools.islice((one for one in lacking if keys.isdisjoint(one)), 1))
    return Uncovered(where, str(side.end.ref), examples, 0, lacks=end.key)


def _among(end: Branch, where: str) -> Uncovered | None:
    """Return the stop of a member test's side among its members, uncovered at them, or None.

    There the value tested is one of the members, each a value its slot admits, so they are its
    examples where no cell holds the value, as none holds one no argument and no goal reads.
    """
    side = end.then
    if (
        end.key
        or end.tool
        or side.calls
        or not isinstance(side.end, Stop)
        or side.end.ref != end.ref
    ):
        return None
    return Uncovered(where, str(end.ref), end.values, 0)


def _at(value: Any, path: tuple[str, ...]) -> Any:
    """Return what ``value`` holds at ``path``, or None where it holds nothing there."""
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _key_of(schema: object) -> str | None:
    """Return the one key a schema requires and asserts nothing else of, or None.

    ``{"required": ["label_id"]}`` is a test a program writes, ``if "label_id" in c3:``, whose
    side lacking the key holds no value of the schema.
    """
    if not isinstance(schema, dict) or set(schema) - {"required", "type"} - ANNOTATIONS:
        return None
    if schema.get("type", "object") != "object":
        return None
    required = schema.get("required")
    if isinstance(required, list) and len(required) == 1 and isinstance(required[0], str):
        return required[0]
    return None


def _checked_key(post: Postcondition) -> str | None:
    """Return the key the block verifying before a retry tests a read for, or None.

    Only a postcondition of a call's acting says what a read after its error shows.
    """
    return _key_of(post.schemas[1]) if post.acted else None


class _KeyTest(NamedTuple):
    """A test of a key a record of a tool's result may lack, or of a value on members it lists."""

    record: Slot
    #: The path of the key's field, or of the value a member test reads, and the fields the test
    #: opens that some argument or the goal may take, with their cells: the key's and each one
    #: every value of it carries, or the value outside the members and each one it carries.
    path: tuple[str, ...]
    fields: _Fields
    #: How many tests the path takes before it: none where the result guarantees the record.
    after: int
    #: The members a member test names, none for a key test, and the value it reads with its
    #: cells inside them, held on the side the test fails.
    members: tuple[Any, ...] = ()
    missed: _Fields = ()


def _branch(test: _KeyTest, ref: Ref, then: Block, otherwise: Block) -> Branch:
    """Return the test ``test`` makes of ``ref``, ``then`` where it opens its fields.

    A key test is ``"key" in ref``; a member test is written negated, ``ref not in (None,)``, so
    the side holding the fields comes first, as a key test's does.
    """
    if test.members:
        return Branch(ref, "", "", otherwise, then, test.members, negated=True)
    return Branch(ref, "", "", then, otherwise, key=test.path[-1])


def _holding(state: _State, held: Sequence[tuple[Ref, frozenset[int]]]) -> _State:
    """Return ``state`` holding each of ``held``: a reference it holds narrowed, another added."""
    new = dict(held)
    refs = tuple((ref, cells & new.pop(ref) if ref in new else cells) for ref, cells in state.refs)
    return state._replace(refs=(*refs, *new.items()))


def _opening(contract: Contract) -> list[Slot]:
    """Return each field a test of a tool's result opens."""
    return [slot for opening in contract.optional() for slot in opening.opened]


def _opened(
    contracts: Mapping[str, Contract], postconditions: Sequence[Postcondition]
) -> list[Slot]:
    """Return the field of each acted postcondition's read its key test makes the program hold."""
    opened = []
    for post in postconditions:
        key = _checked_key(post)
        if key is None or post.read not in contracts or not contracts[post.read].results:
            continue
        if is_record(read := contracts[post.read].result()):
            opened.append(field_slot(read, key))
    return opened


def _first_result(task: Task, tools: Iterable[str]) -> int:
    """Return the number the first result is named for: past each held input's and tool's name.

    A result named like an input rebinds it, so a call after it that reads the input reads the
    result, and one named like a tool makes the program call the value it holds, which
    `valgebra_planning.critic` refuses. A tool's alias is a result's name only where its own
    name is (`valgebra_planning.program.alias`), and an input the task does not hold is read by
    no program.
    """
    names = (*task.held, *tools)
    numbers = [int(found[1]) for name in names if (found := _RESULT.fullmatch(name))]
    return max(numbers, default=0) + 1


def _bounds(depth: int) -> range:
    """Return the bounds the strong search deepens through: no call, then one more to ``depth``.

    A program of no calls is strong where the start holds the goal, so the bounds start at
    none: from one, a plan bounded at none returns that program as weak. Raises `ValueError`
    for a negative ``depth``, which bounds no search.
    """
    if depth < 0:
        message = f"depth is the calls and tests a path may take, 0 or more, not {depth}"
        raise ValueError(message)
    return range(depth + 1)


def plan(
    contracts: Mapping[str, Contract],
    task: Task,
    *,
    depth: int = DEPTH,
    seed: int = 0,
    weak: bool = True,
    errors: bool = False,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
    types: Types | None = None,
    postconditions: Sequence[Postcondition] = (),
) -> Plan:
    """Search a program for ``task`` over ``contracts``: strong first, then weak if asked.

    A path of the program takes at most ``depth`` calls and tests, so at a ``depth`` of 0 the
    program returns a value the task holds or there is none. With ``errors``, any tool may
    answer with an error, and every call is retried or given a block for it, as
    `valgebra_planning.verify.verify` holds with the same flag. A call is made only where
    valgebra proves it keeps every policy away from its bad states, and a call a policy needs is
    kept even where no result of it is read, a call it names and does not need is left out; a
    path ends, in a return or a stop, only where no policy holds a pending state. A value
    reaches a flow rule's sink only as `valgebra_planning.verify.verify` holds it with the same
    rules. With mined ``types``, a value fills an argument only where their types agree, and the
    plan names every binding that rests on one. Where ``errors`` is set, a weak program answers
    an error of a call an acted postcondition covers by reading its effect first
    (`_Search.checked`). A task naming fallbacks has the union of its goals for a goal (Cimatti
    et al. 2003, Def. 2.9): where no program is strong toward the first, the search filling each
    stop toward the next is run whether or not ``weak`` is asked, and a program it leaves no
    stop in is strong, and returned. Where it leaves one, as where a call toward the first goal
    rules the next out, ``weak`` returns that program, and without it the one returned is strong
    toward the union, if there is one.
    Raises `ValueError` for a task naming an input as a tool, for two tools one alias spells
    (`valgebra_planning.program.aliases`), as the program written would call one for the other,
    and for a negative ``depth``, which bounds no search.
    """
    bounds = _bounds(depth)
    fixes(task, contracts)
    aliases(contracts)
    first = _first_result(task, contracts)
    # The tools are tried in their names' order, so a server listing them in another order
    # gets the same program.
    contracts = dict(sorted(contracts.items()))
    kept = frozenset(tool for policy in policies for tool in policy.tools()) | frozenset(
        name
        for name, contract in contracts.items()
        if any(policy.hints() & contract.hints for policy in policies)
    )
    kept |= frozenset(post.read for post in postconditions if _checked_key(post) is not None)
    # The reason names an argument of a tool the goal needs even where nothing can call it.
    listed = contracts
    contracts, mattering = _reachable(contracts, task, kept)
    guards = _guards(policies)
    abstraction = abstract(predicates(contracts, task, policies, postconditions), seed=seed)
    # A task naming goals in an order gets a search toward each, the first's stops filled from
    # the next's: one toward their union would return in whichever is shallowest.
    names = [(*_GOAL, str(index)) for index in range(len(task.preferred))] or [_GOAL]
    searches = [
        _Search(
            contracts,
            abstraction,
            abstraction.cells_of(abstraction.index(name)),
            errors=errors,
            policies=tuple(policies),
            flows=tuple(flows),
            types=types,
        )
        for name in names
    ]
    # Each constant the task fixes is held under a reference no program names, in the cell its
    # value lies in, and written as the literal once the search returns.
    fixed = {
        (tool, argument): Ref(f"{_CONSTANT}{index}")
        for index, (tool, argument, _) in enumerate(task.constants)
    }
    literals = {fixed[tool, argument]: value for tool, argument, value in task.constants}
    goals = [values for values, _ in task.preferred] or [task.goal]
    for one, goal in zip(searches, goals, strict=True):
        one.fixed, one.literals, one.guards = fixed, literals, guards
        one.fresh, one.postconditions = frozenset(task.fresh), tuple(postconditions)
        one.goal_values = goal
        one.given_input = min(map(Ref, task.held), key=str, default=None)
    for one, after in itertools.pairwise(searches):
        one.fallback = after
        after.stops = searches[0].stops
    search = searches[0]
    start = _State(
        tuple(
            (ref, frozenset(i for i, c in enumerate(abstraction.cells) if c.values.is_valid(value)))
            for ref, value in literals.items()
        )
        + tuple(
            (Ref(var, slot.path), search.cells_of(_held_name(slot)))
            for var, slots in task.held.items()
            for slot in slots
            if search.holds(_held_name(slot))
        ),
        frozenset(),
        first,
        tuple(frozenset({policy.initial}) for policy in policies),
        reading=task.reads,
        instances=instances.initial(policies),
    )

    checked = _once(
        partial(
            verify,
            contracts=contracts,
            task=task,
            errors=errors,
            policies=policies,
            flows=flows,
            postconditions=postconditions,
        )
    )

    def reading(program: Block) -> _Read:
        return _reading(checked(program))

    tidy = partial(_tidy, stops=search.stops, kept=kept, first=first)
    left = partial(_left, search, start)
    changes = (
        _unpadded,
        partial(_unrepeated, search=search, start=start),
        partial(
            _untested,
            left=left,
            fits=partial(_fits, search, start),
            preferring=bool(task.preferred),
        ),
        _test_first,
    )

    def tidied(program: Block) -> Block:
        program = _improved(tidy(_literal(program, literals)), reading, changes, tidy)
        return _aimed(program, contracts)

    def planned(
        one: _Search, program: Block, *, strong: bool, gaps: tuple[Uncovered, ...] = ()
    ) -> Plan:
        return Plan(
            program,
            strong=strong,
            uncovered=gaps,
            abstraction=abstraction,
            expanded=sum(each.expanded for each in searches),
            assumed=(*_assumed(program, types, contracts), *_alike(program, one.alike)),
            preferred=_preferred(program, contracts, task),
            timing=_timing(program, policies, checked),
        )

    found = _sought(
        searches, start, task, bounds, weak=weak, tidied=tidied, planned=planned, checked=checked
    )
    if found is not None:
        return found
    return Plan(
        None,
        strong=False,
        uncovered=(),
        abstraction=abstraction,
        expanded=sum(one.expanded for one in searches),
        reason=_reason(
            search.cut,
            depth,
            contracts,
            task,
            mattering,
            listed,
            weak=weak,
            unreturned=search.unreturned,
            never=_never(searches, start),
            policies=policies,
        ),
        cut=search.cut,
    )
