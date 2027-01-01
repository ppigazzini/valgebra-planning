"""The search a plan is found by: a state, and the calls, tests and stops written from it.

`valgebra_planning.planner.plan` runs it. A state (`_State`) holds the cells of each value a
path holds, and what the policies, the flow rules and the task's reads make of the path.
`_Search` writes a program from a state toward its goal: a call where each required argument
meets a value held, a test of a guard a policy reads off a result, by the members it lists
(`_guards`) or by a set the library names (`_named_tests`), or of a key a result may lack
(`_KeyTest`), and a stop naming the cells it leaves. A state that fails is
remembered by what every rule reads of it.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import partial
from types import MappingProxyType
from typing import Any, NamedTuple, cast

from valgebra_planning import _instances as instances
from valgebra_planning._carried import ANSWER, CLEAN, HOLDS_ANSWER, Carried, lets, relayed, told
from valgebra_planning._distance import GOAL, NEVER, Distances, Held, Tool
from valgebra_planning._instances import Instances, Mint, keys_of
from valgebra_planning._ranking import _SpentError
from valgebra_planning._tidying import _refs
from valgebra_planning._valgebra import (
    ANNOTATIONS,
    Validator,
    anything,
    complement,
    intersection,
    union,
)
from valgebra_planning.cells import Abstraction
from valgebra_planning.contracts import (
    ATTEMPTS,
    RECORDS,
    Contract,
    Opening,
    Postcondition,
    Slot,
    apart,
    field_slot,
    inside,
    is_record,
    listed,
    parting,
    record_of,
    relates,
    written,
)
from valgebra_planning.flows import Flow
from valgebra_planning.mining import SlotKey, Types
from valgebra_planning.policy import Policy, Reach, Transition, _taken, result_guards
from valgebra_planning.policy import listings as _listings
from valgebra_planning.program import (
    SETS,
    Block,
    Branch,
    Call,
    Ref,
    Return,
    Stop,
)
from valgebra_planning.verify import Verification

#: How many bindings of one call are tried, a search bound as the depth is. A result's cells do
#: not depend on the binding, but a check may read it, as a policy's guard on an argument does,
#: so a call whose first 16 bindings each fail such a check is not made with a 17th that passes,
#: and the plan's reason names the bound. Two the search tells apart by the names of values alone
#: are one (`_Search.twins`).
MAX_BINDINGS = 16


#: How a plan names a predicate: its kind, then for a slot's set the tool or the input and each
#: step of the path apart, as `predicates` names them. A text joining a tool and a path would
#: spell the argument ``c`` of ``a.b`` and the argument ``b.c`` of ``a`` alike.
_Name = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Guard:
    """A policy's guard on a tool's result that the planner can test: fields and their members.

    ``whole`` is the guard over the whole result, which a policy reads; ``tests`` holds the path
    of each field it reads and the members it lists there, which a test writes.
    """

    tests: tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...]
    whole: Validator[Any]


class _Named(NamedTuple):
    """A test of a result against a set the library names, one side of which decides a guard.

    ``path`` is the field of the result it reads, the result itself where empty, ``slot`` the set,
    ``parts`` the results the test holds on and the others, and ``met`` whether the results of
    each part surely meet the guard, never do, or possibly.
    """

    path: tuple[str, ...]
    slot: Slot
    parts: tuple[Validator[Any], Validator[Any]]
    met: tuple[Reach, Reach]


class _Told(NamedTuple):
    """A test of a result's field a guard is read by: its cells, and those inside.

    What it reads the field against is ``values``, the members a guard lists, or ``named``, a set
    the library names, a value inside which holds each field ``below`` it in the cells beside the
    field.
    """

    ref: Ref
    cells: frozenset[int]
    inside: frozenset[int]
    values: tuple[Any, ...] = ()
    named: str = ""
    below: _Held = ()

    @property
    def sure(self) -> bool:
        """Return whether every value the field may hold lies inside, so no test is written."""
        return self.inside == self.cells

    def holds(self, state: _State) -> _State:
        """Return the state on the side the test holds on."""
        for ref, cells in ((self.ref, self.inside), *self.below):
            state = state.narrowed(ref, cells)
        return state

    def fails(self, state: _State) -> _State:
        """Return the state on the other side."""
        return state.narrowed(self.ref, self.cells - self.inside)

    def branch(self, then: Block, otherwise: Block) -> Branch:
        """Return the test as a program writes it, with a program on each side."""
        read = SETS if self.named else ""
        return Branch(self.ref, read, self.named, then, otherwise, self.values)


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


def _named_tests(
    contracts: Mapping[str, Contract],
    policies: Sequence[Policy],
    sets: Mapping[str, Slot] | None,
) -> dict[str, tuple[_Named, ...]]:
    """Return, by tool, each test of a named set deciding a guard on its result no listing tests."""
    if not sets:
        return {}
    found: dict[str, dict[tuple[tuple[str, ...], str], _Named]] = {}
    for policy in policies:
        for transition in policy.transitions:
            if (contract := contracts.get(transition.tool)) is not None:
                held = found.setdefault(contract.name, {})
                for test in _deciding(contract, transition, sets):
                    held.setdefault((test.path, test.slot.path[0]), test)
    return {tool: tuple(tests.values()) for tool, tests in found.items()}


def _deciding(contract: Contract, transition: Transition, sets: Mapping[str, Slot]) -> list[_Named]:
    """Return each test of a named set that decides a transition's guard on ``contract``'s result.

    A test splits a belief, and a program goes on from each side for itself (Bertoli et al. 2006,
    Def. 3.6), so a set serves where valgebra proves the results on one side of its test all
    inside the guard, or all outside it, whichever side that is. A synthesizer given the
    conditions a user names takes the weakest one that suffices, and none that is a contradiction
    (Polikarpova et al. 2016, §3.4), so the tests come by the widest side each decides, one
    strictly inside another's after it, and a test no result of the tool parts is none. A guard a
    listing tests, or one every result decides, takes no other test.
    """
    guard, whole = transition.result, contract.returns
    if guard is None or whole is None or _taken(whole, guard) != "possibly":
        return []
    fields = sorted(slot.path for slot in contract.results)
    listing = _guard_tests(transition)
    if listing is not None and all(path in fields for path, _ in listing):
        return []
    found: list[_Named] = []
    for path, name in itertools.product(fields, sorted(sets)):
        values = sets[name].values
        # Every result holds the field, so those outside the set hold it outside.
        held, left = (_carrying(path, part) for part in (values, complement(values)))
        if _taken(whole, held) != "possibly":
            continue
        parts = intersection(whole, held), intersection(whole, left)
        met = _taken(parts[0], guard), _taken(parts[1], guard)
        if met != ("possibly", "possibly"):
            found.append(_Named(path, sets[name], parts, met))

    every = [
        part
        for test in found
        for part, met in zip(test.parts, test.met, strict=True)
        if met != "possibly"
    ]

    def narrowness(test: _Named) -> int:
        # A set whose test decides both sides is the guard's own, and none decides a wider one.
        side = test.parts[0 if test.met[0] != "possibly" else 1]
        return sum(inside(side, one) == "subset" != inside(one, side) for one in every)

    return sorted(found, key=narrowness)


class _Endorsing(NamedTuple):
    """A test of a value into the set a flow rule endorses, or into one inside it.

    ``slot`` holds the values it takes, by ``values``, the members it lists, or by ``named``, a set
    the library names.
    """

    slot: Slot
    values: tuple[Any, ...] = ()
    named: str = ""


def _endorsing(
    contracts: Mapping[str, Contract], flows: Sequence[Flow], sets: Mapping[str, Slot] | None
) -> dict[str, dict[int, _Endorsing]]:
    """Return, by a sink's tool and a rule's place, the test that lets it a value of any origin.

    A value held to a listed set carries little of its source's influence, an endorsement (Costa
    et al. 2025, §5.2), so a program that tests one into the set hands it on. The test is of a set
    the library names whose every value valgebra proves endorsed, or of the endorsed members the
    sink takes that the rule, the sink, a named set or a tool the rule holds lists: the one the sink
    takes most of, a named one before a listing as wide. A sink that takes no other value needs
    none, and past a test on a value an `implicit` rule holds every call to its sink is refused, so
    it has none.
    """
    found: dict[str, dict[int, _Endorsing]] = {}
    for at, flow in enumerate(flows):
        if flow.endorsed is None or flow.implicit or flow.tool not in contracts:
            continue
        sink = contracts[flow.tool].argument(flow.argument)
        if inside(sink.values, flow.endorsed) == "subset":
            continue
        tests = [
            _Endorsing(slot, named=name)
            for name, slot in sorted((sets or {}).items())
            if inside(slot.values, flow.endorsed) == "subset"
            and not apart(slot.values, sink.values)
        ]
        schema = flow.endorsed_schema
        listing = [_named(flow, schema, flow.endorsed), sink, *(sets or {}).values()]
        for name, contract in contracts.items():
            listing += contract.results if flow.holds(name) else ()
        # A member two of them list is kept once by its JSON text, which tells 1 from true.
        held = {json.dumps(one): one for slot in listing for one in slot.alternatives()[0]}
        if members := written(
            [m for m in held.values() if flow.endorsed.is_valid(m) and sink.values.is_valid(m)]
        ):
            tests.append(_Endorsing(_named(flow, {"enum": [*members]}, listed(members)), members))
        if tests:
            wide = [intersection(test.slot.values, sink.values) for test in tests]
            widths = [sum(inside(one, held) == "subset" for one in wide) for held in wide]
            found.setdefault(flow.tool, {})[at] = tests[widths.index(max(widths))]
    return found


def _named(flow: Flow, schema: object, values: Validator[Any]) -> Slot:
    """Return the slot of the set ``schema`` compiles to, under a rule's name."""
    return Slot(flow.name, (), schema, values, required=True, root=schema)


def _carrying(path: tuple[str, ...], values: Validator[Any]) -> Validator[Any]:
    """Return the values holding one of ``values`` at ``path``, whatever else they hold."""
    for key in reversed(path):
        values = record_of({key: values}, closed=False)
    return values


def _recorded(
    contract: Contract, goal: Validator[Any]
) -> dict[tuple[str, ...], tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...]]:
    """Return the tests that put each record a result holds inside ``goal``, by the record's path.

    A goal written as a record, as ``{"properties": {"status": {"const": "arrived"}}}``, is met by
    part of a result, and no test reads a record against members. The fields below it that list
    some tell that part, as `listings` reads a guard's: each is tested on the members a value of the
    record in the goal carries there, one that may carry them all by no test, an observation
    splitting the belief (Bertoli et al. 2006, Def. 3.6). The record lies inside past them all where
    valgebra proves that every value carrying them does, and none is named where it does not, as
    where the goal asks two fields to agree.
    """
    found: dict[tuple[str, ...], Any] = {}
    if apart(goal, RECORDS):
        return found
    for slots in (contract.results, *(opening.opened for opening in contract.optional())):
        for record in slots:
            depth = len(record.path)
            below = [
                slot
                for slot in slots
                if slot.path[:depth] == record.path != slot.path and slot.alternatives()[0]
            ]
            if not below or apart(record.values, goal):
                continue
            past, met, tests = record.values, intersection(record.values, goal), []
            for slot in below:
                members, path = slot.alternatives()[0], slot.path[depth:]
                kept = [one for one in members if not apart(met, _carrying(path, listed([one])))]
                if len(kept) < len(members):
                    tests.append((slot.path, written(kept)))
                    past = intersection(past, _carrying(path, listed(kept)))
            if all(values for _, values in tests) and inside(past, goal) == "subset":
                found[record.path] = tuple(tests)
    return found


#: A guard on a result a search tests: the results inside it and outside it, and its tests.
_Cut = tuple[tuple[Validator[Any], Validator[Any]], Sequence[_Told]]


#: A guarded call takes a test and a call on its path.
_GUARD = 2


#: The types of the JSON values a key of `_Search.parted` holds: each is hashable, and its type
#: tells `True` from `1`, which Python holds equal.
_SCALARS = frozenset({str, int, float, bool, type(None)})


def _argument_name(slot: Slot) -> _Name:
    return ("argument", slot.tool, *slot.path)


def _result_name(slot: Slot) -> _Name:
    return ("result", slot.tool, *slot.path)


def _set_name(name: str) -> _Name:
    return ("set", name)


def _endorsed_name(flow: Flow) -> _Name:
    return ("endorsed", flow.name)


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


#: The fields each tool mints, by the tool (`valgebra_planning.contracts.Contract.mints`).
_Mints = Mapping[str, tuple[tuple[str, ...], ...]]
_NO_MINTS: _Mints = MappingProxyType({})
#: What a step no answer is known of is kept under, in the place of its result (`policed`).
_NO_ANSWER = "unread"

#: What a call reads of a value (`_State.kinds`): its cells, and the reference an instance is held
#: for or the mint that tells it apart.
_Kind = tuple[frozenset[int], Ref | Mint | None]


class _Label(NamedTuple):
    """What the flow rules read of every value of one result, or of one task input.

    ``carried`` is what it carries of each rule, and ``tested`` the implicit rules that hold what
    runs under a test on one, each by its place among the rules.
    """

    carried: tuple[Carried, ...] = ()
    tested: frozenset[int] = frozenset()


#: Where the values of one result came from: its tool or its input's name, what the call was given,
#: the required inputs it was read from, None where the task requires none, and its label.
_Came = tuple[str, tuple[tuple[str, Ref], ...], frozenset[str] | None, _Label]


#: The class of a value among those a state tells apart by their names alone, and its place there
#: (`_Search.twins`).
_Twin = tuple[object, int]


class _Argument(NamedTuple):
    """An argument a call fills: its name and slot, and what may fill it (`_Search.required`)."""

    name: str
    slot: Slot
    #: The reference holding the constant the task fixes it to, which alone fills it, or None.
    constant: Ref | None
    #: The cells it takes, unread where a constant fills it.
    cells: frozenset[int]
    #: Whether a flow rule holds it to a value read after the last call that may act.
    fresh: bool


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
    #: The implicit rules that hold what runs from here on, by a value tested on the path.
    tested: frozenset[int] = frozenset()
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
    #: The cells each value tested for a tool's argument held before the first such test.
    known: tuple[tuple[Ref, frozenset[int]], ...] = ()
    #: Whether two values of one input, or of one result, were held in the same cells, without
    #: which no two are each other's twin (`_Search.twins`).
    paired: bool = False
    #: What the flow rules read of each input's and each result's values, by its variable, and
    #: none where each rule reads the tool that returned a value alone (`_Search.labeling`).
    labels: tuple[tuple[str, _Label], ...] = ()

    def cells(self, ref: Ref) -> frozenset[int]:
        for held, cells in self.refs:
            if held is ref:
                return cells
        return dict(self.refs)[ref]

    def origin(self, ref: Ref) -> str:
        return dict(self.origins).get(ref.variable, ref.variable)

    def label(self, variable: str) -> _Label:
        """Return what the flow rules read of the values of ``variable``."""
        for held, label in self.labels:
            if held == variable:
                return label
        return _UNREAD

    def under(self, variable: str) -> _State:
        """Return the state past a test on a value or a key of ``variable``, on either side.

        The side that runs carries the value's influence (Debenedetti et al. 2025, §5.4), so an
        implicit rule holding the value refuses its sink there. A test no such rule reads leaves
        the state as it was: a program not found from it is not found from the state before.
        """
        tested = self.label(variable).tested
        return self._replace(tested=self.tested | tested) if tested else self

    def stepped(self, policed: _Policed) -> _State:
        """Return the state with each policy's states and instances a call left."""
        states, ones = policed
        return self._replace(policed=states, instances=ones)

    def narrowed(
        self, ref: Ref, cells: frozenset[int], known: tuple[tuple[Ref, frozenset[int]], ...] = ()
    ) -> _State:
        # The reference narrowed is the state's own wherever the search reads it off the state.
        own = [r for r, _ in self.refs if r is ref]
        refs = tuple(
            [(r, cells if (r is ref if own else r == ref) else held) for r, held in self.refs]
        )
        read = self.read | ({ref.variable} & self.reading)
        tested = self.tested | self.label(ref.variable).tested
        return self._replace(refs=refs, tested=tested, read=read, known=known or self.known)

    def tested_for(self, ref: Ref, taken: frozenset[int]) -> tuple[_State, _State]:
        """Return the states a test of a value for an argument taking ``taken`` leaves, met first.

        Each keeps the cells the value held before the first such test, by which the search tells
        whether a test alone puts it inside the goal (`_Search.barred`).
        """
        cells = self.cells(ref)
        known = self.known if ref in dict(self.known) else (*self.known, (ref, cells))
        return self.narrowed(ref, cells & taken, known), self.narrowed(ref, cells - taken, known)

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

    def kinds(self, mints: _Mints = _NO_MINTS) -> dict[Ref, _Kind]:
        """Return what a call reads of each value held: its cells, and which it is where that tells.

        A call carrying the argument a policy names in ``per`` steps the instance of that value,
        so a value an instance is told apart by is a kind of its own, and any two others of one
        set of cells are one kind, a call on either stepping alike, but for one a tool of ``mints``
        returned where it mints, which is told from every value it minted before.
        """
        told = {key for ones in self.instances if ones is not None for key in keys_of(ones)}
        origins = dict(self.origins) if mints else {}
        return {
            ref: (cells, ref if ref in told else _mint(mints, origins, ref))
            for ref, cells in self.refs
        }

    def calls_made(
        self, tools: frozenset[str], kinds: Mapping[Ref, _Kind]
    ) -> dict[tuple[str, tuple[tuple[str, _Kind], ...]], int]:
        """Return each call made to one of ``tools``, by its tool and each value's kind (`kinds`).

        A call made is not made again (`_Search.direct`), so the calls a state may still make
        (`_Search.available`) are the bindings its values allow less those made, each by its
        tool and its values' kinds, as many times as each was made.
        """
        made: dict[tuple[str, tuple[tuple[str, _Kind], ...]], int] = {}
        for tool, given in self.made:
            if tool in tools:
                call = tool, tuple([(name, kinds[ref]) for name, ref in given])
                made[call] = made.get(call, 0) + 1
        return made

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


#: What the rules read of a value no label is held for.
_UNREAD = _Label()


class _Solved(NamedTuple):
    """A strong program `_Search.solve` found, and where it found it.

    ``state`` and ``depth`` are what it was searched from, and ``tool`` the one it calls first.
    A record keeps its program alive, so no other program takes its identity.
    """

    program: Block
    state: _State
    depth: int
    tool: str


@dataclass(slots=True, eq=False, repr=False)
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
    #: How many states the search may expand, -1 for any number, and the bound of the pass running
    #: and whether it takes a weak program, which the reason names where they are spent.
    most: int = -1
    seeking: tuple[int, bool] | None = None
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
    #: The search toward a state a path may end in, by which a path that would stop where a policy
    #: holds an obligation open goes on, made at the first such path (`stopping`).
    settlers: list[_Ending] = field(default_factory=list)
    #: The states each policy that holds an obligation ends no path in, by its place.
    pending: tuple[tuple[int, frozenset[str]], ...] = field(init=False)
    #: The reference each constant the task fixes is held under, by its tool and argument, and
    #: the value each such reference holds: only its argument takes it (`call`).
    fixed: dict[tuple[str, str], Ref] = field(default_factory=dict)
    literals: dict[Ref, Any] = field(default_factory=dict)
    #: The guards a policy reads off each tool's result that a test can split on (`split`).
    guards: Mapping[str, tuple[_Guard, ...]] = field(default_factory=dict)
    #: The tests of a set the library names that decide a guard on each tool's result (`split`).
    named: Mapping[str, tuple[_Named, ...]] = field(default_factory=dict)
    sets: Mapping[str, Slot] = field(default_factory=dict)
    #: The test that puts a value in the set a flow rule endorses, by its sink's tool and its place.
    endorsing: Mapping[str, Mapping[int, _Endorsing]] = field(default_factory=dict)
    #: The arguments the task reads fresh, as ``(tool, argument)``: no value held before the
    #: last call that may act fills one.
    fresh: frozenset[tuple[str, str]] = frozenset()
    #: The library's postconditions: an acted one gets the block verifying before a retry.
    postconditions: tuple[Postcondition, ...] = ()
    #: The fields each tool mints, for those that mint one, where a policy names a ``per``: two
    #: of a tool's results are told apart there (`_apart`).
    mints: _Mints = field(default_factory=dict)
    #: The goal's set, which a member a result field lists is read against (`observed`).
    goal_values: Validator[Any] = anything
    #: The cells each argument takes, and the references each tool's result is read by with
    #: theirs, by the tool: read off the abstraction once a search.
    takes: dict[tuple[str, str], frozenset[int]] = field(default_factory=dict)
    #: The arguments a call of each tool fills, by the tool and the optional ones it writes.
    needed: dict[tuple[str, frozenset[str]], tuple[_Argument, ...]] = field(default_factory=dict)
    #: The states a `per` policy's instance steps to from one state on a call, by the policy's
    #: index, the tool, each binding's cells or constant, the side of a split its result lies in
    #: and the state: the call's record and result are theirs alone, so the search asks valgebra
    #: its guards once for each (`_Search.policed`).
    instance_steps: dict[tuple[Any, ...], frozenset[str]] = field(default_factory=dict)
    #: Whether each flow rule holds a value to it, by the value's origin (`_Search.ruled`).
    rulings: dict[str, tuple[bool, ...]] = field(default_factory=dict)
    #: Whether a flow rule reads more of a value than the tool that returned it, and each label
    #: made, one kept for each tool or input and what its values carry (`_Search.labeling`).
    labeled: bool | None = None
    labels: dict[tuple[str, tuple[Carried, ...]], _Label] = field(default_factory=dict)
    #: What the rules read of the values of one result beside their cells, by its tool, what its
    #: call was given and the required inputs it was read from (`_Search.read`).
    sourced: dict[_Came, tuple[object, ...]] = field(default_factory=dict)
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
    #: Whether a policy reads a result of each tool a call of which may err (`erred`).
    answered_by: dict[str, bool] = field(default_factory=dict)
    #: The place of each policy a call of a tool may move, by its name (`movers`).
    moved: dict[str, frozenset[int]] = field(default_factory=dict)
    #: Each policy's states and instances after a call, by what the step reads (`policed`).
    steps: dict[Any, Any] = field(default_factory=dict)
    #: One copy of each step `steps` holds, and of each part of a key it is held under.
    shared: dict[Any, Any] = field(default_factory=dict)
    #: The references and cells of each tool's result fields, by the name the result takes, and
    #: whether two of them, or of those a key test opens, lie in the same cells.
    results: dict[tuple[str, str], tuple[_Held, bool]] = field(default_factory=dict)
    #: Each reference `ref` made, by its variable and path.
    refs_made: dict[tuple[str, tuple[str, ...]], Ref] = field(default_factory=dict)
    #: The last state `keyed` was asked of, and its keys' cells.
    last_keyed: tuple[Any, frozenset[Any]] = (None, frozenset())
    #: The last state `twins` was asked of, and what it answered.
    last_twins: tuple[Any, Mapping[Ref, _Twin]] = (None, MappingProxyType({}))
    #: Whether a result's field is one its tool tells the goal's values by (`reported`), by the
    #: tool and the field's path.
    reports: dict[tuple[str, tuple[str, ...]], bool] = field(default_factory=dict)
    #: Each tool a policy reads, with the arguments a call of it fills (`recalled_slots`).
    slots_read: list[_Slots] | None = None
    #: The cells each of those arguments takes, in their order, and the ones each set of cells
    #: meets, read once a search (`fitting`).
    flat_slots: list[frozenset[int]] = field(default_factory=list)
    fits: dict[frozenset[int], tuple[int, ...]] = field(default_factory=dict)
    #: The calls left, by what `available` counts them of.
    counted: dict[tuple[object, ...], dict[Any, int]] = field(default_factory=dict)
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
    #: The tests that put each record of a tool's result in the goal, by the tool (`records`).
    recorded: dict[str, dict[tuple[str, ...], Any]] = field(default_factory=dict)
    #: The optional arguments an input was written into among others its set lies in alike, by
    #: the tool and the input: the one written first, then the others (`reading`).
    alike: dict[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)
    #: Each strong program `solve` found, by its identity, with where it was found: a side of the
    #: program returned is weighed again from there (`valgebra_planning._ranking._cheapest`).
    solved: dict[int, _Solved] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pending = tuple(
            (at, policy.pending) for at, policy in enumerate(self.policies) if policy.pending
        )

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
        left = self.left()
        return left.tools(self.bits(left, state), depth)

    def bits(self, left: Distances, state: _State) -> Held:
        """Return what ``state`` holds of what a return needs, as `Distances` reads it."""
        return left.held(self.fed(state), state.policed)

    def leading(self, state: _State, depth: int) -> Collection[str]:
        """Return the tools a program from ``state`` may call on a path of at most ``depth`` steps.

        Every tool until the bound cut a path, which a call to any other then says again.
        """
        if not self.cut:
            return self.contracts.keys()
        left = self.left(loose=True)
        return left.along(self.bits(left, state), depth)

    def left(self, *, loose: bool = False) -> Distances:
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

    def barred(self, state: _State) -> frozenset[Ref]:
        """Return the values a test for an argument alone put inside the goal.

        A program returns none: a value given, or a field whose members do not tell the goal's, is
        no outcome of the task for being one an argument takes, as a text spelled as an id is no
        id a tool returned. One inside the goal before the test is returned as it was, and a field
        of members that tell it is what its tool reported, whichever test parts them (`reported`).
        """
        return frozenset(
            [
                ref
                for ref, cells in state.known
                if not cells <= self.goal
                and state.cells(ref) <= self.goal
                and not self.reported(state, ref)
            ]
        )

    def reported(self, state: _State, ref: Ref) -> bool:
        """Return whether ``ref`` is a result's field whose own members tell the goal's values."""
        origin = dict(state.origins).get(ref.variable)
        if origin is None:
            return False
        key = origin, ref.path
        if key not in self.reports:
            contract = self.contracts[origin]
            self.reports[key] = any(
                slot.path == ref.path and self.telling(contract, slot) is not None
                for slot, _ in self.fields(contract)
            )
        return self.reports[key]

    def withheld(self, state: _State, held: _Held) -> frozenset[frozenset[int]]:
        """Return the cells inside the goal that no value a path may return holds, but one barred.

        A failure is remembered by them: a state holding the same cells under a value the path may
        return is another state, and one holding them under both is that other.
        """
        barred = self.barred(state) if state.known else ()
        if not barred:
            return frozenset()
        inside = [(cells, ref in barred) for ref, cells in held if cells <= self.goal]
        free = {cells for cells, kept in inside if not kept}
        return frozenset([cells for cells, _ in inside if cells not in free])

    def tools(self) -> dict[str, Tool]:
        """Return the cells of every tool, by its name (`tool`)."""
        return {name: self.tool(contract) for name, contract in self.contracts.items()}

    def tool(self, contract: Contract) -> Tool:
        """Return the cells of a tool's required arguments and fields, with those a search tests.

        The fields a key test opens are those the search holds past the tests it writes (`asks`).
        """
        guards = self.guards.get(contract.name, ())
        tested = {path for guard in guards for path, _ in guard.tests}
        # A named set narrows the field its test reads and each field below it (`below`).
        tested |= {
            path
            for test in self.named.get(contract.name, ())
            for path, _ in self.given(contract)
            if path[: len(test.path)] == test.path
        }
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
            tells=[
                cells
                for slot, cells in itertools.chain(
                    self.slots(contract), *(test.fields for test in opened)
                )
                if self.narrows(contract, slot, cells)
            ],
        )

    def values(self, cells: frozenset[int]) -> Validator[Any]:
        return union(*(self.abstraction.cells[i].values for i in sorted(cells)))

    def settled(self, state: _State) -> bool:
        """Return whether a path may end here: no policy holds an obligation open."""
        # A step into a bad state is no step (`policed`), so a pending one alone keeps a path open.
        return not self.pending or all(
            state.policed[at].isdisjoint(pending) for at, pending in self.pending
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
        if not self.flows and self.types is None and not state.reading and not self.mints:
            return None
        origins, given, mined = dict(state.origins), dict(state.given), self.types
        read = {}
        for variable in {ref.variable for ref, _ in held}:
            # Every value of one result is read alike, and so is each result a state past this one
            # still holds.
            came = (
                origins.get(variable, variable),
                given.get(variable, ()),
                state.lineage(variable) if state.reading else None,
                state.label(variable),
            )
            if came not in self.sourced:
                origin, taken, inputs, label = came
                self.sourced[came] = self.ruled(origin), self.keys(taken), inputs, label
            read[variable] = self.sourced[came]
        values = frozenset(
            [
                (cells, read[ref.variable], None if mined is None else _mined(mined, state, ref))
                for ref, cells in held
            ]
        )
        if not self.mints:
            return values
        told = [ref for ones in state.instances if ones is not None for ref in keys_of(ones)]
        # What a new value is told apart from is what one its tool minted before holds.
        return values, frozenset((ref, _mint(self.mints, origins, ref)) for ref in told)

    def apart(self, state: _State) -> instances.Apart:
        """Return whether two references hold two values, by their cells or by what mints them."""
        by_cells = _apart(state)
        if not self.mints:
            return by_cells
        origins = dict(state.origins)

        def apart(one: Hashable, other: Hashable) -> bool:
            if by_cells(one, other):
                return True
            # Two references of one field are two calls' where no two are one, as no two asked are.
            found = _mint(self.mints, origins, one)
            return found is not None and found == _mint(self.mints, origins, other)

        return apart

    def ruled(self, origin: str) -> tuple[bool, ...]:
        """Return whether each flow rule holds a value from ``origin`` to it, kept by the origin."""
        if origin not in self.rulings:
            self.rulings[origin] = tuple([flow.holds(origin) for flow in self.flows])
        return self.rulings[origin]

    def labeling(self, name: str, given: Sequence[Sequence[Carried]] = ()) -> _Label:
        """Return the label of a result of the tool ``name``, or of the task input so named.

        ``given`` holds what each value the call took carries of each rule.
        """
        carried = tuple(
            [
                relayed(flow, name, [each[at] for each in given])
                for at, flow in enumerate(self.flows)
            ]
        )
        label = self.labels.get((name, carried))
        if label is None:
            tested = [
                at
                for at, flow in enumerate(self.flows)
                if flow.implicit and told(flow, name, carried[at])
            ]
            label = self.labels[name, carried] = _Label(carried, frozenset(tested))
        return label

    def reads_labels(self) -> bool:
        """Return whether a flow rule reads what a value was read from, or the tests on it."""
        if self.labeled is None:
            self.labeled = any(flow.implicit or not flow.only for flow in self.flows)
        return self.labeled

    def carried(self, state: _State, at: int, ref: Ref) -> Carried:
        """Return what the value ``ref`` holds carries of the rule at ``at``, as `_Walk.label`."""
        label = state.label(ref.variable)
        carried = label.carried[at] if label.carried else CLEAN
        if carried.sources and lets(self.flows[at], carried):
            return CLEAN if inside(self.bound(state, ref), ANSWER) == "subset" else carried
        return carried

    def handed(self, state: _State, ref: Ref) -> list[Carried]:
        """Return what a call given the value ``ref`` holds is handed of each rule's sources."""
        found = [self.carried(state, at, ref) for at in range(len(self.flows))]
        if not any(carried.sources for carried in found):
            return found
        answer = not apart(self.bound(state, ref), HOLDS_ANSWER)
        return [carried._replace(answer=answer) for carried in found]

    def keys(self, given: Iterable[tuple[str, Ref]]) -> tuple[Ref | None, ...]:
        """Return what a call was given at each key a flow rule names, or None where nothing."""
        taken = dict(given)
        return tuple([taken.get(flow.key) for flow in self.flows if flow.key])

    def returnable(self, state: _State) -> Ref | None:
        """Return the first value ``state`` holds that a return may name inside the goal, or None.

        A value meeting the goal is returned only where it was read from each input required
        and no test alone puts it there (`barred`), one held under no cells, which no predicate
        reads, is shown inside no set, and a constant the task fixes is written into a call's
        argument, never returned.
        """
        for ref, cells in self.held(state):
            if (
                cells
                and cells <= self.goal
                and state.fed(ref.variable)
                and ref not in self.barred(state)
            ):
                return ref
        return None

    def solve(self, state: _State, depth: int, *, weak: bool) -> Block | None:
        goal = self.returnable(state)
        if goal is not None and self.settled(state):
            return Block((), Return(goal))
        held = self.held(state)
        signed = state.signature(held, stale=self.reads_staleness())
        key = (
            (signed, self.withheld(state, held)),
            self.read(state, held),
            depth,
            self.asks if weak else None,
        )
        failed, left = self.answered(key, state, depth)
        if failed:
            return None
        if depth == 0:
            self.cut += 1
            return None
        if self.expanded == self.most:
            raise _SpentError
        self.expanded += 1
        for contract in self.calling(state, goal, depth):
            found = self.call(state, contract, depth, weak=weak)
            if found is not None:
                if not weak:
                    self.solved[id(found)] = _Solved(found, state, depth, contract.name)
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
        could, and each value its policies hold an instance for lies in the failure's cells. A
        search no policy reads keeps none.
        """
        left: dict[Any, int] | None = None
        failures = self.failed.get(key)
        if not failures:
            return False, None
        if not self.reads_calls() and not any(failed.failed for _, failed in failures):
            return True, None
        leading = self.leading(state, depth)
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
            # Each count is one at least, so a call the failure could not make is more than none.
            for call, many in left.items():
                if many > had.get(call, 0):
                    break
            else:
                return True, left
        return False, left

    def available(self, state: _State, depth: int, leading: Collection[str]) -> dict[Any, int]:
        """Return how many calls of each tool a policy reads the state may still make, by kind.

        Each tool is one of ``leading``, the tools a program from here may call, and each count is
        one of calls on at most ``depth`` steps. Beside them, under no tool, is the kind of each
        value told apart, by an instance held for it or by its mint: the cells it lies in say which
        values are another. The counts are those of how many values of each kind are held, how many
        calls of each were made and the kinds of the constants the task fixes, so they are counted
        once for the states alike in these.
        """
        kinds = state.kinds(self.mints)
        made = state.calls_made(self.reads_calls(), kinds)
        many: dict[_Kind, int] = {}
        for ref, _ in self.held(state):
            kind = kinds[ref]
            many[kind] = many.get(kind, 0) + 1
        fixed = tuple([kinds[constant] for constant in self.literals])
        key = frozenset(many.items()), frozenset(made.items()), fixed, depth, frozenset(leading)
        if key not in self.counted:
            self.counted[key] = self.counting(kinds, many, made, depth, leading)
        return self.counted[key]

    def counting(
        self,
        kinds: Mapping[Ref, _Kind],
        many: Mapping[_Kind, int],
        made: Mapping[tuple[str, tuple[tuple[str, _Kind], ...]], int],
        depth: int,
        leading: Collection[str],
    ) -> dict[Any, int]:
        """Return what `available` does, of a state holding ``many`` values that made ``made``."""
        recalled = self.recalled_slots()
        counts = self.fitting(many)
        left: dict[Any, int] = {(None, kind): 1 for kind in kinds.values() if kind[1] is not None}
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
                given = tuple([(arg, kind) for arg, kind, _ in picked])
                count = math.prod([many for _, _, many in picked]) - made.get((name, given), 0)
                if count > 0:
                    left[name, given] = min(count, depth)
        return left

    def fitting(self, held: Mapping[_Kind, int]) -> list[dict[_Kind, int]]:
        """Return how many values of each kind meet each argument of `recalled_slots`, in turn."""
        counts: list[dict[_Kind, int]] = [{} for _ in self.flat_slots]
        for kind, many in held.items():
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
        held = self.held(state)
        full: dict[str, list[Ref]] = {}
        partial: dict[str, list[Ref]] = {}
        for name, slot, constant, arg, fresh in self.required(contract, frozenset(reading)):
            if constant is not None:
                # The task fixes this argument: its constant fills it, and nothing else does.
                full[name], partial[name] = [constant], []
                continue
            inside: list[Ref] = []
            meeting: list[Ref] = []
            for ref, cells in self.filling(state, slot, held, fresh=fresh):
                if not cells.isdisjoint(arg):
                    (inside if cells <= arg else meeting).append(ref)
            if not inside and not meeting:
                return None
            full[name], partial[name] = inside, meeting
        if all(full.values()) and not contract.empty():
            block = self.direct(state, contract, full, depth, weak=weak)
            if block is not None:
                return block
        if contract.name in self.endorsing:
            block = self.endorsed(state, contract, full, partial, depth, weak=weak)
            if block is not None:
                return block
        return self.tested(state, contract, partial, depth, weak=weak)

    def required(self, contract: Contract, reading: frozenset[str]) -> tuple[_Argument, ...]:
        """Return each argument a call of a tool fills, those of ``reading`` among them.

        They are the tool's and the task's alone, and a search calls each tool from most states it
        reaches, so they are read once for each set of optional arguments written.
        """
        key = contract.name, reading
        if key not in self.needed:
            needed = []
            for slot in contract.arguments:
                name = slot.path[0]
                constant = self.fixed.get((contract.name, name))
                if constant is not None:
                    needed.append(_Argument(name, slot, constant, frozenset(), fresh=False))
                elif slot.required or name in reading:
                    cells, fresh = self.taken(contract, slot), (contract.name, name) in self.fresh
                    needed.append(_Argument(name, slot, None, cells, fresh=fresh))
            self.needed[key] = tuple(needed)
        return self.needed[key]

    def fields(self, contract: Contract) -> Iterator[tuple[Slot, frozenset[int]]]:
        """Yield each field a search reads of a tool's result, those a key test opens after."""
        yield from self.slots(contract)
        for test in self.openings(contract):
            yield from test.fields

    def twins(self, state: _State) -> Mapping[Ref, _Twin]:
        """Return the class of each value ``state`` holds, and its place there.

        Two values of one result are of one class where the state tells them apart by their names
        alone: they lie in the same cells, no call that returned was given either, no policy's
        instance is held for either, and the mints, the mined types and the goal's members read the
        two alike. Exchanging them is then a structural symmetry that leaves the state as it is: it
        permutes the calls a path may make, a call is applicable exactly where its image is, and the
        states past the two are each other's images (Messa and Pereira 2026, §5.1). A call that
        failed on one is refused on the other too, by the cells they share (`repeats`), and what a
        path may return is read of each value by itself (`returnable`). So a program past a call on
        the second is, the two exchanged, a program past that call on the first, and where the
        search finds none on the first it asks nothing of the second.
        """
        if state is self.last_twins[0]:
            return self.last_twins[1]
        origins = dict(state.origins)
        named: set[object] = {ref for _, given in state.given for _, ref in given}
        named.update(*(keys_of(ones) for ones in state.instances if ones is not None))
        found: dict[Ref, _Twin] = {}
        many: Counter[object] = Counter()
        for ref, cells in state.refs:
            told: object = ref
            if ref not in named:
                mined = None if self.types is None else _mined(self.types, state, ref)
                mint = _mint(self.mints, origins, ref)
                told = ref.variable, cells, mint, mined, self.reported(state, ref)
            found[ref] = told, many[told]
            many[told] += 1
        self.last_twins = (state, found)
        return found

    def distinct(
        self, state: _State, choices: Sequence[Sequence[Ref]]
    ) -> Iterator[tuple[Ref, ...]]:
        """Yield the ways to take a value of each of ``choices``, `twins` exchanged being one way.

        The first exchanges none, so the twins are read only past a first that failed.
        """
        yield tuple([refs[0] for refs in choices])
        twins = self.twins(state)
        # A class gives a call no more values than the call takes.
        kept = [[ref for ref in refs if twins[ref][1] < len(choices)] for refs in choices]
        for picked in itertools.islice(itertools.product(*kept), 1, None):
            if not _exchanged(picked, twins):
                yield picked

    def endorsed(
        self,
        state: _State,
        contract: Contract,
        full: dict[str, list[Ref]],
        partial: dict[str, list[Ref]],
        depth: int,
        *,
        weak: bool,
    ) -> Block | None:
        """Return the call made under a test of a value into the set a flow rule endorses, or None.

        A value whose origin the rule holds, or that is not its source's latest, reaches the sink
        only inside that set. As in `tested`, a test and a call past the bound are a path cut.
        """
        for at, test in self.endorsing[contract.name].items():
            flow = self.flows[at]
            name = _set_name(test.named) if test.named else _endorsed_name(flow)
            taken = self.cells_of(name)
            # An optional argument the call leaves out is given no value.
            for ref in (*full.get(flow.argument, ()), *partial.get(flow.argument, ())):
                cells = state.cells(ref)
                if cells <= taken or cells.isdisjoint(taken):
                    continue
                # With no binding read, a rule with a key holds every value of its sources.
                if not self.ruled_out(state, at, ref) and self.current(
                    state, flow, (), ref, self.origin(state, ref)
                ):
                    continue
                if depth < _GUARD:
                    self.cut += 1
                    return None
                sides = self.guarded(state, contract, ref, taken, depth, weak=weak)
                if sides is not None:
                    read = SETS if test.named else ""
                    return Block((), Branch(ref, read, test.named, *sides, test.values))
        return None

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
                if state.paired and ref is not refs[0] and self.twins(state)[ref][1]:
                    continue
                taken = self.cells_of(_argument_name(contract.argument(name)))
                sides = self.guarded(state, contract, ref, taken, depth, weak=weak)
                if sides is not None:
                    return Block((), Branch(ref, contract.name, name, *sides))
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
        picks: Iterator[tuple[Ref, ...]] = itertools.product(*choices.values())
        if state.paired:
            picks = self.distinct(state, [*choices.values()])
        picks = itertools.islice(picks, MAX_BINDINGS)
        if self.flows:
            picks = self.unrefused(state, contract, choices, picks)
        for picked in picks:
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
            made = self.failure(state, policed, contract, bindings, result, depth, weak=weak)
            if made is None:
                continue
            call, sending, policed = made
            after = self.after(state, contract, bindings, result, policed)
            rest = self.rest(sending, after, contract, bindings, result, depth, weak=weak)
            if rest is not None:
                return Block((call, *rest.calls), rest.end)
        return None

    def unrefused(
        self,
        state: _State,
        contract: Contract,
        choices: Mapping[str, Sequence[Ref]],
        picks: Iterator[tuple[Ref, ...]],
    ) -> Iterator[tuple[Ref, ...]]:
        """Yield each of ``picks`` taking no value a flow rule refuses whatever the others are.

        A rule with no endorsed set refuses at its sink every value whose origin it holds, so a
        call taking one is on no path, and is left out before it is built (`flowing`).
        """
        refused = [
            (at, {ref for ref in refs if self.ruled_out(state, rule, ref)})
            for rule, flow in enumerate(self.flows)
            if flow.tool == contract.name and flow.endorsed is None
            for at, (name, refs) in enumerate(choices.items())
            if name == flow.argument
        ]
        for picked in picks:
            for at, refs in refused:
                if picked[at] in refs:
                    break
            else:
                yield picked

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

        Read by the tool's output set (`policed`), a transition some results alone take is taken
        possibly, so a call it alone allows is never made after it. Tested, each side of the guard
        is a case, as an observation splits a belief execution tree (Bertoli et al. 2006, Def.
        3.6): the result is held inside the guard on one side and outside it on the other, and each
        policy is stepped on that side's set, so the transition is taken surely or never there. A
        guard of several fields is a test of each in turn, the next on the side the last one holds
        on, and outside it wherever one fails. No test is written of a field every value of which
        lies inside, nor of a guard every result meets, which the call has taken. A guard no
        listing tests is split on by each set the library names that decides it (`_deciding`),
        whose two sides are the results inside that set and outside it.
        """
        for sets, tests in self.cuts(contract, result):
            written = [test for test in tests if not test.sure]
            # Where no value of some field lies inside, the side the guard holds on is no path.
            if (
                not written
                or not all(test.inside for test in tests)
                or any(self.parts(test.cells, test.values) for test in written)
                or self.untestable(after, written, depth, weak=weak)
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
        The call and each test written take a step. A weak program goes on from any side and stops
        on each other one nothing reaches the goal from, as an observation splits the belief into
        cases a program is written for apart (Bertoli et al. 2006, Def. 3.6): a guard on what a
        policy refuses past goes on where it fails.
        """
        found: list[tuple[Block | None, _State, int]] = []
        for side, left in _past(met, missed, written, depth):
            block = self.solve(side, left, weak=weak)
            if block is None and not weak:
                return None
            found.append((block, side, left))
        if not any(block for block, *_ in found):
            return None
        tests = [*reversed(written)]
        program: Block | None = None
        # The tests are written inside out: the side every one holds on, then each one fails on.
        for test, (block, side, left) in zip([*tests[:1], *tests], found, strict=True):
            ending = self.stopping(side, test.ref, left) if block is None else block
            if ending is None:
                return None
            program = ending if program is None else Block((), test.branch(program, ending))
        return program

    def untestable(
        self, after: _State, written: Sequence[_Told], depth: int, *, weak: bool
    ) -> bool:
        """Return whether the tests ``written`` of a guard take more steps than ``depth`` leaves.

        The call and each test take a step. A side with none past them only returns: where it holds
        no value a return names inside the goal, the bound cuts that path, and where a strong
        program is cut past every test, or a ``weak`` one on each side, the cut is counted before
        any policy is stepped for it, as `solve` counts it at the bound.
        """
        steps = 1 + len(written)
        if depth != steps:
            return depth < steps
        sides = itertools.islice(_past(after, after, written, depth), None if weak else 1)
        if any(left or self.returnable(side) for side, left in sides):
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
            ] + [
                (test.parts, [self.naming(test, result, held)])
                for test in self.named.get(contract.name, ())
            ]
        return self.told[key]

    def naming(
        self, test: _Named, result: str, held: Mapping[tuple[str, ...], frozenset[int]]
    ) -> _Told:
        """Return the test of a named set of a field ``held`` of a call's result, by its cells."""
        ref, name = self.ref(result, test.path), test.slot.path[0]
        cells, fields = held[test.path], {self.ref(result, path): held[path] for path in held}
        taken = self.cells_of(_set_name(name))
        below = tuple(self.below(test.slot, ref, fields).items())
        return _Told(ref, cells, cells & taken, named=name, below=below)

    def below(
        self, slot: Slot, ref: Ref, held: Mapping[Ref, frozenset[int]]
    ) -> dict[Ref, frozenset[int]]:
        """Return the cells each field of ``ref`` holds where ``ref`` lies in the set of ``slot``.

        A field lies in a cell on some value of the set where the set meets the records carrying a
        member of the cell there, so a cell valgebra proves it apart from holds none.
        """
        depth = len(ref.path)
        return {
            one: frozenset(
                i
                for i in cells
                if not apart(
                    slot.values, _carrying(one.path[depth:], self.abstraction.cells[i].values)
                )
            )
            for one, cells in held.items()
            if one.variable == ref.variable and one.path[:depth] == ref.path and one != ref
        }

    def taken_by(self, end: Branch) -> frozenset[int]:
        """Return the cells the set a test reads takes: a tool's argument's, or a named set's."""
        if (contract := self.contracts.get(end.tool)) is not None:
            return self.taken(contract, contract.argument(end.argument))
        return self.cells_of(_set_name(end.argument))

    def narrowed_by(
        self, end: Branch, held: Mapping[Ref, frozenset[int]]
    ) -> tuple[dict[Ref, frozenset[int]], dict[Ref, frozenset[int]]]:
        """Return the cells each side of a test leaves the values it narrows.

        A test for a key or against members leaves its value none, as no cells tell its sides
        apart, and one against members leaves each record holding the value none where it holds, as
        it may put that record in the goal (`_recorded`).
        """
        if not end.tool:
            none: frozenset[int] = frozenset()
            path = end.ref.path if end.values else ()
            around = [Ref(end.ref.variable, path[:steps]) for steps in range(len(path))]
            return dict.fromkeys([*around, end.ref], none), {end.ref: none}
        cells, taken = held.get(end.ref, frozenset()), self.taken_by(end)
        then = {end.ref: cells & taken}
        if end.tool not in self.contracts:
            then |= self.below(self.sets[end.argument], end.ref, held)
        return then, {end.ref: cells - taken}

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
        2003, Def. 2.10). A weak program going on there is searched only where a policy holds an
        obligation the stop may not leave open, as on the side lacking a key (`lacking`), and
        where it finds none the calls that settle it come before the stop. The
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
                found = self.carried_in(after, contract, result, depth, slot, weak=weak)
                if found is not None:
                    return found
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
            otherwise = self.missing(after.narrowed(ref, cells - tested), ref, depth - 2, weak=weak)
            if otherwise is not None:
                sides = (otherwise, then) if negated else (then, otherwise)
                return Block((), Branch(ref, "", "", *sides, values, negated=negated))
        return None

    def missing(self, state: _State, ref: Ref, depth: int, *, weak: bool) -> Block | None:
        """Return the program where a test of ``ref`` into the goal fails, as `observed` has it."""
        otherwise = self.solve(state, depth, weak=False)
        if otherwise is None and weak:
            if not self.settled(state):
                otherwise = self.solve(state, depth, weak=True)
            otherwise = otherwise or self.stopping(state, ref, depth)
        return otherwise

    def carried_in(
        self,
        after: _State,
        contract: Contract,
        result: str,
        depth: int,
        record: Slot,
        *,
        weak: bool,
    ) -> Block | None:
        """Return the tests that put a record of the call's result in the goal (`_recorded`).

        The side every test holds on returns the record, and each other, a case the observation
        parts (Bertoli et al. 2006, Def. 3.6), is as `observed` has the one a field's test fails on.
        A test takes a step, as one of a guard does (`sides`).
        """
        tests = self.records(contract).get(record.path)
        if tests is None:
            return None
        if depth < _GUARD + len(tests) - 1:
            self.cut += 1
            return None
        told = []
        for path, values in tests:
            ref = self.ref(result, path)
            cells = after.cells(ref)
            told.append(
                _Told(ref, cells, self.inside_of((contract.name, path), cells, values), values)
            )
        if any(self.parts(test.cells, test.values) for test in told):
            return None
        whole = self.ref(result, record.path)
        met = after.narrowed(whole, after.cells(whole) & self.goal)
        (state, left), *missed = _past(met, after, told, depth)
        program = self.solve(state, left, weak=weak)
        for test, (state, left) in zip(reversed(told), missed, strict=True):
            if program is None:
                return None
            otherwise = self.missing(state, test.ref, left, weak=weak)
            program = None if otherwise is None else Block((), test.branch(program, otherwise))
        return program

    def narrows(self, contract: Contract, slot: Slot, cells: frozenset[int]) -> bool:
        """Return whether a test of members may part what meets the goal from the rest."""
        meets = bool(cells & self.goal) and not cells <= self.goal
        return meets and (
            self.telling(contract, slot) is not None or slot.path in self.records(contract)
        )

    def records(
        self, contract: Contract
    ) -> dict[tuple[str, ...], tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...]]:
        """Return the tests that put each record of a tool's result in the goal, read once."""
        if contract.name not in self.recorded:
            self.recorded[contract.name] = _recorded(contract, self.goal_values)
        return self.recorded[contract.name]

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
            after = after.under(result)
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
        marked = after.under(result)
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
            marked = after.under(result)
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
        neither finds one and the side holds an obligation open, the program is weak, or settles
        it before the stop. Elsewhere
        the side stops, though a weak program going on would dominate the stop as the test does:
        the search returns the first program each opening finds, and a side going on makes a
        program of a branch tried first, which stands before one the ranking puts first
        (`valgebra_planning._ranking._ranked`).
        """
        program = self.solve(state, depth, weak=False)
        if program is None and beside is not None:
            program = beside(self)
        if program is None and not self.settled(state):
            program = self.solve(state, depth, weak=True)
        if program is None:
            return self.stopping(state, record, depth, beside)
        return program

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
    ) -> tuple[Call, _State, _Policed] | None:
        """Return the call with what it does on an error, or None where nothing covers one.

        Beside it are the state its last attempt is made from and the policies once it returned:
        a retried call may have been made more than once. A tool that is read-only or idempotent is
        retried where its rules admit each attempt (`_Search.retried`). Any other call gets a block
        searched from the state before the call, the call itself excluded, and a weak program may
        stop there on the value the call was given, or, given none, on another the path holds or at
        the error itself (`unhandled`). A tool whose contract `refuses` errs whatever ``errors``
        says and is never retried, a strong solution being strong of the outcomes the model
        holds (Cimatti et al. 2003, Def. 2.1, Def. 2.10). ``state`` is the state the call is
        made from and ``policed`` the policy states its result leaves.
        """
        tool = contract.name
        if not self.errors and not contract.refuses:
            return Call(tool, bindings, result), state, policed
        if contract.idempotent and not contract.refuses:
            ruled = self.policies or self.flows or self.fresh
            kept = self.retried(state, policed, contract, bindings) if ruled else (state, policed)
            if kept is not None:
                return Call(tool, bindings, result, retry=True), *kept
        # A tool that answered with an error may still have acted, so the block run then starts
        # from either set of policy states, built here, where a block reads it.
        without = self.failing(self.erred(state, policed, contract, bindings), contract, bindings)
        if weak and (checked := self.checked(without, contract, bindings, depth)) is not None:
            return Call(tool, bindings, result, on_error=checked), state, policed
        fallback = self.solve(without, depth - 1, weak=weak)
        if fallback is None and weak:
            fallback = self.stopped(without, bindings, depth - 1)
            if fallback is None:
                bare = self.unhandled(without, Call(tool, bindings, result), depth - 1)
                return None if bare is None else (bare, state, policed)
        if fallback is None:
            return None
        return Call(tool, bindings, result, on_error=fallback), state, policed

    def retried(
        self,
        state: _State,
        policed: _Policed,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
    ) -> tuple[_State, _Policed] | None:
        """Return what a call made again is sent from and leaves, or None where a rule refuses one.

        Each attempt past the first is a call from the state an error of the one before leaves, as
        the verifier walks it: a value a rule reads fresh was read before that one may have acted,
        and a policy may take it into a bad state, a yes given for one call being spent. Under a
        key the attempts are one call (Liu et al. 2026, §3.2).
        """
        if contract.idempotency_key:
            return state, policed
        # What an attempt changes that a rule reads of the next is what it withdraws, and the
        # states of a policy: one that moves none of them is sent again as it was sent.
        if "readOnlyHint" not in contract.hints or any(
            flow.withdraws(contract.name, contract.hints) for flow in self.flows
        ):
            left = self.failing(state, contract, bindings)
            if any(
                (contract.name, name) in self.fresh and ref.variable in left.stale
                for name, ref in bindings
            ) or not self.flowing(left, contract, bindings):
                return None
        # An attempt that adds no state to those the one before was made from is every later one.
        sending = state
        for _ in range(ATTEMPTS - 1):
            before = self.erred(sending, policed, contract, bindings)
            if before == sending:
                break
            after = self.policed(before, contract, bindings)
            if after is None:
                return None
            sending, policed = before, after
        return sending, policed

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

        A stop names a value the program holds, never a constant the task fixes.
        """
        held = [ref for _, ref in bindings if ref not in self.literals]
        return self.stopping(state, held[0], depth) if held else None

    def unhandled(self, state: _State, call: Call, depth: int) -> Call | None:
        """Return ``call`` ending, where it errs, in a stop on a value the path holds, or None.

        The stop names the last result the path holds, else the task's first input by name, each
        a value the program holds, where a constant the call was given is not. Where the path
        holds neither, the error ends the run, a terminal state outside the goal, which a weak
        solution may leave (Cimatti et al. 2003, Def. 2.7, Def. 2.10), unless a program toward a
        later goal takes its place. Neither is written where a policy holds an obligation open
        that no call settles, and both only in the last pass a search makes, so a block a later
        pass finds stands before them.
        """
        if not self.final:
            return None
        ref = Ref(state.origins[-1][0]) if state.origins else self.given_input
        if ref is None and self.settled(state):
            return replace(call, on_error=self.filled(state, depth))
        stop = self.stopping(state, ref, depth)
        return None if stop is None else replace(call, on_error=stop)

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
            found = self.failure(state, policed, reader, reading, read, left, weak=True)
            if found is None:
                continue
            made, _, policed = found
            seen = self.after(state, reader, reading, read, policed).under(read)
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
        left = self.erred(state, policed, contract, bindings)
        stop = self.stopped(left, bindings, depth - 1)
        if stop is None:
            return None
        after = self.after(state, contract, bindings, result, policed)
        rest = self.solve(after, depth - 1, weak=True)
        if rest is None:
            return None
        return Block((Call(contract.name, bindings, result, on_error=stop), *rest.calls), rest.end)

    def stopping(
        self, state: _State, ref: Ref | None, depth: int, beside: _Beside | None = None
    ) -> Block | None:
        """Return what a weak program does where it would stop on ``ref``, or None.

        Where the task accepts a goal after this search's, a program toward it from here takes
        the stop's place, a strong one first; otherwise the path stops, naming its cells. Any set
        of states is a goal (Cimatti et al. 2003, Def. 2.9), so a program each path of which
        returns in one of the task's goals is a strong solution for their union (Cimatti et al.
        2003, Def. 2.10), as one table is strong for one goal and weak for a part of it (Cimatti
        et al. 2003, Ex. 2.12). Where a policy holds an obligation open the path may not end, so
        the calls that settle it come before the stop (`_Ending`), and there is no program where
        none does. A path that holds no value has no ``ref``, and stops on what the last of those
        calls returned.
        """
        filled = self.filled(state, depth, beside)
        if filled is not None:
            return filled
        if ref is not None and self.settled(state):
            return self.stop(state, ref)
        if not self.settlers:
            self.settlers.append(_ending(self))
        (settler,) = self.settlers
        settler.on, cut = ref, settler.cut
        found = settler.ended(state, depth)
        self.cut += settler.cut - cut
        return found

    def stop(self, state: _State, ref: Ref) -> Block:
        """Return a stop on ``ref``, whose cells it leaves uncovered.

        A value no argument and no goal reads is held under none.
        """
        stop = Stop(ref)
        self.stops[id(stop)] = dict(state.refs).get(ref, frozenset())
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
        taken: frozenset[int] = frozenset().union(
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
        ref: Ref,
        taken: frozenset[int],
        depth: int,
        *,
        weak: bool,
    ) -> tuple[Block, Block] | None:
        """Return the sides of a test of ``ref`` into the cells ``taken``, or None.

        The call is made on the side the test holds on, and a program goes on from the other.
        """
        inside, outside = state.tested_for(ref, taken)
        if self.cut and contract.name not in self.reaching(inside, depth - 1):
            return None
        # The narrowed value now fills its argument; another still overlapping is guarded in turn,
        # inside this branch. A tool no value is a result of is not called there.
        if contract.empty():
            then = self.solve(inside, depth - 1, weak=weak)
        else:
            then = self.call(inside, contract, depth - 1, weak=weak)
        if then is None:
            return None
        otherwise = self.solve(outside, depth - 1, weak=weak)
        if otherwise is None and weak:
            otherwise = self.stopping(outside, ref, depth - 1)
        return None if otherwise is None else (then, otherwise)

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
        does. A test and the call past it take a step each.
        """
        if depth < _GUARD:
            return None
        sides = state.tested_for(ref, self.taken(contract, contract.argument(name)))
        found = [(side, self.solve(side, depth - 1, weak=True)) for side in sides]
        if not any(block for _, block in found):
            return None
        then, otherwise = (
            self.stopping(side, ref, depth - 1) if block is None else block for side, block in found
        )
        if then is None or otherwise is None:
            return None
        return Block((), Branch(ref, contract.name, name, then, otherwise))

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
        *,
        unread: bool = False,
    ) -> _Policed | None:
        """Return each policy's states and instances after the call, or None if one may turn bad.

        A policy with ``per`` steps its instances as the walk does, each by the references
        holding its value (`valgebra_planning._instances`): two references hold one value only
        where their cells meet, the cells partitioning every value. ``result`` is the set the
        result lies in on one side of a split, and otherwise it lies in the tool's output set, so
        a guard every result meets is taken surely, and one no result meets never. An ``unread``
        result may be any of those, or none.
        """
        movers = self.movers(contract)
        if not movers:
            return state.policed, state.instances
        # A side of a split on the result is the one set at each call of the tool (`cuts`), so its
        # step is asked again as the step on every result is.
        call = (
            contract.name,
            tuple(
                [
                    (name, ref if ref in self.literals else state.cells(ref))
                    for name, ref in bindings
                ]
            ),
            _NO_ANSWER if unread else result,
        )
        # The steps read the state through the policies' states and instances, the call and the
        # cells of each key an instance is told apart by, so a step asked again is read back.
        kept = (
            state.policed,
            state.instances,
            call,
            bindings,
            self.told_apart(state, bindings) if self.mints else self.keyed(state),
        )
        if kept in self.steps:
            return self.steps[kept]
        argued = self.argued(state, bindings)
        answers = contract.returns
        result = None if unread else answers if result is None else result
        apart = self.apart(state)
        given = dict(bindings)
        after, moved = [], []
        for at, (policy, held) in enumerate(zip(self.policies, state.policed, strict=True)):
            ones = state.instances[at] if state.instances else None
            if at not in movers:
                after.append(held)
                moved.append(ones)
                continue
            if ones is None:
                after.append(
                    policy.step(
                        held, contract.name, argued(), contract.hints, result, answers=answers
                    )
                )
                moved.append(None)
                continue

            def step(
                states: frozenset[str], policy: Policy = policy, at: int = at
            ) -> frozenset[str]:
                cached = at, call, states
                if cached not in self.instance_steps:
                    self.instance_steps[cached] = policy.step(
                        states,
                        contract.name,
                        argued(),
                        contract.hints,
                        result,
                        answers=answers,
                        instance=True,
                    )
                return self.instance_steps[cached]

            def loose(states: frozenset[str], policy: Policy = policy) -> frozenset[str]:
                return policy.step(
                    states, contract.name, argued(), contract.hints, result, answers=answers
                )

            per = policy.per
            key = (
                instances.carried(per, given)
                if isinstance(per, tuple)
                else given.get(per, instances.NO_VALUE)
            )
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
        # Most steps stored equal one stored before, and each is kept for the rest of the search:
        # one copy of each, and of each call, binding and key cells it is stored under, keeps no
        # more for the collector to walk than the steps that differ.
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

    def told_apart(
        self, state: _State, bindings: tuple[tuple[str, Ref], ...]
    ) -> frozenset[tuple[Any, Any]]:
        """Return `keyed` of ``state``, with what mints each key and each value bound.

        A name is one tool's result on one path and another's on another, so a step kept is read
        back only where the same tools mint the same names (`_Search.apart`).
        """
        keyed, origins = self.keyed(state), dict(state.origins)
        refs = {ref for ref, _ in keyed}.union(ref for _, ref in bindings)
        return keyed | {(ref, _mint(self.mints, origins, ref)) for ref in refs}

    def movers(self, contract: Contract) -> frozenset[int]:
        """Return the place of each policy a call of the tool may move.

        One every transition of which either reads no such call or leads back to its own state is
        left as it was, whatever the call's arguments and result, so no step of it is asked.
        """
        found = self.moved.get(contract.name)
        if found is None:
            found = self.moved[contract.name] = frozenset(
                at
                for at, policy in enumerate(self.policies)
                if policy.moved_by(contract.name, contract.hints)
            )
        return found

    def erred(
        self,
        state: _State,
        policed: _Policed,
        contract: Contract,
        bindings: tuple[tuple[str, Ref], ...],
    ) -> _State:
        """Return ``state`` held as an error of a call leaves it, ``policed`` where it returned.

        The call may not have acted, may have acted with its result unread, and may have returned:
        the walk holds each (`_Walk.sent`).
        """
        name = contract.name
        if name not in self.answered_by:
            self.answered_by[name] = bool(result_guards(self.policies, name, contract.hints))
        if self.answered_by[name]:
            policed = self.policed(state, contract, bindings, unread=True) or policed
        return self.either(state, policed)

    def either(
        self,
        state: _State,
        policed: tuple[tuple[frozenset[str], ...], tuple[Instances | None, ...]],
    ) -> _State:
        """Return the state a call's error leaves: before the call or after it, either."""
        if policed == (state.policed, state.instances):
            return state
        states, ones = policed
        either = tuple(a | b for a, b in zip(state.policed, states, strict=True))
        if not state.instances:
            return state._replace(policed=either)
        apart = self.apart(state)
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
        found = self.results.get((contract.name, result))
        if found is None:
            fields = [cells for _, cells in self.fields(contract)]
            found = self.results[contract.name, result] = (
                tuple((Ref(result, path), cells) for path, cells in self.given(contract)),
                len({*fields}) < len(fields),
            )
        results, paired = found
        # A call that mints a value returns another when made again.
        again = contract.name in self.mints
        made = state.made if again else state.made | {(contract.name, bindings)}
        stale = state.stale
        if "readOnlyHint" not in contract.hints:
            # A call that may act may change what every value held so far read, so a read-only
            # call made before it reads something new when made again (Mansoor et al. 2026, §4.1).
            if self.reads_staleness():
                stale |= {ref.variable for ref, _ in self.held(state)}
            made = frozenset(
                (tool, given)
                for tool, given in made
                if "readOnlyHint" not in self.contracts[tool].hints
            )
        sources = state.sources
        if state.reading:
            inputs: frozenset[str] = frozenset().union(
                *(state.lineage(ref.variable) for _, ref in bindings)
            )
            sources = (*sources, (result, inputs))
        labels = state.labels
        if self.flows and self.reads_labels():
            given = [self.handed(state, ref) for _, ref in bindings]
            labels = (*labels, (result, self.labeling(contract.name, given)))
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
            self.withdrawn(state, contract) if self.flows else (),
            state.reading,
            state.read | ({ref.variable for _, ref in bindings} & state.reading),
            ones,
            sources,
            state.known,
            state.paired or paired,
            labels,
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

    def origin(self, state: _State, ref: Ref) -> str | None:
        """Return where a value came from: the tool it is a result of, its input, or None.

        A constant the task fixes comes from no tool and no input, whatever a source is named: its
        reference, `constant:N`, is no origin.
        """
        return None if ref in self.literals else state.origin(ref)

    def ruled_out(self, state: _State, at: int, ref: Ref) -> bool:
        """Return whether the rule at ``at`` holds the value ``ref`` holds, by what it carries."""
        flow = self.flows[at]
        carried = CLEAN if flow.only else self.carried(state, at, ref)
        return told(flow, self.origin(state, ref), carried)

    def flowing(
        self, state: _State, contract: Contract, bindings: tuple[tuple[str, Ref], ...]
    ) -> bool:
        """Return whether every flow rule lets this call's arguments reach it."""
        for at, flow in enumerate(self.flows):
            if flow.tool != contract.name:
                continue
            if at in state.tested:
                return False
            for name, ref in bindings:
                if name != flow.argument:
                    continue
                origin = self.origin(state, ref)
                if not self.ruled_out(state, at, ref) and self.current(
                    state, flow, bindings, ref, origin
                ):
                    continue
                if flow.endorsed is None:
                    return False
                if self.bound(state, ref).relation_to(flow.endorsed) != "subset":
                    return False
        return True


def _exchanged(picked: Iterable[Ref], twins: Mapping[Ref, _Twin]) -> bool:
    """Return whether a call's values are another call's, those of a class exchanged.

    Of the calls that exchanging a class's values makes of one, the search tries the one giving the
    class's values in their order, each first where the one before it was given.
    """
    met: Counter[object] = Counter()
    for ref in picked:
        told, at = twins[ref]
        if at > met[told]:
            return True
        met[told] += at == met[told]
    return False


def _keyed(state: _State) -> frozenset[Any]:
    """Return the cells of each key a policy's instances are told apart by."""
    keys = [key for ones in state.instances if ones is not None for key in keys_of(ones)]
    if not keys:
        return frozenset()
    held = dict(state.refs)
    return frozenset((key, held.get(key)) for key in keys)


def _mint(mints: _Mints, origins: Mapping[str, str], ref: Hashable) -> Mint | None:
    """Return the field of a tool that minted the value ``ref`` holds, or None where none did.

    ``origins`` is the tool each variable's result came from.
    """
    if not mints or not isinstance(ref, Ref):
        return None
    tool = origins.get(ref.variable)
    if tool is None or ref.path not in mints.get(tool, ()):
        return None
    return Mint(tool, ref.path)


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


class _Ending(_Search):
    """A search toward a state a path may end in, each path of its program stopping there.

    Any set of states is a goal (Cimatti et al. 2003, Def. 2.9), and here it is those no policy
    holds an obligation open in, whatever values they hold: so ``goal`` holds no cell, and no test
    of a result reads one into it. A stop names ``on``, or where the path held no value before it,
    the last result.
    """

    __slots__ = ("on", "owed")

    def __init__(self, **shared: Any) -> None:
        super().__init__(**shared)
        self.on: Ref | None = None
        #: Each policy whose obligation the search found no way to settle, by its place, with the
        #: states it was held in.
        self.owed: dict[int, frozenset[str]] = {}

    def ended(self, state: _State, depth: int) -> Block | None:
        """Return a program from ``state`` to a stop, or None, unsearched where no path ends.

        Every path of it settles, so it is a strong program, and no weak search finds more: past a
        test of a key, or a call that failed, the policies hold what they held before or more, so
        what settles them there settles them without. The fewest steps to an end is read no higher
        than any path takes, so a count of none says that none does at any bound (Canonaco et al.
        2026, §5.4).
        """
        left = self.left()
        never = left.least(self.bits(left, state)) == NEVER
        found = None if never else self.solve(state, depth, weak=False)
        if found is None:
            for at, pending in self.pending:
                if owed := state.policed[at] & pending:
                    self.owed[at] = self.owed.get(at, frozenset()) | owed
        return found

    def solve(self, state: _State, depth: int, *, weak: bool) -> Block | None:
        """Return a stop where ``state`` holds no obligation open, else a program toward one."""
        if self.settled(state):
            return self.stop(state, self.on or Ref(state.origins[-1][0]))
        return super().solve(state, depth, weak=weak)

    def bits(self, left: Distances, state: _State) -> Held:
        """Return what ``state`` holds, a value to end on among it: the policies alone are left."""
        now, later = super().bits(left, state)
        return now | GOAL, later


def _ending(search: _Search) -> _Ending:
    """Return a search toward a state a path of ``search`` may end in.

    Its goal holds no cell, so it writes no test into one and shares every set ``search`` reads,
    but not the steps left to an end, nor a failure to reach one. Being strong, it tests no key.
    """
    shared: dict[str, Any] = {
        one.name: getattr(search, one.name) for one in fields(search) if one.init
    }
    shared |= {"goal": frozenset(), "failed": {}, "distances": {}, "asks": 0, "expanded": 0}
    return _Ending(**shared)


def _past(
    met: _State, missed: _State, written: Sequence[_Told], depth: int
) -> Iterator[tuple[_State, int]]:
    """Yield each side of the tests ``written`` of a guard: its state, and the steps left there.

    First the side every test holds on, from ``met``, then the one each fails on where those
    before it hold, from ``missed``, the last test's first. The call and each test take a step.
    Each is read as it is asked for, as most sides past the first are asked for by nothing.
    """
    for test in written:
        met = test.holds(met)
    yield met, depth - 1 - len(written)
    for at, test in reversed([*enumerate(written)]):
        side = test.fails(missed)
        for passed in written[:at]:
            side = passed.holds(side)
        yield side, depth - 2 - at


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
