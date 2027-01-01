"""Policies over the calls a program makes: automata whose guards are valgebra sets.

A policy is a symbolic automaton over call events (D'Antoni and Veanes 2017, Def. 1): a transition
fires on a call to its tool whose argument record lies in its guard, a JSON Schema the
companion reads into a set. Some states are bad: reaching one is a violation, and a bad state
is never left. Some are pending: a path may pass through one and must not end in one, an
obligation still open, as a notice owed after a booking. A call no guard of the current state
matches keeps that state. It states what a domain policy says
in prose (τ-bench, Yao et al. 2024, §3), and what a trace rule checks one prefix at a time
(AgentLTL, Elkoussy and Perez 2026, §3.4), as a set a whole program is decided against before it
runs.

Statically, a program's every path steps the automaton with the argument records it may pass: a
guard is taken surely where valgebra proves the record inside it, never where it proves them
disjoint, and possibly otherwise. A state's transitions on one call are read in file order, each
on what the earlier ones leave, as the monitor takes the first whose guards hold: the walk reads
the deterministic automaton the list is, whose guards from one state meet in nothing (D'Antoni
and Veanes 2017, §2). A path ending in a bad or a pending state surely refutes the
program, possibly leaves it undecided, and no path ending in one proves it; a bad state never
left makes ending in one the same as reaching one. Every path of a program ends, a loop's after
any number of items, so an obligation is decided over the whole program before it runs, where a
monitor reading a run's prefix cannot decide it (Bauer et al. 2011, Def. 3.4). At run time the
same automaton is a monitor stepping on concrete records, and reading the pending states when
the run ends.

A policy reads one program's calls in order. With no ``per`` it carries no value from one call to
another, so a rule about the same parcel across two calls is read as a rule about any two calls: a
program approving one parcel and booking another passes a rule that a booking follows its own
parcel's approval. A rule that a call takes a value another returned is a flow rule with
``only`` (`valgebra_planning.flows`).

A policy naming an argument in ``per`` is a parametric property, one instance of the automaton
per value that argument takes, each checked on its own slice of the trace (Roşu and Chen 2012,
Def. 12): a call carrying the argument is an event of the instance its value names alone, and a
call not carrying it an event of every instance (Roşu and Chen 2012, Def. 11), so "each object
is confirmed before it is grasped" holds of each object, as Agent-C binds a file read to the
file opened before it (Kamath et al. 2025, §5.1). One naming several has an instance per tuple of
their values, and a call is an event of each instance its values agree with: a yes to hand a mug to
Anna is one for that pair, and a mug put down is an event of the pairs of the mug. The monitor
holds the instances at run time, and the walk and the planner hold them by the names holding each
value (`valgebra_planning._instances`).

A state may lapse (`Lapse`): it is left for a named state once it was held its seconds, with no
call. The monitor reads it by a clock at each event. The walk reads no time and takes no lapse, and
a link that rests on one not coming due names the timing (`valgebra_planning.verify`).
"""

from __future__ import annotations

import functools
import json
import math
import operator
import sys
import time
from collections.abc import Callable, Container, Iterable, Mapping, MutableSequence, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from difflib import get_close_matches
from itertools import combinations
from types import GenericAlias
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias

from valgebra_planning._valgebra import (
    ANNOTATIONS,
    JSON,
    Unsupported,
    Validator,
    compile_schema,
    intersection,
    json_key,
    union,
)
from valgebra_planning.contracts import (
    MCP_HINTS,
    Contract,
    emptiness,
    inside,
    keys_read,
    meet,
    reason_of,
    refused_at,
    scope_of,
)
from valgebra_planning.program import quoted, spelled

if TYPE_CHECKING:
    from valgebra_planning._orders import Race, Reading, Sent

__all__ = [
    "Lapse",
    "Monitor",
    "Policy",
    "Reach",
    "Report",
    "Snapshot",
    "Span",
    "Transition",
    "listings",
    "read_policy",
]

Reach = Literal["never", "possibly", "surely"]
#: A set of argument records and one of results: the pairs of a record and a result they hold.
_Pair: TypeAlias = tuple[Validator[Any], Validator[Any]]

#: How many answers `_taken_after` keeps, and `_answered_after` as many: whether a guard is taken
#: after the ones before it.
_STEPS = 1024

#: The clock of each platform that counts the time its host spends suspended, by `sys.platform`:
#: Linux's ``CLOCK_BOOTTIME``, as its ``CLOCK_MONOTONIC``, `time.monotonic`, counts none of it
#: (clock_gettime(2)), and macOS's ``CLOCK_MONOTONIC``, which goes on while the system is asleep,
#: as the ``mach_absolute_time`` `time.monotonic` reads there does not.
_SUSPENDED = {"linux": "CLOCK_BOOTTIME", "darwin": "CLOCK_MONOTONIC"}


def _counting_suspend(platform: str) -> Callable[[], float]:
    """Return the clock a policy's lapses are read by on ``platform`` where none is given.

    A lapse bounds the time since an event in the world (Bauer et al. 2011, Def. 4.2), and a host
    may sleep while a state is held, so the clock is one counting the time the host is suspended
    where the platform has one; elsewhere, Windows among them, it is `time.monotonic`.
    """
    name = _SUSPENDED.get(platform)
    if name is None:
        return time.monotonic
    return functools.partial(time.clock_gettime, getattr(time, name))


#: The clock a policy's lapses are read by where none is given, in seconds (`_counting_suspend`).
LAPSE_CLOCK = _counting_suspend(sys.platform)

#: A time by a monitor's clock, in seconds, as the earliest and the latest it may be: one time
#: where it was read, and two where an order of calls leaves when a state was entered open, the
#: latest an infinity while the call that enters it may still act.
Span: TypeAlias = "tuple[float, float]"


class Snapshot(NamedTuple):
    """A monitor's states, as `Monitor.snapshot` returns them and `Monitor.restore` takes them."""

    state: str
    #: The others the run may be in, and those held before the call observed last.
    also: frozenset[str]
    before: frozenset[str]
    #: The value it is the instance of, and each instance's states, by its value.
    value: str
    instances: dict[object, Snapshot]
    #: When the states held, and those before that call, were entered, and when it was made.
    entered: dict[str, frozenset[Span]]
    earlier: dict[str, frozenset[Span]]
    called: Span


#: What `Monitor.stepped` is given in place of a result for a call made and not yet returned.
_UNRETURNED: Any = object()

#: The state of a monitor, read of each instance.
_STATE = operator.attrgetter("state")

#: What `Monitor.last` holds where the call it read last stepped every instance, and what a tuple
#: of values holds for a name no call gave.
_EVERY: Any = object()
#: The values one policy's instances are told apart by in a proof, at most, on a path.
KEYS = 6


@dataclass(frozen=True, slots=True)
class Transition:
    """From ``source`` to ``target`` on a call to ``tool`` whose arguments lie in ``guard``.

    With ``hint`` set and ``tool`` empty, the call is to any tool whose annotations give that hint,
    ``destructiveHint`` or another, MCP's default read where a tool sets none, so a tool setting
    no annotation is destructive: a hint its server gives, untrusted unless the server is.
    """

    source: str
    tool: str
    guard: Validator[Any]
    target: str
    hint: str = ""
    #: The set the call's result must lie in, for a transition taken when the result arrives;
    #: None for one taken when the call is made.
    result: Validator[Any] | None = None
    #: The JSON Schema ``result`` compiles from, which the planner reads a test off.
    result_schema: object = None
    #: The JSON Schema ``guard`` compiles from, which `check` reads the keys of; None where the
    #: transition writes none, or its guard is built as a set.
    guard_schema: object = None

    def reads(self, tool: str, hints: frozenset[str]) -> bool:
        """Return whether a call to ``tool``, whose annotations set ``hints``, is one it reads."""
        return self.hint in hints if self.hint else self.tool == tool


class Lapse(NamedTuple):
    """From ``source`` to ``target`` once ``source`` has been held ``seconds``, with no call.

    The time is an event-recording clock's, the time since the event that entered the state
    occurred last (Bauer et al. 2011, Def. 4.2), so a monitor decides the lapse at each event
    from the times of events already seen; a walk of a program, whose events have no times, does
    not read it.
    """

    source: str
    seconds: float
    target: str


class Report(NamedTuple):
    """From ``source`` to ``target`` once the host reports ``event``, with no call (`Events`).

    A monitor observes such an event and suppresses none, where it suppresses a call (Hublet et al.
    2026, §2.3), so none leads to a bad state: nothing would refuse it. A walk of a program, whose
    calls are all it reads, does not take it.
    """

    source: str
    event: str
    target: str


@dataclass(frozen=True, slots=True)
class Policy:
    """An automaton over call events: where it starts, its bad states and its pending ones."""

    name: str
    initial: str
    bad: frozenset[str]
    transitions: tuple[Transition, ...]
    #: The states a path may pass through and must not end in: an obligation still open.
    pending: frozenset[str] = frozenset()
    #: The argument whose every value has an instance of its own, or a list of them, whose every
    #: tuple of values has. None is one instance, stated, and empty one instance nothing states,
    #: which `check` notes, as it does a second argument a name alone leaves out.
    per: str | tuple[str, ...] | None = ""
    #: Whom a proxy holds the policy's states for: ``"shared"``, every client together, or
    #: ``"principal"``, each principal a token names apart (`valgebra_planning.proxy.Gate`).
    scope: str = "shared"
    #: The states that lapse, each once and to one state, no chain of them leading back.
    lapses: tuple[Lapse, ...] = ()
    #: Why the policy holds, in its author's words, which a refusal under it carries.
    reason: str = ""
    #: The events its host reports to it, each taken once from a state.
    reports: tuple[Report, ...] = ()
    #: What reads a call of each tool (`Policy.reading`), by its name and hints.
    steps: dict[
        tuple[str, frozenset[str]],
        tuple[dict[str, tuple[Transition, ...]], dict[str, tuple[Transition, ...]]],
    ] = field(default_factory=dict, init=False, repr=False, compare=False)
    #: How it reads a call beside others, by the transitions reading the call (`_orders`).
    readings: dict[tuple[Any, ...], Reading] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def refused(self, message: str) -> str:
        """Return a refusal under the policy, its ``reason`` after it: what an agent reads."""
        return f"{message}: {self.reason}" if self.reason else message

    def lapse(self, state: str) -> Lapse | None:
        """Return the lapse out of ``state``, or None where it is held until a call leaves it."""
        for lapse in self.lapses:
            if lapse.source == state:
                return lapse
        return None

    @property
    def names(self) -> tuple[str, ...]:
        """Return each argument ``per`` names, none for a policy of one instance."""
        per = self.per
        return per if isinstance(per, tuple) else (per,) if per else ()

    @property
    def uncalled(self) -> tuple[Lapse | Report, ...]:
        """Return the moves the policy takes with no call: its lapses, and what is reported."""
        return self.lapses + self.reports

    def due(self, states: frozenset[str]) -> frozenset[str]:
        """Return ``states`` and every one they may move to with no call, whatever time passed."""
        steps = self.uncalled
        if not steps:
            return states
        reached, left = set(states), list(states)
        while left:
            state = left.pop()
            for step in steps:
                if step.source == state and step.target not in reached:
                    reached.add(step.target)
                    left.append(step.target)
        return frozenset(reached)

    def moved_by(self, tool: str, hints: frozenset[str]) -> bool:
        """Return whether a call to ``tool``, of these ``hints``, may take a state to another."""
        return any(t.source != t.target and t.reads(tool, hints) for t in self.transitions)

    def tools(self) -> frozenset[str]:
        """Return every tool a transition names."""
        return frozenset(transition.tool for transition in self.transitions if transition.tool)

    def hints(self) -> frozenset[str]:
        """Return every annotation hint a transition reads."""
        return frozenset(transition.hint for transition in self.transitions if transition.hint)

    def entered(self) -> set[str]:
        """Return each state a transition, a lapse or an event leads to that is not bad."""
        return {step.target for step in (*self.transitions, *self.uncalled)} - self.bad

    def ways(
        self, held: frozenset[str], leading: set[str], named: Callable[[Transition], bool]
    ) -> list[str]:
        """Return each step from a state of ``held`` toward one of ``leading``, as a refusal says.

        Those into ``leading`` are named alone where there are any, and otherwise those the fewest
        steps short of it; one that leads back is no way on. A transition is one where ``named``
        says so, and a lapse and an event the host reports always. A step that reaches no state of
        ``leading`` is not named, since what a refusal names is what is tried next (Lian et al.
        2026, §7.3).
        """
        steps, bad = [*self.transitions, *self.uncalled], self.bad
        ways: dict[str, str] = {}
        for lapse in self.lapses:
            if lapse.source in held and lapse.target not in bad:
                way = f"from {lapse.source}, {lapse.seconds:g} s lead to {lapse.target}"
                ways[way] = lapse.target
        for source, event, target in self.reports:
            if source in held:
                ways[f"from {source}, a report of {event} leads to {target}"] = target
        for transition in self.transitions:
            if transition.source not in held or transition.target in bad | {transition.source}:
                continue
            if named(transition):
                way = f"from {transition.source}, {_called(transition)} leads to"
                ways[f"{way} {transition.target}"] = transition.target
        while not (found := [way for way, target in ways.items() if target in leading]):
            more = {step.source for step in steps if step.target in leading} - leading - bad
            if not more:
                break
            leading = leading | more
        return found

    def kept(
        self,
        held: frozenset[str],
        tool: str,
        record: Validator[Any],
        hints: frozenset[str],
        answers: Validator[Any] | None = None,
    ) -> list[str]:
        """Return each step toward a state where a call of ``record`` to ``tool`` keeps the policy.

        ``held`` is the states a program may be in as it makes the call, which may break the policy
        there. A call of ``tool`` itself is one where its guard does not take all of ``record``.
        """
        leading = {
            at
            for at in self.entered()
            if self.bad.isdisjoint(
                self.step(frozenset({at}), tool, record, hints, answers=answers, instance=True)
            )
        }

        def named(transition: Transition) -> bool:
            if not transition.reads(tool, hints):
                return self.leads(transition, None, None)
            if transition.target not in leading or inside(record, transition.guard) == "subset":
                return False
            return self.leads(transition, (tool, hints), None)

        return self.ways(held, leading, named)

    def owed(self, held: frozenset[str]) -> list[str]:
        """Return each step from a pending state of ``held`` toward one a path may end in."""
        leading = self.entered() - self.pending
        return self.ways(held & self.pending, leading, lambda step: self.leads(step, None, None))

    def leads(
        self,
        transition: Transition,
        call: tuple[str, frozenset[str]] | None,
        arguments: Mapping[str, Any] | None,
    ) -> bool:
        """Return whether a call named as ``transition`` reads it may lead to its target.

        The policy steps on such a call as the walk steps on one (`Policy.sent`, `Policy.answered`),
        so an earlier transition of the state takes its calls first, whatever a later one says.
        The call holds each argument the guard lists, and each ``per`` names, where it is given,
        at the value in ``arguments``, since another's is another instance's event. ``call`` is its
        tool and the hints that sets, or None for a tool of which the transition says all there is
        to read.
        """
        tool, hints = call or (transition.tool, frozenset({transition.hint}))
        held = arguments or {}
        at = {name: {"const": held[name]} for name in self.names if name in held}
        given = _given(tuple(_passed(transition) or ()), json.dumps(at))
        record = intersection(transition.guard, given)
        source = frozenset({transition.source})
        states = self.sent(source, tool, record, hints, instance=True)
        if transition.result is not None:
            states = self.answered(states, tool, record, hints, transition.result)
        return transition.target in states

    def step(
        self,
        states: frozenset[str],
        tool: str,
        record: Validator[Any],
        hints: frozenset[str] = frozenset(),
        result: Validator[Any] | None = None,
        *,
        answers: Validator[Any] | None = None,
        late: bool = False,
        instance: bool = False,
    ) -> frozenset[str]:
        """Return the states the automaton may be in after a call whose record lies in ``record``.

        A transition taken surely leaves its source; one taken possibly adds its target and
        keeps the source, as does a call no guard of the state surely matches. A bad state is
        never left. A state's transitions are read in file order, each on what the earlier ones
        leave, of the records or, for those reading the result, of the pairs of a record and a
        result, so a state's guards meet in nothing, a deterministic automaton (D'Antoni and Veanes
        2017, §2), and the walk takes no transition the monitor's first match would not. A
        transition reading the result is stepped after those reading the call, from the states
        they leave: where ``result`` holds the set the result lies in, as in one case of a split
        on it, its guard is read against that set; otherwise it is taken possibly at most, no
        result being known.

        A lapse is not taken, the events of a walk having no times, nor an event the host reports;
        with ``late``, each may have come before the call, and before its result. A policy with
        ``per`` takes each
        transition possibly at most, a call being maybe another value's event, unless
        ``instance`` says ``states`` are one instance's and the call that instance's event.
        """
        calls, answered = self.reading(tool, hints)
        loose = bool(self.per) and not instance
        if late:
            states = self.due(states)
        if calls:
            states = _stepped(states, calls, record, None, loose=loose)
        if late:
            states = self.due(states)
        if answered:
            lying = (JSON if answers is None else answers) if result is None else result
            states = _stepped(states, answered, record, lying, loose=loose or result is None)
        return states

    def reading(
        self, tool: str, hints: frozenset[str]
    ) -> tuple[dict[str, tuple[Transition, ...]], dict[str, tuple[Transition, ...]]]:
        """Return the transitions a call of ``tool`` is read by as it is made, and once answered.

        Each state is given its own, in file order, and one a call leaves as it is none: a bad one,
        and any no transition reads the call from.
        """
        found = self.steps.get((tool, hints))
        if found is None:
            found = ({}, {})
            for transition in self.transitions:
                if transition.source not in self.bad and transition.reads(tool, hints):
                    by = found[transition.result is not None]
                    by[transition.source] = (*by.get(transition.source, ()), transition)
            # Kept once it is whole: another thread may read the policy.
            self.steps[tool, hints] = found
        return found

    def sent(
        self,
        states: frozenset[str],
        tool: str,
        record: Validator[Any],
        hints: frozenset[str] = frozenset(),
        *,
        instance: bool = False,
    ) -> frozenset[str]:
        """Return the states the automaton may be in once a call is made and not yet answered."""
        calls, _ = self.reading(tool, hints)
        return _stepped(states, calls, record, None, loose=bool(self.per) and not instance)

    def answered(
        self,
        states: frozenset[str],
        tool: str,
        record: Validator[Any],
        hints: frozenset[str] = frozenset(),
        result: Validator[Any] | None = None,
        *,
        answers: Validator[Any] | None = None,
        instance: bool = False,
    ) -> frozenset[str]:
        """Return the states the automaton may be in once a call sent in ``states`` is answered.

        A transition reading the result is read as `step` reads it, by the set ``result`` the
        result lies in where one is given, and without one taken possibly at most, by one of
        ``answers``.
        """
        _, answered = self.reading(tool, hints)
        lying = (JSON if answers is None else answers) if result is None else result
        loose = result is None or (bool(self.per) and not instance)
        return _stepped(states, answered, record, lying, loose=loose)

    def reach(self, states: frozenset[str], *, ended: bool = False) -> Reach:
        """Return whether a bad state is held, or a pending one where a path ends: surely if all.

        A path that has not ended may pass through a pending state.
        """
        bad = states & (self.bad | self.pending if ended else self.bad)
        if not bad:
            return "never"
        return "surely" if bad == states else "possibly"


@functools.lru_cache(maxsize=_STEPS)
def _taken_after(
    values: Validator[Any], earlier: tuple[Validator[Any], ...], guard: Validator[Any]
) -> Reach:
    """Return whether ``guard`` is met by what the ``earlier`` guards leave of ``values``.

    What they leave lies in the guard where the values lie in it and them together, and shares
    nothing with it where they hold all the values share with it: no complement is asked of.
    """
    if not earlier:
        return _taken(values, guard)
    taken = union(*earlier)
    if inside(intersection(values, guard), taken) == "subset":
        return "never"
    return "surely" if inside(values, union(taken, guard)) == "subset" else "possibly"


def _stepped(
    states: frozenset[str],
    by: Mapping[str, tuple[Transition, ...]],
    record: Validator[Any],
    lying: Validator[Any] | None,
    *,
    loose: bool,
) -> frozenset[str]:
    """Return the states a call leaves, by the transitions ``by`` gives each: its image.

    ``lying`` is the set its answer lies in, or None where those are the ones read as it is made.
    """
    after: set[str] = set()
    for state in states:
        steps = by.get(state)
        if steps is None:
            after.add(state)
            continue
        reached, stays = _taking(steps, record, lying, loose=loose)
        after |= reached
        if stays:
            after.add(state)
    return frozenset(after)


def _taking(
    steps: tuple[Transition, ...],
    record: Validator[Any],
    lying: Validator[Any] | None,
    *,
    loose: bool,
) -> tuple[set[str], bool]:
    """Return the states the transitions from one state take on a call, and whether it stays.

    The monitor takes the first transition in file order whose guards hold, so a later one is
    taken only by what the earlier ones leave: of the call's record or, once it answered, of the
    pairs of a record and a result. With ``loose`` each is taken possibly at most: a call may be
    another value's event, no value's identity being held here, and an answer not read none.
    """
    reached: set[str] = set()
    on_call: list[Validator[Any]] = []
    on_pair: list[_Pair] = []
    for transition in steps:
        if lying is None or transition.result is None:
            taken = _taken_after(record, tuple(on_call), transition.guard)
            on_call.append(transition.guard)
        else:
            pair = transition.guard, transition.result
            taken = _answered_after((record, lying), tuple(on_pair), pair)
            on_pair.append(pair)
        if taken != "never":
            reached.add(transition.target)
        if taken == "surely" and not loose:
            return reached, False
    return reached, True


def takeable(lying: Validator[Any], steps: Sequence[Transition]) -> tuple[Transition, ...]:
    """Return each of a state's ``steps`` on a call's result that one of ``lying`` may take.

    The first a result meets is taken, so one holding no result the ones before it leave is not.
    """
    guards = tuple([step.result for step in steps if step.result is not None])
    return tuple(
        [
            step
            for at, step in enumerate(steps)
            if _taken_after(lying, guards[:at], guards[at]) != "never"
        ]
    )


@functools.lru_cache(maxsize=_STEPS)
def _answered_after(values: _Pair, earlier: tuple[_Pair, ...], guard: _Pair) -> Reach:
    """Return whether ``guard`` is met by what the ``earlier`` ones leave of a call and its answer.

    An ``a`` answered yes and a ``b`` answered yes leave no yes to a call that is one of them,
    though each leaves an answer to it, so the pairs are asked of. The results alone tell what is
    left where each guard holds every record or none.
    """
    record, result = values
    met = [(_taken(record, pair[0]), pair) for pair in (*earlier, guard)]
    if met[-1][0] == "never":
        return "never"
    pairs = [pair for on_call, pair in met if on_call != "never"]
    if all(on_call != "possibly" for on_call, _ in met):
        return _taken_after(result, tuple(pair[1] for pair in pairs[:-1]), guard[1])
    held = [Validator(GenericAlias(tuple, pair)) for pair in (values, *pairs)]
    return _taken_after(held[0], tuple(held[1:-1]), held[-1])


def _taken(record: Validator[Any], guard: Validator[Any]) -> Reach:
    # Each state a call steps from asks its record of the same guards, so the answers are kept.
    if emptiness(record) == "subset":
        return "never"
    if inside(record, guard) == "subset":
        return "surely"
    if meet(record, guard) == "subset":
        return "never"
    return "possibly"


#: The keys a policy, each of its transitions and each of its lapses read.
_POLICY_KEYS = frozenset(
    {"name", "initial", "bad", "transitions", "pending", "per", "scope", "reason"}
)
_TRANSITION_KEYS = frozenset({"from", "to", "tool", "hint", "arguments", "result"})
_LAPSE_KEYS = frozenset({"from", "to", "after_s"})
_REPORT_KEYS = frozenset({"from", "to", "event"})


def read_policy(spec: Mapping[str, Any], *, assert_format: bool = False) -> Policy:
    """Read a policy: ``name``, ``initial``, ``bad`` states, ``transitions`` and ``pending``.

    Each transition names its ``from`` and ``to`` states and its ``tool``, or the annotation
    ``hint`` a tool must set, and optionally the JSON Schema its ``arguments`` record must meet,
    every record where it names none. With ``result``, the JSON Schema the call's result must
    meet, the transition is taken when the result arrives rather than when the call is made.
    With ``per``, an argument's name, the policy has an instance for each value it takes, and with a
    list of names one for each tuple of values, a call giving some of them being an event of each
    instance holding those (Roşu and Chen 2012, Def. 11). With
    none it is one instance, which ``"per": None`` states and `check` then does not note: a
    property of no parameter reads the whole trace (Roşu and Chen 2012, Def. 11, 12).
    With ``scope`` ``"principal"`` a proxy holds an instance for each principal a token names,
    and with ``"shared"``, the default, one for every client; a program runs as one principal,
    so the critic and the runner read either alike. ``reason`` is why it holds, which a refusal
    under it carries. A transition of ``from``, ``after_s`` and
    ``to`` alone is a lapse, taken where the state has been held that many seconds with no call
    leaving it (`Lapse`), and one of ``from``, ``event`` and ``to`` is taken where the host reports
    the event (`Report`). A key none reads is refused, naming it, and so is a transition
    naming both a tool and a hint, or neither, a ``scope`` that is neither, and a bad or pending
    state or a transition's source no path of the transitions reaches from ``initial``
    (`_refuse_unreached`). With
    ``assert_format``, ``format`` in a guard is read as an assertion, as the library's contracts
    read it.
    """
    keys_read(spec, _POLICY_KEYS, f"policy {spec.get('name')!r}")
    lapses, reports = _lapses(spec), _reports(spec)
    calls = [t for t in spec["transitions"] if "after_s" not in t and "event" not in t]
    for t in calls:
        where = f"policy {spec.get('name')!r}, a transition from {t.get('from')!r}"
        keys_read(t, _TRANSITION_KEYS, where)
        if ("tool" in t) == ("hint" in t):
            message = f"{where}: a transition names a tool or a hint, one of the two"
            raise ValueError(message)
    _refuse_unreached(spec)
    transitions = []
    for t in calls:
        key = "arguments"
        try:
            guard = compile_schema(t.get(key, True), assert_format=assert_format)
            key = "result"
            result = compile_schema(t[key], assert_format=assert_format) if key in t else None
        except Unsupported as refused:
            where = f"policy {spec.get('name')!r}, a transition from {t['from']!r}, {key!r}"
            refused_at(refused, where)
            raise
        transitions.append(
            Transition(
                source=t["from"],
                tool=t.get("tool", ""),
                guard=guard,
                result=result,
                result_schema=t.get("result"),
                guard_schema=t.get("arguments"),
                target=t["to"],
                hint=t.get("hint", ""),
            )
        )
    return Policy(
        spec["name"],
        spec["initial"],
        frozenset(spec["bad"]),
        tuple(transitions),
        frozenset(spec.get("pending", ())),
        _per(spec),
        scope_of(spec, f"policy {spec.get('name')!r}"),
        lapses,
        reason_of(spec, f"policy {spec.get('name')!r}"),
        reports,
    )


def _reports(spec: Mapping[str, Any]) -> tuple[Report, ...]:
    """Return the events the host reports to a policy, refusing one no monitor could take.

    A bad state is never left, and none is entered by an event, which no refusal averts: the state
    it leads to is one the calls are refused from. One event leads a state to one.
    """
    reports: dict[tuple[str, str], Report] = {}
    for t in spec["transitions"]:
        if "event" not in t:
            continue
        source, event = t.get("from"), t["event"]
        where = f"policy {spec.get('name')!r}, an event from {source!r}"
        keys_read(t, _REPORT_KEYS, where)
        if not isinstance(event, str) or not event:
            message = f"{where}: 'event' is the name the host reports it by"
            raise ValueError(message)
        if source in spec["bad"]:
            message = f"{where}: a bad state is never left"
            raise ValueError(message)
        if t["to"] in spec["bad"]:
            message = (
                f"{where}: {event} is no call, so nothing refuses it: lead it to a state that is "
                "not bad, and the calls it forbids from there to a bad one"
            )
            raise ValueError(message)
        if (source, event) in reports:
            to = reports[source, event].target
            message = f"{where}: {event} is taken once from a state, and it leads to {to!r}"
            raise ValueError(message)
        reports[source, event] = Report(source, event, t["to"])
    return tuple(reports.values())


def _lapses(spec: Mapping[str, Any]) -> tuple[Lapse, ...]:
    """Return the lapses a policy's transitions hold, refusing one no monitor could hold.

    A bad state is never left, so no lapse leaves one; a state lapses once, to one state; and no
    chain of lapses leads back where it began, which would move a policy in a circle for as long
    as no call is made. A lapse out of a state no path reaches, as a misspelled one, which would
    hold a yes for ever, is refused with every such state (`_refuse_unreached`).
    """
    lapses: dict[str, Lapse] = {}
    for t in spec["transitions"]:
        if "after_s" not in t:
            continue
        source, seconds = t.get("from"), t["after_s"]
        where = f"policy {spec.get('name')!r}, a lapse from {source!r}"
        keys_read(t, _LAPSE_KEYS, where)
        known = isinstance(seconds, int | float) and not isinstance(seconds, bool)
        if not known or not math.isfinite(seconds) or seconds <= 0:
            message = f"{where}: 'after_s' is a positive number of seconds"
            raise ValueError(message)
        if source in spec["bad"]:
            message = f"{where}: a bad state is never left"
            raise ValueError(message)
        if source in lapses:
            message = f"{where}: a state lapses once, and it lapses to {lapses[source].target!r}"
            raise ValueError(message)
        lapses[source] = Lapse(source, float(seconds), t["to"])
    for source in lapses:
        chain = [source]
        while chain[-1] in lapses and len(chain) <= len(lapses):
            chain.append(lapses[chain[-1]].target)
        if chain[-1] in chain[:-1]:
            message = f"policy {spec.get('name')!r}: the lapses lead back, {' to '.join(chain)}"
            raise ValueError(message)
    return tuple(lapses.values())


def _refuse_unreached(spec: Mapping[str, Any]) -> None:
    """Refuse a policy naming a state no path of its transitions and lapses reaches.

    A protocol is well formed only where every state is reachable from its initial one, and one
    that is not is rejected as it is built, naming the states (Sikaroudi 2026, Def. 1, §3.1). A
    state is reached here through every transition, lapse and event, whatever its guards, which
    `check` reads (`valgebra_planning.vacuity`): a bad or pending state, or a transition's source,
    that none reaches is most often a misspelling of one that is, as `refusd` of `refused`, which
    would leave the policy refusing nothing it was written to in every command, the proxy's
    among them, where `check` alone names it. Each is named beside the nearest state reached.
    """
    following: dict[str, list[str]] = {}
    for t in spec["transitions"]:
        following.setdefault(t["from"], []).append(t["to"])
    reached, todo = {spec["initial"]}, [spec["initial"]]
    while todo:
        for target in following.get(todo.pop(), []):
            if target not in reached:
                reached.add(target)
                todo.append(target)
    unreached = {*spec["bad"], *spec.get("pending", ()), *following}.difference(reached)
    if not unreached:
        return
    shown = []
    for state in sorted(unreached):
        near = get_close_matches(state, reached)
        shown.append(f"{state!r} ({near[0]!r}?)" if near else repr(state))
    message = (
        f"policy {spec.get('name')!r}: no path of its transitions from {spec['initial']!r} "
        f"reaches {', '.join(shown)}"
    )
    raise ValueError(message)


def _per(spec: Mapping[str, Any]) -> str | tuple[str, ...] | None:
    """Return the arguments a policy has an instance per value of, as `Policy.per` holds them."""
    per = spec.get("per", "")
    if per is None or isinstance(per, str):
        return per
    where = f"policy {spec.get('name')!r}: 'per'"
    if not isinstance(per, list | tuple) or not all(isinstance(name, str) for name in per):
        message = f"{where} is an argument's name, a list of names, or null for none"
        raise TypeError(message)
    twice = [name for at, name in enumerate(per) if name in per[:at]]
    if twice or not per or "" in per:
        why = (
            f"names {twice[0]!r} twice" if twice else "lists no argument: null states one instance"
        )
        message = f"{where} {why}"
        raise ValueError(message)
    if len(per) > KEYS:
        message = f"{where} names {len(per)} arguments, and a proof tells {KEYS} values apart"
        raise ValueError(message)
    # The names of a tuple's values have no order, so a rule listing them otherwise is the same.
    return tuple(sorted(per))


def _called(transition: Transition) -> str:
    """Return how a way out names a transition: its call, and the test of its result, as written.

    A guard is written where it lists members, of an argument, ``arm(action='release')``, or of a
    result's field, ``confirm with status 'yes'``, and is named as what the transition reads
    otherwise.
    """
    passed = _passed(transition)
    given = ", ".join(
        [
            f"{name if spelled(name) else quoted(name)}{_among(values, '=', ' in ')}"
            for name, values in (passed or {}).items()
        ]
    )
    if transition.tool:
        call = transition.tool + (f"({given})" if given else "")
    else:
        call = f"a call{given and f' with {given}'} setting {transition.hint}"
    fields = () if transition.result is None else listings(transition.result_schema)
    if fields is not None and not all(path for path, _ in fields):
        fields = None
    unsaid = [said for said, read in (("arguments", passed), ("result", fields)) if read is None]
    if unsaid:
        call += f", by its {' and '.join(unsaid)},"
    if not fields:
        return call
    tests = [f"{'.'.join(path)}{_among(values, ' ', ' in ')}" for path, values in fields]
    return f"{call} with {' and '.join(tests)}"


@functools.lru_cache(maxsize=256)
def _given(names: tuple[str, ...], at: str) -> Validator[Any]:
    """Return the records holding each of ``names``, its ``properties`` the JSON object ``at``.

    A refusal asks it of each way out, and a policy names few, so a set compiled is kept.
    """
    return compile_schema({"type": "object", "required": list(names), "properties": json.loads(at)})


def _among(values: tuple[Any, ...], one: str, several: str) -> str:
    """Return the members a guard lists as a program writes them, after how it tests one or more."""
    return f"{one}{values[0]!r}" if len(values) == 1 else f"{several}{values!r}"


def _passed(transition: Transition) -> dict[str, tuple[Any, ...]] | None:
    """Return each argument a transition's guard lists with its members, or None for no listing."""
    if transition.guard == JSON:
        return {}
    read = listings(transition.guard_schema)
    if read is None or not all(len(path) == 1 for path, _ in read):
        return None
    return {path[0]: values for path, values in read}


#: The cell of the guards each result a policy reads on a path lies in, by the id of the call
#: that returned it: whether the result lies inside each guard on it (`result_guards`), in order.
#: A walk splits a path into a case per cell (`verify`), and a run lies in one of them.
Cells: TypeAlias = "tuple[tuple[int, tuple[bool, ...]], ...]"


def result_guards(
    policies: Sequence[Policy], tool: str, hints: frozenset[str]
) -> list[Validator[Any]]:
    """Return the set each transition reading a call to ``tool`` on its result guards it by.

    The guards are in the order of the policies, and of each policy's transitions.
    """
    return [
        transition.result
        for policy in policies
        for transition in policy.transitions
        if transition.result is not None and transition.reads(tool, hints)
    ]


def listings(schema: object) -> tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...] | None:
    """Return each field a guard's schema reads with the members it lists, or None.

    A guard of the form ``{"properties": {"confirmed": {"const": true}}}``, a property at a time
    down to a `const` or an `enum`, is a test a program writes: ``if c3.confirmed in (True,):``.
    One of several properties holds where each does (JSON Schema 2020-12 Core, §10.3.2.1), so it
    is a test of each in turn. An annotation constrains no instance (JSON Schema 2020-12
    Validation, §9), so a ``description`` or a ``title`` beside the members hides none of them.
    """
    if not isinstance(schema, dict):
        return None
    keys = set(schema) - {"type", "required"} - ANNOTATIONS
    if keys == {"const"}:
        return (((), (schema["const"],)),)
    if keys == {"enum"} and isinstance(schema["enum"], list):
        return (((), tuple(schema["enum"])),)
    properties = schema.get("properties")
    if keys != {"properties"} or not isinstance(properties, dict) or not properties:
        return None
    found: list[tuple[tuple[str, ...], tuple[Any, ...]]] = []
    for name, below in properties.items():
        read = listings(below)
        if read is None:
            return None
        found += [((name, *path), members) for path, members in read]
    return tuple(found)


class Tuples(dict[Any, "Monitor"]):
    """The instances of several arguments by their tuples, each found by any one value too.

    A call giving some of the values steps every instance it agrees with, which reading each held
    would find: an index from fewer values to the tuples holding them bounds the search (Roşu and
    Chen 2012, Fig. 4, U). It is made at the first call that gives some alone.
    """

    __slots__ = ("among",)

    def __init__(self, held: Mapping[Any, Monitor]) -> None:
        super().__init__(held)
        self.among: dict[tuple[int, object], dict[tuple[object, ...], None]] = {}
        for key in held:
            self.placed(key)

    def __setitem__(self, key: Any, each: Monitor) -> None:
        super().__setitem__(key, each)
        self.placed(key)

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        for value in enumerate(key):
            del self.among[value][key]
            if not self.among[value]:
                del self.among[value]

    def pop(self, key: Any, default: Any = None) -> Any:
        """Drop the instance of ``key``, and return it, or ``default`` where none is held."""
        each = self.get(key, default)
        if key in self:
            del self[key]
        return each

    def placed(self, key: tuple[object, ...]) -> None:
        """Keep ``key`` beside each value it holds, and beside each name it holds none of."""
        for value in enumerate(key):
            self.among.setdefault(value, {})[key] = None

    def meeting(self, given: tuple[object, ...]) -> list[tuple[object, ...]]:
        """Return the tuples holding the value ``given`` gives one name, and those giving it none.

        The name is the one fewest do, and every tuple that agrees with ``given`` is among them:
        each held, where it gives no value.
        """
        among: Callable[..., Iterable[Any]] = self.among.get
        read = [
            (among((at, value), ()), among((at, _EVERY), ()))
            for at, value in enumerate(given)
            if value is not _EVERY
        ]
        one, none = min(read, key=lambda two: sum(map(len, two)), default=(self, ()))
        return [*one, *none]


@dataclass(slots=True, eq=False)
class Monitor:
    """A policy stepped on concrete calls, as a run makes them.

    ``state`` is the state every call observed takes the policy to. A call that answered with
    an error may not have acted, so after one the run may also be in a state ``also`` holds,
    as the verifier reads the error's block from either set of states: a call is refused where
    any state the run may be in reaches a bad one.

    A policy with ``per`` holds an instance for each value its argument takes, each started where
    the calls carrying no value left the policy;
    ``state`` and ``also`` are then the instance those calls step, which every other is too.
    ``instances`` keys each by the value under JSON equality, and ``value`` names it. Where ``per``
    names several arguments, a key is a tuple of their values, `_EVERY` for one no call gave, and
    an instance starts from the largest held of fewer of its values (`below`). An instance
    holding the states a new one would start in is dropped as the next call is read (`forget`).

    Where the policy has lapses, ``entered`` holds when each state held that lapses may have been
    entered, by ``clock``, and a state held for its lapse's seconds moves to the lapse's target
    before each step, before `ended` and before `held`. A policy with none reads no clock.
    """

    policy: Policy
    state: str = ""
    violations: MutableSequence[str] = field(default_factory=list)
    #: The other states the run may be in, the states before a call that answered with an error.
    also: frozenset[str] = frozenset()
    #: The states held before the call observed last.
    before: frozenset[str] = field(default=frozenset(), init=False, repr=False)
    #: The instance of each value the ``per`` argument took, by the value under JSON equality, or
    #: of each tuple of values.
    instances: dict[object, Monitor] = field(default_factory=dict, repr=False)
    #: The value an instance holds the policy for, as JSON text, or the members of an object of
    #: them by their names; empty for the policy's own. A violation names the first instance
    #: breaking the policy in this order.
    value: str = ""
    #: The instances the call observed last stepped.
    touched: list[Monitor] = field(default_factory=list, init=False, repr=False)
    #: The key of the value whose instance the call read last stepped alone, or `_EVERY`.
    last: Any = field(default=_EVERY, init=False, repr=False)
    #: The clock lapses are read by, in seconds: `LAPSE_CLOCK` where none is given.
    clock: Callable[[], float] = field(default=LAPSE_CLOCK, repr=False)
    #: When each state held that lapses may have been entered, and each held before the call
    #: observed last, and when that call was made.
    entered: dict[str, frozenset[Span]] = field(default_factory=dict, repr=False)
    earlier: dict[str, frozenset[Span]] = field(default_factory=dict, init=False, repr=False)
    called: Span = field(default=(0.0, 0.0), init=False, repr=False)
    #: The first time a state held may lapse, no time where it is not known: until then an
    #: instance is as it was, and `elapse` leaves it unread.
    wakes: float = field(default=-math.inf, init=False, repr=False, compare=False)
    #: How many times a state held lapsed into a bad one, in any instance (`elapse`).
    fallen: int = field(default=0, init=False, repr=False, compare=False)
    #: Whether a lapse moved an instance since `forget` last read them all.
    stirred: bool = field(default=False, init=False, repr=False, compare=False)
    #: The states every order of the calls out leaves this instance in, where several step it at
    #: once, and the one call out where one does beside calls on other instances (`_orders`).
    race: Race | None = field(default=None, init=False, repr=False)
    out: Sent | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.state = self.state or self.policy.initial
        unread = [
            state
            for state in self.also | {self.state}
            if state not in self.entered and self.policy.lapse(state) is not None
        ]
        if unread:
            self.entered = self.entered | dict.fromkeys(unread, frozenset({self.now()}))

    def unmoved(self, of: Monitor | None = None) -> bool:
        """Return whether every later call steps this monitor as it steps one just made.

        Each instance holds the initial state alone, no call out steps it, and no lapse leaves that
        state, whose time a new one would count from its start. A monitor a parameter's value has
        none of reads as the policy's own (Roşu and Chen 2012, Cor. 4), so this one may be dropped.
        Where the host reports events to the policy, ``of`` holds the states they left it in alone,
        which a new one starts in: each instance then holds those, and has told of a lapse into a
        bad one (`elapse`) where ``of`` has.
        """
        if self.policy.reports and of is not None:
            now, bad = self.now(), self.policy.bad
            (_, held), told = of.lapsed(now), (of.also | {of.state}) & bad
            return all(
                each.race is None
                and each.out is None
                and (each.also | {each.state}) & bad == told
                and each.lapsed(now)[1] == held
                for each in [self, *self.instances.values()]
            )
        initial = self.policy.initial
        if self.policy.lapse(initial) is not None:
            return False
        now = self.now()
        return all(
            each.race is None
            and each.out is None
            and (
                each.lapsed(now)[1].keys() == {initial}
                if self.policy.lapses
                else each.state == initial and not each.also
            )
            for each in [self, *self.instances.values()]
        )

    def now(self) -> Span:
        """Return the time, as a lapse reads it; a policy with no lapse reads no clock."""
        if not self.policy.lapses:
            return (0.0, 0.0)
        read = self.clock()
        return (read, read)

    def held(self) -> frozenset[str]:
        """Return every state the run may be in, in any instance, as of now.

        A state past its lapse is read where it lapsed to and left unmoved: the step that moves
        it reports the bad state it reaches (`elapse`), and a reading moving it first would leave
        that step nothing to report, the call's result then passed on.
        """
        if not self.policy.lapses:
            return self.holding()
        now = self.now()
        held: set[str] = set()
        for each in [self, *self.instances.values()]:
            if now[1] < each.wakes:
                held.add(each.state)
                held |= each.also
            else:
                held.update(each.lapsed(now)[1])
        return frozenset(held)

    def broke(self) -> str | None:
        """Return the first bad state held, in any instance, as of now, or None."""
        policy = self.policy
        if (
            not self.also
            and not self.instances
            and (not policy.lapses or self.now()[1] < self.wakes)
        ):
            return self.state if self.state in policy.bad else None
        return min(self.held() & policy.bad, default=None)

    def holding(self) -> frozenset[str]:
        """Return every state held, in any instance, as of the last time read."""
        instances = self.instances.values()
        return self.also.union(
            [self.state], map(_STATE, instances), *{each.also for each in instances if each.also}
        )

    def elapse(self, at: Span) -> bool:
        """Move each state held past its lapse, as of ``at``; return whether one reaches a bad.

        A state entered at ``e`` lapses at ``e + seconds``, where its target is entered, so a
        chain of lapses that came due between two events is read in the order they came. Of a
        time known to lie between two, each state it may leave held is held. Where calls out at once
        step an instance, the bad state is one the order the gate saw lapsed into.
        """
        if not self.policy.lapses:
            return False
        found = []
        for instance in [self, *self.instances.values()]:
            if at[1] < instance.wakes:
                continue
            if (race := instance.race) is not None:
                instance.race = passed = race.passed(at[0])
                bad = passed.shown() - race.shown()
                if passed is not race:
                    instance.hold(*passed.lapsed(at[0]))
            else:
                before = instance.also | {instance.state}
                first, moved = instance.lapsed(at)
                instance.hold(first, moved)
                if moved.keys() != before:
                    self.stirred = True
                bad = (moved.keys() - before) & self.policy.bad
            if bad:
                found.append((instance, min(bad)))
        if not found:
            return False
        self.fallen += 1
        self.broken(found, "a state lapsed into")
        return True

    def lapsed(self, at: Span) -> tuple[str, Mapping[str, Iterable[Span]]]:
        """Return this instance's own states past their lapses, as of ``at``, each with its entry.

        The first state's own comes beside them, as `hold` takes the two.
        """
        soonest, latest = at
        if self.race is not None:
            return self.race.lapsed(soonest)
        if latest < self.wakes:
            return self.state, self.beliefs()
        kept: dict[str, set[Span]] = {
            state: set() for state in self.also | {self.state} if self.policy.lapse(state) is None
        }
        waiting = [(state, span) for state, spans in self.entered.items() for span in spans]
        first = self.state
        while waiting:
            state, (low, high) = waiting.pop()
            lapse = self.policy.lapse(state)
            if lapse is None:
                kept.setdefault(state, set())
                continue
            if low + lapse.seconds <= latest:
                due = min(high + lapse.seconds, latest)
                waiting.append((lapse.target, (low + lapse.seconds, due)))
            if high + lapse.seconds > soonest:
                kept.setdefault(state, set()).add((max(low, soonest - lapse.seconds), high))
        while first not in kept and (lapse := self.policy.lapse(first)) is not None:
            first = lapse.target
        return first, kept

    def report(self, moves: Mapping[str, str], at: Span) -> None:
        """Move this instance's own states as an event the host reports at ``at`` ``moves`` them."""
        held: dict[str, frozenset[Span]] = {}
        for state, spans in self.beliefs().items():
            target = moves.get(state)
            to, entered = (state, spans) if target is None else (target, frozenset({at}))
            held[to] = held.get(to, frozenset()) | entered
        self.hold(moves.get(self.state, self.state), held)

    def hold(self, state: str, held: Mapping[str, Iterable[Span]]) -> None:
        """Hold ``state`` and beside it every other of ``held``, entered when it says.

        A state leaves by a lapse no sooner than its seconds past its earliest entry, the value its
        clock was reset at (Bauer et al. 2011, Def. 4.2), so the instance is as it is till then.
        """
        self.state, self.also = state, frozenset(held) - {state}
        self.entered, wakes = {}, math.inf
        for source, seconds, _ in self.policy.lapses:
            if spans := held.get(source):
                self.entered[source] = entered = frozenset(spans)
                wakes = min(wakes, min(entered)[0] + seconds)
        # The calls out may act at any time, each entering a state anew.
        self.wakes = wakes if self.race is None else -math.inf

    def beliefs(self) -> dict[str, frozenset[Span]]:
        """Return each state this instance holds, and when it may have been entered."""
        return {state: self.entered.get(state, frozenset()) for state in self.also | {self.state}}

    def add(self, states: Iterable[str], entered: Mapping[str, Iterable[Span]]) -> None:
        """Hold ``states`` beside those held, each entered when ``entered`` says."""
        held: dict[str, set[Span]] = {name: set(spans) for name, spans in self.beliefs().items()}
        for state in states:
            held.setdefault(state, set()).update(entered.get(state, ()))
        self.hold(self.state, held)

    def snapshot(self, arguments: Mapping[str, Any] | None = None) -> Snapshot:
        """Return what a refused call restores: every instance's states and their times.

        With a call's ``arguments``, the instances are those the call may move, which `undo`
        takes back: its value's alone (`alone`), so a call costs the same however many values
        came before it.
        """
        key = self.alone(arguments)
        instances = self.instances
        if key is not None:
            instances = {key: instances[key]} if key in instances else {}
        elif (some := self.some(arguments)) is not None:
            instances = {key: instances[key] for key in some if key in instances}
        return Snapshot(
            self.state,
            self.also,
            self.before,
            self.value,
            {key: instance.snapshot() for key, instance in instances.items()},
            # Neither map is changed in place: each step holds a new one.
            self.entered,
            self.earlier,
            self.called,
        )

    @classmethod
    def at(
        cls, policy: Policy, snapshot: Snapshot, clock: Callable[[], float] = LAPSE_CLOCK
    ) -> Monitor:
        """Return a monitor of ``policy`` holding the states ``snapshot`` holds."""
        monitor = cls(policy, snapshot.state, clock=clock, entered=snapshot.entered)
        monitor.restore(snapshot)
        return monitor

    def restore(self, snapshot: Snapshot) -> None:
        """Return to the states `snapshot` holds, every instance's among them."""
        self.state, self.also, self.before = snapshot.state, snapshot.also, snapshot.before
        self.entered, self.earlier, self.wakes = snapshot.entered, snapshot.earlier, -math.inf
        self.value, self.called = snapshot.value, snapshot.called
        self.instances = {
            key: Monitor.at(self.policy, held, self.clock)
            for key, held in snapshot.instances.items()
        }

    def undo(self, arguments: Mapping[str, Any] | None, snapshot: Snapshot) -> None:
        """Return to the states held before a call with ``arguments``, as `snapshot` read them."""
        key = self.alone(arguments)
        keys = [key] if key is not None else self.some(arguments)
        if keys is None:
            self.restore(snapshot)
            return
        for key in keys:
            if key in snapshot.instances:
                # A policy whose calls move some instances alone has no lapse, and reads no clock.
                self.instances[key] = Monitor.at(self.policy, snapshot.instances[key])
            else:
                self.instances.pop(key, None)

    def alone(self, arguments: Mapping[str, Any] | None) -> object:
        """Return the value whose instance is all a call with ``arguments`` may move, or None.

        A call carrying the ``per`` argument steps its value's instance (`stepping`), as one
        carrying each of several does their tuple's. Under a lapse each call also moves every
        instance by the time that passed.
        """
        per = self.policy.per
        if not per or self.policy.lapses or arguments is None:
            return None
        if isinstance(per, str):
            return json_key(arguments[per]) if per in arguments else None
        if all(name in arguments for name in per):
            return tuple([json_key(arguments[name]) for name in per])
        return None

    def some(self, arguments: Mapping[str, Any] | None) -> list[tuple[object, ...]] | None:
        """Return the tuples whose instances a call giving some of ``per`` may move, or None.

        None is a call that may move any, as one giving none of them, or under a lapse, does.
        """
        per = self.policy.per
        if arguments is None or not isinstance(per, tuple) or self.policy.lapses:
            return None
        return None if arguments.keys().isdisjoint(per) else [*self.agreeing(per, arguments)]

    def stepped(
        self,
        state: str,
        tool: str,
        arguments: Mapping[str, Any],
        hints: frozenset[str],
        result: Any = _UNRETURNED,
    ) -> str:
        """Return the state one call takes ``state`` to; a bad state is never left.

        Without ``result`` the transitions read are those taken when the call is made; with it,
        those reading the result.
        """
        taken = self.taken(state, tool, arguments, hints, result)
        return state if taken is None else taken.target

    def taken(
        self,
        state: str,
        tool: str,
        arguments: Mapping[str, Any],
        hints: frozenset[str],
        result: Any = _UNRETURNED,
    ) -> Transition | None:
        """Return the transition one call takes from ``state``, or None where it stays."""
        returned = result is not _UNRETURNED
        for transition in self.policy.reading(tool, hints)[returned].get(state, ()):
            if transition.guard.is_valid(dict(arguments)) and (
                transition.result is None or transition.result.is_valid(result)
            ):
                return transition
        return None

    def stepping(self, arguments: Mapping[str, Any]) -> list[Monitor]:
        """Return the instances a call steps.

        A call carrying the ``per`` argument is an event of its value's instance alone, started
        where the calls carrying none left the policy; any other call is an event of every
        instance (Roşu and Chen 2012, Def. 11). One carrying some of several is an event of each
        instance holding the values it gives (`agreeing`).
        """
        per = self.policy.per
        if not per or not isinstance(per, str) or per not in arguments:
            if isinstance(per, tuple) and not arguments.keys().isdisjoint(per):
                return self.sliced(per, arguments)
            self.last = _EVERY
            return [self, *self.instances.values()]
        key = self.last = json_key(arguments[per])
        instance = self.instances.get(key)
        if instance is None:
            instance = self.instances[key] = self.started(
                json.dumps(arguments[per], sort_keys=True)
            )
        return [instance]

    def started(self, value: str) -> Monitor:
        """Return a new instance of ``value``, in the states this one holds."""
        instance = Monitor(
            self.policy,
            self.state,
            also=self.also,
            value=value,
            clock=self.clock,
            entered=self.entered,
        )
        if self.race is not None or self.out is not None:
            # The calls out that step this instance step the new one too.
            instance.race, instance.out = self.race, self.out
            instance.before, instance.earlier = self.before, self.earlier
            instance.called = self.called
        return instance

    def sliced(self, per: tuple[str, ...], arguments: Mapping[str, Any]) -> list[Monitor]:
        """Return the instances a call carrying some of ``per`` steps, making those not held."""
        found = self.agreeing(per, arguments)
        self.last, mine = [*found], {name: arguments[name] for name in per if name in arguments}
        for key, (below, beside) in found.items():
            if key not in self.instances:
                values = json.loads(f"{{{beside.value}}}") | mine if beside.value else mine
                self.instances[key] = below.started(json.dumps(values, sort_keys=True)[1:-1])
        return [self.instances[key] for key in found]

    def agreeing(
        self, per: tuple[str, ...], arguments: Mapping[str, Any]
    ) -> dict[tuple[object, ...], tuple[Monitor, Monitor]]:
        """Return each instance a call carrying some of ``per`` steps, by its key, its own first.

        Beside it come those holding the values the call gives and others too: each held, and the
        join of the call's values with each held that gives none of them otherwise (Roşu and Chen
        2012, Fig. 2, lines 3 and 4). One not held yet is given as the instance it starts from
        (`below`), and beside it the one its other values are of. Those a call may agree with are
        found by one value it gives (`Tuples.meeting`), so it reads no pair of another object.
        """
        given = tuple([json_key(arguments[n]) if n in arguments else _EVERY for n in per])
        found = {given: (self.instances.get(given) or self.below(given)[0], self)}
        if _EVERY not in given:
            return found
        if not isinstance(self.instances, Tuples):
            self.instances = Tuples(self.instances)
        for key in self.instances.meeting(given):
            pairs = [*zip(given, key, strict=True)]
            if all(a is _EVERY or b is _EVERY or a == b for a, b in pairs):
                joined = tuple([b if a is _EVERY else a for a, b in pairs])
                if joined not in found:
                    held = self.instances.get(joined) or self.below(joined)[0]
                    found[joined] = held, self.instances[key]
        return found

    def below(self, key: tuple[object, ...]) -> list[Monitor]:
        """Return the largest instances held of fewer of the values of ``key``, or the policy's own.

        The largest is one where every join is held (Roşu and Chen 2012, Prop. 8), and each of
        several holds the states of the one `forget` dropped above them.
        """
        given = [at for at, value in enumerate(key) if value is not _EVERY]
        found: list[tuple[set[int], Monitor]] = []
        for size in range(len(given) - 1, 0, -1):
            for kept in combinations(given, size):
                if any(larger.issuperset(kept) for larger, _ in found):
                    continue
                fewer = tuple([v if at in kept else _EVERY for at, v in enumerate(key)])
                if (each := self.instances.get(fewer)) is not None:
                    found.append((set(kept), each))
        return [each for _, each in found] or [self]

    def moved(
        self, tool: str, arguments: Mapping[str, Any], hints: frozenset[str], result: Any, at: Span
    ) -> list[str]:
        """Step this instance alone on one call or its result; return the bad states it reaches.

        A state a transition enters is entered at ``at``, one it was already in among them, as an
        event's clock is reset each time the event occurs (Bauer et al. 2011, Def. 4.2).
        """
        if not self.policy.lapses:
            return self.moved_at_once(tool, arguments, hints, result)
        if result is _UNRETURNED:
            self.before, self.earlier, self.called = self.also | {self.state}, self.entered, at
        if not self.also:
            source, taken = self.state, self.taken(self.state, tool, arguments, hints, result)
            if taken is None:
                return []
            self.hold(taken.target, {taken.target: {at}})
            return [taken.target] if taken.target in self.policy.bad - {source} else []
        held = self.beliefs()
        moved: dict[str, set[Span]] = {}
        first = self.state
        for state, spans in held.items():
            taken = self.taken(state, tool, arguments, hints, result)
            target = state if taken is None else taken.target
            moved.setdefault(target, set()).update(spans if taken is None else {at})
            if state == self.state:
                first = target
        self.hold(first, moved)
        return sorted((self.also | {self.state}) & self.policy.bad - held.keys())

    def moved_at_once(
        self, tool: str, arguments: Mapping[str, Any], hints: frozenset[str], result: Any
    ) -> list[str]:
        """Step an instance whose states hold no time, as `moved` steps one; return the bad ones."""
        held = self.also | {self.state}
        if result is _UNRETURNED:
            self.before = held
        self.state = self.stepped(self.state, tool, arguments, hints, result)
        self.also = frozenset(self.stepped(s, tool, arguments, hints, result) for s in self.also)
        self.also -= {self.state}
        return sorted(((self.also | {self.state}) & self.policy.bad) - held)

    def step(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        hints: frozenset[str],
        result: Any = _UNRETURNED,
        among: list[Monitor] | None = None,
        *,
        at: Span | None = None,
    ) -> bool:
        """Step every instance a call reaches; record a bad state one reaches, by `broken`.

        The states past their lapses are moved first, and a state the step enters is entered now.
        One that lapsed into a bad state breaks the policy, and the call steps it still: a stop is
        sent whatever is held. ``among`` is the instances to step, where a call out beside this one
        steps the others, and ``at`` the time they are stepped at, now where none is given.
        """
        at = at or self.now()
        lapsed = bool(self.policy.lapses) and self.elapse(at)
        if among is None:
            if result is _UNRETURNED:
                self.forget()
            among = self.stepping(arguments)
        if result is _UNRETURNED:
            self.touched = among
        found = [
            (instance, reached[0])
            for instance in among
            if (reached := instance.moved(tool, arguments, hints, result, at))
        ]
        if lapsed or not found:
            return lapsed
        self.broken(found, f"{tool} {'reached' if result is _UNRETURNED else 'returned into'}")
        return True

    def broken(self, found: Sequence[tuple[Monitor, str]], says: str) -> None:
        """Record how the first of ``found`` by `Monitor.value` breaks the policy.

        ``found`` pairs each instance an event reached a bad or pending state in with that state,
        and ``says`` what the event did, the state written past it. Each instance the event
        reaches was moved, as an event is one of each (Roşu and Chen 2012, Def. 11), and the
        violation names the policy's own instance first, then the values by their JSON text, so
        a monitor that dropped an instance (`forget`) names the one a monitor keeping it does.
        """
        instance, state = min(found, key=lambda each: each[0].value)
        self.violations.append(self.policy.refused(f"{self.named(instance)}: {says} {state}"))

    def forget(self) -> None:
        """Drop each instance the last call or a lapse moved to the states this one holds.

        A value with no instance is read in the states the calls carrying none left the policy
        in, where its instance starts (`stepping`), as a parameter instance outside a monitor's
        table reads the state of the greatest one inside it below it (Roşu and Chen 2012, Cor. 4).
        An instance holding those states is stepped as they are by every later call, a call
        carrying no value stepping both and one carrying its value starting a new instance there,
        so a value asked of and answered no leaves none. It is dropped as the next call is read,
        once the outcome of its own is: an error, or a result left unread, holds the states it
        held before that call (`errored`). None a call still out steps is dropped (`_orders`).

        Under a lapse time moves each instance too, and one holds when it entered each state that
        lapses: it is dropped where those times are this one's, as a yes never used leaves none
        once it lapsed.
        """
        if not self.instances:
            return
        if isinstance(self.policy.per, tuple):
            self.forget_alike()
            return
        state, also, last, entered = self.state, self.also, self.last, self.entered
        if last is not _EVERY and not self.stirred:
            # A value's call allocates nothing: comparing pairs built two tuples and a list a call,
            # which took a gate's session of 2,000 new objects 2.5 M instructions more, its
            # collector run more often over the instances it holds.
            each = self.instances.get(last)
            if (
                each is not None
                and each.state == state
                and each.also == also
                and each.entered == entered
                and each.race is None
                and each.out is None
            ):
                del self.instances[last]
            return
        self.stirred = False
        items = self.instances.items()
        for key in [
            key
            for key, each in items
            if each.state == state
            and each.also == also
            and each.entered == entered
            and each.race is None
            and each.out is None
        ]:
            del self.instances[key]

    def forget_alike(self) -> None:
        """Drop each instance of several arguments a new one would be made alike, as `forget` does.

        A value is read in the largest instances held of fewer of its values (Roşu and Chen 2012,
        Prop. 8), so one holding what each of those holds is dropped: every later call that would
        step it alone makes it again first, in those states (`agreeing`). Those of fewest values
        are read first, so one pass leaves none that dropping another made alike. A call steps each
        instance held of more values than one it steps, so no other became alike by it.
        """
        whole = self.last is _EVERY or self.stirred
        keys: Iterable[Any] = self.instances if whole else self.last
        self.stirred = False
        for key in sorted(keys, key=lambda key: -key.count(_EVERY)):
            each = self.instances.get(key)
            if (
                each is not None
                and each.race is None
                and each.out is None
                and all(
                    each.state == held.state
                    and each.also == held.also
                    and each.entered == held.entered
                    for held in self.below(key)
                )
            ):
                del self.instances[key]

    def named(self, instance: Monitor) -> str:
        """Return how a violation names the policy: with the value, for a value's instance."""
        per, value = self.policy.per, instance.value
        if not value:
            return self.policy.name
        if isinstance(per, tuple):
            members = json.loads(f"{{{value}}}").items()
            told = ", ".join([f"{name} {json.dumps(held)}" for name, held in members])
            return f"{self.policy.name} for {told}"
        return f"{self.policy.name} for {per} {value}"

    def observe(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        hints: frozenset[str] = frozenset(),
    ) -> bool:
        """Step on one call; return whether it may reach a bad state, which is never left."""
        return self.step(tool, arguments, hints)

    def returned(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        result: Any,
        hints: frozenset[str] = frozenset(),
    ) -> bool:
        """Step on a call's result; return whether it may reach a bad state, never left."""
        return self.step(tool, arguments, hints, result)

    def ways_out(
        self,
        tool: str,
        hints: frozenset[str] = frozenset(),
        arguments: Mapping[str, Any] | None = None,
        *,
        unnamed: Container[str] = (),
    ) -> list[str]:
        """Return each call that may lead the run on to where a refused call to ``tool`` is made.

        Each is a transition from a state the run may be in to one that is not bad, as `from start,
        approve_freight leads to approved`: the calls the policy waits for. Those into a state that
        takes a call with ``arguments`` to no bad one are named alone where there are any, and
        otherwise those the fewest steps short of such a state; one that leads back is no way out.
        Where no path reaches one, or a bad state may be held, there is no way out, and no call is
        named: an agent reads one named in a denial and leading elsewhere as another route to what
        was denied (Lian et al. 2026, §7.3). So a call of ``tool`` itself is named only where its
        guard refuses ``arguments`` and it leads into a state that admits them at once.

        A transition is named by the call and the test a program writes where its guards list
        members, `arm(action='release')` and `confirm with status 'yes'`, and otherwise as reading
        its arguments or its result; one reading a hint by the hint; each is named once, the lapses
        first and then the calls in the order the policy lists them. One is not named where the
        earlier transitions of its state take each of its calls (`leads`). A call carrying the
        ``per`` argument in ``arguments`` is an event of its value's instance alone (Roşu and Chen
        2012, Def. 11), so the states read are that instance's, or, for a value no call has carried,
        the states a new instance starts in; no instance is made. A call to a tool of ``unnamed``,
        one the caller is not offered, is left out.
        """
        policy, held = self.policy, self.instance_held(arguments)
        if held & policy.bad:
            return []
        leading = {at for at in policy.entered() if not self.refuses(at, tool, hints, arguments)}

        def named(transition: Transition) -> bool:
            if transition.tool in unnamed:
                return False
            if not transition.reads(tool, hints):
                return policy.leads(transition, None, arguments)
            if arguments is None or transition.target not in leading:
                return False
            if transition.guard.is_valid(dict(arguments)):
                return False
            return policy.leads(transition, (tool, hints), arguments)

        return policy.ways(held, leading, named)

    def instance_held(self, arguments: Mapping[str, Any] | None = None) -> frozenset[str]:
        """Return the states a call carrying ``arguments`` steps from, every instance's for none.

        A call carrying the ``per`` argument steps its value's instance, which starts where the
        calls carrying none left the policy (`stepping`); this reads it and makes none.
        """
        per = self.policy.per
        if not per or arguments is None:
            return self.held()
        if isinstance(per, str):
            if per not in arguments:
                return self.held()
            instance = self.instances.get(json_key(arguments[per]), self)
            return frozenset(instance.lapsed(self.now())[1])
        now = self.now()
        read = [each.lapsed(now)[1] for each, _ in self.agreeing(per, arguments).values()]
        return frozenset().union(*read)

    def refuses(
        self,
        state: str,
        tool: str,
        hints: frozenset[str],
        arguments: Mapping[str, Any] | None = None,
    ) -> bool:
        """Return whether a call to ``tool`` takes ``state`` to a bad one.

        With no ``arguments`` known, only where every call to it does: a transition reading some
        arguments alone may not be the one taken.
        """
        for transition in self.policy.transitions:
            if (
                transition.source != state
                or transition.result is not None
                or not transition.reads(tool, hints)
            ):
                continue
            into_bad = transition.target in self.policy.bad
            if arguments is None and transition.guard != JSON:
                if not into_bad:
                    return False
            elif arguments is None or transition.guard.is_valid(dict(arguments)):
                return into_bad
        return False

    def errored(self, among: list[Monitor] | None = None) -> None:
        """Hold the states before the call observed last too: it answered with an error.

        ``among`` is the instances it stepped, where a call was observed since.
        """
        for instance in (self.touched or [self]) if among is None else among:
            instance.add(instance.before, instance.earlier)

    def unread(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        hints: frozenset[str],
        among: list[Monitor] | None = None,
        *,
        answers: Validator[Any] | None = None,
        at: Span | None = None,
    ) -> bool:
        """Hold every state the call observed last may have reached, its outcome unread.

        A call whose result is refused, which is canceled, or which no result answers may have
        acted or not, as a call answering with an error may, and may have returned any result. A
        result no guard reads is no observation, so the run may be anywhere in the call's image
        (Bertoli et al. 2006, Def. 3.4): beside the states before the call, every state a
        transition reading its result reaches from the states the call left. Return whether a
        bad state may now be held, recording it. ``among`` is as in `errored`, ``at`` as in `step`,
        and ``answers`` is the set the tool's results lie in, where a contract holds each to it.
        """
        at = at or self.now()
        lapsed = self.elapse(at)
        left = [
            (instance, instance.also | {instance.state})
            for instance in (self.stepping(arguments) if among is None else among)
        ]
        self.errored(among)
        lapsed = self.elapse(at) or lapsed
        return self.reach(tool, arguments, hints, left, at, answers) or lapsed

    def reach(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        hints: frozenset[str],
        left: list[tuple[Monitor, frozenset[str]]],
        at: Span,
        answers: Validator[Any] | None = None,
    ) -> bool:
        """Hold each state a transition reading a result reaches from ``left``; flag a bad one.

        A result not read arrived at no time known: a state it entered was entered between the
        call and ``at``.
        """
        found, lying = [], JSON if answers is None else answers
        for instance, held in left:
            span = (min(instance.called[0], at[0]), at[1])
            reached = frozenset(
                transition.target
                for state in held - self.policy.bad
                for transition in takeable(
                    lying,
                    [
                        step
                        for step in self.policy.transitions
                        if step.source == state
                        and step.result is not None
                        and step.reads(tool, hints)
                        and step.guard.is_valid(dict(arguments))
                    ],
                )
            )
            instance.add(reached, dict.fromkeys(reached, (span,)))
            if bad := sorted(reached & self.policy.bad):
                found.append((instance, bad[0]))
        if not found:
            return False
        self.broken(found, f"{tool} may have returned into")
        return True

    def unmade(self) -> None:
        """Hold what was held before the call read last, which was refused and is not made."""
        for instance in self.touched:
            held = {state: instance.earlier.get(state, ()) for state in instance.before}
            instance.hold(min(held), held)

    def owed(self) -> list[str]:
        """Return each pending state an instance may hold as of now, as an ended run names it."""
        now = self.now()
        return [
            f"{self.named(instance)} may hold {state}"
            for instance in [self, *self.instances.values()]
            for state in sorted(instance.lapsed(now)[1].keys() & self.policy.pending)
        ]

    def ended(self) -> bool:
        """Return whether the run may end in a pending state: an obligation it leaves open."""
        if self.elapse(self.now()):
            return True
        found = [
            (instance, pending[0])
            for instance in [self, *self.instances.values()]
            if (pending := sorted((instance.also | {instance.state}) & self.policy.pending))
        ]
        if not found:
            return False
        self.broken(found, "the run ended in")
        return True


def check_policy(policy: Policy, contracts: Mapping[str, Contract]) -> None:
    """Refuse a policy naming a tool the listing lacks, or a hint no tool can set.

    A transition on a tool no server lists, or on a hint that is none of MCP's and that no listed
    tool sets, reads no call, so the policy holds nothing it seems to: a misspelled ``walk`` for
    ``walk_to`` or ``destructivehint`` for ``destructiveHint`` would leave the motion it names
    unguarded. Nor is a ``per`` any tool the policy reads takes: each call then carries no value of
    it and is read as a call on every one, so ``object`` for ``object_id`` makes one rule of the
    rules it states, and a yes for one object admits a grasp of another. Progent warns on a tool or
    an argument its policy names and no server offers (``policy_type_check.py``); a rule here is
    refused naming it, a `ValueError`.
    """
    hints = MCP_HINTS.union(*(contract.hints for contract in contracts.values()))
    for transition in policy.transitions:
        if transition.hint and transition.hint not in hints:
            message = (
                f"policy {policy.name!r}: the hint {transition.hint!r} is none MCP names and "
                "no tool listed sets"
            )
            raise ValueError(message)
        if not transition.hint and transition.tool not in contracts:
            message = (
                f"policy {policy.name!r}: a transition reads {transition.tool!r}, and no tool "
                "listed is it"
            )
            raise ValueError(message)
    _check_per(policy, contracts)


def _check_per(policy: Policy, contracts: Mapping[str, Contract]) -> None:
    """Refuse a ``per`` that no tool a policy's transitions read takes, where they read one."""
    taken = [
        {slot.path[0] for slot in contract.arguments}
        for tool, contract in contracts.items()
        if any(transition.reads(tool, contract.hints) for transition in policy.transitions)
    ]
    for per in policy.names if taken else ():
        if not any(per in names for names in taken):
            near = get_close_matches(per, sorted(set().union(*taken)))
            message = (
                f"policy {policy.name!r}: 'per' names {per!r}, an argument no tool its "
                f"transitions read takes{f' ({near[0]}?)' if near else ''}"
            )
            raise ValueError(message)


def check_after_violation(
    tools: Iterable[str], policies: Iterable[Policy], contracts: Mapping[str, Contract]
) -> None:
    """Refuse a tool called after a violation that a policy reads, a `ValueError` naming both.

    A session that broke a policy moves no more, and a call the policy reads would move it.
    """
    read = [(policy, policy.transitions) for policy in policies]
    for tool in sorted(tools):
        hints = contracts[tool].hints
        for policy, transitions in read:
            if any(transition.reads(tool, hints) for transition in transitions):
                message = (
                    f"{tool} is called after a violation, and {policy.name} reads it: "
                    "a tool a policy reads would move it after the session stopped"
                )
                raise ValueError(message)


#: The tools whose lost calls each tool ends, each with the arguments the two calls agree on.
Settles: TypeAlias = Mapping[str, Mapping[str, AbstractSet[str]]]


def agreeing(
    settles: Mapping[str, Iterable[str] | Mapping[str, Iterable[str]]],
) -> dict[str, dict[str, frozenset[str]]]:
    """Return ``settles`` with the arguments each pair agrees on, none where a list names a tool."""
    return {
        by: {tool: frozenset(names) for tool, names in ended.items()}
        if isinstance(ended, Mapping)
        else dict.fromkeys(ended, frozenset())
        for by, ended in settles.items()
    }


def check_settles(settles: Settles, contracts: Mapping[str, Contract]) -> None:
    """Refuse a claim that a tool ends another's calls where either is no tool, or it only reads.

    A call settles others by ending them, which is an act. A read that shows nothing happened fits
    a call still running as it fits one that is over (Liu et al. 2026, §3.3), so no read-only
    tool settles one. An argument the two agree on is one both take: a name neither does would be
    left out of every call, and each would end the calls of all. Each is refused naming the tool, a
    `ValueError`.
    """
    for tool, ended in sorted(settles.items()):
        for name in (tool, *sorted(ended)):
            if name not in contracts:
                message = f"settles: {name!r} is no tool listed"
                raise ValueError(message)
        for name, argument in sorted((name, each) for name, held in ended.items() for each in held):
            for one in (tool, name):
                if all(slot.path[0] != argument for slot in contracts[one].arguments):
                    message = f"settles: {one} takes no argument {argument!r}"
                    raise ValueError(message)
        if "readOnlyHint" in contracts[tool].hints:
            message = f"settles: {tool} only reads, by its annotations, so it ends no call"
            raise ValueError(message)
