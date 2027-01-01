"""The states a policy may hold while calls overlap, over every order they may act in.

A call acts at a moment between its send and its answer, and its result is reached at a later one.
Where two calls are out at once, any of the one's moments may lie between the other's, and the
answers say nothing of which came first. The run may then be on any of those executions, so the
belief holds the states each leaves (Bertoli et al. 2006, §3). A `Race` holds them by the phase each
call out is in, an answer keeps those it agrees with, and nothing is held of a call that ended.

This module sends no call, reads no clock and refuses nothing: the gate does each, and asks it what
the policies may hold.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeAlias

from valgebra_planning._valgebra import json_key
from valgebra_planning.contracts import JSON
from valgebra_planning.policy import Settles, takeable

if TYPE_CHECKING:
    from valgebra_planning._valgebra import Validator
    from valgebra_planning.policy import Lapse, Monitor, Policy, Span, Transition

_LOG = logging.getLogger("valgebra_planning.proxy")

#: The phase each call out stands in, in the order of `Race.calls`.
_Where: TypeAlias = tuple[int, ...]
#: The states held, each with the spans of time it may have been entered in.
_Held: TypeAlias = Mapping[str, "frozenset[Span]"]

#: The phases of a call: sent, acted, and ended with a result the policy reads nowhere. Each phase
#: past them is a result the policy tells from the others, in the state it was reached in.
_SENT, _ACTED, _ENDED = range(3)
#: How many ways the calls out may stand are told apart. A call that would make them more is held
#: as one that may act and end at any time until it is answered, any number of times: more states
#: than its orders leave, and never fewer, at a cost a stop does not wait for.
POSITIONS = 512
#: How many readings a policy keeps, one for each set of its transitions a call may meet.
READINGS = 256
#: When a state no lapse leaves was entered, which nothing reads.
_WHENEVER: Span = (-math.inf, -math.inf)
_ALWAYS = frozenset({_WHENEVER})
_EARLY = frozenset({_SENT, _ACTED})


#: Values a call carries, each an argument and its value's JSON, by which `Settles` tells it apart.
_Carried: TypeAlias = frozenset[tuple[str, object]]


def _carried(arguments: Mapping[str, Any], names: Iterable[str]) -> _Carried:
    """Return the values ``arguments`` hold at ``names``, one it leaves out left out."""
    return frozenset([(name, json_key(arguments[name])) for name in names if name in arguments])


class Lost:
    """Calls no answer will come for, as one that settles them reads them.

    ``carried`` is what tells them from the other calls to their ``tool``, and ``gone`` how many
    calls were made before no answer was known to come for the last.
    """

    __slots__ = ("carried", "gone", "tool")

    def __init__(self, tool: str, carried: _Carried = frozenset(), gone: float = math.inf) -> None:
        self.tool, self.carried, self.gone = tool, carried, gone


@dataclass(slots=True, eq=False, repr=False)
class Sent:
    """One call a gate or a run admitted, from its send until it ends."""

    tool: str
    arguments: Mapping[str, Any]
    hints: frozenset[str]
    #: The monitors of the policies reading it, none where no policy does.
    monitors: Sequence[Monitor] = ()
    #: The tools whose lost calls it settles, each with the values those carry (`told`), its place
    #: among the calls made, and how many were made before no answer was known to come for it.
    settles: Mapping[str, _Carried] = field(default_factory=dict)
    place: int = 0
    gone: float = math.inf
    #: The set an answer of its tool lies in, where whoever reads one holds it to its contract.
    answers: Validator[Any] | None = None

    #: The values by which a call that settles it is told from one that does not.
    carried: _Carried = frozenset()

    def told(self, settles: Settles) -> None:
        """Read which lost calls it settles, and by what a call settling it is told, by ``settles``.

        A tool may end another's calls that carry what it was called with, as a stop of one arm
        ends that arm's motion. A call leaving the argument out ends each of them, as it is an
        event of every instance of a policy `per` that argument (Roşu and Chen 2012, Def. 11),
        and one lost that left it out is ended by such a call alone: which arm it moves, nothing
        says.
        """
        ended = settles.get(self.tool)
        if ended:
            self.settles = {tool: _carried(self.arguments, names) for tool, names in ended.items()}
        by = [
            names
            for ended in settles.values()
            for tool, names in ended.items()
            if tool == self.tool
        ]
        self.carried = _carried(self.arguments, frozenset().union(*by))

    def left(self) -> Lost:
        """Return it as one no answer will come for."""
        return Lost(self.tool, self.carried, self.gone)

    def settling(self, lost: Lost) -> bool:
        """Return whether it settles ``lost``, gone before its own send."""
        agreed = self.settles.get(lost.tool)
        return agreed is not None and lost.gone < self.place and agreed <= lost.carried


class NoResult:
    """What a run's tool answers a call with that is no result of it: an error, or a round more."""

    __slots__ = ()


class Unfinished(NoResult):
    """What a run's tool answers whose call goes on in another round, which ``again`` makes.

    The run holds each policy to the call anew before it makes the round, as a state may have
    lapsed while the server worked. The wait before it is the round's own: the call may act in it.
    """

    __slots__ = ("again",)

    def __init__(self, again: Callable[[], Any]) -> None:
        self.again = again


@dataclass(slots=True, repr=False)
class Reading:
    """How a policy reads one call: where it takes each state as it acts, and as it ends."""

    #: The moves the call may make from each phase and state, a phase and a state or None each.
    moves: Mapping[tuple[int, str], tuple[tuple[int, str | None], ...]]
    #: Those from each phase and any other state, which none of them moves.
    others: tuple[tuple[tuple[int, None], ...], ...]
    starts: Mapping[str, str]
    #: The transitions reading its result out of each state, in order: the first it meets is taken.
    ends: Mapping[str, tuple[Transition, ...]]
    #: The phases it may end in from each state, each with the transition it takes there or None.
    phases: Mapping[str, tuple[tuple[int, Transition | None], ...]]
    #: How many phases there are, and how many of them the call may stand in.
    size: int
    ways: int
    #: Every state it may take another to.
    targets: AbstractSet[str]

    @classmethod
    def of(cls, policy: Policy, call: Sent) -> Reading:
        """Return how ``policy`` reads ``call``, kept with the policy; a bad state is never left."""
        arguments = dict(call.arguments)
        read = tuple(
            at
            for at, step in enumerate(policy.transitions)
            if step.reads(call.tool, call.hints)
            and step.source not in policy.bad
            and step.guard.is_valid(arguments)
        )
        # Two tools of one hint are read by the same transitions, their answers in two sets.
        key = read if call.answers is None else (read, call.answers)
        held = policy.readings.get(key)
        if held is None:
            lying = JSON if call.answers is None else call.answers
            held = cls.by([policy.transitions[at] for at in read], lying)
            if len(policy.readings) < READINGS:
                policy.readings[key] = held
        return held

    @classmethod
    def by(cls, steps: Iterable[Transition], lying: Validator[Any]) -> Reading:
        """Return how a call is read by ``steps``, each reading it, its result in ``lying``."""
        starts: dict[str, str] = {}
        ends: dict[str, tuple[Transition, ...]] = {}
        for step in steps:
            if step.result is None:
                starts.setdefault(step.source, step.target)
            else:
                ends[step.source] = (*ends.get(step.source, ()), step)
        ends = {state: left for state, read in ends.items() if (left := takeable(lying, read))}
        phases: dict[str, tuple[tuple[int, Transition | None], ...]] = {}
        size = _ENDED + 1 if ends else _ACTED + 1
        for state, read in ends.items():
            phases[state] = tuple(enumerate((*read, None), size))
            size += len(read) + 1
        moves: dict[tuple[int, str], tuple[tuple[int, str | None], ...]] = {
            (_SENT, state): ((_ACTED, target),) for state, target in starts.items()
        }
        for state, options in phases.items():
            moves[_ACTED, state] = tuple(
                (phase, None if step is None else step.target) for phase, step in options
            )
        others = (
            ((_ACTED, None),),
            ((_ENDED, None),) if ends else (),
            *(() for _ in range(2, size)),
        )
        # A call the policy reads as it acts alone has no phase past that, and one it reads as it
        # ends alone none before.
        ways = size if starts else size - 1
        targets = {step.target for read in ends.values() for step in read}
        return cls(moves, others, starts, ends, phases, size, ways, targets.union(starts.values()))

    def anytime(self, state: str) -> Iterator[str]:
        """Yield each state the call takes ``state`` to as it acts or as it ends."""
        if state in self.starts:
            yield self.starts[state]
        for step in self.ends.get(state, ()):
            yield step.target

    def taken(self, value: Any) -> dict[str, Transition]:
        """Return the transition a result takes out of each state it moves."""
        return {
            state: step
            for state, steps in self.ends.items()
            if (step := next((step for step in steps if _meets(step, value)), None)) is not None
        }

    def ended(self, taken: Mapping[str, Transition]) -> frozenset[int]:
        """Return the phases a call may have ended in whose result took ``taken``."""
        if not self.ends:
            return frozenset({_ACTED})
        return frozenset({_ENDED}).union(
            phase
            for state, options in self.phases.items()
            for phase, step in options
            if step is taken.get(state)
        )


def _meets(step: Transition, value: Any) -> bool:
    return step.result is not None and step.result.is_valid(value)


class _Reached:
    """The states found by position as time goes on to ``until``: when each may have been entered.

    A state's spans of entry each hold the time it is met from.
    """

    __slots__ = ("found", "lapses", "left", "until")

    def __init__(
        self, lapses: Mapping[str, Lapse], at: Mapping[_Where, _Held], now: float, until: float
    ) -> None:
        self.found: dict[tuple[_Where, str], list[tuple[float, float, float]]] = {
            (where, state): [(low, high, now) for low, high in spans]
            for where, held in at.items()
            for state, spans in held.items()
        }
        self.left: list[tuple[_Where, str, float, float, float]] = []
        self.lapses, self.until = lapses, until

    def add(self, where: _Where, state: str, low: float, high: float, since: float) -> None:
        """Hold ``state`` entered in ``low`` to ``high`` and met from ``since``, if it is news."""
        spans = self.found.setdefault((where, state), [])
        if any(lo <= low and high <= hi and met <= since for lo, hi, met in spans):
            return
        spans.append((low, high, since))
        self.left.append((where, state, low, high, since))

    def lapse(self, where: _Where, state: str, low: float, high: float) -> float:
        """Hold what ``state`` lapses to by then; return the last time it is itself held."""
        lapse = self.lapses.get(state)
        if lapse is None:
            return self.until
        due, last = low + lapse.seconds, min(self.until, high + lapse.seconds)
        if due <= last:
            self.add(where, lapse.target, due, last, due)
        return last

    def held(self) -> Mapping[_Where, _Held]:
        """Return the states still held once it is ``until``, the spans that meet as one."""
        at: dict[_Where, dict[str, frozenset[Span]]] = {}
        for (where, state), spans in self.found.items():
            lapse = self.lapses.get(state)
            if lapse is None:
                at.setdefault(where, {})[state] = _ALWAYS
                continue
            since = self.until - lapse.seconds
            merged: list[Span] = []
            for low, high, _ in sorted(spans):
                if high <= since:
                    continue
                if merged and low <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
                else:
                    merged.append((max(low, since), high))
            if merged:
                at.setdefault(where, {})[state] = frozenset(merged)
        return at


@dataclass(slots=True, eq=False, repr=False)
class Race:
    """The states one instance of a policy may hold while calls that step it overlap.

    ``at`` holds them for every order of the calls' moments, and ``seen`` for the order the gate
    saw alone, each call acting as it was sent, or not at all, and ending as it was answered: a bad
    state in ``at`` and not in ``seen`` is one no answer shows was reached. Each step returns
    another race and leaves this one, so a refused call leaves the race that was.
    """

    policy: Policy
    now: float
    at: Mapping[_Where, _Held]
    seen: Mapping[_Where, _Held]
    #: The calls out told apart by position, and how the policy reads each.
    calls: tuple[Sent, ...] = ()
    readings: tuple[Reading, ...] = ()
    #: Those of them between two rounds, which do not act and may reach their result, and those no
    #: answer will come for. One of both was handed over (`Race.asked`): it acts between the two.
    paused: frozenset[Sent] = frozenset()
    lost: frozenset[Sent] = frozenset()
    #: The calls held past `POSITIONS`, and those of them no answer will come for, each with how the
    #: policy reads it.
    loose: Mapping[Sent, Reading] = field(default_factory=dict)
    late: tuple[tuple[Lost, Reading], ...] = ()
    #: Whether one of ``calls`` settles others (`Race.settled`).
    settling: bool = False

    @classmethod
    def begun(cls, instance: Monitor, first: Sent) -> Race:
        """Return the race ``first`` opened, from the states ``instance`` held as it was sent."""
        held = {state: instance.earlier.get(state, _ALWAYS) for state in instance.before}
        now, _ = instance.called
        return cls(instance.policy, now, {(): held}, {(): held}).sent(first, now)

    @property
    def over(self) -> bool:
        """Return whether every call of the race has ended."""
        return not self.calls and not self.loose and not self.late

    def states(self) -> frozenset[str]:
        """Return every state some order leaves, as of the last step."""
        return frozenset().union(*self.at.values())

    def shown(self) -> frozenset[str]:
        """Return the bad states the order the gate saw leaves, each call out having acted.

        Every step holds that position in ``seen``: a call is seen to act as it is sent, and one
        that ends leaves the states of the others as they stood.
        """
        return self.policy.bad.intersection(self.seen[(_ACTED,) * len(self.calls)])

    def reached(self, call: Sent) -> frozenset[str]:
        """Return the bad states held where ``call`` has acted: those a refusal of it averts."""
        if call in self.loose:
            starts = self.loose[call].starts
            return frozenset(starts[s] for s in self.states() & starts.keys()) & self.policy.bad
        if call not in self.calls:
            return frozenset()
        which = self.calls.index(call)
        if not self.readings[which].starts:
            return frozenset()
        acted = [held for where, held in self.at.items() if where[which] == _ACTED]
        return frozenset().union(*acted) & self.policy.bad

    def lapsed(self, now: float) -> tuple[str, dict[str, frozenset[Span]]]:
        """Return each state held as of ``now``, with its spans, one the gate saw before them.

        The spans are those of one position: the race that is over has no other, and nothing reads
        them before it is.
        """
        race = self.passed(now)
        held = {state: spans for states in race.at.values() for state, spans in states.items()}
        return min(min(states) for states in race.seen.values()), held

    def passed(self, now: float) -> Race:
        """Return the race as of ``now``: what each call out may have done since, and each lapse."""
        if not self.policy.lapses or now == self.now:
            # Every step leaves each position's states closed, and no time passed.
            return self
        return replace(
            self,
            now=now,
            at=self.closed(self.at, now, acting=True),
            seen=self.closed(self.seen, now),
        )

    def reported(self, moves: Mapping[str, str], now: float) -> Race:
        """Return the race once the host reports an event that ``moves`` each state it is read in.

        It is at one moment, so a call out may have acted before it, and may act after it.
        """
        race = self.passed(now)
        left = (
            (where, *((state, spans) if (to := moves.get(state)) is None else (to, None)))
            for where, held in race.at.items()
            for state, spans in held.items()
        )
        return replace(
            race,
            at=race.spread({}, left, now),
            seen={where: self.moved(held, moves.get, now) for where, held in race.seen.items()},
        )

    def sent(self, call: Sent, now: float) -> Race:
        """Return the race once ``call`` is sent."""
        race, reading = self.passed(now), Reading.of(self.policy, call)
        if not reading.starts and not reading.ends:
            return race
        if math.prod(held.ways for held in (*self.readings, reading)) > POSITIONS:
            race = replace(race, loose={**race.loose, call: reading})
            race.seen = race.acted(race.seen, reading, now)
            race.at = race.spread(race.at, race.whenever(race.at, reading), now)
            return race
        phase = _SENT if reading.starts else _ACTED
        race = Race(
            race.policy,
            now,
            {(*where, phase): held for where, held in race.at.items()},
            {(*where, phase): held for where, held in race.seen.items()},
            (*race.calls, call),
            (*race.readings, reading),
            race.paused,
            race.lost,
            race.loose,
            race.late,
            race.settling or bool(call.settles),
        )
        return race.sending(len(self.calls), now)

    def sending(self, which: int, now: float) -> Race:
        """Return this race with the call ``which``, sent at ``now``, acting from then on."""
        self.seen = self.acting(self.seen, which, now)
        moves = (
            (to, state if target is None else target, spans if target is None else None)
            for where, held in self.at.items()
            for state, spans in held.items()
            for to, target in self.moves_of(which, where, state)
        )
        self.at = self.spread(self.at, moves, now)
        return self

    def acting(
        self, seen: Mapping[_Where, _Held], which: int, now: float
    ) -> Mapping[_Where, _Held]:
        """Return ``seen`` with, beside each position the call ``which`` was sent in, it acted."""
        starts = self.readings[which].starts
        return _joined(
            [
                *seen.items(),
                *(
                    (_at(where, which, _ACTED), self.moved(held, starts.get, now))
                    for where, held in seen.items()
                    if where[which] == _SENT
                ),
            ]
        )

    @staticmethod
    def whenever(
        at: Mapping[_Where, _Held], reading: Reading
    ) -> Iterator[tuple[_Where, str, frozenset[Span] | None]]:
        """Yield each move of a call read as ``reading`` that leaves no position."""
        for where, held in at.items():
            for state in held:
                for target in reading.anytime(state):
                    yield where, target, None

    def acted(
        self, seen: Mapping[_Where, _Held], reading: Reading, now: float
    ) -> Mapping[_Where, _Held]:
        """Return ``seen`` with, beside each state, the one a loose call acting takes it to."""
        return _joined(
            (where, states)
            for where, held in seen.items()
            for states in (held, self.moved(held, reading.starts.get, now))
        )

    @staticmethod
    def moved(held: _Held, target: Callable[[str], str | None], now: float) -> _Held:
        """Return ``held`` with each state moved to its ``target`` at ``now``, or kept for None."""
        found: dict[str, frozenset[Span]] = {}
        for state, spans in held.items():
            to = target(state)
            if to is None:
                found[state] = found[state] | spans if state in found else spans
            else:
                entered = frozenset({(now, now)})
                found[to] = found[to] | entered if to in found else entered
        return found

    def ended(self, call: Sent, now: float, how: str, value: Any = None) -> Race:
        """Return the race once ``call`` ended.

        ``how`` is ``result``, with its ``value``; ``error``, a call that may not have acted and
        reached no result; or ``unread``, one that may have done any of it.
        """
        race = self.passed(now)
        read, unread = how == "result", how == "unread"
        if call in race.loose:
            reading = race.loose[call]
            taken = reading.taken(value) if read else {}
            race = replace(race, loose={k: r for k, r in race.loose.items() if k is not call})
            if unread:
                race.seen = _imaged(race.seen, reading, now)
        elif call in race.calls:
            which = race.calls.index(call)
            reading = race.readings[which]
            taken = reading.taken(value) if read else {}
            may = range(reading.size) if unread else _EARLY
            seen = _imaged(race.seen, reading, now, which) if unread else race.seen
            race = race.without(
                which,
                reading.ended(taken) if read else may,
                _without(seen, which, frozenset({_ACTED}) if read else _EARLY),
            )
        else:
            return race
        if taken:
            to = {state: step.target for state, step in taken.items()}
            race.seen = {where: self.moved(held, to.get, now) for where, held in race.seen.items()}
        return race

    def without(self, which: int, phases: Iterable[int], seen: Mapping[_Where, _Held]) -> Race:
        """Return the race with the call ``which`` out no more, ended in one of ``phases``.

        ``seen`` is what the order the gate saw leaves of it.
        """
        call = self.calls[which]
        calls = self.calls[:which] + self.calls[which + 1 :]
        return Race(
            self.policy,
            self.now,
            _without(self.at, which, phases),
            seen,
            calls,
            self.readings[:which] + self.readings[which + 1 :],
            self.paused - {call},
            self.lost - {call},
            self.loose,
            self.late,
            self.settling and any(other.settles for other in calls),
        )

    def settled(self, by: Sent) -> Race:
        """Return the race once ``by`` answered with a result: each call it settles is over.

        A tool settles the calls its library says it ends, as a robot's stop ends a walk: once a
        call to it acts, no call lost before it was sent moves the policy. A call still out is not
        one of them, since two requests may reach their server in either order.
        """
        race = self
        for call in [call for call in self.lost if by.settling(call.left())]:
            if call in race.paused:
                # Its next round may be sent yet, and reads what it returns.
                race = replace(race, lost=race.lost - {call})
                continue
            which = race.calls.index(call)
            phases = range(race.readings[which].size)
            race = race.without(which, phases, _without(race.seen, which, _EARLY))
        late = tuple(held for held in race.late if not by.settling(held[0]))
        return replace(race, late=late)

    def overtaken(self, lost: Lost, where: _Where) -> bool:
        """Return whether one settling ``lost`` acted in ``where``."""
        return any(
            call.settling(lost) and phase >= (_ACTED if reading.starts else _ENDED)
            for call, reading, phase in zip(self.calls, self.readings, where, strict=True)
        )

    def missed(self, call: Sent, now: float) -> Race:
        """Return the race once no answer will come for ``call``: it may act at any later time.

        A receiver may leave a canceled request running, and a sender hears no more of it (MCP
        2026-07-28, cancellation), so nothing the gate reads ends the call. Of several the policy
        reads alike one alone is told apart, and the others are held to act any number of times.
        """
        race = self.passed(now)
        if call in race.loose:
            reading = race.loose[call]
            loose = {other: read for other, read in race.loose.items() if other is not call}
            race = replace(race, loose=loose).beside(call, reading)
            race.seen = _imaged(race.seen, reading, now)
        elif call in race.calls:
            which = race.calls.index(call)
            reading = race.readings[which]
            imaged = _imaged(race.seen, reading, now, which)
            gone = race.lost - race.paused
            if any(race.readings[race.calls.index(of)] == reading for of in gone):
                seen = _without(imaged, which, _EARLY)
                race = race.without(which, range(reading.size), seen).beside(call, reading)
            else:
                # In the order seen it acted or it did not, and no later step tells which.
                seen = _joined((_at(where, which, _ACTED), held) for where, held in imaged.items())
                paused, lost = race.paused - {call}, race.lost | {call}
                race = replace(race, seen=seen, paused=paused, lost=lost)
        return race

    def beside(self, call: Sent, reading: Reading) -> Race:
        """Return the race with ``call``, read as ``reading``, held to act at any later time."""
        alike = call.tool, call.carried
        others = (
            (lost, read)
            for lost, read in self.late
            if (lost.tool, lost.carried) != alike or read != reading
        )
        return replace(self, late=(*others, (call.left(), reading)))

    def asked(self, call: Sent, now: float, *, handed: bool) -> Race:
        """Return the race once ``call`` ended a round with no result: acted, or not yet.

        The answer ends its request (MCP 2026-07-28, the multi round-trip pattern). Where it asks a
        person, the server waits for the answer, and the call acts no more until its next round is
        sent. Where it is a state alone the work is ``handed`` over and may go on, so the call acts
        until that round, or a call that settles it. What the last round returns may rest on what an
        earlier one kept in the request's state, or on a person's answer given between two, so its
        result may be reached already, or at any moment until then: a yes given before a stop is
        read after it.
        """
        race = self.passed(now)
        if call not in race.calls:
            return race
        lost = race.lost | {call} if handed else race.lost
        return replace(race, paused=race.paused | {call}, lost=lost)

    def resumed(self, call: Sent, now: float) -> Race:
        """Return the race once the round answering ``call``'s request is sent: it may act again."""
        race = self.passed(now)
        if call not in race.calls:
            return race
        race = replace(race, paused=race.paused - {call}, lost=race.lost - {call})
        return race.sending(race.calls.index(call), now)

    def closed(
        self, at: Mapping[_Where, _Held], until: float, *, acting: bool = False
    ) -> Mapping[_Where, _Held]:
        """Return the states ``at`` leads to by ``until``, each lapse taken as it comes due.

        With ``acting``, each call out may act, and end, at any moment from the last step to
        ``until``: the states are those of every such word (Tan et al. 2026, Fig. 7). ``at`` holds
        each state a call may have moved another to by the last step, so what the time adds
        is a lapse come due, and a later entry into a state that lapses.
        """
        lapses = {lapse.source: lapse for lapse in self.policy.lapses}
        calls = range(len(self.calls)) if acting else ()
        enter = [which for which in calls if not self.readings[which].targets.isdisjoint(lapses)]
        anytime = self.anytime() if acting else []
        if not enter and not anytime and not _due(lapses, at, until):
            return at
        reached = _Reached(lapses, at, self.now, until)
        for (where, state), spans in [(of, spans[:]) for of, spans in reached.found.items()]:
            for low, high, since in spans:
                last = reached.lapse(where, state, low, high)
                for to, target in self.moves(where, state, anytime, enter):
                    if target in lapses:
                        reached.add(to, target, since, last, since)
        while reached.left:
            where, state, low, high, since = reached.left.pop()
            last = reached.lapse(where, state, low, high)
            for to, target in self.moves(where, state, anytime, calls):
                if target is None:
                    reached.add(to, state, low, high, since)
                else:
                    reached.add(to, target, since, last, since)
        return reached.held()

    def moves(
        self,
        where: _Where,
        state: str,
        anytime: Iterable[tuple[Lost, Reading]],
        calls: Iterable[int],
    ) -> Iterator[tuple[_Where, str | None]]:
        """Yield each move one of ``calls`` may make from ``state``: a position, a state or None.

        A call read as one of ``anytime`` may make each of its moves, and leaves no position.
        """
        for which in calls:
            yield from self.moves_of(which, where, state)
        for lost, reading in anytime:
            if self.settling and self.overtaken(lost, where):
                continue
            for target in reading.anytime(state):
                yield where, target

    def moves_of(self, which: int, where: _Where, state: str) -> list[tuple[_Where, str | None]]:
        """Return each move the call ``which`` may make from ``state``, as `moves` yields them."""
        phase, reading, call = where[which], self.readings[which], self.calls[which]
        moves = reading.moves.get((phase, state)) or reading.others[phase]
        if not moves:
            return []
        over = waits = call in self.paused
        if call in self.lost:
            over = self.settling and self.overtaken(call.left(), where)
        # One that acts no more may have reached what its next round returns.
        if over and (phase == _SENT or not waits):
            return []
        before, after = where[:which], where[which + 1 :]
        return [((*before, to, *after), target) for to, target in moves]

    def spread(
        self,
        at: Mapping[_Where, _Held],
        left: Iterable[tuple[_Where, str, frozenset[Span] | None]],
        now: float,
    ) -> Mapping[_Where, _Held]:
        """Return ``at`` with the states ``left``, and each a call out may move one of them to now.

        A state is met with when it was entered, None where a call entered it now. What ``at``
        holds was closed under the other calls' moves as they were sent, so none of it is asked
        again.
        """
        found, anytime, todo = dict(at), self.anytime(), list(left)
        lapsing, entered = {lapse.source for lapse in self.policy.lapses}, frozenset({(now, now)})
        while todo:
            where, state, spans = todo.pop()
            if spans is None:
                spans = entered if state in lapsing else _ALWAYS
            held = found.get(where, {})
            if state in held:
                if spans <= held[state]:
                    continue
                spans |= held[state]
            found[where] = {**held, state: spans}
            todo += [
                (to, state, spans) if target is None else (to, target, None)
                for to, target in self.moves(where, state, anytime, range(len(where)))
            ]
        return found

    def anytime(self) -> list[tuple[Lost, Reading]]:
        """Return each call held past `POSITIONS`, as ``late`` holds one: many alike are one."""
        if not self.loose:
            return list(self.late)
        out = {id(reading): (Lost(""), reading) for reading in self.loose.values()}
        return [*out.values(), *self.late]


def _due(lapses: Mapping[str, Lapse], at: Mapping[_Where, _Held], until: float) -> bool:
    """Return whether a state of ``at`` may lapse by ``until``; until then each is as it was."""
    return any(
        low + lapses[state].seconds <= until
        for held in at.values()
        for state, spans in held.items()
        if state in lapses
        for low, _ in spans
    )


def _at(where: _Where, which: int, phase: int) -> _Where:
    """Return ``where`` with the call ``which`` in ``phase``."""
    return (*where[:which], phase, *where[which + 1 :])


def _without(
    at: Mapping[_Where, _Held], which: int, phases: Iterable[int]
) -> Mapping[_Where, _Held]:
    """Return the states of ``at`` where the call ``which`` is in ``phases``, told apart no more."""
    return _joined(
        [
            (where[:which] + where[which + 1 :], held)
            for where, held in at.items()
            if where[which] in phases
        ]
    )


def _imaged(
    seen: Mapping[_Where, _Held], reading: Reading, now: float, which: int | None = None
) -> Mapping[_Where, _Held]:
    """Return ``seen`` with, beside its states, each a result of a call read so leads to at now.

    The call ``which`` returned one only where it acted; None is a call no position tells of.
    """
    images = (
        (where, {step.target: frozenset({(now, now)})})
        for where, held in seen.items()
        if which is None or where[which] == _ACTED
        for state in held
        for step in reading.ends.get(state, ())
    )
    return _joined([*seen.items(), *images])


def _joined(found: Iterable[tuple[_Where, _Held]]) -> Mapping[_Where, _Held]:
    """Return the states of ``found`` by position, those of one position held together."""
    at: dict[_Where, _Held] = {}
    for where, held in found:
        have = at.get(where)
        if have is not None and have is not held:
            both = {state: have[state] | held[state] for state in have.keys() & held.keys()}
            at[where] = {**have, **held, **both}
        else:
            at[where] = held
    return at


def overlapped(call: Sent) -> None:
    """Mark each instance ``call``, the one call out, was stepped on as held by it."""
    for monitor in call.monitors:
        if Reading.of(monitor.policy, call).targets:
            for instance in monitor.touched:
                instance.out = call


def sent(monitor: Monitor, call: Sent, *, ordered: bool) -> tuple[bool, Callable[[], None]]:
    """Step ``monitor`` on ``call``, sent while others are out.

    Return whether it breaks the policy, and what takes the step back. An instance no call out
    steps is stepped as any is, at the time of the send; on one a call out steps, the two race. An
    ``ordered`` call breaks the policy where it reaches a bad state in some order. Any other is
    sent whatever is held, and breaks it only where the order the gate saw does.
    """
    at, before = monitor.now(), len(monitor.instances)
    lapsed, now = monitor.elapse(at), at[0]
    instances = monitor.stepping(call.arguments)
    made = list(monitor.instances)[before:] if len(monitor.instances) > before else ()
    backs = [_states(each) for each in instances]

    def back() -> None:
        for restore in backs:
            restore()
        for key in made:
            del monitor.instances[key]

    races = [(each, _racing(each)) for each in instances]
    alone = [each for each, race in races if race is None]
    broken = bool(alone) and monitor.step(call.tool, call.arguments, call.hints, among=alone, at=at)
    if alone and Reading.of(monitor.policy, call).targets:
        for each in alone:
            each.out = call
    found = []
    for each, begun in races:
        if begun is None:
            continue
        was = begun.passed(now)
        race = was.sent(call, now)
        if bad := race.reached(call) if ordered else race.shown() - was.shown():
            found.append((each, min(bad)))
        _hold(each, race)
    return lapsed or _broken(monitor, found, f"{call.tool} reached") or broken, back


def resumed(monitor: Monitor, call: Sent) -> tuple[bool, Callable[[], None]]:
    """Step ``monitor`` on ``call`` made again: a round answering what it asked, or an attempt."""
    at = monitor.now()
    lapsed, now = monitor.elapse(at), at[0]
    backs = [_states(each) for each in monitor.stepping(call.arguments)]
    instances = _holding(monitor, call)

    def back() -> None:
        for restore in backs:
            restore()

    found = []
    for each in instances:
        if each.race is not None:
            race = each.race.passed(now).resumed(call, now)
            if bad := race.reached(call):
                found.append((each, min(bad)))
            _hold(each, race)
    return lapsed or _broken(monitor, found, f"{call.tool} reached"), back


def ended(monitor: Monitor, call: Sent, how: str, value: Any = None) -> bool:
    """Step ``monitor`` on how ``call`` ended, as `Race.ended` names it.

    Return whether the order the gate saw reaches a bad state by it.
    """
    at = monitor.now()
    lapsed, instances = monitor.elapse(at), monitor.stepping(call.arguments)
    alone = [each for each in instances if each.out is call]
    if how == "result":
        broken = monitor.step(call.tool, call.arguments, call.hints, value, among=alone, at=at)
    elif how == "error":
        monitor.errored(alone)
        broken = False
    else:
        broken = monitor.unread(
            call.tool, call.arguments, call.hints, among=alone, answers=call.answers, at=at
        )
    for each in alone:
        each.out = None
    said = "returned" if how == "result" else "may have returned"
    broken = (
        _stepped(monitor, instances, said, call, at[0], lambda r: r.ended(call, at[0], how, value))
        or broken
        or lapsed
    )
    if monitor.race is None and monitor.out is None:
        monitor.forget()
    return broken


def lost(monitor: Monitor, call: Sent) -> bool:
    """Hold ``call`` as out for good: no answer will come. Return as `ended` does."""
    at = monitor.now()
    lapsed, instances, said = monitor.elapse(at), _holding(monitor, call), "may have returned"
    return (
        _stepped(monitor, instances, said, call, at[0], lambda race: race.missed(call, at[0]))
        or lapsed
    )


def settled(monitor: Monitor, by: Sent) -> bool:
    """Read that each call ``by`` settles is over, in every instance. Return as `ended` does."""
    at = monitor.now()
    lapsed, instances = monitor.elapse(at), [monitor, *monitor.instances.values()]
    said = "may have returned"
    return _stepped(monitor, instances, said, by, at[0], lambda r: r.settled(by)) or lapsed


def closing(monitor: Monitor) -> bool:
    """Read the end of a run some call of which no answer came for; return whether it breaks.

    No later call reads what the call may do, so the run breaks where any order leaves a bad state,
    as it does where one leaves an obligation (`Monitor.ended`).
    """
    if monitor.elapse(monitor.now()):
        return True
    found = [
        (each, min(bad))
        for each in [monitor, *monitor.instances.values()]
        if each.race is not None and (bad := each.race.states() & each.race.policy.bad)
    ]
    says = "past the run's end, a call no answer came for may reach"
    return _broken(monitor, found, says) or monitor.ended()


def reported(monitor: Monitor, event: str, now: float) -> None:
    """Step every instance of ``monitor`` on an ``event`` its host reports ``now``, as no call's.

    An event that names no value of a parameter is one of each value's trace (Roşu and Chen 2012,
    Def. 11). A state that lapsed is read where it lapsed to first.
    """
    moves = {step.source: step.target for step in monitor.policy.reports if step.event == event}
    if not moves:
        return
    at = (now, now) if monitor.policy.lapses else monitor.now()
    monitor.elapse(at)
    for each in [monitor, *monitor.instances.values()]:
        race = _racing(each)
        if race is None:
            each.report(moves, at)
        else:
            _hold(each, race.reported(moves, at[0]))
    monitor.stirred = True


def asked(monitor: Monitor, call: Sent, *, handed: bool = False) -> bool:
    """Hold ``call`` as waiting for its next round, its work ``handed`` over or not.

    Return whether a state lapsed into a bad one in that round.
    """
    at = monitor.now()
    lapsed = monitor.elapse(at)
    for each in _holding(monitor, call):
        if each.race is not None:
            _hold(each, each.race.asked(call, at[0], handed=handed))
    return lapsed


def _holding(monitor: Monitor, call: Sent) -> list[Monitor]:
    """Return the instances ``call`` steps, a race begun on each it is alone on."""
    instances = monitor.stepping(call.arguments)
    for each in instances:
        if each.out is call:
            each.race = _racing(each)
    return instances


def _stepped(
    monitor: Monitor,
    instances: Iterable[Monitor],
    said: str,
    call: Sent,
    now: float,
    step: Callable[[Race], Race],
) -> bool:
    """Step each race of ``instances`` by ``step``; return whether the order seen reaches a bad.

    One ``call`` was alone on begins where it was sent, and `Monitor.elapse` told of a lapse since.
    """
    found = []
    for each in instances:
        if each.race is None:
            continue
        was = each.race.passed(now)
        race = step(was)
        if bad := race.shown() - was.shown():
            found.append((each, min(bad)))
        _hold(each, race)
    return _broken(monitor, found, f"{call.tool} {said} into")


def _racing(instance: Monitor) -> Race | None:
    """Return the race ``instance`` holds, else the one its only call out begins, else None."""
    first, instance.out = instance.out, None
    return instance.race if first is None else Race.begun(instance, first)


def _hold(instance: Monitor, race: Race) -> None:
    """Hold the states ``race`` leaves; where it is over, those no answer shows were bad go.

    The log names the policy and the state, never a value a call carried.
    """
    first, held = race.lapsed(race.now)
    instance.race = race
    if race.over:
        instance.race = None
        if not race.policy.bad.isdisjoint(held) and (
            unseen := (race.policy.bad & held.keys()) - race.shown()
        ):
            _LOG.warning(
                "%s may have been broken: in an order no answer rules out, calls that overlapped "
                "reached %s",
                race.policy.name,
                ", ".join(sorted(unseen)),
            )
            held = {state: spans for state, spans in held.items() if state not in unseen}
    instance.hold(first, held)


def _broken(monitor: Monitor, found: Sequence[tuple[Monitor, str]], says: str) -> bool:
    if found:
        monitor.broken(found, says)
    return bool(found)


def _states(instance: Monitor) -> Callable[[], None]:
    """Return what takes ``instance`` back to what it holds now, its values' instances aside."""
    state, also, before = instance.state, instance.also, instance.before
    entered, earlier, called = instance.entered, instance.earlier, instance.called
    race, out = instance.race, instance.out

    def back() -> None:
        instance.state, instance.also, instance.before = state, also, before
        instance.entered, instance.earlier, instance.called = entered, earlier, called
        instance.race, instance.out, instance.wakes = race, out, -math.inf

    return back
