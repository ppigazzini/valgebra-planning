"""The states a gate holds while calls overlap are those the orders of their moments leave.

A call acts at a moment between its send and its answer and reaches its result at a later one, so
the oracle here walks every assignment of those moments to whole seconds. It is written apart from
the package: tuples and sets alone, no belief kept between two checks.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import random
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, TypeAlias

import pytest
from reached_part import reached_part

from valgebra_planning import _orders
from valgebra_planning._valgebra import compile_schema
from valgebra_planning.contracts import Contract, read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Monitor, agreeing, read_policy
from valgebra_planning.proxy import SEALED_SECONDS, Call, Gate

TOOLS = ("walk", "stop", "halt")
STATES = ("s", "t", "u", "v")
CONTRACTS = {
    name: read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": {"order": {"enum": ["x", "y"]}}},
            "outputSchema": {"enum": ["yes", "no"]},
        }
    )
    for name in TOOLS
}
#: How a call may end: with either result, an error, a result refused, or no answer at all. A round
#: of it may end too, its person ``asked`` or its work ``handed`` over.
ENDS = ("yes", "no", "error", "unread", "lost")


@dataclass(eq=False)
class Sent:
    """One call as the session made it: the rounds it was out in, and how the last ended.

    A round is its first second and its last, and how many calls were sent before it was lost or
    handed over, past which a call that settles it ends what it does.
    """

    tool: str
    order: str | None
    rounds: list[list[Any]]
    end: str = "out"
    ticket: Any = None
    #: Its place among the calls sent.
    place: int = 0

    @property
    def last(self) -> float:
        out = self.end in ("out", "lost", "asked", "handed")
        return float("inf") if out else self.rounds[-1][1] or 0

    @property
    def gone(self) -> float:
        return self.rounds[-1][2]


#: Which tools' lost calls each tool ends: all of them, or those of its own order.
Claim: TypeAlias = Mapping[str, Iterable[str] | Mapping[str, Iterable[str]]]


def settled_by(settles: Claim, by: Sent, call: Sent) -> bool:
    """Return whether ``by``'s tool ends ``call``, as the library claims."""
    ended = settles.get(by.tool, ())
    if call.tool not in ended:
        return False
    apart = isinstance(ended, Mapping) and "order" in ended[call.tool]
    return not apart or by.order is None or by.order == call.order


@dataclass
class Session:
    """A gate and the calls made through it, on a clock of whole seconds."""

    spec: dict[str, Any]
    now: int = 0
    calls: list[Sent] = field(default_factory=list)
    settles: Claim = field(default_factory=dict)
    tools: Mapping[str, Contract] = field(default_factory=lambda: CONTRACTS)
    #: What the host reported, by the second it did.
    events: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gate = Gate(
            self.tools,
            [Monitor(read_policy(self.spec), clock=lambda: float(self.now))],
            [],
            preempts=frozenset({"stop", "halt"}),
            settles=agreeing(self.settles),
            clock=lambda: float(self.now),
        )

    def send(self, tool: str, order: str | None) -> bool:
        arguments = {} if order is None else {"order": order}
        if self.gate.before(tool, arguments) is not None:
            return False
        ticket = self.gate.made(tool)
        first = [self.now, None, float("inf")]
        self.calls.append(Sent(tool, order, [first], "out", ticket, len(self.calls)))
        return True

    def report(self, event: str) -> None:
        self.events[self.now] = event
        self.gate.overlap()
        _orders.reported(self.gate.monitors[0], event, float(self.now))

    def ends(self, call: Sent, end: str) -> None:
        arguments = dict(call.ticket.arguments)
        call.end, call.rounds[-1][1] = end, None if end == "handed" else self.now
        if end in ("yes", "no"):
            self.gate.after(call.tool, end, arguments, call.ticket)
        elif end == "error":
            self.gate.errored(call.tool, call.ticket)
        elif end == "handed":
            call.rounds[-1][2] = len(self.calls)
            self.gate.waits(call.ticket, handed=True)
        elif end == "asked":
            self.gate.waits(call.ticket)
        elif end == "unread":
            self.gate.unread(call.tool, arguments, call.ticket)
        else:
            call.rounds[-1][2] = len(self.calls)
            self.gate.lost(call.ticket)

    def resume(self, call: Sent) -> bool:
        if self.gate.before(call.tool, dict(call.ticket.arguments), resumed=call.ticket):
            if self.gate.question(call.ticket.number) is None:
                # A stop made since is the later word on the call, sent no more: it is over, acted
                # or not, but where its server works on.
                settled = any(
                    settled_by(self.settles, by, call)
                    for by in self.calls
                    if by.end in ("yes", "no") and by.place >= call.gone
                )
                if call.end == "handed":
                    call.rounds[-1][1] = self.now
                call.end = "lost" if call.end == "handed" and not settled else "error"
            return False
        self.gate.made(call.tool)
        if call.end == "handed":
            call.rounds[-1][1] = self.now
        call.rounds.append([self.now, None, float("inf")])
        call.end = "out"
        return True


class Policy:
    """A drawn policy's steps, by the state, the tool and the answer read, None for the call."""

    def __init__(self, spec: dict[str, Any], settles: Claim) -> None:
        self.settles = settles
        self.steps: dict[tuple[str, str, str | None], str] = {}
        self.lapses: dict[str, tuple[int, str]] = {}
        self.reports: dict[str, dict[str, str]] = {}
        for t in spec["transitions"]:
            if "after_s" in t:
                self.lapses[t["from"]] = (t["after_s"], t["to"])
            elif "event" in t:
                self.reports.setdefault(t["event"], {})[t["from"]] = t["to"]
            else:
                read = t.get("result", {}).get("const")
                self.steps.setdefault((t["from"], t["tool"], read), t["to"])
        self.initial, self.bad = spec["initial"], set(spec["bad"])
        self.per = "per" in spec

    def reads(self, call: Sent, order: str | None) -> bool:
        """Return whether ``call`` steps the instance of ``order``, None for the policy's own."""
        mine = not self.per or call.order is None or call.order == order
        return mine and any(tool == call.tool for _, tool, _ in self.steps)

    def settled(self, by: Sent, call: Sent) -> bool:
        """Return whether ``by``'s tool ends the calls to ``call``'s that no answer came for."""
        return settled_by(self.settles, by, call)

    def states(
        self,
        calls: list[Sent],
        order: str | None,
        now: int,
        events: Mapping[int, str] = MappingProxyType({}),
    ) -> set[str]:
        """Return every state some assignment of the calls' moments to seconds leaves at ``now``.

        ``events`` is what the host reported, by the second it did, each a moment of its own.
        """
        events = {at: event for at, event in events.items() if event in self.reports}
        mine = [call for call in calls if self.reads(call, order)]
        calls = [call for call in calls if call in mine or call.tool in self.settles]
        # The calls that end what each call does past each of its rounds.
        over = [
            [
                [n for n, by in enumerate(calls) if gone <= by.place and self.settled(by, call)]
                for _, _, gone in call.rounds
            ]
            for call in calls
        ]
        # A call that is lost is out until one that ends it is answered.
        last = [
            min([call.last, *(calls[n].last for n in by[-1] if calls[n].end in ("yes", "no"))])
            for call, by in zip(calls, over, strict=True)
        ]
        spread = [
            call not in mine
            or call.end in ("lost", "asked", "handed")
            or len(call.rounds) > 1
            or any((call.rounds[0][0] or 0) <= at <= last[n] for at in events)
            or any(
                other is not call
                and other in mine
                and (call.rounds[0][0] or 0) <= last[m]
                and (other.rounds[0][0] or 0) <= last[n]
                for m, other in enumerate(calls)
            )
            for n, call in enumerate(calls)
        ]
        live = {((0,) * len(calls), self.initial, 0)}
        for second in range(now + 1):
            due = set()
            for at, state, entered in live:
                due.add((at, *self.lapsed(state, entered, second)))
            seen = self.moved(due, calls, mine, over, spread, second)
            if second in events:
                moves = self.reports[events[second]]
                told = {
                    (at, moves[state], second) if state in moves else (at, state, entered)
                    for at, state, entered in seen
                }
                seen = self.moved(told, calls, mine, over, spread, second)
            live = {
                each
                for each in seen
                if all(
                    self.fits(call, each[0][n], second, spread=spread[n])
                    for n, call in enumerate(calls)
                )
            }
        return {state for _, state, _ in live}

    def moved(
        self,
        due: set[Any],
        calls: list[Sent],
        mine: list[Sent],
        over: list[list[list[int]]],
        spread: list[bool],
        second: int,
    ) -> set[Any]:
        """Return ``due`` and what any moments of the calls in ``second`` lead from it to."""
        seen, left = set(due), list(due)
        while left:
            at, state, entered = left.pop()
            for which, call in enumerate(calls):
                ended = [any(at[n] for n in by) for by in over[which]]
                if call.end == "lost" and ended[-1]:
                    continue
                for phase, read in self.moves(call, at[which], second, ended, spread=spread[which]):
                    to = self.steps.get((state, call.tool, read)) if call in mine else None
                    if state in self.bad:
                        to = None
                    moved = (*at[:which], phase, *at[which + 1 :])
                    next_ = (moved, *((state, entered) if to is None else (to, second)))
                    if next_ not in seen:
                        seen.add(next_)
                        left.append(next_)
        return seen

    def lapsed(self, state: str, entered: int, second: int) -> tuple[str, int]:
        """Return the state one entered at ``entered`` lapsed to by ``second``, and since when."""
        while state in self.lapses and entered + self.lapses[state][0] <= second:
            seconds, target = self.lapses[state]
            entered, state = entered + seconds, target
        return state, entered

    @staticmethod
    def moves(
        call: Sent, phase: int, second: int, ended: list[bool], *, spread: bool
    ) -> list[tuple[int, Any]]:
        """Return the moves ``call`` may make at ``second``: the phase, and what the policy reads.

        The phase is 0 before it acts, 1 once it has, and 2 once it reached its result. A call no
        other overlaps acts as it is sent and reaches its result as it is answered.

        One of several rounds acts while a round is out, and one handed over acts past it, until
        its next round or a call that settles it, which ``ended`` says of each round. What its last
        round returns may rest on what an earlier one kept in the request's state, or on what a
        person answered between two, so its result is reached at any moment from its first send.
        """
        out = [
            r
            for r, past in zip(call.rounds, ended, strict=True)
            if not past and r[0] <= second <= (call.last if r[1] is None else r[1])
        ]
        lost = call.end == "lost" and second >= (call.rounds[-1][0] or 0)
        if phase == 0 and not out and not lost:
            return []
        if phase == 0:
            return [(1, None)] if spread or second == call.rounds[0][0] else []
        if phase != 1 or call.end == "error":
            return []
        if not (call.rounds[0][0] or 0) <= second <= call.last:
            return []
        if not spread and second != call.rounds[-1][1]:
            return []
        if call.end in ("yes", "no"):
            return [(2, call.end)]
        return [(2, "yes"), (2, "no")] if call.end != "out" or spread else []

    @staticmethod
    def fits(call: Sent, phase: int, second: int, *, spread: bool) -> bool:
        """Return whether ``call`` may stand in ``phase`` past ``second``, as it was answered."""
        if call.end in ("yes", "no") and call.rounds[-1][1] == second:
            return phase == 2
        return spread or call.end != "out" or second < (call.rounds[0][0] or 0) or phase == 1


class Seen:
    """The states of the order the gate saw: each call acts as it is sent, or not at all."""

    def __init__(self, policy: Policy, order: str | None) -> None:
        self.policy, self.order = policy, order
        self.begin({policy.initial})

    def begin(self, states: set[str]) -> None:
        """Hold ``states`` with no call out."""
        self.live: set[tuple[frozenset[Sent], str]] = {(frozenset(), state) for state in states}
        self.out: set[Sent] = set()

    def to(self, state: str, call: Sent, read: str | None) -> str:
        moved = self.policy.steps.get((state, call.tool, read), state)
        return state if state in self.policy.bad else moved

    def shown(self) -> bool:
        """Return whether a bad state is held where each call out acted."""
        return any(state in self.policy.bad and acted >= self.out for acted, state in self.live)

    def read(self, call: Sent) -> None:
        """Read that ``call`` was sent, or how it ended."""
        if not self.policy.reads(call, self.order):
            return
        if call.end == "out":
            acted = {(at | {call}, self.to(state, call, None)) for at, state in self.live}
            self.live, self.out = self.live | acted, self.out | {call}
            return
        if call.end in ("yes", "no"):
            self.live = {(at, self.to(s, call, call.end)) for at, s in self.live if call in at}
        elif call.end != "error":
            self.live |= {(at, self.to(s, call, r)) for at, s in self.live for r in ENDS[:2]}
        self.live, self.out = {(at - {call}, s) for at, s in self.live}, self.out - {call}


def drawn(rng: random.Random, *, lapses: bool, bad: bool) -> dict[str, Any]:
    """Draw a policy over the tools and the states."""
    transitions: list[dict[str, Any]] = []
    targets = (*STATES, "bad") if bad else STATES
    for state in STATES:
        for tool in TOOLS:
            which = rng.random()
            if which < 0.35:
                transitions.append({"from": state, "tool": tool, "to": rng.choice(targets)})
            elif which < 0.7:
                read = {"const": rng.choice(["yes", "no"])}
                step = {"from": state, "tool": tool, "result": read, "to": rng.choice(targets)}
                transitions.append(step)
    if lapses:
        one, two = rng.sample(STATES, 2)
        transitions.append({"from": one, "after_s": rng.randint(1, 6), "to": two})
    spec = {"name": "p", "initial": "s", "bad": ["bad"] if bad else [], "transitions": transitions}
    spec = reached_part(spec)
    if rng.random() < 0.4:
        spec["per"] = "order"
    return spec


#: What a host reports to the policies `told` draws.
EVENTS = ("stopped", "cleared")


def told(rng: random.Random, spec: dict[str, Any]) -> dict[str, Any]:
    """Return ``spec`` with events between those of its states that are not bad."""
    at = {spec["initial"]} | {t[side] for t in spec["transitions"] for side in ("from", "to")}
    good = [state for state in STATES if state in at]
    events = [
        {"from": state, "event": event, "to": rng.choice(good)}
        for state in good
        for event in EVENTS
        if rng.random() < 0.6
    ]
    return spec | {"transitions": [*spec["transitions"], *events]}


#: The orders each instance is read for, None for the policy's own.
KEYS = ("x", "y", None)


def held(session: Session, policy: Policy, order: str | None) -> frozenset[str]:
    """Return the states the gate holds for ``order`` that are not bad."""
    # An order no call has named is read where the calls naming none left the policy.
    return session.gate.monitors[0].instance_held({"order": order or "z"}) - policy.bad


def step(
    session: Session, policy: Policy, rng: random.Random, ends: tuple[str, ...]
) -> Sent | None:
    """Make one move of a session: a call sent, one resumed or one ended; return it, if made."""
    session.now += rng.randint(1, 3)
    out = [call for call in session.calls if call.end == "out"]
    asked = [call for call in session.calls if call.end in ("asked", "handed")]
    can = [tool for tool in TOOLS if tool != "walk" or all(call.tool != "walk" for call in out)]
    if asked and rng.random() < 0.4:
        call = rng.choice(asked)
        return call if session.resume(call) else None
    if len(out) < 3 and (not out or rng.random() < 0.55):
        tool, order = rng.choice(can), rng.choice(KEYS)
        orders = [order] if policy.per and order else KEYS if policy.per else [None]
        reached = {
            policy.steps.get((state, tool, None))
            for each in orders
            for state in policy.states(session.calls, each, session.now, session.events)
        }
        admitted = session.send(tool, order)
        assert not (admitted and tool == "walk" and reached & policy.bad)
        return session.calls[-1] if admitted else None
    call = rng.choice(out)
    session.ends(call, rng.choice(ends))
    return call


#: What a robot's library says its tools end: a stop the walks, and a halt the stops and itself.
SETTLES = {"stop": ["walk"], "halt": ["stop", "halt"]}
#: The same, each ending the calls of its own order alone, and a call of none those of every one.
APART = {"stop": {"walk": ["order"]}, "halt": {"stop": ["order"], "halt": ["order"]}}


@pytest.mark.parametrize(
    ("ends", "settles"),
    [
        (ENDS[:2], {}),
        (ENDS[:4], {}),
        (ENDS, {}),
        ((*ENDS, "asked"), {}),
        ((*ENDS, "lost"), SETTLES),
        ((*ENDS, "lost", "asked"), SETTLES),
        ((*ENDS, "handed"), {}),
        ((*ENDS, "asked", "handed", "handed"), SETTLES),
        ((*ENDS, "lost", "lost"), APART),
        ((*ENDS, "asked", "handed", "handed"), APART),
    ],
    ids=[
        "answers",
        "errors",
        "lost",
        "asked",
        "settled",
        "settled-asked",
        "handed",
        "settled-handed",
        "settled-apart",
        "settled-apart-handed",
    ],
)
@pytest.mark.parametrize("lapses", [False, True], ids=["untimed", "timed"])
@pytest.mark.parametrize("positions", [_orders.POSITIONS, 1])
def test_a_gate_holds_every_state_an_order_of_the_calls_moments_leaves(
    monkeypatch: pytest.MonkeyPatch,
    ends: tuple[str, ...],
    settles: Claim,
    positions: int,
    *,
    lapses: bool,
) -> None:
    """The gate holds each state the oracle finds, and refuses each walk that acts into a bad one.
    It may hold another beside them, past `POSITIONS`, which one check of fifty does at most."""
    monkeypatch.setattr(_orders, "POSITIONS", positions)
    exact = more = 0
    for seed in range(100):
        rng = random.Random(seed)
        spec = drawn(rng, lapses=lapses, bad=seed % 2 == 0)
        session, policy = Session(spec, settles=settles), Policy(spec, settles)
        for _ in range(8):
            step(session, policy, rng, ends)
            for order in KEYS if policy.per else [None]:
                true = policy.states(session.calls, order, session.now) - policy.bad
                found = held(session, policy, order)
                assert found >= true, (seed, true - found, json.dumps(spec), session.calls)
                exact, more = exact + (found == true), more + (found != true)
    assert positions == 1 or 50 * more <= exact


#: What a violation says of each way a call ends, the bad state past it.
SAYS = {"out": "reached", "yes": "returned into", "no": "returned into"}


@pytest.mark.parametrize(
    ("ends", "settles"),
    [(ENDS[:4], {}), (ENDS, {}), ((*ENDS, "lost"), SETTLES), ((*ENDS, "lost"), APART)],
    ids=["errors", "lost", "settled", "settled-apart"],
)
@pytest.mark.parametrize("positions", [10**6, 1])
def test_a_gate_records_a_break_where_the_order_it_saw_reaches_one(
    monkeypatch: pytest.MonkeyPatch,
    ends: tuple[str, ...],
    settles: Claim,
    positions: int,
) -> None:
    """A call that takes the order the gate saw into a bad state is named with how it ended, and
    another is not. Once no call is out the bad state is held where that order reached it alone,
    and where each call is answered the states held are those the orders leave. Past `POSITIONS`
    a break may be recorded of a state no order reached."""
    monkeypatch.setattr(_orders, "POSITIONS", positions)
    past = 0
    for seed in range(100):
        rng = random.Random(seed)
        spec = drawn(rng, lapses=False, bad=True)
        session, policy = Session(spec, settles=settles), Policy(spec, settles)
        monitor = session.gate.monitors[0]
        orders = {order: Seen(policy, order) for order in (KEYS if policy.per else [None])}
        for _ in range(8):
            told = len(monitor.violations)
            before = {order: seen.shown() for order, seen in orders.items()}
            call = step(session, policy, rng, ends)
            if call is None:
                continue
            for seen in orders.values():
                seen.read(call)
            broken = any(seen.shown() > before[order] for order, seen in orders.items())
            said = monitor.violations[told:]
            end = f"{call.tool} {SAYS.get(call.end, 'may have returned into')} bad"
            assert all(text.endswith(end) for text in said), (seed, said, end)
            assert bool(said) >= broken, (seed, json.dumps(spec), session.calls)
            past += bool(said) > broken
            for order, seen in orders.items():
                left = policy.states(session.calls, order, session.now) - policy.bad
                if ends == ENDS[:4] and positions > 1:
                    assert held(session, policy, order) == left, (seed, order, json.dumps(spec))
                lost = [c for c in session.calls if c.end == "lost" and policy.reads(c, order)]
                if seen.out or lost:
                    continue
                held_bad = "bad" in monitor.instance_held({"order": order or "z"})
                assert held_bad >= seen.shown(), (seed, order, json.dumps(spec), session.calls)
                past += held_bad > seen.shown()
                seen.begin(left | (policy.bad if seen.shown() else set()))
    assert past == 0 or positions == 1


YES, NO = {"const": "yes"}, {"const": "no"}


@pytest.mark.parametrize(
    ("steps", "size", "ways"),
    [
        ([("s", "walk", "t")], 2, 2),
        ([("s", "walk", "t", YES)], 5, 4),
        ([("s", "walk", "t", YES), ("s", "walk", "u", NO), ("t", "walk", "u", YES)], 8, 7),
        ([("s", "walk", "t"), ("t", "walk", "u", YES)], 5, 5),
    ],
    ids=["acts", "ends", "each-answer", "both"],
)
def test_a_call_stands_in_a_phase_for_each_answer_the_policy_tells_apart(
    steps: list[tuple[Any, ...]], size: int, ways: int
) -> None:
    """Sent, acted, ended, and one for each result read out of a state beside any other. A call no
    policy reads as it acts is never held as sent alone."""
    policy = read_policy(_told(*steps))
    reading = _orders.Reading.of(policy, _orders.Sent("walk", {}, frozenset()))
    assert (reading.size, reading.ways, len(reading.others)) == (size, ways, size)
    phases = [phase for options in reading.phases.values() for phase, _ in options]
    assert phases == list(range(3, size))
    assert _orders.Reading.of(policy, _orders.Sent("walk", {}, frozenset())) is reading


def test_the_times_a_state_may_have_been_entered_in_are_one_span_where_they_meet() -> None:
    """A state lapses four seconds after its entry, and it is ten seconds: an entry at six or
    before is over, and what is left of two spans that meet is one."""
    spec = _told(("s", "walk", "t"))
    spec["transitions"] += [{"from": "t", "after_s": 4, "to": "s"}]
    lapses = {lapse.source: lapse for lapse in read_policy(spec).lapses}
    for spans, left in (
        ([(1, 6)], set()),
        ([(1, 7)], {(6, 7)}),
        ([(7, 8), (8, 9)], {(7, 9)}),
        ([(7, 9), (7, 8)], {(7, 9)}),
        ([(7, 8), (9, 9)], {(7, 8), (9, 9)}),
    ):
        reached = _orders._Reached(lapses, {(): {"t": frozenset(spans)}}, 9, 10)
        assert reached.held() == ({(): {"t": left}} if left else {})


def _told(*steps: tuple[Any, ...], per: str = "", scope: str = "") -> dict[str, Any]:
    """Return a policy of ``steps``: a state, a tool, the state it leads to and the result read."""
    spec: dict[str, Any] = {
        "name": "p",
        "initial": steps[0][0],
        "bad": ["bad"] if any(to == "bad" for _, _, to, *_ in steps) else [],
        "transitions": [
            {"from": one, "tool": tool, "to": to, **({"result": read[0]} if read else {})}
            for one, tool, to, *read in steps
        ],
    }
    return spec | ({"per": per} if per else {}) | ({"scope": scope} if scope else {})


#: No walk follows another till a stop has ended it.
MOVING = _told(("still", "walk", "moving"), ("moving", "stop", "still"), ("moving", "walk", "bad"))
#: The same, the walk read by its answer.
MOVED = _told(
    ("still", "walk", "moving", YES), ("moving", "stop", "still", YES), ("moving", "walk", "bad")
)


def _refused(session: Session, order: str | None = None) -> bool:
    """Return whether the next walk is refused, one admitted then answered as an error."""
    if not session.send("walk", order):
        return True
    session.ends(session.calls[-1], "error")
    return False


@pytest.mark.parametrize("per", ["", "order"], ids=["shared", "per-order"])
@pytest.mark.parametrize("end", ["error", "unread", "lost"])
def test_calls_that_fail_together_may_none_of_them_have_acted(end: str, per: str) -> None:
    """Two stops, or a stop and a halt no policy reads, are out at once after a walk and fail in
    either order: the robot may be walking still."""
    order = "x" if per else None
    for tools in (("stop", "stop"), ("stop", "halt"), ("halt", "stop")):
        for last in (0, 1):
            session = Session(MOVING | ({"per": per} if per else {}))
            assert session.send("walk", order)
            session.ends(session.calls[0], "yes")
            for tool in tools:
                assert session.send(tool, order)
            both = session.calls[1:]
            session.ends(both[1 - last], end)
            session.ends(both[last], end)
            assert _refused(session, order)


@pytest.mark.parametrize("answered", [("walk", "stop"), ("stop", "walk")])
@pytest.mark.parametrize("sent", [("walk", "stop"), ("stop", "walk")])
def test_a_stop_read_by_its_answer_may_have_acted_before_the_walk(
    sent: tuple[str, str], answered: tuple[str, str]
) -> None:
    session = Session(MOVED)
    assert all(session.send(tool, None) for tool in sent)
    out = {call.tool: call for call in session.calls}
    for tool in answered:
        session.ends(out[tool], "yes")
    assert _refused(session)


def test_an_answer_may_come_between_two_calls_sent_past_it() -> None:
    """The walk's answer moves the robot only between the stop and the halt: loaded, then limp."""
    session = Session(
        _told(
            ("free", "stop", "open"),
            ("open", "walk", "loaded", YES),
            ("loaded", "halt", "limp"),
            ("open", "halt", "shut"),
            ("limp", "walk", "bad"),
        )
    )
    for tool in ("walk", "stop", "halt"):
        assert session.send(tool, None)
        if tool != "walk":
            session.ends(session.calls[-1], "yes")
    session.ends(session.calls[0], "yes")
    assert "limp" in session.gate.monitors[0].held()
    assert _refused(session)


def test_a_retry_answered_was_made_whatever_became_of_the_first() -> None:
    """A walk no answer came for may not have acted, and one like it, sent again and answered, did:
    each is told by its own answer, so what follows a walk is admitted."""
    session = Session(_told(("still", "walk", "moved"), ("still", "halt", "bad")))
    assert session.send("walk", None)
    session.ends(session.calls[0], "lost")
    assert session.gate.monitors[0].held() == {"still", "moved"}
    assert session.send("walk", None)
    session.ends(session.calls[1], "yes")
    assert session.gate.monitors[0].held() == {"moved"}


def test_a_call_is_refused_where_one_still_out_may_not_have_acted() -> None:
    """The walk needs the stop made. The gate sent the stop first and no answer says it acted, so
    the walk is refused, though the order sent admits it, until the stop is answered."""
    session = Session(_told(("still", "stop", "ready"), ("still", "walk", "bad")))
    assert session.send("stop", None)
    assert not session.send("walk", None)
    session.ends(session.calls[0], "yes")
    assert session.send("walk", None)


def test_calls_no_answer_came_for_may_each_act_after_the_other() -> None:
    """Two walks timed out, and either may act still: a stop answered since leaves the robot where
    it began, where one of them has moved it, and where both have."""
    session = Session(
        _told(
            ("one", "walk", "two"),
            ("two", "walk", "three"),
            ("two", "stop", "one"),
            ("three", "stop", "one"),
        )
    )
    monitor = session.gate.monitors[0]
    for held in ({"one", "two"}, {"one", "two", "three"}):
        assert session.send("walk", None)
        session.ends(session.calls[-1], "lost")
        assert monitor.held() == held
    assert session.send("stop", None)
    session.ends(session.calls[-1], "yes")
    assert monitor.held() == {"one", "two", "three"}


def test_a_refused_call_beside_one_out_leaves_no_instance_for_its_value() -> None:
    """The walk for `x` is refused while a stop is out, so the policy holds nothing for `x`."""
    session = Session(_told(("still", "stop", "still"), ("still", "walk", "bad"), per="order"))
    assert session.send("stop", None)
    monitor = session.gate.monitors[0]
    assert not session.send("walk", "x")
    assert not monitor.instances
    assert session.send("halt", "x")
    assert not session.send("walk", "x")
    assert monitor.held() == {"still"}


def test_calls_no_answer_came_for_are_told_by_what_the_policy_reads_of_each() -> None:
    """Two walks and a halt timed out, each read by its answer alone. Both walks may arrive after a
    stop answered since, the second as well as the first."""
    session = Session(
        _told(
            ("one", "walk", "two", YES),
            ("two", "walk", "three", YES),
            ("one", "halt", "four", YES),
            *((state, "stop", "one") for state in ("two", "three", "four")),
        )
    )
    for tool in ("walk", "halt", "walk"):
        assert session.send(tool, None)
        session.ends(session.calls[-1], "lost")
    assert session.send("stop", None)
    session.ends(session.calls[-1], "yes")
    assert "three" in session.gate.monitors[0].held()


def test_two_calls_no_answer_came_for_that_the_policy_reads_apart_each_act_once() -> None:
    """A walk and a halt count alike as each acts, and a halt's answer is read too. Timed out both,
    they take the policy at most two states on from where a stop took it back to."""
    steps = [("one", "two"), ("two", "three"), ("three", "four")]
    told = [(one, tool, to) for tool in ("walk", "halt") for one, to in steps]
    back = [(one, "stop", "one") for one in ("two", "three")]
    session = Session(_told(*told, ("one", "halt", "one", YES), *back))
    for tool in ("walk", "halt"):
        assert session.send(tool, None)
        session.ends(session.calls[-1], "lost")
    assert session.send("stop", None)
    session.ends(session.calls[-1], "yes")
    assert session.gate.monitors[0].held() == {"one", "two", "three"}


@pytest.mark.parametrize("kept", [_orders.READINGS, 0], ids=["kept", "past what is kept"])
def test_calls_no_answer_came_for_that_the_policy_reads_alike_are_held_as_one(
    monkeypatch: pytest.MonkeyPatch, kept: int
) -> None:
    """Of five walks timed out, one is told apart and one stands for the rest, where the policy
    keeps how it reads a call and where it reads each anew."""
    monkeypatch.setattr(_orders, "READINGS", kept)
    session = Session(_told(("still", "walk", "moved")))
    for _ in range(5):
        assert session.send("walk", None)
        session.ends(session.calls[-1], "lost")
    race = session.gate.monitors[0].race
    assert race is not None
    assert (len(race.calls), len(race.late)) == (1, 1)


def test_a_bad_state_is_left_by_no_call_beside_the_one_that_reached_it() -> None:
    """The policy says a halt leads out of the bad state a stop reaches, and no call does."""
    session = Session(_told(("still", "stop", "bad"), ("bad", "halt", "still")))
    for tool in ("stop", "halt"):
        assert session.send(tool, None)
    for call in session.calls:
        session.ends(call, "yes")
    assert session.gate.monitors[0].held() == {"bad"}


def test_a_policy_keeps_so_many_readings_and_reads_a_call_past_them_alike(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The policy reads a walk, a stop and a halt each its own way, and keeps one of the three."""
    monkeypatch.setattr(_orders, "READINGS", 1)
    session = Session(
        _told(("one", "walk", "two"), ("two", "stop", "three"), ("three", "halt", "four"))
    )
    for tool in ("walk", "stop", "halt"):
        assert session.send(tool, None)
    assert session.gate.monitors[0].held() == {"one", "two", "three", "four"}
    assert len(session.gate.monitors[0].policy.readings) == 1


def test_a_refused_call_takes_back_no_lapse_that_came_due() -> None:
    """A yes lapses into a bad state ten seconds on. A call that meets it is taken back, and the
    state is held: the lapse is told of once, and no call follows it."""
    spec = _told(("still", "walk", "yes"), ("still", "stop", "still"))
    spec["transitions"] += [{"from": "yes", "after_s": 10, "to": "bad"}]
    spec["bad"] = ["bad"]
    session = Session(spec)
    assert session.send("walk", None)
    session.ends(session.calls[0], "yes")
    session.now = 10
    monitor = session.gate.monitors[0]
    broken, back = _orders.sent(monitor, Call("stop", {}, frozenset()), ordered=True)
    back()
    assert (broken, monitor.held()) == (True, {"bad"})
    assert session.gate.before("walk", {}) == "p holds bad: no call is made after it"
    assert [*monitor.violations] == ["p: a state lapsed into bad"]


@pytest.mark.parametrize("end", ["yes", "error", "unread", "lost", "asked"])
@pytest.mark.parametrize("sent", [("walk", "stop"), ("stop", "walk")])
def test_a_call_the_policy_reads_by_no_guard_moves_nothing(end: str, sent: tuple[str, str]) -> None:
    """The policy reads a stop for order `x` alone. One for no order beside a walk, sent before it
    or after, ends as it may and leaves the walk the only call that moves the policy."""
    only = {"type": "object", "properties": {"order": {"const": "x"}}, "required": ["order"]}
    spec = _told(("still", "walk", "moved"), ("still", "stop", "shut"))
    spec["transitions"][1]["arguments"] = only
    session = Session(spec)
    assert all(session.send(tool, None) for tool in sent)
    out = {call.tool: call for call in session.calls}
    session.ends(out["stop"], end)
    if end == "asked":
        assert session.resume(out["stop"])
        session.ends(out["stop"], "yes")
    session.ends(out["walk"], "yes")
    assert session.gate.monitors[0].held() == {"moved"}


def test_an_answer_after_the_order_seen_lapsed_into_a_bad_state_is_refused() -> None:
    """A walk is to be answered within ten seconds. A stop that moves nothing was sent beside it,
    and in every order of the two the walk is ten seconds old."""
    spec = _told(("still", "walk", "moving"), ("still", "stop", "still"))
    spec["transitions"] += [{"from": "moving", "after_s": 10, "to": "bad"}]
    spec["bad"] = ["bad"]
    for seconds, refused in ((9, None), (10, "p: a state lapsed into bad")):
        session = Session(spec)
        assert session.send("walk", None)
        assert session.send("stop", None)
        session.now = seconds
        assert session.gate.after("walk", "yes", {}, session.calls[0].ticket) == refused


@pytest.mark.parametrize("end", ["error", "yes"])
def test_a_guard_reads_the_arguments_of_a_call_beside_another(end: str) -> None:
    """The policy reads a stop for order `x` alone, and one for `x` is out beside a walk."""
    only = {"type": "object", "properties": {"order": {"const": "x"}}, "required": ["order"]}
    spec = _told(("still", "walk", "moved"), ("still", "stop", "shut"))
    spec["transitions"][1]["arguments"] = only
    session = Session(spec)
    assert session.send("walk", None)
    assert session.send("stop", "x")
    session.ends(session.calls[0], "error")
    session.ends(session.calls[1], end)
    left = {"shut", "moved"} | ({"still"} if end == "error" else set())
    assert session.gate.monitors[0].held() == left


@pytest.mark.parametrize("end", ["yes", "unread"])
def test_an_annotation_is_read_of_a_call_beside_another(end: str) -> None:
    """The policy reads a walk by its annotation. One for `x`, which no other call steps, and one
    for `y` beside a stop for it, are read alike."""
    spec = _told(("still", "stop", "still", NO), ("still", "", "moved"), per="order")
    spec["transitions"][1] = {
        "from": "still",
        "hint": "openWorldHint",
        "result": YES,
        "to": "moved",
    }
    walk = dataclasses.replace(CONTRACTS["walk"], hints=frozenset({"openWorldHint"}))
    session = Session(spec, tools={**CONTRACTS, "walk": walk})
    monitor = session.gate.monitors[0]
    assert session.send("stop", "y")
    for order in ("x", "y"):
        assert session.send("walk", order)
        session.ends(session.calls[-1], end)
        left = {"moved"} | ({"still"} if end == "unread" else set())
        assert monitor.instance_held({"order": order}) == left


def test_a_bad_state_reached_where_a_stop_out_had_not_acted_refuses_no_answer() -> None:
    """The walk's answer is bad from where the stop had not acted, and the gate saw the stop sent
    first. The answer is passed on, and no call follows it until the stop is answered."""
    session = Session(_told(("still", "stop", "shut"), ("still", "walk", "bad", YES)))
    for tool in ("stop", "walk"):
        assert session.send(tool, None)
    stop, walk = session.calls
    assert session.gate.after("walk", "yes", {}, walk.ticket) is None
    assert session.gate.before("walk", {}) == "p holds bad: no call is made after it"
    session.ends(stop, "yes")
    assert not session.gate.monitors[0].violations
    assert session.gate.monitors[0].held() == {"shut"}


def test_a_bad_state_reached_where_a_lost_call_never_acted_is_recorded() -> None:
    """A walk timed out, and the stop is bad where the walk did not act: no later answer says it
    did, so the order the gate saw may have broken the policy."""
    session = Session(_told(("still", "walk", "moved"), ("still", "stop", "bad")))
    assert session.send("walk", None)
    session.ends(session.calls[0], "lost")
    assert session.send("stop", None)
    assert session.gate.monitors[0].violations == ["p: stop reached bad"]


def test_a_call_past_the_bound_is_admitted_where_it_acts_into_no_bad_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Held at no position beside a halt, the walk moves the policy to no bad state, though a stop
    would."""
    monkeypatch.setattr(_orders, "POSITIONS", 1)
    steps = [("still", "walk", "moved"), ("still", "halt", "moved"), ("still", "stop", "bad")]
    session = Session(_told(*steps))
    assert session.send("halt", None)
    assert session.send("walk", None)


def test_as_many_calls_as_the_bound_admits_are_told_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two walks stand in four ways, and a third in more. A walk read by its answer alone is out as
    one that acted, so it stands in no phase before that."""
    monkeypatch.setattr(_orders, "POSITIONS", 4)
    session = Session(_told(("still", "walk", "moved")))
    for told, loose in ((1, 0), (2, 0), (2, 1)):
        assert session.send("walk", None)
        race = session.gate.monitors[0].race
        assert (len(race.calls), len(race.loose)) == (told, loose) if race else told == 1
    monkeypatch.undo()
    session = Session(_told(("still", "walk", "moved", YES)))
    for _ in range(2):
        assert session.send("walk", None)
    race = session.gate.monitors[0].race
    assert race is not None
    assert {phase for where in race.at for phase in where} == {1, 2, 3, 4}


def test_a_state_two_moves_lead_to_was_entered_when_each_did() -> None:
    """A state held since it was entered, and one a call takes to it now, are one state entered at
    either time, whichever of the two is read first."""
    old, now = frozenset({(1.0, 1.0)}), frozenset({(3.0, 3.0)})
    for held in ({"s": old, "t": old}, {"t": old, "s": old}):
        assert _orders.Race.moved(held, {"s": "t"}.get, 3.0) == {"t": old | now}


def test_a_walk_a_person_answered_late_moves_the_policy_from_then_on() -> None:
    """A walk asks at 2 s and is answered at 10 s: walking since 10 s at the earliest where its
    first round did not act, it is over by 15 s at the earliest there."""
    spec = _told(("still", "walk", "moving"), ("still", "halt", "ready"), ("ready", "walk", "on"))
    spec["transitions"] += [{"from": "on", "after_s": 5, "to": "over"}]
    session = Session(spec)
    session.gate.preempts = frozenset()
    assert session.send("walk", None)
    session.now = 2
    session.ends(session.calls[0], "asked")
    session.now = 9
    assert session.send("halt", None)
    session.ends(session.calls[1], "yes")
    session.now = 10
    assert session.resume(session.calls[0])
    monitor = session.gate.monitors[0]
    for second, over in ((14, False), (15, True)):
        session.now = second
        assert ("over" in monitor.held()) == over


def test_a_call_acts_until_its_round_ends_and_no_later_whatever_else_asks() -> None:
    """A walk sent at 0 s asks at 2 s, and a halt at 3 s: the walk acted by 2 s if at all, so it is
    over by 7 s at the latest."""
    spec = _told(("still", "walk", "moving"), ("over", "halt", "ready"))
    spec["transitions"] += [{"from": "moving", "after_s": 5, "to": "over"}]
    session = Session(spec)
    session.gate.preempts = frozenset()
    for tool in ("walk", "halt"):
        assert session.send(tool, None)
    for second, call in ((2, 0), (3, 1)):
        session.now = second
        session.ends(session.calls[call], "asked")
    monitor = session.gate.monitors[0]
    for second, moving in ((6, True), (8, False)):
        session.now = second
        assert ("moving" in monitor.held()) == moving


def test_one_that_settles_a_lost_call_and_is_read_by_its_answer_acts_past_its_send() -> None:
    """The walk timed out where it moved nothing. A stop that ends it is out, and may not have acted
    yet, so a walk past the halt made since may have arrived."""
    session = Session(
        _told(
            ("still", "halt", "ready"), ("ready", "walk", "moved"), ("moved", "stop", "ready", YES)
        ),
        settles=SETTLES,
    )
    assert session.send("walk", None)
    session.ends(session.calls[0], "lost")
    for tool in ("stop", "halt"):
        assert session.send(tool, None)
    assert session.gate.monitors[0].held() == {"still", "ready", "moved"}


def test_one_that_settles_the_walks_ends_each_of_them_and_no_halt() -> None:
    """Two walks and two halts timed out where none moved the policy, and a stop ends walks alone.
    From where it takes the policy both halts may act, and no walk."""
    session = Session(
        _told(
            ("still", "stop", "one"),
            ("one", "halt", "two"),
            ("two", "halt", "three"),
            ("one", "walk", "gone"),
            ("two", "walk", "gone"),
        ),
        settles={"stop": ["walk"]},
    )
    for tool in ("walk", "walk", "halt", "halt"):
        assert session.send(tool, None)
        session.ends(session.calls[-1], "lost")
    assert session.send("stop", None)
    monitor = session.gate.monitors[0]
    assert monitor.held() == {"still", "one", "two", "three"}
    session.ends(session.calls[-1], "yes")
    assert monitor.held() == {"one", "two", "three"}


@pytest.mark.parametrize(
    ("positions", "left"), [(_orders.POSITIONS, {"still"}), (1, {"still", "moving"})]
)
def test_a_race_is_over_once_each_lost_call_is_settled(
    monkeypatch: pytest.MonkeyPatch, positions: int, left: set[str]
) -> None:
    """Three walks timed out, one told apart and the others held as one, or all of them so. The
    stop that ends walks is answered, and none is held. Past the bound the stop may have acted at
    any time, so a walk may have moved the robot after it."""
    monkeypatch.setattr(_orders, "POSITIONS", positions)
    steps = [("still", "walk", "moving", YES), ("moving", "stop", "still", YES)]
    session = Session(_told(*steps), settles=SETTLES)
    for _ in range(3):
        assert session.send("walk", None)
        session.ends(session.calls[-1], "lost")
    assert session.send("stop", None)
    session.ends(session.calls[-1], "yes")
    monitor = session.gate.monitors[0]
    assert (monitor.race, monitor.out, monitor.held()) == (None, None, left)


def test_two_lost_walks_the_policy_reads_apart_each_act_past_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A walk to `x` and one to `y` timed out, each held at no position. Once a halt has moved the
    robot on from where both took it, the walk to `x` may act again."""
    monkeypatch.setattr(_orders, "POSITIONS", 1)
    spec = _told(
        ("one", "walk", "two"),
        ("two", "walk", "three"),
        ("three", "halt", "four"),
        ("four", "walk", "five"),
    )
    for at, order in ((0, "x"), (1, "y"), (3, "x")):
        to = {"type": "object", "properties": {"order": {"const": order}}, "required": ["order"]}
        spec["transitions"][at]["arguments"] = to
    session = Session(spec)
    for order in ("x", "y"):
        assert session.send("walk", order)
        session.ends(session.calls[-1], "lost")
    assert session.send("halt", None)
    assert session.gate.monitors[0].held() == {"one", "two", "three", "four", "five"}


def test_no_lost_call_acts_again_in_the_order_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """A walk timed out, held at no position. It acted as it was sent or not at all in the order the
    gate saw, so the bad state a second walk would reach refuses no answer as time goes by."""
    monkeypatch.setattr(_orders, "POSITIONS", 1)
    spec = _told(("still", "walk", "moved"), ("moved", "walk", "bad"), ("still", "halt", "shut"))
    spec["transitions"] += [{"from": "shut", "after_s": 5, "to": "still"}]
    session = Session(spec)
    assert session.send("walk", None)
    session.ends(session.calls[0], "lost")
    assert session.send("halt", None)
    session.now = 9
    halt = session.calls[1]
    assert session.gate.after("halt", "yes", {}, halt.ticket) is None
    assert not session.gate.monitors[0].violations
    assert "bad" in session.gate.monitors[0].held()


def test_a_state_a_call_lapses_into_lapses_in_its_turn() -> None:
    """A walk moves for two seconds, coasts for three and stops, all before anything is read."""
    spec = _told(("still", "walk", "moving"), ("still", "halt", "still"))
    spec["transitions"] += [
        {"from": "moving", "after_s": 2, "to": "coasting"},
        {"from": "coasting", "after_s": 3, "to": "stopped"},
    ]
    session = Session(spec)
    assert session.send("walk", None)
    session.ends(session.calls[0], "yes")
    for _ in range(2):
        assert session.send("halt", None)
    for seconds, held in ((4, {"coasting"}), (5, {"stopped"})):
        session.now = seconds
        monitor = session.gate.monitors[0]
        assert monitor.race is not None
        assert monitor.race.passed(seconds).states() == held


def test_the_end_of_a_run_reads_what_its_lost_call_lapsed_into() -> None:
    """A walk timed out and may be moving since, and a robot moving for ten seconds is a fault."""
    spec = _told(("still", "walk", "moving"))
    spec["transitions"] += [{"from": "moving", "after_s": 10, "to": "bad"}]
    spec["bad"] = ["bad"]
    for seconds, broken in ((9, False), (10, True)):
        session = Session(spec)
        assert session.send("walk", None)
        session.ends(session.calls[0], "lost")
        session.now = seconds
        assert _orders.closing(session.gate.monitors[0]) is broken


def test_the_end_of_a_run_reads_what_its_lost_call_lapsed_into_and_must_leave() -> None:
    """A robot moving for ten seconds owes a rest, and a run may not end before it has one."""
    spec = _told(("still", "walk", "moving"), ("tired", "halt", "still"))
    spec["transitions"] += [{"from": "moving", "after_s": 10, "to": "tired"}]
    spec["pending"] = ["tired"]
    for seconds, owed in ((9, False), (10, True)):
        session = Session(spec)
        assert session.send("walk", None)
        session.ends(session.calls[0], "lost")
        # The clock runs on between two readings of it.
        ticks = itertools.count(seconds * 4)
        monitor = session.gate.monitors[0]
        monitor.clock = lambda ticks=ticks: next(ticks) / 4
        assert _orders.closing(monitor) is owed


@pytest.mark.parametrize("answers", [None, "yes"])
def test_an_outcome_no_check_read_is_one_its_tool_s_contract_lists(answers: str | None) -> None:
    """A walk answered "no" faults the robot, which a walk that only ever says "yes" never does."""
    steps = [("still", "walk", "moving"), ("moving", "walk", "bad", {"const": "no"})]
    monitor = Monitor(read_policy(_told(*steps)))
    told = None if answers is None else compile_schema({"const": answers})
    walk = _orders.Sent("walk", {}, frozenset(), [monitor], answers=told)
    assert not monitor.observe("walk", {})
    _orders.overlapped(walk)
    assert _orders.ended(monitor, walk, "unread") is (answers is None)


def test_a_call_that_answered_with_an_error_may_not_have_acted_in_the_order_seen() -> None:
    """The stop moves a walking robot to rest and faults one at rest, so where the walk answers that
    it did not start, the order the gate saw is one the stop faulted in."""
    steps = [("still", "walk", "moving"), ("moving", "stop", "still"), ("still", "stop", "bad")]
    for end, broken in (("error", True), ("yes", False)):
        session = Session(_told(*steps))
        for tool in ("walk", "stop"):
            assert session.send(tool, None)
        [monitor], walk = session.gate.monitors, session.calls[0].ticket
        value = "yes" if end == "yes" else None
        how = "result" if end == "yes" else end
        assert _orders.ended(monitor, walk, how, value) is broken


@pytest.mark.parametrize("positions", [_orders.POSITIONS, 1], ids=["told-apart", "past-the-bound"])
def test_an_error_meets_no_guard_on_an_answer(
    monkeypatch: pytest.MonkeyPatch, positions: int
) -> None:
    """The guard takes any answer, null among them. An error is none."""
    monkeypatch.setattr(_orders, "POSITIONS", positions)
    session = Session(_told(("still", "walk", "arrived", {}), ("still", "halt", "still")))
    for tool in ("halt", "walk"):
        assert session.send(tool, None)
    monitor = session.gate.monitors[0]
    assert _orders.ended(monitor, session.calls[1].ticket, "error") is False
    assert monitor.race is not None
    seen = {state for held in monitor.race.seen.values() for state in held}
    assert seen == {"still"}


def test_a_question_no_one_answers_beside_another_call_returned_no_result() -> None:
    """The walk is bad once it answers yes. It asked a person, who answered nothing in time."""
    session = Session(_told(("still", "walk", "bad", YES), ("still", "halt", "still")))
    for tool in ("halt", "walk"):
        assert session.send(tool, None)
    session.ends(session.calls[1], "asked")
    session.now = SEALED_SECONDS
    session.gate.expire()
    [monitor] = session.gate.monitors
    assert (monitor.violations, monitor.held()) == ([], {"still"})


def test_a_walk_lost_after_a_stop_ended_one_is_ended_by_the_next() -> None:
    """The halt may act yet, so the calls are held beside each other all along."""
    steps = [("still", "walk", "moving"), ("moving", "stop", "still"), ("still", "halt", "shut")]
    session = Session(_told(*steps), settles={"stop": ["walk"]})
    assert session.send("halt", None)
    session.ends(session.calls[0], "lost")
    for _ in range(2):
        for tool, end in (("walk", "lost"), ("stop", "yes")):
            assert session.send(tool, None)
            session.ends(session.calls[-1], end)
        assert session.gate.monitors[0].held() == {"still", "shut"}


def test_a_stop_still_out_ends_the_lost_walk_whatever_other_call_was_answered() -> None:
    """The stop is out as the halt beside it is answered. Once the stop has acted the walk that
    timed out moves nothing, so the robot is at rest or was never stopped."""
    steps = [("still", "stop", "at rest"), ("at rest", "walk", "gone"), ("still", "halt", "still")]
    session = Session(_told(*steps), settles={"stop": ["walk"]})
    assert session.send("walk", None)
    session.ends(session.calls[0], "lost")
    for tool in ("stop", "halt"):
        assert session.send(tool, None)
    session.ends(session.calls[2], "yes")
    assert session.send("halt", None)
    assert session.gate.monitors[0].held() == {"still", "at rest"}


def test_an_order_no_answer_showed_is_logged_with_each_bad_state_it_reaches(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The stop is bad before the halt, and the halt before the walk, in no order the gate saw."""
    session = Session(
        _told(
            ("still", "walk", "moved"),
            ("moved", "halt", "shut"),
            ("still", "halt", "stuck"),
            ("moved", "stop", "limp"),
        )
        | {"bad": ["limp", "stuck"]}
    )
    for tool in ("walk", "halt", "stop"):
        assert session.send(tool, None)
    for call in session.calls:
        session.ends(call, "yes")
    said = "p may have been broken: in an order no answer rules out, calls that overlapped reached"
    assert caplog.messages == [f"{said} limp, stuck"]
    assert session.gate.monitors[0].held() == {"shut"}


def test_a_value_two_calls_left_where_they_found_it_is_held_no_more() -> None:
    """A walk for each order is out at once, and each is answered no. The next call drops the
    instance of the last, which holds the states a new one would, and keeps none for a call out."""
    session = Session(_told(("still", "walk", "moved", YES), per="order"))
    monitor = session.gate.monitors[0]
    for order in ("x", "x"):
        assert session.send("walk", order)
    session.ends(session.calls[0], "no")
    assert len(monitor.instances) == 1
    session.ends(session.calls[1], "no")
    assert not monitor.instances


def test_a_bad_state_reached_past_the_bound_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop held at no position is one no answer tells from the others, so the bad state it
    reaches stays once it is answered."""
    monkeypatch.setattr(_orders, "POSITIONS", 1)
    session = Session(_told(("still", "halt", "still"), ("still", "stop", "bad")))
    assert session.send("halt", None)
    assert session.send("stop", None)
    for call in session.calls:
        session.ends(call, "yes")
    assert "bad" in session.gate.monitors[0].held()


def test_an_instance_first_named_beside_a_call_out_begins_as_that_call_was_sent() -> None:
    """The stop, sent at 10 s, is one of every order. Order `x`, first named at 11 s, may be ready
    since 10 s at the earliest, so it is not gone before 15 s."""
    spec = _told(("still", "stop", "ready"), ("still", "walk", "moved"), per="order")
    spec["transitions"] += [
        {"from": "ready", "after_s": 5, "to": "gone"},
    ]
    session = Session(spec)
    session.gate.preempts = frozenset({"walk"})
    session.now = 10
    assert session.send("stop", None)
    session.now = 11
    assert session.send("walk", "x")
    x, monitor = {"order": "x"}, session.gate.monitors[0]
    assert monitor.instance_held(x) == {"still", "moved", "ready"}
    session.now = 15
    assert monitor.instance_held(x) == {"still", "moved", "ready", "gone"}


def test_an_instance_a_call_out_steps_is_kept_though_it_holds_the_states_a_new_one_would() -> None:
    """The walk for `x` arrived nowhere and the stop for it moves nothing yet, so `x` is where an
    order no call named is. A halt for every order readies each, and the stop, out still, may then
    have shut `x`."""
    session = Session(
        _told(
            ("still", "halt", "ready"),
            ("ready", "stop", "shut"),
            ("still", "walk", "moved", YES),
            per="order",
        )
    )
    assert session.send("stop", "x")
    assert session.send("walk", "x")
    session.ends(session.calls[1], "no")
    assert session.send("halt", None)
    session.ends(session.calls[2], "yes")
    assert session.gate.monitors[0].instance_held({"order": "x"}) == {"ready", "shut"}
    assert session.gate.monitors[0].instance_held({"order": "y"}) == {"ready"}


def test_a_state_an_order_not_seen_lapses_into_refuses_no_other_call_s_answer() -> None:
    """A halt sent into the walk for `x` may have acted before it, and the walk then lapses into a
    bad state. The answer for `y` is passed on, and no call follows."""
    spec = _told(("still", "walk", "moving"), ("moving", "halt", "still"), per="order")
    spec["transitions"] += [{"from": "moving", "after_s": 5, "to": "bad"}]
    spec["bad"] = ["bad"]
    session = Session(spec)
    assert session.send("walk", "x")
    assert session.send("halt", "x")
    session.ends(session.calls[0], "yes")
    assert session.send("halt", "y")
    session.now = 10
    answered = session.calls[2]
    assert session.gate.after("halt", "yes", {"order": "y"}, answered.ticket) is None
    assert session.gate.before("walk", {"order": "y"}) == "p holds bad: no call is made after it"


#: What a run and a gate step a policy by, of the call out that a lapse came due in.
STEPS: dict[str, Callable[[Monitor, _orders.Sent], Any]] = {
    "sent": lambda m, _: _orders.sent(m, Call("stop", {}, frozenset()), ordered=True)[0],
    "stop-sent": lambda m, _: _orders.sent(m, Call("stop", {}, frozenset()), ordered=False)[0],
    "resumed": lambda m, walk: _orders.resumed(m, walk)[0],
    "result": lambda m, walk: _orders.ended(m, walk, "result", "yes"),
    "error": lambda m, walk: _orders.ended(m, walk, "error"),
    "unread": lambda m, walk: _orders.ended(m, walk, "unread"),
    "lost": _orders.lost,
    "asked": _orders.asked,
    "settled": lambda m, _: _orders.settled(
        m, Call("stop", {}, frozenset(), settles={"walk": frozenset()})
    ),
    "closing": lambda m, _: _orders.closing(m),
}


@pytest.mark.parametrize("due", [False, True], ids=["in-time", "due"])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-halt"])
@pytest.mark.parametrize("step", STEPS)
def test_each_step_tells_once_of_a_lapse_that_came_due_since_the_last(
    step: str, *, beside: bool, due: bool
) -> None:
    """A walk is out, and its state lapses into a bad one after ten seconds. The next step says so,
    whichever it is, by one reading of the clock: two could tell a chain of lapses out of order."""
    spec = _told(("still", "walk", "moving"), ("still", "halt", "still"))
    spec["transitions"] += [{"from": "moving", "after_s": 10, "to": "bad"}]
    spec["bad"] = ["bad"]
    now, read = 0.0, 0

    def clock() -> float:
        nonlocal read
        read += 1
        return now

    monitor = Monitor(read_policy(spec), clock=clock)
    walk = Call("walk", {}, frozenset())
    assert (_orders.sent(monitor, walk, ordered=True)[0], read) == (False, 1)
    if beside:
        assert not _orders.sent(monitor, Call("halt", {}, frozenset()), ordered=True)[0]
    now, read = 10.0 if due else 9.0, 0
    assert (STEPS[step](monitor, walk), read) == (due, 1 if due or step != "closing" else 2)
    assert [*monitor.violations] == ["p: a state lapsed into bad"] * due
    assert not monitor.elapse(monitor.now())
    assert ("bad" in monitor.held()) is due


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-halt"])
@pytest.mark.parametrize("how", ["unread", "lost"])
def test_a_walk_no_answer_came_for_returned_nothing_where_it_did_not_act(
    how: str, *, beside: bool
) -> None:
    """A "no" leads from still to a bad state, and a walk that acted left it before it answered."""
    spec = _told(
        ("still", "walk", "moving"), ("still", "walk", "bad", NO), ("still", "halt", "still")
    )
    monitor = Monitor(read_policy(spec))
    walk = Call("walk", {}, frozenset())
    _orders.sent(monitor, walk, ordered=True)
    if beside:
        _orders.sent(monitor, Call("halt", {}, frozenset()), ordered=True)
    assert not (_orders.lost(monitor, walk) if how == "lost" else _orders.ended(monitor, walk, how))
    assert (monitor.held(), [*monitor.violations]) == ({"still", "moving"}, [])


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-halt"])
def test_a_walk_that_failed_may_have_acted_and_lapse_whatever_is_out_beside_it(
    *, beside: bool
) -> None:
    """A robot told to walk for `x` answered with an error, so it may be walking, and it lapses into
    a bad state while the call for `y` is out: that call's answer is refused."""
    spec = _told(("still", "walk", "moving"), ("still", "halt", "still"), per="order")
    spec["transitions"] += [{"from": "moving", "after_s": 5, "to": "bad"}]
    spec["bad"] = ["bad"]
    session = Session(spec)
    if beside:
        assert session.send("halt", "x")
    assert session.send("walk", "x")
    session.ends(session.calls[-1], "error")
    assert session.send("halt", "y")
    session.now = 10
    answered = session.gate.after("halt", "yes", {"order": "y"}, session.calls[-1].ticket)
    assert answered == 'p for order "x": a state lapsed into bad'


def test_a_yes_spent_by_a_walk_a_stop_overtook_leaves_the_session_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A yes admits one walk and a stop withdraws it. A stop into the walk may have withdrawn the
    yes first, which is logged once both are answered, and the next question is asked."""
    asks = _told(
        ("unasked", "halt", "yes", YES),
        ("yes", "walk", "unasked"),
        ("yes", "stop", "unasked"),
        ("unasked", "walk", "bad"),
    )
    session = Session(asks)
    for tool in ("halt", "walk", "stop"):
        assert session.send(tool, None)
        if tool == "halt":
            session.ends(session.calls[-1], "yes")
    session.ends(session.calls[2], "yes")
    session.ends(session.calls[1], "yes")
    assert session.gate.monitors[0].held() == {"unasked"}
    assert len(caplog.messages) == 1
    assert session.send("halt", None)
    session.ends(session.calls[-1], "yes")
    assert session.send("walk", None)


def test_a_round_that_answers_a_question_is_read_beside_the_calls_made_since() -> None:
    """A walk asks a person, and a halt is made while they think. Where the halt forbids a walk the
    answered one is refused, though its first round was admitted, and may be answered once a halt
    has let it be; where it does not, the walk answered is one walk."""
    limp = _told(
        ("up", "walk", "up"),
        ("up", "halt", "limp"),
        ("limp", "halt", "up"),
        ("limp", "walk", "bad"),
    )
    session = Session(limp)
    session.gate.preempts = frozenset()
    assert session.send("walk", None)
    walk = session.calls[0]
    session.ends(walk, "asked")
    assert session.send("halt", None)
    session.ends(session.calls[1], "yes")
    assert not session.resume(walk)
    assert session.send("halt", None)
    session.ends(session.calls[2], "yes")
    assert session.gate.question(walk.ticket.number) is walk.ticket
    assert session.resume(walk)
    # One answer makes one call, sent again before the call is answered or after it.
    assert session.gate.question(walk.ticket.number) is None
    session.ends(walk, "yes")
    assert session.gate.question(walk.ticket.number) is None
    assert session.gate.monitors[0].held() == {"up"}


def test_an_answer_to_one_question_makes_the_call_that_asked_it() -> None:
    """Two walks ask under one text, and the first is answered: the second may have acted or not."""
    session = Session(_told(("still", "walk", "moved"), per="order"))
    for order in ("x", "y"):
        assert session.send("walk", order)
        session.ends(session.calls[-1], "asked")
    first = session.calls[0]
    assert session.gate.question(1) is first.ticket
    assert session.resume(first)
    session.ends(first, "yes")
    monitor = session.gate.monitors[0]
    assert monitor.instance_held({"order": "x"}) == {"moved"}
    assert monitor.instance_held({"order": "y"}) == {"still", "moved"}


def test_a_stop_made_while_a_person_is_asked_ends_the_call_that_asked() -> None:
    """The walk was sent before the stop, the later word on it, so its answer makes no walk: it may
    have acted in its first round, and the agent is told to send it again."""
    session = Session(_told(("still", "walk", "moved")))
    assert session.send("walk", None)
    walk = session.calls[0]
    session.ends(walk, "asked")
    assert session.send("stop", None)
    session.ends(session.calls[1], "yes")
    assert session.gate.before("walk", {}, resumed=walk.ticket) == (
        "walk was sent before stop, which was made while it waited: "
        "send it again if it is still wanted"
    )
    assert session.gate.question(walk.ticket.number) is None
    assert session.gate.monitors[0].held() == {"still", "moved"}
    assert session.gate.monitors[0].race is None


def test_a_question_no_one_answers_ends_with_its_state() -> None:
    """Each question is held for the time its state is sealed, and no longer, so a gate that asks
    for ever holds only those still answerable. The walk of one that ends so may have acted."""
    session = Session(_told(("still", "walk", "moved"), ("moved", "walk", "moved")))
    for asked in range(1, 21):
        assert session.send("walk", None)
        session.ends(session.calls[-1], "asked")
        assert session.calls[-1].ticket.number == asked
        session.now += SEALED_SECONDS - 1
        assert session.gate.question(asked) is session.calls[-1].ticket
        session.now += 1
        # The next call reads the time, and so does an answer to a question.
        if asked % 2:
            assert session.gate.before("halt", {"order": "no order"}) is not None
        else:
            assert session.gate.question(asked) is None
        assert session.gate.monitors[0].race is None
    assert session.gate.monitors[0].held() == {"still", "moved"}


def test_each_principal_s_stops_are_read_beside_its_own_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ann walks, and she and Bob stop, in either order: her walk may have loaded the robot before
    her own stop, whoever stopped last."""
    limp = _told(
        ("empty", "walk", "loaded", YES),
        ("loaded", "stop", "limp"),
        ("limp", "walk", "bad"),
        scope="principal",
    )
    who = [""]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    for stops in (["ann"], ["ann", "bob"], ["bob", "ann"]):
        session = Session(limp)
        for name, tool in (("ann", "walk"), *((name, "stop") for name in stops)):
            who[0] = name
            assert session.send(tool, None)
        for call, name in zip(session.calls[1:], stops, strict=True):
            who[0] = name
            session.ends(call, "yes")
        who[0] = "ann"
        session.ends(session.calls[0], "yes")
        assert _refused(session)


def test_an_instance_two_calls_step_in_turn_keeps_the_states_of_both() -> None:
    """A switch shuts an open door or opens a shut one. One made between a walk's question and its
    answer, after a halt that shuts the door, ends with an error: the door may be shut."""
    session = Session(
        _told(
            ("shut", "stop", "open"),
            ("open", "stop", "shut"),
            ("open", "halt", "shut"),
            ("shut", "walk", "bad"),
        )
    )
    session.gate.preempts = frozenset()
    assert session.send("stop", None)
    session.ends(session.calls[0], "yes")
    assert session.send("walk", None)
    walk = session.calls[1]
    session.ends(walk, "asked")
    for tool, end in (("halt", "yes"), ("stop", "error")):
        assert session.send(tool, None)
        session.ends(session.calls[-1], end)
    assert not session.resume(walk)


FRESH = read_flow(
    {
        "name": "measured",
        "sources": ["halt"],
        "sink": {"tool": "grasp", "argument": "status"},
        "only": True,
        "fresh": True,
    }
)
GRASP = read_contract(
    {
        "name": "grasp",
        "inputSchema": {"type": "object", "properties": {"status": {"enum": ["yes", "no"]}}},
        "outputSchema": {"type": "object"},
    }
)


@pytest.mark.parametrize(
    ("walk_ends", "fresh"), [("yes", False), ("error", False), ("lost", False), ("before", True)]
)
def test_a_reading_taken_while_a_call_that_may_act_is_out_is_not_fresh(
    walk_ends: str, *, fresh: bool
) -> None:
    """A walk is out while a reading is taken, or no answer came for it and it may act yet: what
    was read may be from before it. A reading taken once the walk is answered is fresh."""
    reading = dataclasses.replace(CONTRACTS["halt"], hints=frozenset({"readOnlyHint"}))
    tools = {**CONTRACTS, "halt": reading, "grasp": GRASP}
    gate = Gate(tools, [], [FRESH], preempts=frozenset({"halt"}))
    walk = _admitted(gate, "walk")
    if walk_ends == "before":
        gate.after("walk", "yes", {}, walk)
    elif walk_ends == "lost":
        gate.lost(walk)
    read = _admitted(gate, "halt")
    if walk_ends == "yes":
        gate.after("walk", "yes", {}, walk)
    elif walk_ends == "error":
        gate.errored("walk", walk)
    assert gate.after("halt", "yes", {}, read) is None
    assert (gate.before("grasp", {"status": "yes"}) is None) == fresh


def _admitted(gate: Gate, tool: str) -> Call:
    assert gate.before(tool, {}) is None
    return gate.made(tool)
