"""The states a gate holds while calls overlap are those the orders of their moments leave.

A call acts at a moment between its send and its answer and reaches its result at a later one, so
the oracle here walks every assignment of those moments to whole seconds. It is written apart from
the package: tuples and sets alone, no belief kept between two checks.
"""

from __future__ import annotations

import dataclasses
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pytest
from reached_part import reached_part

from valgebra_planning import _orders
from valgebra_planning.contracts import read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Monitor, read_policy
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
#: How a call may end: with either result, an error, a result refused, or no answer at all.
ENDS = ("yes", "no", "error", "unread", "lost")


@dataclass(eq=False)
class Sent:
    """One call as the session made it: the rounds it was out in, and how the last ended."""

    tool: str
    order: str | None
    rounds: list[list[int | None]]
    end: str = "out"
    ticket: Any = None
    #: Its place among the calls sent, and how many were sent before no answer came for it.
    place: int = 0
    gone: float = float("inf")

    @property
    def last(self) -> float:
        return float("inf") if self.end in ("out", "lost", "asked") else self.rounds[-1][1] or 0


@dataclass
class Session:
    """A gate and the calls made through it, on a clock of whole seconds."""

    spec: dict[str, Any]
    now: int = 0
    calls: list[Sent] = field(default_factory=list)
    settles: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gate = Gate(
            CONTRACTS,
            [Monitor(read_policy(self.spec), clock=lambda: float(self.now))],
            [],
            preempts=frozenset({"stop", "halt"}),
            settles=self.settles,
            clock=lambda: float(self.now),
        )

    def send(self, tool: str, order: str | None) -> bool:
        arguments = {} if order is None else {"order": order}
        if self.gate.before(tool, arguments) is not None:
            return False
        ticket = self.gate.made(tool)
        self.calls.append(Sent(tool, order, [[self.now, None]], "out", ticket, len(self.calls)))
        return True

    def ends(self, call: Sent, end: str) -> None:
        arguments = dict(call.ticket.arguments)
        call.end, call.rounds[-1][1] = end, self.now
        if end in ("yes", "no"):
            self.gate.after(call.tool, end, arguments, call.ticket)
        elif end == "error":
            self.gate.errored(call.tool, call.ticket)
        elif end == "asked":
            self.gate.waits(call.ticket)
        elif end == "unread":
            self.gate.unread(call.tool, arguments, call.ticket)
        else:
            call.gone = len(self.calls)
            self.gate.lost(call.ticket)

    def resume(self, call: Sent) -> bool:
        if self.gate.before(call.tool, dict(call.ticket.arguments), resumed=call.ticket):
            if self.gate.question(call.ticket.number) is None:
                # A stop made since ended the call, acted or not.
                call.end = "error"
            return False
        self.gate.made(call.tool)
        call.rounds.append([self.now, None])
        call.end = "out"
        return True


class Policy:
    """A drawn policy's steps, by the state, the tool and the answer read, None for the call."""

    def __init__(self, spec: dict[str, Any], settles: Mapping[str, frozenset[str]]) -> None:
        self.settles = settles
        self.steps: dict[tuple[str, str, str | None], str] = {}
        self.lapses: dict[str, tuple[int, str]] = {}
        for t in spec["transitions"]:
            if "after_s" in t:
                self.lapses[t["from"]] = (t["after_s"], t["to"])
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
        return call.tool in self.settles.get(by.tool, ())

    def states(self, calls: list[Sent], order: str | None, now: int) -> set[str]:
        """Return every state some assignment of the calls' moments to seconds leaves at ``now``."""
        mine = [call for call in calls if self.reads(call, order)]
        calls = [call for call in calls if call in mine or call.tool in self.settles]
        over = [
            [n for n, by in enumerate(calls) if call.gone <= by.place and self.settled(by, call)]
            for call in calls
        ]
        # A call that is lost is out until one that ends it is answered.
        last = [
            min([call.last, *(calls[n].last for n in by if calls[n].end in ("yes", "no"))])
            for call, by in zip(calls, over, strict=True)
        ]
        spread = [
            call not in mine
            or call.end in ("lost", "asked")
            or len(call.rounds) > 1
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
            seen, left = set(due), list(due)
            while left:
                at, state, entered = left.pop()
                for which, call in enumerate(calls):
                    if any(at[n] for n in over[which]):
                        continue
                    for phase, read in self.moves(call, at[which], second, spread=spread[which]):
                        to = self.steps.get((state, call.tool, read)) if call in mine else None
                        if state in self.bad:
                            to = None
                        moved = (*at[:which], phase, *at[which + 1 :])
                        next_ = (moved, *((state, entered) if to is None else (to, second)))
                        if next_ not in seen:
                            seen.add(next_)
                            left.append(next_)
            live = {
                each
                for each in seen
                if all(
                    self.fits(call, each[0][n], second, spread=spread[n])
                    for n, call in enumerate(calls)
                )
            }
        return {state for _, state, _ in live}

    def lapsed(self, state: str, entered: int, second: int) -> tuple[str, int]:
        """Return the state one entered at ``entered`` lapsed to by ``second``, and since when."""
        while state in self.lapses and entered + self.lapses[state][0] <= second:
            seconds, target = self.lapses[state]
            entered, state = entered + seconds, target
        return state, entered

    @staticmethod
    def moves(call: Sent, phase: int, second: int, *, spread: bool) -> list[tuple[int, Any]]:
        """Return the moves ``call`` may make at ``second``: the phase, and what the policy reads.

        The phase is 0 before it acts, 1 once it has, and 2 once it reached its result. A call no
        other overlaps acts as it is sent and reaches its result as it is answered.
        """
        out = [
            r for r in call.rounds if (r[0] or 0) <= second <= (call.last if r[1] is None else r[1])
        ]
        lost = call.end == "lost" and second >= (call.rounds[-1][0] or 0)
        if not out and not lost:
            return []
        if phase == 0:
            return [(1, None)] if spread or second == call.rounds[0][0] else []
        if phase != 1 or call.end in ("error", "asked"):
            return []
        if len(call.rounds) > 1 and not lost and second < (call.rounds[-1][0] or 0):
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


#: The orders each instance is read for, None for the policy's own.
KEYS = ("x", "y", None)


def held(session: Session, policy: Policy, order: str | None) -> frozenset[str]:
    """Return the states the gate holds for ``order`` that are not bad."""
    # An order no call has named is read where the calls naming none left the policy.
    return session.gate.monitors[0].instance_held({"order": order or "z"}) - policy.bad


def step(session: Session, policy: Policy, rng: random.Random, ends: tuple[str, ...]) -> None:
    """Make one move of a session: a call sent, one resumed or one ended."""
    session.now += rng.randint(1, 3)
    out = [call for call in session.calls if call.end == "out"]
    asked = [call for call in session.calls if call.end == "asked"]
    can = [tool for tool in TOOLS if tool != "walk" or all(call.tool != "walk" for call in out)]
    if asked and rng.random() < 0.4:
        session.resume(rng.choice(asked))
    elif len(out) < 3 and (not out or rng.random() < 0.55):
        tool, order = rng.choice(can), rng.choice(KEYS)
        orders = [order] if policy.per and order else KEYS if policy.per else [None]
        reached = {
            policy.steps.get((state, tool, None))
            for each in orders
            for state in policy.states(session.calls, each, session.now)
        }
        admitted = session.send(tool, order)
        assert not (admitted and tool == "walk" and reached & policy.bad)
    else:
        session.ends(rng.choice(out), rng.choice(ends))


#: What a robot's library says its tools end: a stop the walks, and a halt the stops and itself.
SETTLES = {"stop": frozenset({"walk"}), "halt": frozenset({"stop", "halt"})}


@pytest.mark.parametrize(
    ("ends", "settles"),
    [
        (ENDS[:2], {}),
        (ENDS[:4], {}),
        (ENDS, {}),
        ((*ENDS, "asked"), {}),
        ((*ENDS, "lost"), SETTLES),
        ((*ENDS, "lost", "asked"), SETTLES),
    ],
    ids=["answers", "errors", "lost", "asked", "settled", "settled-asked"],
)
@pytest.mark.parametrize("lapses", [False, True], ids=["untimed", "timed"])
@pytest.mark.parametrize("positions", [_orders.POSITIONS, 1])
def test_a_gate_holds_every_state_an_order_of_the_calls_moments_leaves(
    monkeypatch: pytest.MonkeyPatch,
    ends: tuple[str, ...],
    settles: Mapping[str, frozenset[str]],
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


YES, NO = {"const": "yes"}, {"const": "no"}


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


def test_calls_no_answer_came_for_that_the_policy_reads_alike_are_held_as_one() -> None:
    """Of five walks timed out, one is told apart and one stands for the rest."""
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


def test_a_refused_call_leaves_a_lapse_that_came_due_for_the_next_to_meet() -> None:
    """A yes lapses into a bad state ten seconds on. A call that meets it is taken back, and the
    next meets it again."""
    spec = _told(("still", "walk", "yes"), ("still", "stop", "still"))
    spec["transitions"] += [{"from": "yes", "after_s": 10, "to": "bad"}]
    spec["bad"] = ["bad"]
    session = Session(spec)
    assert session.send("walk", None)
    session.ends(session.calls[0], "yes")
    session.now = 10
    monitor = session.gate.monitors[0]
    for _ in range(2):
        broken, back = _orders.sent(monitor, Call("stop", {}, frozenset()), ordered=True)
        assert broken
        back()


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
    """The walk for `x` was refused by the robot, and a halt no answer came for may have started it:
    walking, it lapses into a bad state. The answer for `y` is passed on, and no call follows."""
    spec = _told(("still", "walk", "moving"), ("still", "halt", "still"), per="order")
    spec["transitions"] += [{"from": "moving", "after_s": 5, "to": "bad"}]
    spec["bad"] = ["bad"]
    session = Session(spec)
    assert session.send("halt", "x")
    assert session.send("walk", "x")
    session.ends(session.calls[1], "error")
    assert session.send("halt", "y")
    session.now = 10
    answered = session.calls[2]
    assert session.gate.after("halt", "yes", {"order": "y"}, answered.ticket) is None
    assert session.gate.before("walk", {"order": "y"}) == "p holds bad: no call is made after it"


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
