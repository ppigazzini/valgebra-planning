"""What a proxy holds of each principal: their own calls' states, and nothing of one who left none.

The law compares the gate with one that drops no principal and reads every one's policies at each
call. The two answer alike and hold the same states, whoever calls, whatever is out or lost.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from typing import Any

import pytest
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from test_held_values import _gate, _sent
from test_orders import CONTRACTS, EVENTS, SETTLES, TOOLS, drawn, told

from valgebra_planning import _orders
from valgebra_planning.policy import Monitor, agreeing, read_policy
from valgebra_planning.proxy import Call, Gate, Refusal, _principal, _refusal, _unnamed

WHO = ("ann", "bob", "eve")


class Plain(Gate):
    """The gate as its rules read: every principal's instance is kept, and read at each call.

    So is that of a principal yet to call, which holds what the host reported.
    """

    def stopped(self, tool: str) -> Refusal | None:
        return next(
            (
                _refusal("holds a bad state", f"policy {monitor.policy.name}")
                for monitor in [*self.everyone(), *(m for m in self.monitors if m.policy.reports)]
                if tool not in self.preempts and monitor.held() & monitor.policy.bad
            ),
            None,
        )


class Session:
    """The two gates, asked the same calls by the principal of the moment."""

    def __init__(self, specs: list[dict[str, Any]], who: Callable[[], str]) -> None:
        self.now, self.who = 0.0, who
        self.policies = [read_policy(spec) for spec in specs]
        self.gates = [
            kind(
                CONTRACTS,
                [Monitor(policy, clock=lambda: self.now) for policy in self.policies],
                [],
                preempts=frozenset({"stop", "halt"}),
                settles=agreeing(SETTLES),
                clock=lambda: self.now,
            )
            for kind in (Gate, Plain)
        ]
        #: Each call made: its two tickets, whether it waits for a person, and who made it.
        self.calls: list[tuple[list[Call], bool, str]] = []

    def alike(self, ask: Callable[[Gate, int], object]) -> bool:
        """Ask both gates, and return whether they refuse, which they do together."""
        refused = [ask(gate, at) is not None for at, gate in enumerate(self.gates)]
        assert refused[0] is refused[1]
        for at, policy in enumerate(self.policies):
            for who in WHO if policy.scope == "principal" else (None,):
                assert self.held(0, at, who) == self.held(1, at, who)
        return refused[0]

    def held(self, gate: int, at: int, who: str | None) -> frozenset[str]:
        """Return the states a gate holds of a policy for ``who``, a new one's where it has none."""
        monitor = self.gates[gate].monitors[at]
        if who is not None:
            monitor = self.gates[gate].instances.get(who, {}).get(at, monitor)
        return monitor.held()

    def send(self, tool: str, arguments: dict[str, Any]) -> None:
        if not self.alike(lambda gate, _: gate.before(tool, dict(arguments))):
            self.calls.append(([gate.made(tool) for gate in self.gates], False, self.who()))

    def report(self, event: str) -> None:
        for gate in self.gates:
            gate.reported(event, self.now)
            for monitor in gate.monitors:
                _orders.reported(monitor, event, self.now)
        self.alike(lambda _, __: None)

    def resume(self, made: tuple[list[Call], bool, str]) -> None:
        self.calls.remove(made)
        tickets, _, who = made
        tool, arguments = tickets[0].tool, dict(tickets[0].arguments)
        if not self.alike(lambda gate, at: gate.before(tool, arguments, resumed=tickets[at])):
            for gate in self.gates:
                gate.made(tool)
            self.calls.append((tickets, False, who))
        elif self.gates[0].question(tickets[0].number) is not None:
            self.calls.append((tickets, True, who))

    def ends(self, made: tuple[list[Call], bool, str], end: str) -> None:
        self.calls.remove(made)
        tickets, _, who = made
        tool, arguments = tickets[0].tool, dict(tickets[0].arguments)
        if end == "asked":
            self.alike(lambda gate, at: gate.waits(tickets[at]))
            self.calls.append((tickets, True, who))
        elif end in ("yes", "no"):
            self.alike(lambda gate, at: gate.after(tool, end, arguments, tickets[at]))
        elif end == "error":
            self.alike(lambda gate, at: gate.errored(tool, tickets[at]))
        elif end == "unread":
            self.alike(lambda gate, at: gate.unread(tool, arguments, tickets[at]))
        else:
            self.alike(lambda gate, at: gate.lost(tickets[at]))


@pytest.mark.parametrize("events", [False, True], ids=["", "events"])
@pytest.mark.parametrize("lapses", ["none", "held", "bad"])
@pytest.mark.parametrize("seed", range(6))
def test_a_gate_reads_each_principal_as_one_that_drops_none(
    lapses: str, seed: int, monkeypatch: pytest.MonkeyPatch, *, events: bool
) -> None:
    rng, who, dropped = random.Random(f"{lapses}{seed}"), ["ann"], 0
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    for _ in range(60):
        specs = []
        for name, scope in (("mine", "principal"), ("yours", "principal"), ("ours", "shared")):
            spec = drawn(rng, lapses=lapses == "held", bad=True) | {"name": name, "scope": scope}
            steps: Any = spec["transitions"]
            if lapses == "bad" and (named := {step["to"] for step in steps} - {"bad"}):
                late = {"from": rng.choice(sorted(named)), "after_s": rng.randint(2, 9)}
                steps.append(late | {"to": "bad"})
            specs.append(told(rng, spec) if events else spec)
        session = Session([spec for spec in specs if spec["bad"]], lambda: who[0])
        for _step in range(25):
            session.now += rng.choice([0, 0, 1, 3])
            if events and rng.random() < 0.15:
                session.report(rng.choice(EVENTS))
            who[0] = rng.choice(WHO)
            asked = [made for made in session.calls if made[1]]
            out = [made for made in session.calls if not made[1]]
            which = rng.random()
            if asked and which < 0.2:
                made = rng.choice(asked)
                who[0] = made[2]
                session.resume(made)
            elif out and which < 0.65:
                made = rng.choice(out)
                who[0] = made[2]
                session.ends(
                    made, rng.choice(["yes", "yes", "no", "error", "unread", "asked", "lost"])
                )
            elif len(out) < 3:
                session.send(rng.choice(TOOLS), rng.choice([{}, {"order": "x"}, {"order": "y"}]))
            dropped += len(session.gates[1].instances) > len(session.gates[0].instances)
    assert dropped


def _asked(lapse: float | None = None) -> dict[str, Any]:
    """Return a policy each principal has an instance of: a walk takes a yes of its own."""
    steps: list[dict[str, Any]] = [
        {"from": "unasked", "tool": "stop", "result": {"const": "yes"}, "to": "yes"},
        {"from": "yes", "tool": "walk", "to": "unasked"},
        {"from": "unasked", "tool": "walk", "to": "bad"},
    ]
    if lapse is not None:
        steps.append({"from": "yes", "after_s": lapse, "to": "unasked"})
    return {
        "name": "asked",
        "initial": "unasked",
        "bad": ["bad"],
        "scope": "principal",
        "transitions": steps,
    }


def _visits(gate: Gate, who: list[str], *names: object, walks: bool = True) -> None:
    for name in names:
        who[0] = str(name)
        for tool, said in (("stop", "yes"), *([("walk", "no")] if walks else [])):
            assert gate.before(tool, {}) is None
            assert gate.after(tool, said, {}, gate.made(tool)) is None


def _reads(gate: Gate, monkeypatch: pytest.MonkeyPatch) -> int:
    """Return how many monitors a call is held to."""
    read: list[str] = []
    broke = Monitor.broke

    def reading(self: Monitor) -> str | None:
        read.append(self.policy.name)
        return broke(self)

    with monkeypatch.context() as patched:
        patched.setattr(Monitor, "broke", reading)
        assert gate.before("walk", {}) is not None
    return len(read)


def test_a_principal_whose_policies_hold_what_a_new_one_s_would_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each asked, walked and left: a call reads none of them, however many there were."""
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    gate = Gate(CONTRACTS, [Monitor(read_policy(_asked()))], [])
    _visits(gate, who, *range(300))
    # The last one is read again at the next call, and dropped once another principal calls.
    assert list(gate.instances) == ["299"]
    who[0] = "new"
    assert _reads(gate, monkeypatch) == 1
    assert _reads(gate, monkeypatch) == 2
    assert list(gate.instances) == ["new"]


def test_a_principal_who_asked_and_waits_is_held_and_read_by_no_other_s_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    gate = Gate(CONTRACTS, [Monitor(read_policy(_asked()))], [])
    _visits(gate, who, *range(300), walks=False)
    who[0] = "new"
    assert [_reads(gate, monkeypatch) for _ in range(3)] == [2, 2, 1]
    assert len(gate.instances) == 301
    # A yes held is its principal's to use, whenever they come back.
    who[0] = "7"
    assert gate.before("walk", {}) is None


def test_a_principal_whose_yes_lapsed_is_dropped_though_it_calls_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    who, now = ["ann"], [0.0]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    policy = read_policy(_asked(lapse=60))
    gate = Gate(CONTRACTS, [Monitor(policy, clock=lambda: now[0])], [])
    most = 0
    for each in range(400):
        now[0] = float(each)
        _visits(gate, who, each, walks=False)
        most = max(most, len(gate.instances))
    # Sixty hold a yes at a time.
    assert 60 <= most <= 125
    now[0] = 1000.0
    who[0] = "new"
    for _ in range(most):
        gate.before("walk", {})
    assert len(gate.instances) <= 2


def test_a_call_under_a_lapse_reads_two_of_the_principals_who_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Their yes may have lapsed with no call of theirs: a call reads two, however many wait."""
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    gate = Gate(CONTRACTS, [Monitor(read_policy(_asked(lapse=60)), clock=lambda: 0.0)], [])
    _visits(gate, who, *range(300), walks=False)
    who[0] = "new"
    # The caller, the two read longest ago, and the last of those the call before read.
    assert [_reads(gate, monkeypatch) for _ in range(5)] == [4] * 5
    assert len(gate.instances) == 301


def test_a_yes_that_lapsed_is_dropped_past_principals_who_hold_what_no_time_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Those read longest ago are read next, so three who halted first hide none after them."""
    who, now = ["ann"], [0.0]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    spec = _asked(lapse=60)
    spec["transitions"].append({"from": "unasked", "tool": "halt", "to": "halted"})
    gate = Gate(CONTRACTS, [Monitor(read_policy(spec), clock=lambda: now[0])], [])
    for each in range(3):
        who[0] = f"halted {each}"
        assert gate.before("halt", {}) is None
        assert gate.after("halt", "yes", {}, gate.made("halt")) is None
    _visits(gate, who, *range(20), walks=False)
    now[0] = 100.0
    for _ in range(20):
        who[0] = "new"
        assert gate.before("walk", {}) is not None
    assert {name for name in gate.instances if name != "new"} == {f"halted {n}" for n in range(3)}


def _bad(*steps: tuple[str, str, str | None, str], **timed: float) -> dict[str, Any]:
    """Return a policy each principal has an instance of: a state, a tool, a result, a state."""
    moves: list[dict[str, Any]] = [
        {"from": source, "tool": tool, "to": to} | ({"result": {"const": read}} if read else {})
        for source, tool, read, to in steps
    ]
    moves += [{"from": source, "after_s": after, "to": "bad"} for source, after in timed.items()]
    spec = {"name": "kept", "initial": "s", "bad": ["bad"], "scope": "principal"}
    return spec | {"transitions": moves}


def test_a_state_lapsing_into_a_bad_one_stops_every_principal_with_no_call_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A walk not stopped in ten seconds breaks the policy, whoever calls next and however many
    hold a state no time ends."""
    who, now = ["ann"], [0.0]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    spec = _bad(("s", "walk", None, "moving"), ("s", "halt", None, "halted"), moving=10)
    gate = Gate(CONTRACTS, [Monitor(read_policy(spec), clock=lambda: now[0])], [])
    for each, tool in [("ann", "walk"), *((str(n), "halt") for n in range(12))]:
        who[0] = each
        assert gate.before(tool, {}) is None
        assert gate.after(tool, "yes", {}, gate.made(tool)) is None
    for at, refused in ((1.0, False), (9.0, False), (10.0, True), (11.0, True)):
        now[0] = at
        assert (gate.before("stop", {}) is not None) is refused


def _sends(gate: Gate, who: list[str], principal: str, tool: str) -> Call:
    who[0] = principal
    assert gate.before(tool, {}) is None
    return gate.made(tool)


@pytest.mark.parametrize("end", ["answers", "lost"])
def test_a_call_ending_past_another_principal_s_may_break_the_policy_for_every_one(
    end: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bob's calls read Ann's instance while her walk is out, and it holds no bad state yet."""
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    steps = (("s", "walk", "no", "bad"), ("s", "stop", None, "s"), ("s", "halt", None, "s"))
    gate = Gate(CONTRACTS, [Monitor(read_policy(_bad(*steps)))], [])
    walk = _sends(gate, who, "ann", "walk")
    stop, halt = _sends(gate, who, "bob", "stop"), _sends(gate, who, "bob", "halt")
    who[0] = "ann"
    if end == "answers":
        assert gate.after("walk", "no", {}, walk) is not None
    else:
        gate.lost(walk)
    who[0] = "bob"
    gate.after("stop", "yes", {}, stop)
    gate.after("halt", "yes", {}, halt)
    assert gate.before("stop", {}) == "kept holds bad: no call is made after it"


def test_a_stop_made_again_past_another_principal_s_call_may_break_the_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ann's stop asks her first, and she walks before she says yes: it is sent whatever it
    reaches, and Bob's next call is held to it."""
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    steps = (("s", "walk", None, "w"), ("w", "stop", None, "bad"), ("s", "halt", None, "s"))
    policy = read_policy(_bad(*steps))
    gate = Gate(CONTRACTS, [Monitor(policy)], [], preempts=frozenset({"stop"}))
    stop = _sends(gate, who, "ann", "stop")
    gate.waits(stop)
    _sends(gate, who, "ann", "walk")
    for _ in range(2):
        _sends(gate, who, "bob", "halt")
    who[0] = "ann"
    assert gate.before("stop", {}, resumed=stop) is None
    gate.made("stop")
    who[0] = "bob"
    assert gate.before("halt", {}) == "kept holds bad: no call is made after it"


def test_a_principal_whose_lost_call_another_s_stop_settled_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ann's walk may yet return a no past a halt of hers, so her instance is kept until Bob's stop
    ends the walk, and is a new one's from then on."""
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    steps = (("s", "halt", None, "t"), ("t", "walk", "no", "bad"), ("s", "stop", None, "s"))
    gate = Gate(CONTRACTS, [Monitor(read_policy(_bad(*steps)))], [], settles=agreeing(SETTLES))
    gate.lost(_sends(gate, who, "ann", "walk"))
    for _ in range(3):
        gate.errored("stop", _sends(gate, who, "bob", "stop"))
        assert "ann" in gate.instances
    assert gate.after("stop", "yes", {}, _sends(gate, who, "bob", "stop")) is None
    for _ in range(2):
        gate.errored("stop", _sends(gate, who, "bob", "stop"))
    assert "ann" not in gate.instances


def test_a_refusal_names_the_first_of_the_bad_states_held() -> None:
    policy = read_policy(
        {
            "name": "two",
            "initial": "s",
            "bad": ["late", "broken"],
            "transitions": [
                {"from": "s", "tool": "walk", "to": "late"},
                {"from": "s", "tool": "stop", "to": "broken"},
            ],
        }
    )
    assert Monitor(policy).broke() is None
    assert Monitor(policy, "late").broke() == "late"
    assert Monitor(policy, "late", also=frozenset({"s", "broken"})).broke() == "broken"


def test_a_rule_keeps_no_store_for_a_principal_it_holds_nothing_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    gate = _gate({"type": "string"}, scope="principal", key="page", only=True)
    for each in range(50):
        who[0] = str(each)
        assert gate.after("read_page", {"said": "eve"}, {"page": 1}) is None
        assert _sent(gate, "eve", page=1)
        # The page as it reads now names no one a letter may go to.
        assert gate.after("read_page", {"said": 3}, {"page": 1}) is None
        assert not _sent(gate, "eve", page=1)
        assert gate._provenance.stores == {"r": {}}


def _token(**named: Any) -> AccessToken:
    given: Mapping[str, Any] = {"token": "t", "client_id": "console", "scopes": []}
    return AccessToken.model_validate({**given, **named})


@pytest.mark.parametrize(
    ("named", "principal"),
    [
        ({"subject": "ann"}, ("console", None, "ann")),
        ({"claims": {"sub": "ann", "iss": "https://a"}}, ("console", "https://a", "ann")),
        ({"subject": "ann", "claims": {"sub": "bob"}}, ("console", None, "ann")),
        ({}, ("console", None, None)),
        ({"subject": ""}, ("console", None, None)),
        ({"claims": {"sub": None}}, ("console", None, None)),
        ({"claims": {"sub": ""}}, ("console", None, None)),
        ({"claims": {"sub": 7}}, ("console", None, "7")),
    ],
)
def test_a_token_names_its_subject_in_its_field_or_in_its_claims(
    named: dict[str, Any], principal: tuple[str | None, ...]
) -> None:
    held = auth_context_var.set(AuthenticatedUser(_token(**named)))
    try:
        assert _principal() == principal
        for over_http in (False, True):
            said = None if principal[2] else "a token naming no subject"
            assert _unnamed(over_http=over_http) == said
    finally:
        auth_context_var.reset(held)


def test_a_call_over_stdio_names_no_one_and_is_no_call_unnamed() -> None:
    assert _principal() is None
    assert _unnamed(over_http=False) is None
    assert _unnamed(over_http=True) == "a caller nothing names"
