"""A proxy whose server treats each customer apart: a gate each, and the tools each is offered.

The law compares the gates a proxy keeps with gates it never drops: each call of each customer is
answered alike, whatever is out, asked, lost or lapsed when a gate is dropped.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable, Hashable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, TypeAlias

import pytest
from mcp import MCPError, types
from mcp.server.lowlevel import Server
from test_callers import DONE, LISTING, OPEN, TEXT, TOLD, TOOLS, _header, _record, _said, _served
from test_orders import CONTRACTS, SETTLES, drawn, told
from test_orders import TOOLS as MOVES

from valgebra_planning.contracts import read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import Call, Events, _Callers, _Held

ONE, TWO = "customer-1", "customer-2"
#: A van read since a call that may act was made, though no answer came for it.
FRESH = read_flow(
    {
        "name": "a van read since",
        "sources": ["find"],
        "sink": {"tool": "days", "argument": "van"},
        "only": True,
        "fresh": True,
        "scope": "principal",
    }
)
NO_VAN = _record({"van": {"const": ""}})
#: No van is found after a find that told of none: a call no answer came for may have.
FOUND = read_policy(
    {
        "name": "a van is found",
        "initial": "good",
        "bad": ["none"],
        "scope": "principal",
        "transitions": [
            {
                "from": "good",
                "tool": "find",
                "result": NO_VAN,
                "to": "none",
            }
        ],
    }
)


def _hanging(made: list[str], hangs: asyncio.Event) -> Server[Any]:
    """Return a server whose first ``find`` is answered once ``hangs`` is set, and no call waits."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in LISTING])

    async def called(_: Any, params: types.CallToolRequestParams) -> Any:
        made.append(params.name)
        if made == ["find"]:
            await hangs.wait()
        value = {"van": f"van_{len(made)}"} if params.name == "find" else {"done": True}
        text = types.TextContent(text=json.dumps(value))
        return types.CallToolResult(content=[text], structured_content=value)

    return Server("vans", on_list_tools=listed, on_call_tool=called)


@pytest.mark.parametrize("apart", [False, True], ids=["one-gate", "a-gate-each"])
def test_a_customer_who_hangs_up_stops_no_other_where_the_server_treats_them_apart(
    *, apart: bool
) -> None:
    """A find no answer came for may have told of no van, which holds its caller for good."""
    made: list[str] = []

    async def session() -> list[str]:
        server = _hanging(made, asyncio.Event())
        rules: Any = {"policies": [FOUND], "principal": _header, "apart": apart}
        async with (
            _served(made, guarded=False, server=server, **rules) as client,
            client(ONE) as first,
            client(TWO) as second,
        ):
            with pytest.raises(MCPError):
                await first.call_tool("find", {}, read_timeout_seconds=0.3)
            return [_said(await who.call_tool("find", {})) for who in (second, first)]

    held = "refused: a van is found holds none: no call is made after it"
    assert asyncio.run(session()) == ['{"van": "van_2"}' if apart else held, held]


def test_a_customer_waits_for_no_other_s_call_and_is_held_to_their_own() -> None:
    """While one's find is out the other makes three; its answer is then held for the one alone."""
    made: list[str] = []

    async def session() -> list[str]:
        hangs = asyncio.Event()
        rules: Any = {"policies": [FOUND], "flows": [TOLD], "principal": _header, "apart": True}
        async with (
            _served(made, guarded=False, server=_hanging(made, hangs), **rules) as client,
            client(ONE) as first,
            client(TWO) as second,
        ):
            out = asyncio.create_task(first.call_tool("find", {}))
            async with asyncio.timeout(20):
                while not made:  # noqa: ASYNC110 - the server says so by its list alone
                    await asyncio.sleep(0.01)
                met = [_said(await second.call_tool("find", {})) for _ in range(3)]
            hangs.set()
            met.append(_said(await out))
            days = [(second, "van_4"), (first, "van_4"), (first, "van_2"), (second, "van_2")]
            return met + [_said(await who.call_tool("days", {"van": van})) for who, van in days]

    said = asyncio.run(session())
    assert said[:4] == [f'{{"van": "van_{at}"}}' for at in (2, 3, 4, 4)]
    untold = (
        "refused: flow a van this client was told of: days.van holds a value none of find returned"
    )
    assert said[4:] == ['{"done": true}', '{"done": true}', untold, '{"done": true}']


def test_a_question_asked_of_one_customer_is_open_for_no_other() -> None:
    """Each gate reads its own questions, whose numbers no two gates give alike."""
    made: list[str] = []
    given: Any = {"may": types.ElicitResult(action="accept", content={"done": True})}

    async def person(*_: Any) -> types.ElicitResult:
        pytest.fail("a person was asked")

    async def session() -> list[str]:
        rules: Any = {
            "forwards_elicitation": {"ask": {"form": _record(DONE)}},
            "principal": _header,
            "apart": True,
        }
        async with (
            _served(made, guarded=False, **rules) as client,
            client(ONE, elicitation_callback=person) as first,
            client(TWO, elicitation_callback=person) as second,
        ):
            states = []
            for who in (first, second):
                asked = await who.session.call_tool("ask", {}, allow_input_required=True)
                assert isinstance(asked, types.InputRequiredResult)
                states.append(asked.request_state)
            tries = [(second, states[0]), (second, states[1]), (first, states[1])]
            return [
                _said(
                    await who.session.call_tool("ask", {}, input_responses=given, request_state=at)
                )
                for who, at in [*tries, (first, states[0]), (first, states[0])]
            ]

    done = '{"done": true}'
    assert asyncio.run(session()) == [OPEN, done, OPEN, done, OPEN]


OFFERED = {ONE: ["find", "days", "no such tool"], TWO: ["mail"]}


@pytest.mark.parametrize("apart", [False, True], ids=["one-gate", "a-gate-each"])
def test_a_customer_is_listed_and_makes_the_calls_they_are_offered(*, apart: bool) -> None:
    """Any other tool is told of as one the proxy lacks, and nobody named is offered none."""
    made: list[str] = []

    async def session() -> tuple[list[list[str]], set[str], list[str]]:
        rules: Any = {"principal": _header, "offers": OFFERED.__getitem__, "apart": apart}
        async with (
            _served(made, guarded=False, **rules) as client,
            client(ONE) as first,
            client(TWO) as second,
            client("") as nobody,
        ):
            each = first, second, nobody
            listings = [await who.list_tools() for who in each]
            calls = [(who, name) for who in each for name in ("find", "mail", "no such tool")]
            said = [_said(await who.call_tool(name, {})) for who, name in calls]
        names = [[tool.name for tool in listing.tools] for listing in listings]
        return names, {listing.cache_scope for listing in listings}, said

    names, scopes, said = asyncio.run(session())
    assert names == [["find", "days"], ["mail"], []]
    # A cache shared among callers keeps no listing that turns on who asks.
    assert scopes == {"private"}
    lacks = "refused: {} is no tool the proxy holds".format
    nameless = "refused: {} is asked by a caller nothing names, and each principal is held apart"
    assert said == [
        *('{"van": "van_1"}', lacks("mail"), lacks("no such tool")),
        *(lacks("find"), '{"done": true}', lacks("no such tool")),
        *(nameless.format(name) for name in ("find", "mail", "no such tool")),
    ]
    assert made == ["find", "mail"]


def test_a_caller_nothing_names_shares_no_gate_with_another() -> None:
    made: list[str] = []

    async def session() -> tuple[int, str]:
        rules: Any = {"principal": _header, "apart": True}
        async with _served(made, guarded=False, **rules) as client, client("") as nobody:
            return len((await nobody.list_tools()).tools), _said(await nobody.call_tool("find", {}))

    listed, said = asyncio.run(session())
    assert listed == len(LISTING)
    assert said.startswith("refused: find is asked by a caller nothing names")
    assert made == []


def test_what_a_principal_is_offered_is_a_list_of_names() -> None:
    callers = _Callers(TOOLS, offers=lambda _: "find")
    with pytest.raises(TypeError, match=r"^offers is a list of tool names, not 'find'$"):
        callers.offered()


@pytest.mark.parametrize("kind", ["policies", "flows"])
def test_a_rule_over_every_caller_s_calls_is_refused_where_each_has_a_gate(kind: str) -> None:
    """Split among the gates, a rule meant for every caller's calls would read one's."""
    steps = [{"from": "s", "tool": "mail", "to": "b"}]
    policy = {"name": "ours", "initial": "s", "bad": ["b"], "transitions": steps}
    flow = {"name": "ours", "sources": ["find"], "sink": {"tool": "days", "argument": "van"}}
    reads: Any = {"policies": lambda scope: read_policy(policy | scope)}
    reads["flows"] = lambda scope: read_flow(flow | scope)
    ours: Any = {kind: [reads[kind]({})]}
    each: Any = {kind: [reads[kind]({"scope": "principal"})]}
    said = (
        "apart holds each principal by a gate of its own, and 'ours' reads the calls of every one: "
        'name its "scope": "principal", or leave apart out'
    )
    with pytest.raises(ValueError, match=r"^apart holds") as raised:
        _Callers(TOOLS, apart=True, **ours)
    assert str(raised.value) == said
    assert not _Callers(TOOLS, **ours).apart
    assert _Callers(TOOLS, apart=True, **each).apart


class _Keeping(_Callers):
    """The gates of a proxy that drops none."""

    def rest(self) -> None: ...


#: A tool telling of a van, and one that takes it, beside the tools the drawn policies read.
VANS = {
    "find": read_contract(
        {"name": "find", "inputSchema": _record({}), "outputSchema": _record({"van": TEXT})}
    ),
    "days": read_contract({"name": "days", "inputSchema": _record({"van": TEXT})}),
}
WHO = ("ann", "bob", "eve", "joe")


_Entered: TypeAlias = Sequence[tuple[AbstractContextManager[_Held], _Held]]


@dataclass(eq=False)
class _Out:
    """One call as both proxies answer it: each one's gate, left once it is, and its ticket."""

    who: str
    entered: _Entered
    tickets: list[Call]


class _Session:
    """Two proxies asked the same calls: one drops the gates that hold nothing, one drops none."""

    def __init__(
        self, rng: random.Random, lapses: str, who: list[Hashable], *, events: bool = False
    ) -> None:
        self.rng, self.who, self.now, self.events = rng, who, 0.0, Events()
        specs = [drawn(rng, lapses=lapses == "held", bad=True) for _ in range(2)]
        for at, spec in enumerate(specs):
            spec |= {"name": f"p{at}", "scope": "principal"}
            named = {step["to"] for step in spec["transitions"]} - {"bad"}
            if lapses == "bad" and named:
                late = {"from": rng.choice(sorted(named)), "after_s": rng.randint(2, 9)}
                spec["transitions"].append(late | {"to": "bad"})
        if events:
            specs = [told(rng, spec) for spec in specs]
        rules: Any = {
            "events": self.events,
            "policies": [read_policy(spec) for spec in specs if spec["bad"]],
            "flows": rng.choice([[], [TOLD], [FRESH]]),
            "preempts": ["stop", "halt"],
            "settles": SETTLES,
            "clock": lambda: self.now,
        }
        self.reports = {step.event for policy in rules["policies"] for step in policy.reports}
        self.proxies = [
            kind(CONTRACTS | VANS, apart=True, **rules) for kind in (_Callers, _Keeping)
        ]
        self.out: list[_Out] = []
        self.asked: list[_Out] = []

    def alike(self, ask: Callable[[int], object]) -> bool:
        """Ask both proxies; return whether they refuse, which they do in the same words.

        Of two policies broken, the one a gate read first is named, and either may be.
        """
        told = [ask(at) for at in range(2)]
        broken = [str(said).endswith("no call is made after it") for said in told]
        assert told[0] == told[1] or all(broken)
        return told[0] is not None

    def makes(self, tool: str, given: dict[str, Any], resumed: _Out | None = None) -> None:
        entered = [(cm, cm.__enter__()) for cm in (each.holding() for each in self.proxies)]
        gates = [held.gate for _, held in entered]
        if resumed is not None:
            numbers = [call.number for call in resumed.tickets]
            waits = [gate.question(at) for gate, at in zip(gates, numbers, strict=True)]
            assert (waits[0] is None) is (waits[1] is None)
            if waits[0] is None:
                return self.leaves(entered)
        tickets = [None, None] if resumed is None else resumed.tickets
        if self.alike(lambda at: gates[at].before(tool, dict(given), resumed=tickets[at])):
            if resumed is not None and gates[1].question(resumed.tickets[1].number) is not None:
                self.asked.append(resumed)
            return self.leaves(entered)
        self.out.append(_Out(str(self.who[0]), entered, [gate.made(tool) for gate in gates]))
        return None

    @staticmethod
    def leaves(entered: _Entered) -> None:
        for each, _ in entered:
            each.__exit__(None, None, None)

    def ends(self, call: _Out, end: str) -> None:
        gates, tickets = [held.gate for _, held in call.entered], call.tickets
        tool, given = tickets[0].tool, dict(tickets[0].arguments)
        if end == "asked":
            self.alike(lambda at: gates[at].waits(tickets[at]))
            self.asked.append(call)
        elif end == "answer":
            van = {"van": self.rng.choice("xyz")}
            value = {"find": van, "days": None}.get(tool, self.rng.choice(["yes", "no"]))
            self.alike(lambda at: gates[at].after(tool, value, given, tickets[at]))
        elif end == "lost":
            self.alike(lambda at: gates[at].lost(tickets[at]))
        else:
            self.alike(lambda at: gates[at].ends(tickets[at], end) and None)
        self.leaves(call.entered)

    def steps(self) -> None:
        """Make, resume or end one call of one caller."""
        self.now += self.rng.choice([0, 0, 1, 3, 3, 700])
        if self.reports and self.rng.random() < 0.15:
            self.events.report(self.rng.choice(sorted(self.reports)))
        which = self.rng.random()
        if self.asked and which < 0.2:
            call = self.asked.pop(self.rng.randrange(len(self.asked)))
            self.who[0] = call.who
            self.makes(call.tickets[0].tool, dict(call.tickets[0].arguments), call)
        elif self.out and which < 0.65:
            call = self.out.pop(self.rng.randrange(len(self.out)))
            self.who[0] = call.who
            self.ends(call, self.rng.choice(["answer"] * 4 + ["error", "unread", "asked", "lost"]))
        elif len(self.out) < 4:
            self.who[0], tool = self.rng.choice(WHO), self.rng.choice([*MOVES, *VANS, *VANS])
            given = {"days": {"van": self.rng.choice("xyz")}, "find": {}}.get(tool)
            drawn_order: dict[str, Any] = self.rng.choice([{}, {"order": "x"}, {"order": "y"}])
            self.makes(tool, drawn_order if given is None else given)


@pytest.fixture
def who(monkeypatch: pytest.MonkeyPatch) -> list[Hashable]:
    """Return a list whose first item is who calls."""
    named: list[Hashable] = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: named[0])
    return named


@pytest.mark.parametrize("events", [False, True], ids=["", "events"])
@pytest.mark.parametrize("lapses", ["none", "held", "bad"])
@pytest.mark.parametrize("seed", range(6))
def test_a_proxy_dropping_the_gates_that_hold_nothing_answers_as_one_dropping_none(
    lapses: str, seed: int, who: list[Hashable], *, events: bool
) -> None:
    rng, fewer = random.Random(f"apart{lapses}{seed}"), 0
    for _ in range(150):
        session = _Session(rng, lapses, who, events=events)
        for _step in range(30):
            session.steps()
            kept, every = (len(each.own) for each in session.proxies)
            fewer += kept < every
    assert fewer


def _asked(**more: Any) -> Any:
    """Return a policy under which a find is a yes, for a call to `days`, and lapses."""
    steps = [
        {"from": "none", "tool": "find", "to": "yes"},
        {"from": "none", "tool": "days", "to": "bad"},
        {"from": "yes", "after_s": 60, "to": "none"},
    ]
    return read_policy(
        {"name": "a yes", "initial": "none", "bad": ["bad"], "transitions": steps} | more
    )


@pytest.mark.parametrize(
    ("rules", "ends", "holds"),
    [
        ({"policies": [_asked(scope="principal")]}, "yes", True),
        ({"forwards_elicitation": {"find": {"form": True}}}, "asked", True),
        ({"flows": [TOLD]}, "none", False),
        ({}, "yes", False),
    ],
    ids=["a-yes-that-lapses", "a-question-nobody-answers", "no-value-held", "no-rule"],
)
def test_a_customer_whose_gate_holds_nothing_is_kept_no_more(
    rules: Any, ends: str, who: list[Hashable], *, holds: bool
) -> None:
    """Each call reads two gates, so those of forty customers who left are gone in twenty."""
    now, text = 0.0, {"van": {"type": ["string", "null"]}}
    find = {"name": "find", "inputSchema": _record({}), "outputSchema": _record(text)}
    tools = VANS | {"find": read_contract(find)}
    callers = _Callers(tools, apart=True, clock=lambda: now, **rules)

    def call(named: Hashable) -> None:
        who[0] = named
        with callers.holding() as held:
            assert held.gate.before("find", {}) is None
            made = held.gate.made("find")
            if ends == "asked":
                held.gate.waits(made)
            else:
                value = {"van": None if ends == "none" else "x"}
                assert held.gate.after("find", value, {}, made) is None

    for at in range(40):
        call(at)
    assert len(callers.own) == (40 if holds else 1)
    now += 1000
    call("late")
    assert len(callers.own) == (39 if holds else 1)
    for _ in range(20):
        call("late")
    assert list(callers.own) == ["late"]


def test_a_value_one_server_mints_twice_is_refused_whoever_it_is_given_to(
    who: list[Hashable],
) -> None:
    """Two customers given one ticket break what the library says of the tool that mints it."""
    spec = {"name": "find", "inputSchema": _record({}), "outputSchema": _record({"van": TEXT})}
    callers = _Callers({"find": read_contract(spec, mints=["van"])}, apart=True)
    said = []
    for named, van in (("ann", "x"), ("bob", "y"), ("eve", "x")):
        who[0] = named
        with callers.holding() as held:
            assert held.gate.before("find", {}) is None
            said.append(held.gate.after("find", {"van": van}, {}, held.gate.made("find")))
    assert said[:2] == [None, None]
    assert said[2] is not None
