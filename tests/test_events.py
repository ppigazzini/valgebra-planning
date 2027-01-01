"""An event the host of a proxy reports: a person's stop, which no call makes."""

from __future__ import annotations

import asyncio
import inspect
import json
import random
import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest
from mcp import Client, types
from mcp.server.lowlevel import Server
from test_orders import ENDS, EVENTS, KEYS, SETTLES, Policy, Session, drawn, held, step, told

from valgebra_planning import _orders
from valgebra_planning import proxy as proxy_module
from valgebra_planning._valgebra import compile_schema
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.library import Library, Problem
from valgebra_planning.planner import plan
from valgebra_planning.policy import Monitor, Report, read_policy
from valgebra_planning.policy import Policy as Rule
from valgebra_planning.proxy import Events, Gate, GateMiddleware, _Callers, proxy
from valgebra_planning.servers import declaring
from valgebra_planning.vacuity import vacuities
from valgebra_planning.verify import _Walk

TEXT = {"type": "string"}


def _record(**fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": [*fields]}


YES = _record(answer={"const": "yes"})
LISTING: list[Any] = [
    {"name": name, "inputSchema": _record(**given), "outputSchema": returned}
    for name, given, returned in [
        ("confirm", {"object": TEXT}, _record(answer={"enum": ["yes", "no"]})),
        ("walk", {"object": TEXT}, _record(arrived={"type": "boolean"})),
        ("reset", {}, _record(done={"const": True})),
    ]
]
TOOLS = {listed["name"]: read_contract(listed) for listed in LISTING}
ANSWERS = {"confirm": {"answer": "yes"}, "walk": {"arrived": True}, "reset": {"done": True}}
#: A walk needs a yes for what it walks to, and a person's stop takes back every yes.
STEPS: list[dict[str, Any]] = [
    {"from": "unasked", "tool": "confirm", "result": YES, "to": "yes"},
    {"from": "unasked", "tool": "walk", "to": "refused"},
    {"from": "yes", "event": "stopped", "to": "unasked"},
]


def _rule(steps: list[dict[str, Any]], **more: Any) -> Rule:
    spec = {"name": "a walk needs a yes", "initial": "unasked", "bad": ["refused"]}
    return read_policy(spec | {"transitions": steps} | more)


#: No walk follows a stop till a person clears it.
LATCHED = _rule(
    [
        {"from": "ready", "event": "stopped", "to": "halted"},
        {"from": "halted", "event": "cleared", "to": "ready"},
        {"from": "halted", "tool": "walk", "to": "refused"},
    ],
    name="no walk after a stop",
    initial="ready",
)


def _robot(
    made: list[str], sent: asyncio.Event | None = None, walking: asyncio.Event | None = None
) -> Server[Any]:
    """Return a robot's server, a walk of which sets ``sent`` and waits for ``walking``."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in LISTING])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        made.append(params.name)
        if params.name == "walk" and sent is not None and walking is not None:
            sent.set()
            await walking.wait()
        text = types.TextContent(text=json.dumps(ANSWERS[params.name]))
        return types.CallToolResult(content=[text], structured_content=ANSWERS[params.name])

    return Server("robot", on_list_tools=listed, on_call_tool=called)


def _said(result: Any) -> str:
    return result.content[0].text


CUP = {"object": "cup"}


@pytest.mark.parametrize("inside", [False, True], ids=["a proxy", "inside the server"])
def test_a_person_s_stop_takes_back_a_yes(*, inside: bool) -> None:
    made: list[str] = []

    async def session() -> str:
        events, robot = Events(), _robot(made)
        rules: Any = {"policies": [_rule(STEPS, per="object")], "events": events}
        async with Client(robot, validate_tool_results=False) as upstream:
            if inside:
                robot.middleware.append(GateMiddleware(TOOLS, **rules))
                front = robot
            else:
                front = proxy(upstream, (await upstream.list_tools()).tools, TOOLS, **rules)
            async with Client(front) as client:
                await client.call_tool("confirm", CUP)
                assert not (await client.call_tool("walk", CUP)).is_error
                events.report("stopped")
                refused = await client.call_tool("walk", CUP)
                await client.call_tool("confirm", CUP)
                again = await client.call_tool("walk", CUP)
        assert refused.is_error
        assert not again.is_error
        return _said(refused)

    said = (
        'refused: a walk needs a yes for object "cup": walk reached refused; from unasked, '
        "confirm with answer 'yes' leads to yes"
    )
    assert asyncio.run(session()) == said
    assert made == ["confirm", "walk", "confirm", "walk"]


def test_a_walk_out_as_the_stop_is_reported_answers_and_the_next_waits_for_the_all_clear() -> None:
    """It may act before the stop or after, so its answer passes and is no more than what it was;
    the refusal of the next names the event that clears the way."""
    made: list[str] = []

    async def session() -> tuple[Any, Any, Any, Any]:
        events, sent, walking = Events(), asyncio.Event(), asyncio.Event()
        async with Client(_robot(made, sent, walking), validate_tool_results=False) as upstream:
            listing = (await upstream.list_tools()).tools
            front = proxy(upstream, listing, TOOLS, policies=[LATCHED], events=events)
            async with Client(front) as client:
                out = asyncio.create_task(client.call_tool("walk", CUP))
                await sent.wait()
                events.report("stopped")
                walking.set()
                first = await out
                refused = await client.call_tool("walk", CUP)
                other = await client.call_tool("reset", {})
                events.report("cleared")
                return first, refused, other, await client.call_tool("walk", CUP)

    first, refused, other, cleared = asyncio.run(session())
    assert [each.is_error for each in (first, refused, other, cleared)] == [
        False,
        True,
        False,
        False,
    ]
    assert _said(refused) == (
        "refused: no walk after a stop: walk reached refused; from halted, a report of cleared "
        "leads to ready"
    )
    assert made == ["walk", "reset", "walk"]


@pytest.mark.parametrize("scope", ["shared", "principal"])
def test_a_yes_answered_past_a_stop_may_have_been_given_before_it(
    monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    """The question was out as the stop was pressed, so no order of the two is ruled out."""
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: "ann")
    events = Events()
    gate = _Callers(TOOLS, policies=[_rule(STEPS, scope=scope)], events=events).held.gate
    assert gate.before("confirm", CUP) is None
    asked = gate.made("confirm")
    events.report("stopped")
    assert gate.after("confirm", {"answer": "yes"}, CUP, asked) is None
    assert str(gate.before("walk", CUP)).startswith("a walk needs a yes: walk reached refused")
    assert gate.before("confirm", CUP) is None
    assert gate.after("confirm", {"answer": "yes"}, CUP, gate.made("confirm")) is None
    assert gate.before("walk", CUP) is None


@pytest.mark.parametrize("apart", [False, True], ids=["one gate", "a gate each"])
def test_a_deadline_an_event_opens_holds_whoever_calls_first_after_it(
    monkeypatch: pytest.MonkeyPatch, *, apart: bool
) -> None:
    """Nobody reset the arm within the five seconds a fall allows, so no call is made."""
    who, now = ["ann"], [0.0]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    policy = _rule(
        [
            {"from": "up", "event": "fell", "to": "down"},
            {"from": "down", "tool": "reset", "to": "up"},
            {"from": "down", "after_s": 5, "to": "lost"},
        ],
        initial="up",
        bad=["lost"],
        scope="principal",
    )
    events = Events()
    rules: Any = {"policies": [policy], "events": events, "clock": lambda: now[0]}
    callers = _Callers(TOOLS, apart=apart, **rules)
    events.report("fell")
    for at, name, refused in (
        (4.0, "ann", None),
        (6.0, "bob", "a walk needs a yes holds lost: no call is made after it"),
    ):
        now[0], who[0] = at, name
        with callers.holding() as mine:
            assert mine.gate.before("walk", CUP) == refused
            if refused is None:
                mine.gate.errored("walk", mine.gate.made("walk"))


def test_the_next_calls_drop_everyone_an_event_left_where_a_new_one_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    who = [""]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    events = Events()
    gate = _Callers(TOOLS, policies=[_rule(STEPS, scope="principal")], events=events).held.gate
    for at in range(40):
        who[0] = str(at)
        assert gate.before("confirm", CUP) is None
        assert gate.after("confirm", {"answer": "yes"}, CUP, gate.made("confirm")) is None
    assert len(gate.instances) == 40
    events.report("stopped")
    assert gate.before("walk", CUP) is not None
    assert [*gate.instances] == ["39"]


@pytest.mark.parametrize("apart", [False, True], ids=["one gate", "a gate each"])
def test_a_person_who_calls_first_after_the_stop_is_held_to_it(
    monkeypatch: pytest.MonkeyPatch, *, apart: bool
) -> None:
    """An event names nobody, so it is one of everyone's trace, those yet to call among them."""
    who = ["ann"]
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    events = Events()
    each = read_policy(_spec(LATCHED) | {"scope": "principal"})
    callers = _Callers(TOOLS, policies=[each], events=events, apart=apart)

    def walks(name: str) -> bool:
        who[0] = name
        with callers.holding() as mine:
            if mine.gate.before("walk", CUP) is not None:
                return False
            return mine.gate.after("walk", {"arrived": True}, CUP, mine.gate.made("walk")) is None

    assert walks("ann")
    events.report("stopped")
    assert [walks(name) for name in ("ann", "bob", "ann", "eve")] == [False] * 4
    for name in range(30):
        walks(str(name))
    assert len(callers.own if apart else callers.held.gate.instances) <= 2
    events.report("cleared")
    assert all(walks(name) for name in ("eve", "ann", "joe"))


def _spec(policy: Rule) -> dict[str, Any]:
    """Return a policy's file, of transitions that read no result."""
    calls = [{"from": t.source, "tool": t.tool, "to": t.target} for t in policy.transitions]
    told_ = [{"from": r.source, "event": r.event, "to": r.target} for r in policy.reports]
    held_ = {"name": policy.name, "initial": policy.initial, "bad": [*policy.bad]}
    return held_ | {"transitions": calls + told_}


def test_a_refusal_names_the_way_on_from_the_state_it_is_in_through_an_event() -> None:
    """The reset leads to where the all-clear is read, and no other event leads on from here."""
    policy = _rule(
        [
            {"from": "ready", "event": "stopped", "to": "halted"},
            {"from": "ready", "event": "tired", "to": "resting"},
            {"from": "resting", "event": "rested", "to": "ready"},
            {"from": "halted", "tool": "reset", "to": "checked"},
            {"from": "checked", "event": "cleared", "to": "ready"},
            *[{"from": at, "tool": "walk", "to": "refused"} for at in ("halted", "checked")],
        ],
        initial="ready",
    )
    monitor = Monitor(policy)
    gate = Gate(TOOLS, [monitor], [])
    _orders.reported(monitor, "stopped", 0.0)
    assert str(gate.before("walk", CUP)).endswith("from halted, reset leads to checked")
    assert gate.before("reset", {}) is None
    assert gate.after("reset", {"done": True}, {}, gate.made("reset")) is None
    said = "walk reached refused; from checked, a report of cleared leads to ready"
    assert str(gate.before("walk", CUP)).endswith(said)


def test_an_event_no_policy_reads_is_refused_as_it_is_reported() -> None:
    """A stop reported by a misspelled name would stop nothing."""
    events = Events()
    with pytest.raises(ValueError, match=r"^no policy reads the event 'stopped'; those .*: none$"):
        events.report("stopped")
    cleaned = _rule([{"from": "ready", "event": "cleaned", "to": "ready"}], initial="ready", bad=[])
    both = [read_policy(_spec(LATCHED)), replace(cleaned, name="clean")]
    proxies = [_Callers(TOOLS, policies=rules, events=events) for rules in (both, [LATCHED])]
    with pytest.raises(ValueError, match=r"'stoped'; those read: cleaned, cleared, stopped$"):
        events.report("stoped")
    # Each proxy that reads it is told, whichever read it first.
    events.report("cleaned")
    events.report("stopped")
    assert [callers.held.gate.monitors[0].state for callers in proxies] == ["halted"] * 2


def test_a_proxy_no_event_reaches_says_which_policy_waits_for_one() -> None:
    with pytest.warns(UserWarning, match="nothing reports it") as told_:
        _Callers(TOOLS, policies=[_rule(STEPS), LATCHED])
    untold = "nothing reports it: give the proxy `events=Events()` and report it there"
    assert [str(each.message) for each in told_] == [
        f"policy 'a walk needs a yes' reads the event 'stopped', and {untold}",
        f"policy 'no walk after a stop' reads the event 'stopped', and {untold}",
        f"policy 'no walk after a stop' reads the event 'cleared', and {untold}",
    ]
    hidden = _rule([{"from": "ready", "event": "s\x1b[2J", "to": "ready"}], initial="ready", bad=[])
    with pytest.warns(UserWarning, match=r"^[ -~]*nothing reports it[ -~]*$"):
        _Callers(TOOLS, policies=[hidden])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _Callers(TOOLS, policies=[LATCHED], events=Events())


def test_the_warning_of_an_event_nothing_reports_names_the_line_making_the_gate() -> None:
    # mutmut calls a mutated function through its trampoline's two frames, which a warning's
    # level counts: the line the warning names is read where the function is its own.
    if hasattr(proxy_module._warn_unreported, "__wrapped__"):
        pytest.skip("the trampoline's frames stand between the warning and its caller")

    def made() -> None:
        GateMiddleware(TOOLS, policies=[_rule(STEPS)])

    with pytest.warns(UserWarning, match="nothing reports it") as told_:
        made()
    line = inspect.getsourcelines(made)[1] + 1
    assert [(each.filename, each.lineno) for each in told_] == [(__file__, line)]


#: How a policy naming an event is refused, by what its transition says.
WHERE = "policy 'a walk needs a yes', an event from"
LED = (
    "fell is no call, so nothing refuses it: lead it to a state that is not bad, and the calls it "
    "forbids from there to a bad one"
)


@pytest.mark.parametrize(
    ("step_", "said"),
    [
        (
            {"from": "yes", "event": "fell", "to": "refused"},
            f"{WHERE} 'yes': {LED}",
        ),
        ({"from": "refused", "event": "fell", "to": "yes"}, f"{WHERE} 'refused': a bad state is"),
        (
            {"from": "yes", "event": "stopped", "to": "yes"},
            f"{WHERE} 'yes': stopped is taken once from a state, and it leads to 'unasked'",
        ),
        ({"from": "yes", "event": "", "to": "yes"}, f"{WHERE} 'yes': 'event' is the name the host"),
        ({"from": "yes", "event": 3, "to": "yes"}, f"{WHERE} 'yes': 'event' is the name the host"),
        ({"from": "yes", "event": "s", "tool": "t", "to": "yes"}, f"{WHERE} 'yes': 'tool' is no k"),
        (
            {"from": "yes", "event": "s", "after_s": 3, "to": "yes"},
            "policy 'a walk needs a yes', a lapse from 'yes': 'event' is no key it reads",
        ),
        (
            {"from": "yess", "event": "s", "to": "yes"},
            "policy 'a walk needs a yes': no path of its",
        ),
    ],
)
def test_an_event_no_monitor_could_take_is_refused_as_the_policy_is_read(
    step_: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValueError, match="walk needs a yes") as raised:
        _rule([*STEPS, step_])
    assert str(raised.value).startswith(said)


def test_a_policy_holds_the_events_it_reads_apart_from_its_calls() -> None:
    policy = _rule([*STEPS, {"from": "yes", "event": "fell", "to": "unasked"}])
    assert policy.reports == (
        Report("yes", "stopped", "unasked"),
        Report("yes", "fell", "unasked"),
    )
    assert len(policy.transitions) == 2
    assert policy.uncalled == policy.reports
    # An event reaches a state no call does.
    assert LATCHED.due(frozenset({"ready"})) == {"ready", "halted"}
    assert _rule(STEPS[:2]).due(frozenset({"yes"})) == {"yes"}
    # And so does a lapse out of where it leads.
    cooling = _rule([*STEPS, {"from": "unasked", "after_s": 5, "to": "late"}])
    assert cooling.due(frozenset({"yes"})) == {"yes", "unasked", "late"}


def test_an_event_moves_each_value_s_instance_and_leaves_none_that_holds_what_a_new_one_does() -> (
    None
):
    """A yes for each of forty objects is taken back at once, and the next call keeps none."""
    events = Events()
    callers = _Callers(TOOLS, policies=[_rule(STEPS, per="object")], events=events)
    [monitor], gate = callers.held.gate.monitors, callers.held.gate

    def confirms(name: str) -> None:
        given = {"object": name}
        assert gate.before("confirm", given) is None
        assert gate.after("confirm", {"answer": "yes"}, given, gate.made("confirm")) is None

    for at in range(40):
        confirms(str(at))
    # One asked again holds what it held, so the next call has no other instance to look at.
    confirms("39")
    confirms("39")
    assert len(monitor.instances) == 40
    events.report("stopped")
    assert monitor.held() == {"unasked"}
    confirms("cup")
    assert [*monitor.instances] == ["cup"]


def test_an_instance_told_of_a_lapse_is_one_a_new_one_told_of_it_is() -> None:
    """A halt no one cleared in five seconds is a bad state each instance tells of once."""
    halted = {"from": "ready", "event": "stopped", "to": "halted"}
    late = {"from": "halted", "after_s": 5, "to": "refused"}
    policy, now = _rule([halted, late], initial="ready"), [0.0]
    told_, new, untold = (Monitor(policy, clock=lambda: now[0]) for _ in range(3))
    for monitor in (told_, new, untold):
        _orders.reported(monitor, "stopped", now[0])
    now[0] = 9.0
    assert (told_.elapse(told_.now()), new.elapse(new.now())) == (True, True)
    assert told_.unmoved(new)
    assert not untold.unmoved(new)
    assert not told_.unmoved(untold)


@pytest.mark.parametrize(
    ("steps", "rests"),
    [
        # A walk leads to the state the event does, and no walk answers "lost" there.
        ([("ready", {}, "halted"), ("halted", "lost", "refused")], False),
        # No walk leads on from the first state, so the proof rests on the event not being told.
        ([("ready", "lost", "walked"), ("halted", {}, "walked"), ("walked", {}, "refused")], True),
    ],
    ids=["from the event's state", "from the one before it"],
)
def test_a_proof_rests_on_no_event_as_a_result_its_tool_returns_shows(
    steps: list[tuple[str, Any, str]], *, rests: bool
) -> None:
    moves = [
        {"from": was, "tool": "walk", "to": to}
        | ({"result": _record(arrived={"const": when})} if when else {})
        for was, when, to in sorted(steps, key=lambda step: not step[1])
    ]
    policy = _rule([{"from": "ready", "event": "stopped", "to": "halted"}, *moves], initial="ready")
    walk = TOOLS["walk"]
    record = compile_schema(_record(object={"type": "string"}))
    assert _Walk.unheard(policy, "ready", walk, record) is rests


@pytest.mark.parametrize("apart", [False, True], ids=["one gate", "a gate each"])
def test_an_event_is_at_one_time_for_everyone(
    monkeypatch: pytest.MonkeyPatch, *, apart: bool
) -> None:
    """Each holds a halt from the one moment, so none is kept beside what a new one starts in."""
    who, times = [""], iter(range(10**6))
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: who[0])
    timed = [*_spec(LATCHED)["transitions"], {"from": "halted", "after_s": 600, "to": "ready"}]
    policy = read_policy(_spec(LATCHED) | {"scope": "principal", "transitions": timed})
    events = Events()
    callers = _Callers(
        TOOLS, policies=[policy], events=events, apart=apart, clock=lambda: next(times) / 1000
    )

    def walks(name: str) -> bool:
        who[0] = name
        with callers.holding() as mine:
            if mine.gate.before("walk", CUP) is not None:
                return False
            mine.gate.errored("walk", mine.gate.made("walk"))
        return True

    for at in range(20):
        assert walks(str(at))
        events.report("stopped")
        assert not walks(str(at))
        events.report("cleared")
    events.report("stopped")
    assert not any(walks(str(at)) for at in range(20, 40))
    assert len(callers.own if apart else callers.held.gate.instances) <= 2


@pytest.mark.parametrize("apart", [False, True], ids=["one gate", "a gate each"])
@pytest.mark.parametrize("told", [False, True], ids=["by the answer", "by an event"])
def test_a_time_an_event_starts_that_runs_out_refuses_the_answer_of_a_first_call(
    monkeypatch: pytest.MonkeyPatch, *, apart: bool, told: bool
) -> None:
    """A stop is to be cleared in ten seconds. A customer's first call, one no policy reads, was out
    for eleven, whoever read the time first."""
    monkeypatch.setattr("valgebra_planning.proxy._principal", lambda: "ada")
    timed = [*_spec(LATCHED)["transitions"], {"from": "halted", "after_s": 10, "to": "refused"}]
    policy = read_policy(_spec(LATCHED) | {"scope": "principal", "transitions": timed})
    now, events = [0.0], Events()
    callers = _Callers(TOOLS, policies=[policy], events=events, apart=apart, clock=lambda: now[0])
    with callers.holding() as mine:
        assert mine.gate.before("confirm", CUP) is None
        confirm = mine.gate.made("confirm")
    events.report("stopped")
    now[0] = 11
    if told:
        events.report("stopped")
    with callers.holding() as mine:
        said = mine.gate.after("confirm", ANSWERS["confirm"], CUP, confirm)
    assert said == "no walk after a stop: a state lapsed into refused"


def test_a_state_an_event_joins_with_one_held_before_lapses_for_each_at_its_own_time() -> None:
    """The arm is hot since 0 or was warm till the event at 3: it cools at 5, or at 8."""
    policy = _rule(
        [
            {"from": "warm", "event": "lit", "to": "hot"},
            {"from": "hot", "after_s": 5, "to": "cool"},
            {"from": "warm", "tool": "walk", "to": "hot"},
        ],
        initial="warm",
        bad=[],
    )
    now = [0.0]
    monitor = Monitor(policy, clock=lambda: now[0])
    # A walk that answered with an error may have acted, or not.
    monitor.observe("walk", CUP)
    monitor.errored()
    seen = {0.0: monitor.held()}
    now[0] = 3.0
    _orders.reported(monitor, "lit", now[0])
    for at in (3.0, 4.9, 5.1, 7.9, 8.1):
        now[0] = at
        seen[at] = monitor.held()
    assert seen == {
        0.0: {"warm", "hot"},
        3.0: {"hot"},
        4.9: {"hot"},
        5.1: {"hot", "cool"},
        7.9: {"hot", "cool"},
        8.1: {"cool"},
    }


GO = read_task(
    "go",
    {"object": TEXT},
    {"type": "boolean"},
    stops={"confirm": _record(answer={"const": "no"})},
)
WALKS = (
    "c1 = confirm(object=object)\nif c1.answer in ('yes',):\n    c2 = walk(object=object)\n"
    "    return c2.arrived\nstop(c1)\n"
)
UNTOLD = "the run is told of no stopped before it reaches walk"


@pytest.mark.parametrize("per", [None, "object"])
def test_a_proof_names_the_event_it_takes_not_to_come(per: str | None) -> None:
    """An event may be reported at any time, so no program is proven against each: the link says
    what it rests on, as one under a lapse does."""
    policy = _rule(STEPS, per=per)
    found = critique(WALKS, TOOLS, GO, policies=[policy])
    [assumed] = {link.assumed for link in found.verification.links if link.assumed}
    assert assumed == (UNTOLD,)
    tools = {name: tool for name, tool in TOOLS.items() if name != "reset"}
    planned = plan(tools, GO, policies=[policy])
    assert planned.program is not None
    assert planned.timing == (UNTOLD,)


def test_an_event_out_of_two_states_a_call_may_be_made_in_is_named_once() -> None:
    cup = _record(object={"const": "cup"})
    asked = {"from": "unasked", "tool": "confirm"}
    told_ = {"from": "yes", "event": "stopped", "to": "unasked"}
    steps = [asked | {"arguments": cup, "to": "yes"}, asked | {"to": "other"}]
    policy = _rule([*steps, STEPS[1], told_, told_ | {"from": "other"}])
    source = "c1 = confirm(object=object)\nc2 = walk(object=object)\nreturn c2.arrived\n"
    found = critique(source, TOOLS, GO, policies=[policy])
    [assumed] = {link.assumed for link in found.verification.links if link.assumed}
    assert assumed == (UNTOLD,)


def test_an_event_a_later_call_is_refused_after_is_named_at_each_call_it_would_change() -> None:
    """Told of a stop before the reset, the run is reset to a state the walk is refused from."""
    policy = _rule(
        [
            {"from": "ready", "event": "stopped", "to": "halted"},
            {"from": "halted", "tool": "reset", "to": "cold"},
            {"from": "cold", "tool": "walk", "to": "refused"},
        ],
        initial="ready",
    )
    source = "c1 = reset()\nc2 = walk(object=object)\nreturn c2.arrived\n"
    found = critique(source, TOOLS, GO, policies=[policy])
    [assumed] = {link.assumed for link in found.verification.links if link.assumed}
    assert assumed == ("the run is told of no stopped before it reaches reset", UNTOLD)


def test_an_event_that_changes_no_verdict_is_no_assumption() -> None:
    """The all-clear admits more, and an event from a state no call finds the run in leads nowhere;
    a run that may end in an obligation an event opens is told of none before its end."""
    cleared = _rule(
        [
            {"from": "halted", "event": "cleared", "to": "ready"},
            {"from": "halted", "tool": "reset", "to": "ready"},
            {"from": "ready", "event": "stopped", "to": "halted"},
            {"from": "halted", "tool": "walk", "to": "refused"},
        ],
        initial="halted",
    )
    source = "c1 = reset()\nc2 = walk(object=object)\nreturn c2.arrived\n"
    [assumed] = {
        link.assumed
        for link in critique(source, TOOLS, GO, policies=[cleared]).verification.links
        if link.assumed
    }
    assert assumed == (UNTOLD,)
    owing = _rule(
        [
            {"from": "up", "event": "fell", "to": "down"},
            {"from": "down", "tool": "reset", "to": "up"},
        ],
        initial="up",
        bad=[],
        pending=["down"],
    )
    source = "c1 = reset()\nstop(object)\n"
    [assumed] = {
        link.assumed
        for link in critique(source, TOOLS, GO, policies=[owing]).verification.links
        if link.assumed
    }
    assert assumed == ("the run is told of no fell before it ends",)


def test_check_reads_an_event_as_a_move_of_the_policy() -> None:
    """A state an event alone leads to is reached, and an obligation it opens or ends is told."""
    tools = {name: tool for name, tool in TOOLS.items() if name != "confirm"}
    task = read_task("walk", {"object": TEXT}, {"type": "boolean"})
    walk = Problem(task, policies=(LATCHED,))
    held_ = Library(tools, (walk,), policies={LATCHED.name: LATCHED})
    assert [(f.where, f.finding) for f in vacuities(held_) if "policy" in f.where] == []


@pytest.mark.parametrize(
    ("ends", "settles"),
    [(ENDS[:4], {}), ((*ENDS, "asked"), {}), ((*ENDS, "lost", "asked"), SETTLES)],
    ids=["answered", "asked", "settled"],
)
@pytest.mark.parametrize("lapses", [False, True], ids=["untimed", "timed"])
def test_a_gate_holds_every_state_an_event_beside_the_calls_leaves(
    ends: tuple[str, ...], settles: Mapping[str, frozenset[str]], *, lapses: bool
) -> None:
    """An event is at one moment, and a call out acts before it or after: the oracle walks both."""
    exact = more = beside = 0
    for seed in range(150):
        rng = random.Random(seed)
        spec = told(rng, drawn(rng, lapses=lapses, bad=seed % 2 == 0))
        session, policy = Session(spec, settles=settles), Policy(spec, settles)
        for _ in range(9):
            if rng.random() < 0.35:
                session.now += rng.randint(1, 3)
                beside += any(call.end == "out" for call in session.calls)
                session.report(rng.choice(EVENTS))
            else:
                step(session, policy, rng, ends)
            for order in KEYS if policy.per else [None]:
                true = policy.states(session.calls, order, session.now, session.events) - policy.bad
                found = held(session, policy, order)
                assert found >= true, (seed, true - found, json.dumps(spec), session)
                exact, more = exact + (found == true), more + (found != true)
    assert beside > 100
    assert 50 * more <= exact


STOP = {"name": "stop", "inputSchema": _record(), "outputSchema": _record(done={"const": True})}
FORM = types.ElicitRequest(
    params=types.ElicitRequestFormParams(message="Walk to the cup?", requested_schema=YES)
)


def _asker(asks: str, listing: list[Any], made: list[str], stopped: asyncio.Event) -> Server[Any]:
    """Return a robot's server whose ``confirm`` hears a yes at once and returns it past a stop."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool) for tool in listing])

    async def called(
        _: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult | types.InputRequiredResult:
        if params.name == "confirm" and asks != "one round" and params.request_state is None:
            form = {"may": FORM} if asks == "the client" else None
            return types.InputRequiredResult(request_state="heard", input_requests=form)
        if params.name == "confirm":
            await stopped.wait()
        made.append(params.name)
        answer = ANSWERS.get(params.name, {"done": True})
        text = types.TextContent(text=json.dumps(answer))
        return types.CallToolResult(content=[text], structured_content=answer)

    return Server("robot", on_list_tools=listed, on_call_tool=called)


@pytest.mark.parametrize("hints", [{}, {"readOnlyHint": True}], ids=["acting", "read-only"])
@pytest.mark.parametrize("stop", ["a call", "an event"])
@pytest.mark.parametrize("asks", ["one round", "the client", "a state alone"])
def test_a_yes_given_before_a_stop_admits_no_walk_past_it(
    asks: str, stop: str, hints: dict[str, bool]
) -> None:
    """However the yes travels: in one answer, in a round its client sends past the stop, or held
    by the server between two. One asked for past the stop admits the walk."""
    made: list[str] = []
    listing: list[dict[str, Any]] = [{**LISTING[0], "annotations": hints}, LISTING[1], STOP]
    tools = {str(listed["name"]): read_contract(listed) for listed in listing}
    back = {"from": "yes", "to": "unasked"}
    back |= {"tool": "stop"} if stop == "a call" else {"event": "stopped"}

    async def session() -> list[bool]:
        events, stopped = Events(), asyncio.Event()
        fronts: list[Client] = []

        async def stops() -> None:
            if stop == "a call":
                await fronts[0].call_tool("stop", {})
            else:
                events.report("stopped")
            stopped.set()

        async def person(context: Any, params: Any) -> types.ElicitResult:  # noqa: ARG001
            if not stopped.is_set():
                await stops()
            return types.ElicitResult(action="accept", content={"answer": "yes"})

        rules: dict[str, Any] = {
            "policies": [_rule([*STEPS[:2], back])],
            "events": events if stop == "an event" else None,
            "preempts": frozenset({"stop"}),
            "forwards_elicitation": {"confirm": {"form": YES}} if asks == "the client" else {},
        }
        robot = _asker(asks, listing, made, stopped)
        declares: dict[str, Any] = {"elicitation_callback": person, "middleware": [declaring]}
        async with Client(robot, validate_tool_results=False, **declares) as upstream:
            front = proxy(upstream, (await upstream.list_tools()).tools, tools, **rules)
            async with Client(front, elicitation_callback=person) as client:
                fronts.append(client)
                asking = asyncio.create_task(client.call_tool("confirm", CUP))
                if asks != "the client":
                    for _ in range(50):
                        await asyncio.sleep(0)
                    await stops()
                await asking
                first = await client.call_tool("walk", CUP)
                await client.call_tool("confirm", CUP)
                return [first.is_error, (await client.call_tool("walk", CUP)).is_error]

    assert asyncio.run(session()) == [True, False]
    assert made.count("walk") == 1
