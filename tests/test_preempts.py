"""A preempting call, as a robot's stop, is sent past the order a policy's calls hold.

A call a policy or an ordered rule reads holds the proxy's gate from its check to its result, so
a stop would wait behind the walk it must end. A tool of ``preempts`` is sent at once, and the
gate holds every order the two may take (Bertoli et al. 2006, §3): the stop acting before the
walk's effect, between its effect and its result, and after its result.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import pytest
from mcp import Client, types
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.lowlevel import Server

from valgebra_planning._orders import POSITIONS
from valgebra_planning.contracts import read_contract
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Monitor, read_policy
from valgebra_planning.proxy import Gate, proxy


def _tool(name: str, inputs: dict[str, Any], outputs: dict[str, Any], *, acts: bool) -> Any:
    def closed(properties: dict[str, Any]) -> dict[str, Any]:
        required = list(properties)
        return {"type": "object", "properties": properties, "required": required}

    return {
        "name": name,
        "inputSchema": {**closed(inputs), "additionalProperties": False},
        "outputSchema": {**closed(outputs), "additionalProperties": False},
        "annotations": {"readOnlyHint": not acts},
    }


LISTING = [
    _tool("walk_to", {}, {"arrived": {"type": "boolean"}}, acts=True),
    _tool("stop", {}, {"stopped": {"type": "boolean"}}, acts=True),
    _tool("grasp", {"distance": {"type": "number"}}, {"status": {"const": "grasped"}}, acts=True),
    _tool("pose", {}, {"distance": {"type": "number"}}, acts=False),
]
CONTRACTS = {tool["name"]: read_contract(tool) for tool in LISTING}
ANSWERS = {
    "walk_to": {"arrived": True},
    "stop": {"stopped": True},
    "grasp": {"status": "grasped"},
    "pose": {"distance": 0.4},
}
#: An answer the server gives with ``isError`` set.
FAILED = object()

MEASURED = read_flow(
    {
        "name": "measured",
        "sources": ["pose"],
        "sink": {"tool": "grasp", "argument": "distance"},
        "only": True,
        "fresh": True,
    }
)
MOVING = read_policy(
    {
        "name": "no grasp while moving",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "walk_to", "to": "moving"},
            {"from": "moving", "tool": "stop", "to": "still"},
            {"from": "moving", "tool": "grasp", "to": "violated"},
        ],
    }
)
DOCKING = read_policy(
    {
        "name": "no grasp once docked",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "walk_to", "to": "moving"},
            {
                "from": "moving",
                "tool": "walk_to",
                "result": {"properties": {"arrived": {"const": True}}},
                "to": "arrived",
            },
            {"from": "moving", "tool": "stop", "to": "halted"},
            {"from": "arrived", "tool": "stop", "to": "docked"},
            {"from": "docked", "tool": "grasp", "to": "violated"},
        ],
    }
)
WALKED_FIRST = read_policy(
    {
        "name": "a grasp follows a walk",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "walk_to", "to": "moving"},
            {"from": "moving", "tool": "stop", "to": "still"},
            {"from": "idle", "tool": "grasp", "to": "violated"},
        ],
    }
)
GRASP = ("grasp", {"distance": 0.4})


WALK_MOVES = {"from": "idle", "tool": "walk_to", "to": "moving"}
#: A policy reads the stop, and no record meets its guard, so it moves no state.
STOPPED = {"from": "idle", "tool": "stop", "arguments": False, "to": "parked"}
#: The walk's answer, read as an arrival only where it is a record saying so.
ARRIVED = {
    "from": "moving",
    "tool": "walk_to",
    "result": {
        "type": "object",
        "required": ["arrived"],
        "properties": {"arrived": {"const": True}},
    },
    "to": "arrived",
}
#: A stop breaks the rule once the walk has arrived.
STOPPED_LATE = {"from": "arrived", "tool": "stop", "to": "violated"}
NONE_FOLLOWS = "p holds violated: no call is made after it"
#: What the log says of an order no answer rules out, once the calls that overlapped are answered.
MAY_HAVE_BROKEN = (
    "{} may have been broken: in an order no answer rules out, calls that overlapped "
    "reached violated"
)


def _robot(answers: dict[str, Any], made: list[str] | None = None) -> Server[Any]:
    """Serve the robot's tools, each answering from ``answers`` after the delay it names.

    Each call the robot receives is appended to ``made``, where one is given.
    """

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(t) for t in LISTING])

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        if made is not None:
            made.append(params.name)
        value, seconds = answers[params.name]
        await asyncio.sleep(seconds)
        if value is FAILED:
            text = types.TextContent(type="text", text="no answer")
            return types.CallToolResult(content=[text], is_error=True)
        text = types.TextContent(type="text", text=json.dumps(value))
        return types.CallToolResult(content=[text], structured_content=value)

    return Server("robot", on_list_tools=listed, on_call_tool=called)


def _overtaken(
    first: str, *later: tuple[str, dict[str, Any]], slow: Any = None, **rules: Any
) -> tuple[list[str], list[Any]]:
    """Send ``first``, slow, a stop 0.05 s into it, then each of ``later``.

    Return the order the first two were answered in, then the stop's answer and each later one.
    """
    answered: list[str] = []
    answers = {name: (value, 0.0) for name, value in ANSWERS.items()}
    answers[first] = (ANSWERS[first] if slow is None else slow, 0.3)

    async def session() -> list[Any]:
        async with Client(_robot(answers), validate_tool_results=False) as upstream:
            front = proxy(upstream, (await upstream.list_tools()).tools, CONTRACTS, **rules)
            async with Client(front) as client:

                async def call(name: str) -> Any:
                    result = await client.call_tool(name, {})
                    answered.append(name)
                    return result

                flying = asyncio.create_task(call(first))
                await asyncio.sleep(0.05)
                stopped = await call("stop")
                await flying
                return [stopped, *[await client.call_tool(n, given) for n, given in later]]

    return answered, asyncio.run(session())


#: Reads the walk, the grasp and the pose in order and refuses none of them in any state: each
#: holds the gate's order, so a call sent while the walk is in flight waits for its result.
IN_ORDER = read_policy(
    {
        "name": "calls are read in order",
        "initial": "idle",
        "bad": [],
        "transitions": [
            {"from": "idle", "tool": tool, "to": "idle"} for tool in ("walk_to", "grasp", "pose")
        ],
    }
)


def _queued(waiting: tuple[str, dict[str, Any]], *, stop: bool = True) -> tuple[list[str], Any]:
    """Send a slow walk, ``waiting`` 0.03 s into it, then a stop 0.03 s later, where ``stop``.

    Return the calls the robot received in order, and the answer ``waiting`` got.
    """
    made: list[str] = []
    answers = {name: (value, 0.0) for name, value in ANSWERS.items()}
    answers["walk_to"] = (ANSWERS["walk_to"], 0.3)

    async def session() -> Any:
        async with Client(_robot(answers, made), validate_tool_results=False) as upstream:
            listing = (await upstream.list_tools()).tools
            front = proxy(upstream, listing, CONTRACTS, policies=[IN_ORDER], preempts=["stop"])
            async with Client(front) as client:
                walk = asyncio.create_task(client.call_tool("walk_to", {}))
                await asyncio.sleep(0.03)
                queued = asyncio.create_task(client.call_tool(*waiting))
                await asyncio.sleep(0.03)
                if stop:
                    await client.call_tool("stop", {})
                await walk
                return await queued

    answered = asyncio.run(session())
    return made, answered


def test_a_call_sent_before_a_stop_is_refused_once_the_stop_is_made() -> None:
    # A robot's action server cancels every goal accepted before a cancel's stamp: the grasp
    # waiting behind the walk was sent before the stop, so the stop is the later word on it.
    made, grasped = _queued(GRASP)
    assert made == ["walk_to", "stop"]
    assert _refused(grasped) == (
        "refused: grasp was sent before stop, which was made while it waited: "
        "send it again if it is still wanted"
    )


def test_a_read_only_call_sent_before_a_stop_is_made() -> None:
    made, posed = _queued(("pose", {}))
    assert made == ["walk_to", "stop", "pose"]
    assert not posed.is_error


def test_a_call_waiting_for_no_stop_is_made() -> None:
    made, grasped = _queued(GRASP, stop=False)
    assert made == ["walk_to", "grasp"]
    assert not grasped.is_error


def _refused(result: Any) -> str:
    assert result.is_error
    return "".join(block.text for block in result.content)


@pytest.mark.parametrize(
    "rules",
    [
        {"flows": [MEASURED], "preempts": ["stop"]},
        {"flows": [MEASURED], "after_violation": ["stop"]},
        {"policies": [MOVING], "preempts": ["stop"]},
    ],
    ids=["fresh-rule", "after-violation", "policy-reading-it"],
)
def test_a_stop_is_answered_before_the_walk_it_overtakes(rules: dict[str, Any]) -> None:
    assert _overtaken("walk_to", **rules)[0] == ["stop", "walk_to"]
    held = {
        name: value for name, value in rules.items() if name not in ("preempts", "after_violation")
    }
    assert _overtaken("walk_to", **held)[0] == ["walk_to", "stop"]


def test_a_stop_acting_before_the_walk_it_overtakes_is_held() -> None:
    # The stop may act before the walk does, and the walk then moves the robot after it.
    _, (_, grasped) = _overtaken("walk_to", GRASP, policies=[MOVING], preempts=["stop"])
    assert _refused(grasped) == (
        "refused: no grasp while moving: grasp reached violated; from moving, stop leads to still"
    )
    _, (_, waited) = _overtaken("walk_to", GRASP, policies=[MOVING])
    assert not waited.is_error


def test_a_stop_a_policy_forbids_is_sent_and_the_order_it_breaks_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A stop with no walk to end is a violation here, and the overtaking stop may act first. It is
    # sent, and once both are answered in the order the policy admits, the other is logged.
    ending = read_policy(
        {
            "name": "a stop ends a walk",
            "initial": "idle",
            "bad": ["violated"],
            "transitions": [
                {"from": "idle", "tool": "walk_to", "to": "moving"},
                {"from": "moving", "tool": "stop", "to": "idle"},
                {"from": "idle", "tool": "stop", "to": "violated"},
            ],
        }
    )
    answered, results = _overtaken("walk_to", ("pose", {}), policies=[ending], preempts=["stop"])
    assert answered == ["stop", "walk_to"]
    assert not any(result.is_error for result in results)
    assert caplog.messages == [MAY_HAVE_BROKEN.format("a stop ends a walk")]


def test_a_bad_state_some_order_reaches_is_held_until_the_calls_are_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop breaks the rule where the walk arrived before it. While either is out no other call is
    made, and the stop is; once both are answered the rule may have been broken and is logged."""
    halts = {"from": "moving", "tool": "stop", "to": "halted"}
    gate, monitor = _gate(_Clock(), WALK_MOVES, ARRIVED, halts, STOPPED_LATE)
    assert gate.before("walk_to", {}) is None
    assert gate.before("stop", {}) is None
    assert gate.before("pose", {}) == NONE_FOLLOWS
    assert gate.after("stop", {"stopped": True}, {}) is None
    assert gate.before("pose", {}) == NONE_FOLLOWS
    assert not caplog.messages
    assert gate.after("walk_to", {"arrived": True}, {}) is None
    assert monitor.held() == {"halted", "arrived"}
    assert gate.before("pose", {}) is None
    assert caplog.messages == [MAY_HAVE_BROKEN.format("p")]


def test_a_bad_state_every_order_reaches_stays_once_the_calls_are_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The stop breaks the rule whenever it acts, so no call but another stop follows it."""
    broken = [{"from": state, "tool": "stop", "to": "violated"} for state in ("idle", "moving")]
    gate, _ = _gate(_Clock(), WALK_MOVES, ARRIVED, *broken, STOPPED_LATE)
    assert gate.before("walk_to", {}) is None
    assert gate.before("stop", {}) is None
    assert gate.after("stop", {"stopped": True}, {}) is None
    assert gate.after("walk_to", {"arrived": True}, {}) is None
    assert gate.before("pose", {}) == NONE_FOLLOWS
    assert gate.before("stop", {}) is None
    assert not caplog.messages


def test_a_stop_is_sent_however_many_calls_are_out() -> None:
    """A thousand calls no answer came for are each held to act at any time, and forty stops are
    out past them. The policy's states are held at as few positions as `POSITIONS` allows, so
    no stop waits for a count of the orders."""
    monitor = Monitor(MOVING)
    gate = Gate(CONTRACTS, [monitor], [], preempts=frozenset({"stop"}))
    for _ in range(1000):
        assert gate.before("walk_to", {}) is None
        gate.lost(gate.made("walk_to"))
        assert monitor.race is not None
        assert len(monitor.race.at) <= POSITIONS
    for _ in range(40):
        assert gate.before("stop", {}) is None
        assert len(monitor.race.at) <= POSITIONS
    assert monitor.held() == {"idle", "moving", "still"}
    assert (gate.before(*GRASP) or "").startswith("no grasp while moving: grasp reached violated")
    for _ in range(40):
        assert gate.after("stop", {"stopped": True}, {}) is None
    assert monitor.held() == {"idle", "moving", "still"}


def test_a_walk_answering_before_the_stop_it_was_overtaken_by_is_held() -> None:
    # The walk may arrive before the stop acts: only that order docks the robot.
    _, (_, grasped) = _overtaken("walk_to", GRASP, policies=[DOCKING], preempts=["stop"])
    assert _refused(grasped).startswith("refused: no grasp once docked: grasp reached violated")


def test_a_result_only_the_other_order_takes_to_a_bad_state_is_passed_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Stopping once arrived is the violation: the walk may have arrived before the stop acted, and
    # its result says no more, so it is passed on and the log says what may have happened.
    arriving = read_policy(
        {
            "name": "no stop once arrived",
            "reason": "a robot at its goal is still",
            "initial": "idle",
            "bad": ["violated"],
            "transitions": [
                {"from": "idle", "tool": "walk_to", "to": "moving"},
                {
                    "from": "moving",
                    "tool": "walk_to",
                    "result": {"properties": {"arrived": {"const": True}}},
                    "to": "arrived",
                },
                {"from": "moving", "tool": "stop", "to": "halted"},
                {"from": "arrived", "tool": "stop", "to": "violated"},
            ],
        }
    )
    walked: list[Any] = []

    async def session() -> None:
        answers = {n: (v, 0.3 if n == "walk_to" else 0.0) for n, v in ANSWERS.items()}
        async with Client(_robot(answers), validate_tool_results=False) as upstream:
            listing = (await upstream.list_tools()).tools
            front = proxy(upstream, listing, CONTRACTS, policies=[arriving], preempts=["stop"])
            async with Client(front) as client:
                flying = asyncio.create_task(client.call_tool("walk_to", {}))
                await asyncio.sleep(0.05)
                await client.call_tool("stop", {})
                walked.append(await flying)

    asyncio.run(session())
    assert not walked[0].is_error
    assert caplog.messages == [MAY_HAVE_BROKEN.format("no stop once arrived")]


def test_a_walk_failing_after_a_stop_overtook_it_may_not_have_acted() -> None:
    # The walk answered with an error may never have moved the robot: the grasp it gates waits.
    _, (_, grasped) = _overtaken(
        "walk_to", GRASP, slow=FAILED, policies=[WALKED_FIRST], preempts=["stop"]
    )
    assert _refused(grasped).startswith("refused: a grasp follows a walk: grasp reached violated")


def test_a_reading_a_stop_may_have_outdated_reaches_no_fresh_sink() -> None:
    # The stop acts while the pose is read, so the distance may be one from before it moved.
    _, (_, grasped) = _overtaken("pose", GRASP, flows=[MEASURED], preempts=["stop"])
    assert _refused(grasped) == (
        "refused: flow measured: grasp.distance holds a value none of pose returned "
        "since the last call that may act"
    )
    _, (_, read, again) = _overtaken(
        "walk_to", ("pose", {}), GRASP, flows=[MEASURED], preempts=["stop"]
    )
    assert not read.is_error
    assert not again.is_error


def test_a_preempting_tool_the_proxy_lacks_is_refused() -> None:
    with pytest.raises(ValueError, match="halt"):
        Gate(CONTRACTS, [], [], preempts=frozenset({"halt"}))


class _Clock:
    """A clock a test sets."""

    now = 0.0

    def __call__(self) -> float:
        return self.now


def _gate(clock: _Clock, *transitions: dict[str, Any]) -> tuple[Gate, Monitor]:
    """Return a gate whose stop overtakes, under one policy read by ``clock``."""
    bad = ["violated"] if any(one["to"] == "violated" for one in transitions) else []
    policy = read_policy(
        {"name": "p", "initial": "idle", "bad": bad, "transitions": list(transitions)}
    )
    monitor = Monitor(policy, clock=clock)
    return Gate(CONTRACTS, [monitor], [], preempts=frozenset({"stop"})), monitor


def test_a_walk_a_stop_overtook_enters_its_state_whenever_it_acts_until_it_answers() -> None:
    # The walk may act at any time until its answer: idle holds until then, and moving, which may
    # be entered as late, holds ten seconds more.
    clock = _Clock()
    gate, monitor = _gate(
        clock,
        WALK_MOVES,
        {"from": "moving", "after_s": 10, "to": "rested"},
        {"from": "moving", "tool": "stop", "to": "still"},
        {"from": "moving", "tool": "grasp", "to": "violated"},
    )
    assert gate.before("walk_to", {}) is None
    clock.now = 1
    assert gate.before("stop", {}) is None
    clock.now = 50
    assert monitor.held() == {"idle", "still", "moving", "rested"}
    clock.now = 60
    gate.after("stop", {"stopped": True}, {})
    gate.after("walk_to", {"arrived": True}, {})
    for now, held in ((69, {"still", "moving", "rested"}), (70, {"still", "rested"})):
        clock.now = now
        assert monitor.held() == held
    assert gate.before(*GRASP) is None


@pytest.mark.parametrize("rule", ["", "preempts", "after_violation"])
def test_a_result_that_comes_once_a_state_lapsed_into_a_bad_one_is_refused(rule: str) -> None:
    """A walk is to end within its ten seconds. Its answer past them is refused whatever was asked
    while it was out: a pose, refused since no call follows a bad state, and a stop, sent all the
    same where it preempts, whose own answer passes where the stop may follow one."""
    late = [WALK_MOVES, {"from": "moving", "after_s": 10, "to": "violated"}]
    policy = {"name": "p", "initial": "idle", "bad": ["violated"], "transitions": late}
    for seconds, refused in ((9, False), (10, True)):
        clock = _Clock()
        monitor = Monitor(read_policy(policy), clock=clock)
        stop: dict[str, Any] = {rule: frozenset({"stop"})} if rule else {}
        gate = Gate(CONTRACTS, [monitor], [], **stop)
        assert gate.before("walk_to", {}) is None
        clock.now = seconds
        none_follows = NONE_FOLLOWS if refused else None
        assert gate.before("pose", {}) == none_follows
        assert gate.before("stop", {}) == (None if rule else none_follows)
        if rule == "after_violation" or not refused:
            assert gate.after("stop", {"stopped": True}, {}) is None
        lapsed = "p: a state lapsed into violated" if refused else None
        assert gate.after("walk_to", {"arrived": True}, {}) == lapsed


def test_a_time_that_runs_out_as_a_call_is_sent_refuses_its_answer() -> None:
    """The gate reads the clock at nine seconds of ten and sends a pose no policy reads: whatever it
    read later, the time ran out while the pose was out."""
    late = [WALK_MOVES, {"from": "moving", "after_s": 10, "to": "violated"}]
    policy = {"name": "p", "initial": "idle", "bad": ["violated"], "transitions": late}
    now, step = 0.0, 0.0

    def clock() -> float:
        nonlocal now
        now += step
        return now

    held = [Monitor(read_policy(policy), clock=clock)]
    gate = Gate(CONTRACTS, held, [], preempts=frozenset({"stop"}))
    assert gate.before("walk_to", {}) is None
    now, step = 8.0, 1.0
    assert gate.before("pose", {}) is None
    pose = gate.made("pose")
    now, step = 20.0, 0.0
    answered = gate.after("pose", {"distance": 0.4}, {}, pose)
    assert answered == "p: a state lapsed into violated"


#: A walk is to end within ten seconds, and a policy may read the stop that ends it.
OVERDUE = [WALK_MOVES, {"from": "moving", "after_s": 10, "to": "violated"}]
ENDS_IT = {"from": "moving", "tool": "stop", "to": "idle"}


def _overdue(*, reads: bool, rule: str = "preempts") -> tuple[Gate, _Clock]:
    clock = _Clock()
    steps = [*OVERDUE, ENDS_IT] if reads else OVERDUE
    policy = {"name": "p", "initial": "idle", "bad": ["violated"], "transitions": steps}
    stop: dict[str, Any] = {rule: frozenset({"stop"})}
    return Gate(CONTRACTS, [Monitor(read_policy(policy), clock=clock)], [], **stop), clock


@pytest.mark.parametrize(
    ("reads", "rule", "sent", "refused"),
    [
        (False, "preempts", 11, {"walk_to"}),
        (False, "preempts", 5, {"walk_to", "stop"}),
        (True, "preempts", 11, {"walk_to"}),
        (True, "preempts", 5, set()),
        (False, "after_violation", 11, {"walk_to"}),
        (False, "after_violation", 5, {"walk_to"}),
    ],
)
@pytest.mark.parametrize("first", ["walk_to", "stop"])
def test_a_walk_past_its_time_is_refused_whatever_stop_was_sent_since(
    *, first: str, reads: bool, rule: str, sent: float, refused: set[str]
) -> None:
    """A stop sent once the time ran out is answered: it was not out as it did. One a policy reads,
    sent in time, ends the walk, and no time runs out."""
    gate, clock = _overdue(reads=reads, rule=rule)
    calls = {}
    for tool, now in (("walk_to", 0.0), ("stop", sent)):
        clock.now = now
        assert gate.before(tool, {}) is None
        calls[tool] = gate.made(tool)
    clock.now = 11
    for tool in (first, *(calls.keys() - {first})):
        said = "p: a state lapsed into violated" if tool in refused else None
        assert gate.after(tool, ANSWERS[tool], {}, calls[tool]) == said
    assert (gate.before("pose", {}) is None) is (refused == set())


@pytest.mark.parametrize("how", ["error", "unread", "asks", "lost", "event"])
def test_a_time_that_ran_out_as_another_call_ended_refuses_the_walk_still(how: str) -> None:
    """Whatever the gate read as the time ran out, the walk was out then."""
    gate, clock = _overdue(reads=False)
    assert gate.before("walk_to", {}) is None
    walk = gate.made("walk_to")
    assert gate.before("stop", {}) is None
    stop = gate.made("stop")
    clock.now = 11
    if how == "asks":
        gate.waits(stop)
    elif how == "lost":
        gate.lost(stop)
    elif how == "event":
        gate.reported("fire", clock())
    else:
        gate.ends(stop, how)
    said = "p: a state lapsed into violated"
    assert gate.after("walk_to", ANSWERS["walk_to"], {}, walk) == said


@pytest.mark.parametrize("seen", [False, True], ids=["by-its-answer", "by-another-stop"])
def test_a_second_time_that_runs_out_refuses_the_stop_sent_after_the_first(*, seen: bool) -> None:
    """Each distance is to be let go within ten seconds of its grasp."""
    clock = _Clock()
    steps = [
        {"from": "idle", "tool": "grasp", "to": "held"},
        {"from": "held", "after_s": 10, "to": "violated"},
    ]
    policy = {"name": "p", "initial": "idle", "bad": ["violated"], "per": "distance"}
    monitor = Monitor(read_policy({**policy, "transitions": steps}), clock=clock)
    gate = Gate(CONTRACTS, [monitor], [], preempts=frozenset({"stop"}))
    for distance, now in ((1, 0.0), (2, 5.0)):
        clock.now = now
        assert gate.before("grasp", {"distance": distance}) is None
        assert gate.after("grasp", ANSWERS["grasp"], {"distance": distance}) is None
    clock.now = 12
    assert gate.before("stop", {}) is None
    stop = gate.made("stop")
    clock.now = 16
    if seen:
        assert gate.before("stop", {}) is None
        gate.made("stop")
    said = "p for distance 2: a state lapsed into violated"
    assert gate.after("stop", ANSWERS["stop"], {}, stop) == said


def _expected(events: list[tuple[str, float, int]], *, reads: bool) -> dict[int, bool]:
    """Return whether each answer is refused, by when the time ran out in the order sent.

    An event is a send or an answer, its time and its call's number, a walk's even.
    """
    state, since, ran, sent, refused = "idle", 0.0, float("inf"), {}, {}
    for kind, now, call in events:
        if state == "moving" and now >= since + 10:
            state, ran = "violated", since + 10
        if kind == "sent":
            # What ran out by then was held as it was sent.
            sent[call] = now if ran <= now else -1.0
            if call % 2 == 0 and state == "idle":
                state, since = "moving", now
            elif call % 2 and reads and state == "moving":
                state = "idle"
        else:
            refused[call] = ran < float("inf") and sent[call] == -1.0
    return refused


@pytest.mark.parametrize("reads", [False, True])
def test_a_gate_refuses_the_answers_of_the_calls_out_as_the_time_ran_out(*, reads: bool) -> None:
    """Drawn walks and stops, one of each out at most, over a clock of whole seconds. Where a policy
    reads the stop, one sent into a walk may have acted before it: a walk that no stop ended runs
    out of time as well, and the gate refuses more than the order sent does."""
    rng, late = random.Random(380), 0
    for _ in range(400):
        gate, clock = _overdue(reads=reads)
        events: list[tuple[str, float, int]] = []
        out: dict[str, tuple[int, Any]] = {}
        said: dict[int, bool] = {}
        for number in range(12):
            clock.now += rng.choice([0, 1, 4, 9, 11])
            tool = rng.choice(["walk_to", "stop"])
            if tool in out:
                call, made = out.pop(tool)
                events.append(("ended", clock.now, call))
                said[call] = gate.after(tool, ANSWERS[tool], {}, made) is not None
            elif gate.before(tool, {}) is None:
                call = 2 * number + (tool == "stop")
                events.append(("sent", clock.now, call))
                out[tool] = (call, gate.made(tool))
        due = _expected(events, reads=reads)
        assert said == due if not reads else all(said[call] >= due[call] for call in due), events
        late += any(said.values())
    assert late > 50


def test_a_grasp_a_stop_overtook_leaves_every_other_grasp_where_it_was() -> None:
    policy = {
        "name": "p",
        "initial": "idle",
        "bad": [],
        "per": "distance",
        "transitions": [{"from": "idle", "tool": "grasp", "to": "held"}, STOPPED],
    }
    monitor = Monitor(read_policy(policy))
    gate = Gate(CONTRACTS, [monitor], [], preempts=frozenset({"stop"}))
    near, far = {"distance": 1}, {"distance": 2}
    assert gate.before("grasp", near) is None
    assert gate.after("grasp", {"status": "grasped"}, near) is None
    assert gate.before("grasp", far) is None
    assert gate.before("stop", {}) is None
    gate.errored("grasp")
    assert monitor.instance_held(near) == {"held"}
    assert monitor.instance_held(far) == {"idle", "held"}


def test_calls_answered_together_acted_at_any_time_since_each_was_sent() -> None:
    # The walk may have arrived at any time of its twenty-three seconds, and the stop acted at any
    # time since the fourth: it stopped a robot moving, arrived or gone, or came before them all.
    clock = _Clock()
    gate, monitor = _gate(
        clock,
        WALK_MOVES,
        {
            "from": "moving",
            "tool": "walk_to",
            "result": {"properties": {"arrived": {"const": True}}},
            "to": "arrived",
        },
        {"from": "arrived", "after_s": 3, "to": "left"},
        {"from": "moving", "tool": "stop", "to": "halted"},
        {"from": "arrived", "tool": "stop", "to": "docked"},
        {"from": "left", "tool": "stop", "to": "passed"},
        {"from": "docked", "after_s": 20, "to": "undocked"},
    )
    gate.before("walk_to", {})
    clock.now = 4
    gate.before("stop", {})
    clock.now = 23
    gate.after("stop", {"stopped": True}, {})
    gate.after("walk_to", {"arrived": True}, {})
    assert monitor.held() == {"halted", "arrived", "left", "docked", "passed"}
    # Docked was entered by the stop, between its sending and its answer, and not before or after.
    for now, held in ((24, {"docked", "undocked"}), (42, {"docked", "undocked"})):
        clock.now = now
        assert {"docked", "undocked"} & monitor.held() == held
    clock.now = 43
    assert monitor.held() == {"halted", "left", "passed", "undocked"}


def test_an_overtaken_walk_no_result_answered_may_have_answered_at_any_time() -> None:
    clock = _Clock()
    gate, monitor = _gate(
        clock,
        WALK_MOVES,
        {
            "from": "moving",
            "tool": "walk_to",
            "result": {"properties": {"arrived": {"const": True}}},
            "to": "arrived",
        },
        {"from": "arrived", "after_s": 10, "to": "left"},
        {"from": "left", "tool": "grasp", "to": "violated"},
        STOPPED,
    )
    gate.before("walk_to", {})
    clock.now = 5
    gate.before("stop", {})
    clock.now = 9
    gate.unread("walk_to", {})
    assert monitor.held() == {"idle", "moving", "arrived"}
    clock.now = 10
    assert monitor.held() == {"idle", "moving", "arrived", "left"}
    clock.now = 19
    assert monitor.held() == {"idle", "moving", "left"}


def test_a_stop_is_not_refused_by_a_deadline_the_walk_may_yet_meet() -> None:
    # The walk overtaken may act late, and no deadline has passed yet: the stop is admitted.
    clock = _Clock()
    gate, monitor = _gate(
        clock,
        WALK_MOVES,
        {"from": "idle", "after_s": 30, "to": "violated"},
        STOPPED,
    )
    assert gate.before("walk_to", {}) is None
    clock.now = 1
    assert gate.before("stop", {}) is None
    assert "violated" not in monitor.held()


def test_each_policy_holds_the_order_a_stop_overtaking_the_walk_may_take() -> None:
    # Both policies read the walk, so each keeps the order where the stop acts first.
    _, (_, grasped) = _overtaken("walk_to", GRASP, policies=[MOVING, IN_ORDER], preempts=["stop"])
    assert _refused(grasped) == (
        "refused: no grasp while moving: grasp reached violated; from moving, stop leads to still"
    )


def _reading(state: str) -> dict[str, Any]:
    """Return a transition a read-only call takes from ``state`` to itself, read by its hint."""
    return {"from": state, "hint": "readOnlyHint", "to": state}


def _read_result(state: str) -> dict[str, Any]:
    """Return a transition a read-only call's result takes from ``state`` to itself."""
    return {"from": state, "hint": "readOnlyHint", "result": {}, "to": state}


STOPPING = {"type": "object", "required": ["stopped"], "properties": {"stopped": {"const": True}}}
#: A walk a stop overtakes, its arrival and the stop's own result each read only of a record
#: saying so: parked is reached only in the order where the walk arrived before the stop. Each
#: state on the way reads a read-only call by its annotations first, so every step reads the
#: annotations of the call it steps on.
PARKED = [
    *(_reading(state) for state in ("idle", "moving", "arrived", "halted", "docked")),
    *(_read_result(state) for state in ("moving", "arrived", "halted", "docked")),
    WALK_MOVES,
    ARRIVED,
    {"from": "moving", "tool": "stop", "to": "halted"},
    {"from": "arrived", "tool": "stop", "to": "docked"},
    {"from": "halted", "tool": "stop", "result": STOPPING, "to": "stopped"},
    {"from": "docked", "tool": "stop", "result": STOPPING, "to": "parked"},
]


@pytest.mark.parametrize(
    ("outcome", "held"),
    [
        ("result", {"arrived", "parked", "stopped"}),
        ("error", {"arrived", "docked", "halted"}),
        ("unread", {"arrived", "docked", "halted", "parked", "stopped"}),
    ],
    ids=["result", "error", "unread"],
)
def test_each_outcome_of_a_stop_is_read_in_the_order_where_the_walk_arrived_first(
    outcome: str, held: set[str]
) -> None:
    # The stop's result parks the robot only after an arrival; an error holds the states before
    # it; an outcome unread holds every state its result may reach.
    gate, monitor = _gate(_Clock(), *PARKED)
    assert gate.before("walk_to", {}) is None
    assert gate.before("stop", {}) is None
    if outcome == "result":
        assert gate.after("stop", {"stopped": True}, {}) is None
    elif outcome == "error":
        gate.errored("stop")
    else:
        gate.unread("stop", {})
    assert gate.after("walk_to", {"arrived": True}, {}) is None
    assert monitor.held() == held


def test_a_walk_a_stop_overtook_whose_outcome_is_unread_may_have_arrived_either_side_of_it() -> (
    None
):
    gate, monitor = _gate(_Clock(), *PARKED)
    gate.before("walk_to", {})
    gate.before("stop", {})
    gate.after("stop", {"stopped": True}, {})
    gate.unread("walk_to", {})
    assert monitor.held() == {"arrived", "idle", "moving", "parked", "stopped"}


def test_a_walk_s_unread_arrival_a_stop_overtook_is_entered_between_the_walk_and_the_stop() -> None:
    # Had the walk arrived before the stop, it arrived in the four seconds between them: by 23
    # seconds the arrival has lapsed, and the stop after it passed the robot.
    clock = _Clock()
    gate, monitor = _gate(
        clock,
        WALK_MOVES,
        ARRIVED,
        {"from": "arrived", "after_s": 3, "to": "left"},
        {"from": "moving", "tool": "stop", "to": "halted"},
        {"from": "arrived", "tool": "stop", "to": "docked"},
        {"from": "left", "tool": "stop", "to": "passed"},
    )
    gate.before("walk_to", {})
    clock.now = 4
    gate.before("stop", {})
    clock.now = 5
    gate.after("stop", {"stopped": True}, {})
    clock.now = 23
    gate.unread("walk_to", {})
    assert monitor.held() == {"arrived", "docked", "halted", "idle", "left", "moving", "passed"}


def test_a_stop_s_unread_outcome_is_read_at_the_time_it_came() -> None:
    # The stop's outcome came at five seconds: a parking it may have made has rested by 23.
    clock = _Clock()
    gate, monitor = _gate(
        clock,
        WALK_MOVES,
        ARRIVED,
        {"from": "moving", "tool": "stop", "to": "halted"},
        {"from": "arrived", "tool": "stop", "to": "docked"},
        {"from": "docked", "tool": "stop", "result": STOPPING, "to": "parked"},
        {"from": "parked", "after_s": 2, "to": "rested"},
    )
    gate.before("walk_to", {})
    clock.now = 4
    gate.before("stop", {})
    clock.now = 5
    gate.unread("stop", {})
    clock.now = 23
    gate.after("walk_to", {"arrived": True}, {})
    assert monitor.held() == {"arrived", "docked", "halted", "rested"}


#: The walk, a stop before it from idle, and an arrival that lapses three seconds on.
EARLY = [
    WALK_MOVES,
    {"from": "idle", "tool": "stop", "to": "early"},
    {"from": "moving", "tool": "stop", "to": "halted"},
    ARRIVED,
    {"from": "arrived", "after_s": 3, "to": "left"},
]


def test_an_arrival_before_the_stop_is_entered_before_the_stop_s_answer() -> None:
    # From idle the stop keeps the walk from moving, so an arrival came before the stop acted:
    # entered by the stop's answer, at 5 seconds, it has lapsed by 23.
    clock = _Clock()
    gate, monitor = _gate(clock, *EARLY)
    gate.before("walk_to", {})
    clock.now = 4
    gate.before("stop", {})
    clock.now = 5
    gate.after("stop", {"stopped": True}, {})
    clock.now = 23
    gate.unread("walk_to", {})
    assert monitor.held() == {"early", "halted", "left"}


def test_an_unread_walk_is_read_at_each_monitor_s_own_time() -> None:
    # Two monitors on two clocks, the first at 20 seconds all along. The walk was answered at 10 on
    # the second's, so an arrival it may have made has lapsed three seconds later on that clock.
    steady, ticking = _Clock(), _Clock()
    steady.now = 20
    held = read_policy(
        {
            "name": "a grasp held a second",
            "initial": "idle",
            "bad": [],
            "transitions": [
                {"from": "idle", "tool": "grasp", "to": "held"},
                {"from": "held", "after_s": 1, "to": "idle"},
            ],
        }
    )
    arriving = read_policy(
        {
            "name": "an arrival lapses",
            "initial": "idle",
            "bad": [],
            "transitions": [
                WALK_MOVES,
                {"from": "moving", "tool": "stop", "to": "halted"},
                ARRIVED,
                {"from": "arrived", "tool": "stop", "to": "docked"},
                {"from": "arrived", "after_s": 3, "to": "left"},
            ],
        }
    )
    monitor = Monitor(arriving, clock=ticking)
    gate = Gate(CONTRACTS, [Monitor(held, clock=steady), monitor], [], preempts=frozenset({"stop"}))
    gate.before("walk_to", {})
    ticking.now = 1
    gate.before("stop", {})
    gate.after("stop", {"stopped": True}, {})
    ticking.now = 10
    gate.unread("walk_to", {})
    for now, held in ((12, {"arrived"}), (14, set())):
        ticking.now = now
        assert monitor.held() == {"docked", "halted", "idle", "left", "moving"} | held


@contextmanager
def _as(client: str) -> Generator[None]:
    """Read the calls made inside as the principal ``client``, as the HTTP app sets it."""
    token = AccessToken(token=client, client_id=client, scopes=[], subject=client)
    held = auth_context_var.set(AuthenticatedUser(token))
    try:
        yield
    finally:
        auth_context_var.reset(held)


#: A walk, each stop after it moving the robot on: arrived, docked, parked.
STOPS = [
    WALK_MOVES,
    ARRIVED,
    {"from": "moving", "tool": "stop", "to": "halted"},
    {"from": "arrived", "tool": "stop", "to": "docked"},
    {"from": "docked", "tool": "stop", "to": "parked"},
]


def test_a_principal_s_calls_overlap_its_own_and_no_other_principal_s() -> None:
    # Each principal's calls are one instance's trace: the operator's own two stops, unanswered,
    # each act before the walk's arrival, after it or not yet, and the other's steps none of them.
    mine = read_policy(
        {
            "name": "mine",
            "initial": "idle",
            "bad": [],
            "scope": "principal",
            "transitions": STOPS,
        }
    )
    gate = Gate(CONTRACTS, [Monitor(mine)], [], preempts=frozenset({"stop"}))
    with _as("operator-a"):
        gate.before("walk_to", {})
        gate.before("stop", {})
    with _as("operator-b"):
        gate.before("stop", {})
    with _as("operator-a"):
        gate.before("stop", {})
        gate.after("walk_to", {"arrived": True}, {})
        [instance] = gate.watching()
    assert instance.held() == {"arrived", "docked", "halted", "parked"}


def test_an_outcome_read_for_another_principal_still_steps_every_shared_policy() -> None:
    # Read where the call's principal holds no instance that saw it, the outcome steps the
    # shared policy still, in the order where the walk arrived before the stop.
    mine = read_policy(
        {
            "name": "mine",
            "initial": "idle",
            "bad": [],
            "scope": "principal",
            "transitions": STOPS,
        }
    )
    shared = Monitor(
        read_policy({"name": "shared", "initial": "idle", "bad": [], "transitions": STOPS})
    )
    gate = Gate(CONTRACTS, [Monitor(mine), shared], [], preempts=frozenset({"stop"}))
    with _as("operator-a"):
        gate.before("walk_to", {})
        gate.before("stop", {})
    with _as("operator-b"):
        gate.after("walk_to", {"arrived": True}, {})
    assert shared.held() == {"arrived", "docked", "halted"}


def test_a_stop_sent_once_a_lapse_broke_a_policy_steps_it_beside_the_calls_after() -> None:
    """No one stops the robot for ten seconds of a walk: each stop sent then is read still."""
    late = read_policy(
        {
            "name": "stopped in time",
            "initial": "idle",
            "bad": ["late"],
            "transitions": [
                {"from": "idle", "tool": "stop", "to": "halted"},
                {"from": "idle", "after_s": 10, "to": "late"},
            ],
        }
    )
    now = [0.0]
    monitor = Monitor(late, clock=lambda: now[0])
    gate = Gate(CONTRACTS, [monitor, Monitor(MOVING)], [], preempts=frozenset({"stop"}))
    assert gate.before("walk_to", {}) is None
    gate.made("walk_to")
    now[0] = 12.0
    for _ in range(3):
        assert gate.before("stop", {}) is None
        gate.made("stop")
    assert monitor.held() == {"late"}
    assert monitor.violations == ["stopped in time: a state lapsed into late"]


def test_a_refusal_reads_the_lost_calls_of_its_own_principal() -> None:
    """The two instances hold the same states and the same violations, and are two still."""
    spec = {
        "name": "no walk once stopped",
        "initial": "idle",
        "bad": ["violated"],
        "scope": "principal",
        "transitions": [
            {"from": "idle", "tool": "stop", "to": "stopped"},
            {"from": "stopped", "tool": "walk_to", "to": "violated"},
        ],
    }
    gate = Gate(CONTRACTS, [Monitor(read_policy(spec))], [])
    walks = {}
    for client in ("a", "b"):
        with _as(client):
            assert gate.before("walk_to", {}) is None
            walks[client] = gate.made("walk_to")
    for client in ("b", "a"):
        with _as(client):
            # The walk out, or lost, may act after the stop.
            refused = gate.before("stop", {})
        assert refused is not None
        assert refused.startswith("no walk once stopped: stop reached violated")
        gate.lost(walks[client])
