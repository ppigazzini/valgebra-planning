"""A call no answer came for may act at any later time, until a call its library says ends it.

A walk that timed out may walk yet: a run and a proxy hold each policy and each fresh reading to
it, and a stop the library says settles walks ends it once it is answered (Liu et al. 2026, §3.3:
a call that shows no effect may still be running, and commit).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from itertools import combinations_with_replacement
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import MCPError, types
from mcp.client.streamable_http import SessionNotFoundError

from valgebra_planning import _orders
from valgebra_planning.contracts import echoing, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Monitor, agreeing, read_policy
from valgebra_planning.proxy import (
    SEALED_SECONDS,
    Asking,
    Call,
    Gate,
    _Caller,
    _checked,
    _read,
)
from valgebra_planning.proxy import _gate as _gate_of
from valgebra_planning.proxy import _made as _made_by
from valgebra_planning.run import (
    ATTEMPTS,
    Refusal,
    Run,
    ToolError,
    UnansweredError,
    arun,
    blame,
    run,
)
from valgebra_planning.servers import Rounds


def _tool(name: str, given: Mapping[str, Any], returned: Mapping[str, Any], **hints: bool) -> Any:
    def record(properties: Mapping[str, Any]) -> dict[str, Any]:
        return {"type": "object", "properties": properties, "required": sorted(properties)}

    listed = {"name": name, "inputSchema": record(given), "outputSchema": record(returned)}
    return read_contract({**listed, "annotations": hints})


STRING, NUMBER, YES = {"type": "string"}, {"type": "number"}, {"type": "boolean"}
TOOLS = {
    contract.name: contract
    for contract in (
        _tool("walk_to", {"place": STRING}, {"arrived": YES}, idempotentHint=True),
        _tool("stop", {}, {"stopped": YES}),
        _tool("estimate_pose", {"object_id": STRING}, {"distance_m": NUMBER}, readOnlyHint=True),
        _tool("grasp", {"distance_m": NUMBER}, {"grasp_id": STRING}),
    )
}
ANSWERS: dict[str, Any] = {
    "walk_to": {"arrived": True},
    "stop": {"stopped": True},
    "estimate_pose": {"distance_m": 0.4},
    "grasp": {"grasp_id": "g_1"},
}
ENDS_WALKS = {"stop": ["walk_to"]}
TASK = read_task("pick", {"o": STRING, "d": NUMBER}, STRING)
GIVEN = {"o": "obj_1", "d": 0.4}
STILL = read_policy(
    {
        "name": "no grasp while moving",
        "initial": "still",
        "bad": ["violated"],
        "transitions": [
            {"from": "still", "tool": "walk_to", "to": "moving"},
            {"from": "moving", "tool": "stop", "to": "still"},
            {"from": "moving", "tool": "grasp", "to": "violated"},
        ],
    }
)
RULE = {
    "name": "measured",
    "sources": ["estimate_pose"],
    "sink": {"tool": "grasp", "argument": "distance_m"},
    "only": True,
}
MEASURED = read_flow({**RULE, "fresh": ["walk_to"]})
#: A walk that fails, then a stop and a grasp.
PICK = (
    "try:\n"
    "    c1 = walk_to(place=o)\n"
    "except ToolError:\n"
    "    c2 = stop()\n"
    "    c3 = grasp(distance_m=d)\n"
    "    return c3.grasp_id\n"
    "return o\n"
)
LATE = "a call to walk_to no answer came for may act yet"
AFTER = "past the run's end, a call no answer came for may reach"
TIMED_OUT, OVER = UnansweredError("timed out"), UnansweredError("refused", over=True)


def _ran(source: str, fails: Mapping[str, list[Any]], **rules: Any) -> tuple[Run, list[str]]:
    """Run ``source``, each tool answering what ``fails`` lists for it first; return its calls."""
    made: list[str] = []
    left = {tool: list(answers) for tool, answers in fails.items()}

    def tool(name: str) -> Callable[..., Any]:
        def call(**_: Any) -> Any:
            made.append(name)
            answer = left[name].pop(0) if left.get(name) else ANSWERS[name]
            if isinstance(answer, Exception):
                raise answer
            return answer

        return call

    tools = {name: tool(name) for name in TOOLS}
    task, contracts = rules.pop("task", TASK), rules.pop("contracts", TOOLS)
    program = read_program(source)
    return run(program, contracts, task, GIVEN, tools, pause=lambda _: 0, **rules), made


@pytest.mark.parametrize(
    ("walk", "settles", "ended"),
    [
        (ToolError("blocked"), {}, True),
        (OVER, {}, True),
        (TIMED_OUT, {}, False),
        (TIMED_OUT, {"stop": ["grasp"]}, False),
        (TIMED_OUT, {"grasp": ["walk_to"]}, False),
        (TIMED_OUT, ENDS_WALKS, True),
    ],
    ids=["error", "over", "lost", "ends-another", "ended-later", "ended"],
)
def test_a_run_holds_a_walk_that_timed_out_until_a_stop_that_ends_it_is_answered(
    walk: Exception, settles: Mapping[str, list[str]], *, ended: bool
) -> None:
    ran, made = _ran(PICK, {"walk_to": [walk]}, settles=settles, policies=[STILL])
    if ended:
        assert (ran.value, made) == ("g_1", ["walk_to", "stop", "grasp"])
        return
    assert made == ["walk_to", "stop"]
    assert ran.why == Refusal("policy", "grasp", lost="walk_to")
    assert ran.refused == "no grasp while moving: grasp reached violated"
    assert blame(ran, TOOLS, proven=True) == f"{LATE}, which its proof took as over: the server's"
    assert blame(ran, TOOLS, proven=False) == "a policy no link of the program proves broke"


@pytest.mark.parametrize("stop", [ToolError("jammed"), OVER, TIMED_OUT], ids=repr)
def test_a_stop_that_gave_no_result_ends_no_walk(stop: Exception) -> None:
    source = (
        "try:\n"
        "    c1 = walk_to(place=o)\n"
        "except ToolError:\n"
        "    try:\n"
        "        c2 = stop()\n"
        "    except ToolError:\n"
        "        c3 = grasp(distance_m=d)\n"
        "        return c3.grasp_id\n"
        "    return o\n"
        "return o\n"
    )
    fails = {"walk_to": [TIMED_OUT], "stop": [stop]}
    ran, made = _ran(source, fails, settles=ENDS_WALKS, policies=[STILL])
    assert made == ["walk_to", "stop"]
    assert ran.why == Refusal("policy", "grasp", lost="walk_to")


KEYED_WALK = {**TOOLS, "walk_to": replace(TOOLS["walk_to"], idempotency_key="place")}


@pytest.mark.parametrize(
    ("last", "tools", "how"),
    [
        (ToolError("blocked"), TOOLS, "lost"),
        (OVER, TOOLS, "lost"),
        (ANSWERS["walk_to"], TOOLS, "lost"),
        (OVER, KEYED_WALK, "lost"),
        (ANSWERS["walk_to"], KEYED_WALK, "over"),
    ],
    ids=["then-an-error", "then-refused", "then-answered", "keyed-refused", "keyed-answered"],
)
def test_an_attempt_that_timed_out_may_act_yet_unless_a_result_of_its_key_is_read(
    last: Any, tools: Mapping[str, Any], how: str
) -> None:
    """The last attempt's error says nothing of the one that timed out, and its result ends it
    where the tool takes a key: only then does the server tell one from the other's replay."""
    source = PICK.replace("walk_to(place=o)", "retry(walk_to(place=o))").replace(
        "return o\n", "c4 = stop()\nc5 = grasp(distance_m=d)\nreturn c5.grasp_id\n"
    )
    fails = {"walk_to": [TIMED_OUT, *[last] * ATTEMPTS]}
    ran, made = _ran(source, fails, policies=[STILL], contracts=tools)
    walks = ["walk_to"] * (2 if isinstance(last, dict) else ATTEMPTS)
    if how == "over":
        assert (ran.value, made) == ("g_1", [*walks, "stop", "grasp"])
    else:
        assert made == [*walks, "stop"]
        assert ran.why == Refusal("policy", "grasp", lost="walk_to")


#: A walk that fails, then a reading before and one after the stop, and a grasp at one.
READ = (
    "try:\n"
    "    c1 = walk_to(place=o)\n"
    "except ToolError:\n"
    "    c2 = estimate_pose(object_id=o)\n"
    "    c3 = stop()\n"
    "    c4 = estimate_pose(object_id=o)\n"
    "    c5 = grasp(distance_m={}.distance_m)\n"
    "    return c5.grasp_id\n"
    "return o\n"
)
FRESH = read_task("pick", {"o": STRING, "d": NUMBER}, STRING, fresh={"grasp": ["distance_m"]})


@pytest.mark.parametrize(
    ("read", "walk", "settles", "says"),
    [
        ("c4", TIMED_OUT, ENDS_WALKS, None),
        ("c2", TIMED_OUT, ENDS_WALKS, "before walk_to, which the rule names"),
        ("c4", TIMED_OUT, {}, f"and {LATE}"),
        ("c2", ToolError("blocked"), {}, None),
        ("c2", OVER, {}, None),
    ],
    ids=["after-the-stop", "before-the-stop", "never-ended", "an-error", "refused"],
)
def test_a_reading_taken_while_a_lost_walk_may_act_is_not_fresh(
    read: str, walk: Exception, settles: Mapping[str, list[str]], says: str | None
) -> None:
    # A rule that names another tool holds each reading, whatever the walk does.
    flows = [MEASURED, read_flow({**RULE, "name": "grasped", "fresh": ["grasp"]})]
    ran, made = _ran(READ.format(read), {"walk_to": [walk]}, settles=settles, flows=flows)
    if says is None:
        assert ran.value == "g_1"
    else:
        assert made[-1] == "estimate_pose"
        assert (ran.refused or "").startswith(f"flow measured: {read}.distance_m from")
        assert (ran.refused or "").endswith(says)


@pytest.mark.parametrize("settles", [{}, ENDS_WALKS], ids=["never-ended", "ended"])
def test_a_task_s_fresh_argument_reads_no_value_a_lost_call_may_have_outdated(
    settles: Mapping[str, list[str]],
) -> None:
    fails = {"walk_to": [TIMED_OUT]}
    ran, _ = _ran(READ.format("c4"), fails, settles=settles, task=FRESH)
    if settles:
        assert ran.value == "g_1"
    else:
        assert ran.refused == f"grasp.distance_m reads c4.distance_m, and {LATE}"
        assert ran.why == Refusal("task", "grasp", lost="walk_to")


def test_a_lost_call_that_reads_only_outdates_no_reading() -> None:
    source = (
        "try:\n"
        "    c1 = estimate_pose(object_id=o)\n"
        "except ToolError:\n"
        "    c2 = estimate_pose(object_id=o)\n"
        "    c3 = grasp(distance_m=c2.distance_m)\n"
        "    return c3.grasp_id\n"
        "return o\n"
    )
    ran, _ = _ran(source, {"estimate_pose": [TIMED_OUT]}, task=FRESH)
    assert ran.value == "g_1"


def test_a_check_a_lost_call_has_no_part_in_names_none() -> None:
    fails = {"walk_to": [TIMED_OUT], "stop": [{"stopped": "yes"}]}
    ran, _ = _ran(PICK, fails, policies=[STILL])
    assert ran.why == Refusal("result", "stop")


#: A policy that reads no walk, and holds what it held whatever a lost one does.
NO_GRASP = {
    "name": "never grasp",
    "initial": "start",
    "bad": ["violated"],
    "transitions": [{"from": "start", "tool": "grasp", "to": "violated"}],
}
PARKED = read_policy(
    {
        "name": "once stopped it stays",
        "initial": "free",
        "bad": ["violated"],
        "transitions": [
            {"from": "free", "tool": "stop", "to": "parked"},
            {"from": "parked", "tool": "walk_to", "to": "violated"},
        ],
    }
)


@pytest.mark.parametrize(
    ("rules", "made", "why", "refused"),
    [
        ({"settles": ENDS_WALKS}, ["walk_to", "stop"], None, None),
        (
            {},
            ["walk_to"],
            Refusal("policy", "stop", lost="walk_to"),
            "once stopped it stays: stop reached violated",
        ),
        (
            {"preempts": ["stop"]},
            ["walk_to", "stop"],
            Refusal("policy", lost="walk_to"),
            f"once stopped it stays: {AFTER} violated",
        ),
    ],
    ids=["ended", "refused", "preempting"],
)
def test_a_lost_call_that_may_break_a_policy_after_a_stop_never_holds_one_that_preempts(
    rules: dict[str, Any], made: list[str], why: Refusal | None, refused: str | None
) -> None:
    """The lost walk may set out once the robot is stopped. The stop is sent where it preempts, and
    the run then ends refused, as the walk may break the policy yet."""
    source = PICK.replace(
        "    c3 = grasp(distance_m=d)\n    return c3.grasp_id\n", "    return o\n"
    )
    policies = [read_policy(NO_GRASP), PARKED]
    ran, sent = _ran(source, {"walk_to": [TIMED_OUT]}, policies=policies, **rules)
    assert (sent, ran.why, ran.refused) == (made, why, refused)


@pytest.mark.parametrize(
    ("rules", "says"),
    [
        ({"settles": {"stop": ["fly_to"]}}, "settles: 'fly_to' is no tool listed"),
        ({"settles": {"halt": ["walk_to"]}}, "settles: 'halt' is no tool listed"),
        (
            {"settles": {"estimate_pose": ["walk_to"]}},
            "settles: estimate_pose only reads, by its annotations, so it ends no call",
        ),
        ({"preempts": ["halt"]}, "preempts: 'halt' is no tool listed"),
    ],
    ids=["ended", "ending", "read-only", "preempting"],
)
def test_a_run_refuses_a_claim_its_contracts_do_not_bear(rules: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(says)}$"):
        _ran(PICK, {}, **rules)
    if "settles" in rules:
        named = agreeing(rules["settles"])
        with pytest.raises(ValueError, match=f"^{re.escape(says)}$"):
            _gate(settles=named)


ANSWERED = "the run gets an answer to each call to walk_to"
READ_ONLY = "the read-only annotations of the calls before it"


def _assumed(source: str, **rules: Any) -> dict[str, list[tuple[str, ...]]]:
    """Return what each proven link of ``source`` on a rule rests on, by the rule."""
    task = rules.pop("task", TASK)
    found: dict[str, list[tuple[str, ...]]] = {}
    for link in critique(source, TOOLS, task, **rules).verification.links:
        for named in ("policy no grasp while moving", "flow measured", "grasp.distance_m is read"):
            if named in link.claim and link.verdict == "proven":
                found.setdefault(named, []).append(link.assumed)
    return found


def test_a_proof_past_a_walk_that_failed_rests_on_an_answer_having_come() -> None:
    """The walk of the program reads an error as a call that is over, so a policy the call moves
    and a rule it withdraws each name the answer; a run whose walk timed out is refused."""
    assert _assumed(PICK, policies=[STILL]) == {"policy no grasp while moving": [(ANSWERED,), ()]}
    named = ("flow measured: only walk_to change what estimate_pose read", ANSWERED)
    assert _assumed(READ.format("c4"), flows=[MEASURED]) == {"flow measured": [named]}
    whole = read_flow({**RULE, "fresh": True})
    assert _assumed(READ.format("c4"), flows=[whole]) == {"flow measured": [(READ_ONLY, ANSWERED)]}
    fresh = "grasp.distance_m is read"
    assert _assumed(READ.format("c4"), task=FRESH) == {fresh: [(READ_ONLY, ANSWERED)]}


def test_a_link_not_proven_past_a_walk_that_failed_rests_on_nothing() -> None:
    """The walk may have started, so the path past its error may owe a stop."""
    owing = replace(STILL, pending=frozenset({"moving"}))
    source = "try:\n    c1 = walk_to(place=o)\nexcept ToolError:\n    return o\nreturn o\n"
    links = critique(source, TOOLS, TASK, policies=[owing]).verification.links
    ends = [(link.verdict, link.assumed) for link in links if link.claim.startswith("policy ")]
    assert ends == [("undecided", ()), ("refuted", ())]


def test_a_proof_past_a_call_its_rule_does_not_read_names_no_answer() -> None:
    walked = PICK.replace("walk_to(place=o)", "estimate_pose(object_id=o)")
    assert _assumed(walked, policies=[STILL]) == {"policy no grasp while moving": [(), ()]}
    again = (
        "try:\n    c1 = estimate_pose(object_id=o)\nexcept ToolError:\n"
        "    c2 = estimate_pose(object_id=o)\n    c3 = grasp(distance_m=c2.distance_m)\n"
        "    return c3.grasp_id\nreturn o\n"
    )
    assert _assumed(again, task=FRESH) == {"grasp.distance_m is read": [(READ_ONLY,)]}


def test_an_answer_that_settles_a_walk_reads_the_state_its_wait_left() -> None:
    """A guard's minute ends while the stop that ends the walk is out: its answer finds it over."""
    guarded = read_policy(
        {
            "name": "a guard within a minute",
            "initial": "guarded",
            "bad": ["unguarded"],
            "transitions": [
                {"from": "guarded", "after_s": 60, "to": "unguarded"},
                {"from": "guarded", "tool": "walk_to", "to": "guarded"},
            ],
        }
    )
    now = 0.0

    def tool(name: str) -> Callable[..., Any]:
        def call(**_: Any) -> Any:
            nonlocal now
            if name == "walk_to":
                raise TIMED_OUT
            now += 70
            return ANSWERS[name]

        return call

    ran = run(
        read_program(PICK),
        TOOLS,
        TASK,
        GIVEN,
        {name: tool(name) for name in TOOLS},
        policies=[guarded],
        settles=ENDS_WALKS,
        clock=lambda: now,
    )
    assert ran.outcome == "refused"
    assert ran.why == Refusal("policy", "stop", lapsed=True)


#: A walk within a minute of the yes that allows it.
ALLOWED = read_policy(
    {
        "name": "a walk within a minute of a yes",
        "initial": "asked",
        "bad": ["violated"],
        "transitions": [
            {"from": "asked", "after_s": 60, "to": "lapsed"},
            {"from": "lapsed", "tool": "walk_to", "to": "violated"},
        ],
    }
)


@pytest.mark.parametrize("awaited", [False, True], ids=["called", "awaited"])
@pytest.mark.parametrize(
    ("seconds", "last", "outcome"),
    [
        (10, ANSWERS["walk_to"], "returned"),
        (10, ToolError("blocked"), "error"),
        (10, TIMED_OUT, "error"),
        (40, ANSWERS["walk_to"], "refused"),
    ],
    ids=["answered", "an-error", "lost", "lapsed"],
)
def test_each_round_of_a_call_is_made_where_each_policy_admits_it(
    seconds: float, last: Any, outcome: str, *, awaited: bool
) -> None:
    """A server that answers with its state alone is sent the call again: the yes the first round
    was sent under lapses while it works, and the next round is not sent."""
    now, sent = 0.0, 0

    def next_round() -> Any:
        nonlocal now, sent
        now, sent = now + seconds, sent + 1
        if sent < 3:
            return _orders.Unfinished(again)
        if isinstance(last, Exception):
            raise last
        return last

    async def later() -> Any:
        return next_round()

    def again() -> Any:
        return later() if awaited else next_round()

    program = read_program("c1 = walk_to(place=o)\nreturn o\n")
    tools = {"walk_to": lambda **_: again()}
    rules: Any = {"policies": [ALLOWED], "clock": lambda: now}
    if awaited:
        ran = asyncio.run(arun(program, TOOLS, TASK, GIVEN, tools, **rules))
    else:
        ran = run(program, TOOLS, TASK, GIVEN, tools, **rules)
    assert ran.outcome == outcome
    assert sent == (2 if outcome == "refused" else 3)
    if outcome == "refused":
        assert ran.why == Refusal("policy", "walk_to", lapsed=True)


def test_a_run_canceled_between_two_rounds_names_the_call_it_was_making() -> None:
    waiting = asyncio.Event()

    async def held() -> Any:
        waiting.set()
        await asyncio.sleep(60)

    async def canceled() -> BaseException:
        program = read_program("c1 = walk_to(place=o)\nreturn o\n")
        tools = {"walk_to": lambda **_: _orders.Unfinished(held)}
        ran = asyncio.ensure_future(arun(program, TOOLS, TASK, GIVEN, tools, policies=[STILL]))
        await waiting.wait()
        ran.cancel()
        with pytest.raises(asyncio.CancelledError) as raised:
            await ran
        return raised.value

    said = asyncio.run(canceled())
    stopped = "canceled at walk_to: no obligation left pending"
    ended = getattr(said, "run", None)
    assert stopped in (getattr(said, "__notes__", []) if ended is None else [ended.stopped])


def _gate(**rules: Any) -> Gate:
    return Gate(TOOLS, [Monitor(STILL)], [MEASURED], preempts=frozenset({"stop"}), **rules)


def _made(gate: Gate, tool: str, arguments: dict[str, Any]) -> Call:
    assert gate.before(tool, arguments) is None
    return gate.made(tool)


def _answered(gate: Gate, tool: str, arguments: dict[str, Any]) -> str | None:
    call = _made(gate, tool, arguments)
    return gate.after(tool, ANSWERS[tool], arguments, call)


SETTLES = {"stop": {"walk_to": frozenset[str]()}}
POSE, GRASP = {"object_id": "obj_1"}, {"distance_m": 0.4}


def test_a_gate_s_refusal_names_the_call_that_may_act_yet_and_what_ends_it() -> None:
    gate = _gate(settles=SETTLES)
    gate.lost(_made(gate, "walk_to", {"place": "a"}))
    _answered(gate, "estimate_pose", POSE)
    assert gate.before("grasp", GRASP) == (
        "flow measured: grasp.distance_m holds a value none of estimate_pose returned since"
        f" the last call to walk_to; {LATE}: stop ends it"
    )
    gate = _gate()
    gate.flows = []
    gate.lost(_made(gate, "walk_to", {"place": "a"}))
    _answered(gate, "stop", {})
    assert gate.before("grasp", GRASP) == (
        f"no grasp while moving: grasp reached violated; from moving, stop leads to still; {LATE}"
    )


def test_a_gate_admits_what_a_lost_walk_held_once_a_stop_that_ends_it_is_answered() -> None:
    gate = _gate(settles=SETTLES)
    gate.lost(_made(gate, "walk_to", {"place": "a"}))
    assert _answered(gate, "stop", {}) is None
    assert _answered(gate, "estimate_pose", POSE) is None
    assert _answered(gate, "grasp", GRASP) is None
    assert gate.monitors[0].race is None


@pytest.mark.parametrize("first", ["stop", "walk"])
def test_a_stop_ends_no_walk_still_out_when_it_was_sent(first: str) -> None:
    """Two requests may reach their server in either order, so a stop answered says nothing of a
    walk that was out beside it, whether the walk timed out before the answer or after it."""
    gate = _gate(settles=SETTLES)
    gate.flows = []
    walk, stop = _made(gate, "walk_to", {"place": "a"}), _made(gate, "stop", {})
    if first == "walk":
        gate.lost(walk)
    assert gate.after("stop", ANSWERS["stop"], {}, stop) is None
    if first == "stop":
        gate.lost(walk)
    assert LATE in (gate.before("grasp", GRASP) or "")
    # A stop sent since ends it.
    assert _answered(gate, "stop", {}) is None
    assert gate.before("grasp", GRASP) is None


def _proxied(
    gate: Gate, answers: list[Any], between: Callable[[], None] = lambda: None
) -> tuple[Any, list[str | None]]:
    """Ask the proxy for a walk its server answers with ``answers``, ``between`` run past each."""
    sent: list[str | None] = []
    left = iter(answers)

    async def call_tool(*_: Any, request_state: str | None, **__: Any) -> Any:
        sent.append(request_state)
        between()
        answer = next(left)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    client: Any = SimpleNamespace(
        session=SimpleNamespace(call_tool=call_tool),
        input_required_max_rounds=10,
        read_timeout_seconds=None,
        protocol_version="2026-07-28",
    )
    params = types.CallToolRequestParams(name="walk_to", arguments={"place": "a"})
    ended = asyncio.run(_checked(gate, partial(_made_by, client), params, _Caller(frozenset())))
    return ended.answer, sent


def _state(name: str) -> types.InputRequiredResult:
    return types.InputRequiredResult(request_state=name)


ARRIVED = types.CallToolResult(content=[], structured_content=ANSWERS["walk_to"])
STALE = MCPError(types.HEADER_MISMATCH, "stale")


def test_a_proxy_makes_each_round_of_a_call_its_server_works_on() -> None:
    gate = _gate()
    answer, sent = _proxied(gate, [_state("s1"), _state("s2"), ARRIVED])
    assert (answer.is_error, sent) == (False, [None, "s1", "s2"])
    assert gate.monitors[0].held() == {"moving"}
    assert not gate._asked


@pytest.mark.parametrize("settles", [{}, SETTLES], ids=["any-stop", "one-that-ends-it"])
@pytest.mark.parametrize("at_work", [True, False], ids=["as-it-is-out", "between-rounds"])
def test_a_proxy_sends_no_round_of_a_walk_past_a_stop(
    monkeypatch: pytest.MonkeyPatch, settles: dict[str, Any], *, at_work: bool
) -> None:
    """The server answers a walk with its state alone, and a stop is made before the next round:
    the walk is sent no more. It may act past the stop, but where the library says the stop ends a
    walk and it was sent once the walk's round was answered."""
    gate = _gate(settles=settles)

    def stopping() -> None:
        _answered(gate, "stop", {})

    async def pause(_: Any) -> None:
        if not at_work:
            stopping()

    monkeypatch.setattr(Rounds, "pause", pause)
    answers = [_state("s1"), ARRIVED]
    answer, sent = _proxied(gate, answers, stopping if at_work else lambda: None)
    assert sent == [None]
    assert answer.content[0].text == (
        "refused: walk_to was sent before stop, which was made while it waited: send it again if it"
        " is still wanted"
    )
    ended = bool(settles) and not at_work
    assert gate.monitors[0].held() == ({"still"} if ended else {"moving", "still"})
    _answered(gate, "estimate_pose", POSE)
    assert (gate.before("grasp", GRASP) is None) is ended


@pytest.mark.parametrize(
    ("while_out", "waiting"), [(40, 0), (0, 40)], ids=["at-work", "between-rounds"]
)
def test_a_proxy_sends_no_round_of_a_walk_whose_yes_lapsed(
    monkeypatch: pytest.MonkeyPatch, while_out: float, waiting: float
) -> None:
    """The yes stands a minute. A walk its server works on may act past it, whether a round of it
    is out or waits to be sent, and nothing is made till a stop ends it."""
    now = 0.0

    def passes(seconds: float) -> None:
        nonlocal now
        now += seconds

    async def pause(_: Any) -> None:
        passes(waiting)

    monkeypatch.setattr(Rounds, "pause", pause)
    rules: dict[str, Any] = {"preempts": frozenset({"stop"}), "settles": SETTLES}
    gate = Gate(TOOLS, [Monitor(ALLOWED, clock=lambda: now)], [], clock=lambda: now, **rules)
    answers = [_state("s1"), _state("s2"), ARRIVED]
    answer, sent = _proxied(gate, answers, lambda: passes(while_out))
    assert sent == [None, "s1"]
    assert "holds violated: no call is made after it" in answer.content[0].text
    assert gate.monitors[0].held() == {"lapsed", "violated"}
    assert gate.before("grasp", GRASP) is not None
    assert _answered(gate, "stop", {}) is None
    assert gate.before("grasp", GRASP) is None


@pytest.mark.parametrize("ends", ["never sent", "an error", "asked for more than an answer"])
def test_a_walk_that_ended_with_no_result_is_read_as_none(ends: str) -> None:
    """No walk to a place follows one that arrived nowhere, and one that returned nothing is none
    of those: it leaves the place's policy what it held, as a walk to another place is out."""
    nowhere = {"properties": {"arrived": {"const": False}}}
    step = {"from": "ready", "tool": "walk_to", "result": nowhere, "to": "stuck"}
    spec = {"name": "stuck", "per": "place", "initial": "ready", "bad": ["stuck"]}
    gate = Gate(TOOLS, [Monitor(read_policy(spec | {"transitions": [step]}))], [])

    def beside() -> None:
        _made(gate, "walk_to", {"place": "b"})

    if ends == "never sent":
        _proxied(gate, [SessionNotFoundError(types.INVALID_REQUEST, "x")], beside)
    elif ends == "an error":
        _proxied(gate, [types.CallToolResult(content=[], is_error=True)], beside)
    else:
        walk = _made(gate, "walk_to", {"place": "a"})
        beside()
        roots = types.ListRootsRequest(params=types.RequestParams())
        asked = types.InputRequiredResult(input_requests={"roots": roots})
        assert getattr(gate.forwarded(walk, asked, frozenset()), "is_error", False)
    assert gate.monitors[0].held() == {"ready"}
    assert gate.before("walk_to", {"place": "a"}) is None


def test_a_call_not_done_in_the_rounds_its_client_makes_may_act_yet() -> None:
    gate = _gate(settles=SETTLES)
    answer, sent = _proxied(gate, [_state("s")] * 20)
    assert len(sent) == 11
    assert answer.content[0].text == (
        "walk_to did not answer: it was not done in as many rounds as the client makes"
    )
    assert gate.monitors[0].held() == {"still", "moving"}
    assert LATE in (gate.before("grasp", GRASP) or "")
    _answered(gate, "stop", {})
    _answered(gate, "estimate_pose", POSE)
    assert gate.before("grasp", GRASP) is None


@pytest.mark.parametrize(
    ("last", "lost"),
    [(MCPError(-32603, "down"), False), (MCPError(types.REQUEST_TIMEOUT, "none"), True)],
    ids=["refused", "timed-out"],
)
def test_a_later_round_is_lost_where_no_answer_came_for_it(last: Exception, *, lost: bool) -> None:
    gate = _gate()
    answer, sent = _proxied(gate, [_state("s1"), last])
    assert (answer.is_error, sent) == (True, [None, "s1"])
    _answered(gate, "stop", {})
    gate.flows = []
    assert (LATE in (gate.before("grasp", GRASP) or "")) is lost


@pytest.mark.parametrize("settles", [{}, SETTLES], ids=["any-stop", "one-that-ends-it"])
@pytest.mark.parametrize("walks", [True, False], ids=["its-state-alone", "a-stale-header"])
def test_a_call_given_up_between_two_rounds_may_act_where_its_server_works(
    monkeypatch: pytest.MonkeyPatch, settles: dict[str, Any], *, walks: bool
) -> None:
    """No request of the walk is out as its caller leaves, and the robot walks on: a grasp waits
    for a stop that ends the walk, and for a distance read since. A server that refused the walk's
    headers started none."""

    async def canceled(_: Any) -> None:
        raise asyncio.CancelledError

    gate = _gate(settles=settles)
    monkeypatch.setattr(Rounds, "pause", canceled)
    with pytest.raises(asyncio.CancelledError):
        _proxied(gate, [_state("s1") if walks else STALE, ARRIVED])
    _answered(gate, "estimate_pose", POSE)
    assert (LATE in (gate.before("grasp", GRASP) or "")) is walks
    _answered(gate, "stop", {})
    _answered(gate, "estimate_pose", POSE)
    assert (gate.before("grasp", GRASP) is None) is (bool(settles) or not walks)


@pytest.mark.parametrize(
    ("since", "ends", "works"),
    [
        ([], "late", True),
        (["stop"], "late", False),
        (["again", "asks"], "late", False),
        (["stop", "again", "state"], "late", True),
        ([], "unsent", True),
        (["stop"], "unsent", False),
        (["again"], "error", False),
        (["again"], "result", False),
    ],
    ids=lambda case: " ".join(case) if isinstance(case, list) else str(case),
)
def test_a_walk_handed_over_acts_till_it_is_answered_or_settled(
    since: list[str], ends: str, *, works: bool
) -> None:
    """Its server answered a round with its state alone. It may walk until a round answers the
    call, a stop that ends walks is answered, or a later round waits for a person."""
    now = 0.0
    gate = _gate(settles=SETTLES, clock=lambda: now)
    gate.preempts, gate.monitors, given = frozenset(), [], {"place": "a"}
    walk = _made(gate, "walk_to", given)
    gate.forwarded(walk, _state("s1"), frozenset())
    for step in since:
        if step == "stop":
            _answered(gate, "stop", {})
        elif step == "again":
            assert gate.before("walk_to", given, resumed=walk) is None
            assert gate.made("walk_to") is walk
        elif step == "state":
            gate.forwarded(walk, _state("s2"), frozenset())
        else:
            gate.waits(walk)
    if ends == "late":
        now = SEALED_SECONDS
        assert gate.question(walk.number) is None
    elif ends == "unsent":

        async def unsent(*_: Any) -> Any:
            raise SessionNotFoundError(types.INVALID_REQUEST, "x")

        state = json.dumps({"call": walk.number, "state": "s1", "asked": {}})
        params = types.CallToolRequestParams(name="walk_to", arguments=given, request_state=state)
        ended = asyncio.run(_checked(gate, unsent, params, _Caller(frozenset())))
        assert ended.outcome == ("unanswered" if works else "unsent")
    elif ends == "error":
        gate.errored("walk_to", walk)
    else:
        gate.after("walk_to", ANSWERS["walk_to"], given, walk)
    _answered(gate, "estimate_pose", POSE)
    assert (gate.before("grasp", GRASP) is None) is not works


def test_a_reading_a_call_was_admitted_with_stands_for_its_next_round() -> None:
    """A grasp's own first round withdraws the reading it was sent with, as it may have acted; the
    next round sends the same distance, and a walk made since makes it stale."""
    grasped = read_flow({**RULE, "fresh": True})
    for walked in (False, True):
        gate = Gate(TOOLS, [], [grasped])
        _answered(gate, "estimate_pose", POSE)
        grasp = _made(gate, "grasp", GRASP)
        gate.waits(grasp)
        if walked:
            _answered(gate, "walk_to", {"place": "a"})
        refused = gate.before("grasp", GRASP, resumed=grasp)
        assert (refused is not None) is walked
        # Another grasp at the distance is refused: the first one may have moved the object.
        assert gate.before("grasp", GRASP) is not None


@pytest.mark.parametrize("left", [False, True], ids=["waiting", "given-up"])
def test_a_stop_sent_past_a_walk_handed_over_ends_it_as_it_is_answered(*, left: bool) -> None:
    """The server had the walk when the stop was sent, so the stop answered ends it, whether its
    caller gave it up as the stop was out or sends it again later."""
    gate = _gate(settles=SETTLES)
    gate.monitors = []
    walk = _made(gate, "walk_to", {"place": "a"})
    gate.waits(walk, handed=True)
    _answered(gate, "estimate_pose", POSE)
    assert gate.before("grasp", GRASP) is not None
    stop = _made(gate, "stop", {})
    if left:
        assert gate.before("walk_to", {"place": "a"}, resumed=walk) is not None
    assert gate.after("stop", ANSWERS["stop"], {}, stop) is None
    _answered(gate, "estimate_pose", POSE)
    assert gate.before("grasp", GRASP) is None


def test_a_stop_settles_each_walk_lost_beside_one_that_waits_for_its_next_round() -> None:
    """The one that waits stays out, as its next round may be sent, and acts no more until then."""
    gate = _gate(settles=SETTLES)
    gate.flows = []
    walks = [_made(gate, "walk_to", {"place": place}) for place in ("a", "b")]
    for walk in walks:
        gate.waits(walk, handed=True)
    stop = _made(gate, "stop", {})
    race = gate.monitors[0].race
    assert race is not None
    assert race.lost == {*walks}
    for waits in walks:
        over = replace(race, paused=frozenset({waits})).settled(stop)
        assert (over.calls, over.lost) == ((waits, stop), frozenset())


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "lost"])
@pytest.mark.parametrize("stopped", [True, False], ids=["past-a-stop", "past-none"])
def test_a_walk_sent_again_may_act_again(*, stopped: bool, answered: bool) -> None:
    """A stop ends what the server had of the walk, and a later round may start it anew. Two
    requests out at once may reach the server in either order, so a stop out beside that round ends
    nothing of it."""
    given = {"place": "a"}
    gate = _gate(settles=SETTLES)
    gate.preempts = frozenset()
    walk = _made(gate, "walk_to", given)
    gate.waits(walk, handed=True)
    if stopped:
        _answered(gate, "stop", {})
    assert gate.before("walk_to", given, resumed=walk) is None
    assert gate.made("walk_to") is walk
    assert gate._reading == [walk]
    if answered:
        gate.after("walk_to", ANSWERS["walk_to"], given, walk)
    else:
        stop = _made(gate, "stop", {})
        gate.lost(walk)
        gate.after("stop", ANSWERS["stop"], {}, stop)
    _answered(gate, "estimate_pose", POSE)
    # A walk that is over leaves the distance fresh, and the robot where it walked to.
    refused = "no grasp while moving" if answered else "flow measured"
    assert refused in (gate.before("grasp", GRASP) or "")


@pytest.mark.parametrize("again", [False, True], ids=["between-rounds", "in-a-later-round"])
def test_a_walk_handed_over_and_given_up_is_one_walk(*, again: bool) -> None:
    once = {"name": "one walk", "initial": "still", "bad": ["twice"]}
    steps = [
        {"from": "still", "tool": "walk_to", "to": "walked"},
        {"from": "walked", "tool": "walk_to", "to": "twice"},
        {"from": "still", "tool": "stop", "to": "still"},
    ]
    gate = Gate(TOOLS, [Monitor(read_policy(once | {"transitions": steps}))], [])
    given = {"place": "a"}
    walk = _made(gate, "walk_to", given)
    gate.waits(walk, handed=True)
    if again:
        assert gate.before("walk_to", given, resumed=walk) is None
        gate.made("walk_to")
        gate.lost(walk)
    else:
        gate.dropped(walk)
    _answered(gate, "stop", {})
    assert gate.monitors[0].held() == {"still", "walked"}


def _measured_beside(walk: tuple[int, int], rounds: int) -> bool:
    """Return whether a distance measured in ``rounds`` is fresh, a walk sent and answered at the
    moments ``walk`` names: each from 0, before the first round, to ``rounds``, past the last."""
    gate = _gate()
    gate.monitors, sent = [], None
    measure: Call | None = None
    for moment in range(rounds + 1):
        if moment == walk[0]:
            sent = _made(gate, "walk_to", {"place": "a"})
        if moment == walk[1]:
            gate.after("walk_to", ANSWERS["walk_to"], {"place": "a"}, sent)
        if moment == rounds:
            break
        assert gate.before("estimate_pose", POSE, resumed=measure) is None
        measure = gate.made("estimate_pose")
        if moment < rounds - 1:
            gate.waits(measure)
        else:
            gate.after("estimate_pose", ANSWERS["estimate_pose"], POSE, measure)
    return gate.before("grasp", GRASP) is None


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_a_reading_of_several_rounds_is_as_old_as_its_first(rounds: int) -> None:
    """A server may read the distance in any round of its call and return it in the last, so a walk
    answered before the first round alone leaves it fresh."""
    for walk in combinations_with_replacement(range(rounds + 1), 2):
        assert _measured_beside(walk, rounds) == (walk[1] == 0), walk


def test_a_question_whose_time_passes_as_its_answer_is_read_is_sent_no_more() -> None:
    """The answer comes a moment before the state it answers is read no more. By the time the gate
    checks the walk it was dropped, and no policy would hold what its next round does."""
    now = 0.0
    gate = _gate(clock=lambda: now)
    walk = _made(gate, "walk_to", {"place": "a"})
    gate.waits(walk)
    now = SEALED_SECONDS - 1
    assert gate.question(walk.number) is walk
    now = SEALED_SECONDS
    refused = gate.before("walk_to", {"place": "a"}, resumed=walk)
    assert refused == (
        "walk_to answers no request open for its caller: whom it asked answers once, in time"
    )
    assert gate.monitors[0].held() == {"still", "moving"}


def test_a_stop_made_before_a_walk_asks_ends_no_later_round_of_it() -> None:
    gate = _gate()
    _answered(gate, "stop", {})
    walk = _made(gate, "walk_to", {"place": "a"})
    gate.waits(walk)
    assert gate.before("walk_to", {"place": "a"}, resumed=walk) is None


def test_the_calls_a_gate_admits_are_placed_as_they_are_made() -> None:
    gate = _gate()
    made = [_made(gate, tool, {}) for tool in ("stop", "stop", "stop")]
    assert [call.place for call in made] == [1, 2, 3]
    # One the gate was not asked of is read by its name and its tool's annotations.
    other = gate.made("estimate_pose")
    assert (other.arguments, other.place) == ({}, 0)
    assert other.hints == TOOLS["estimate_pose"].hints
    assert gate.readers("stop") is gate.readers("stop")


def test_a_refusal_names_each_tool_that_ends_the_call_it_waits_on() -> None:
    gate = _gate(settles=agreeing({"stop": ["walk_to"], "grasp": ["walk_to"]}))
    gate.lost(_made(gate, "walk_to", {"place": "a"}))
    assert (gate.before("grasp", GRASP) or "").endswith(f"{LATE}: grasp or stop ends it")


#: A walk is read by its answer alone.
ARRIVES = read_policy(
    {
        "name": "a walk that arrives",
        "initial": "still",
        "bad": [],
        "transitions": [
            {"from": "still", "tool": "walk_to", "result": {"type": "object"}, "to": "there"},
            {"from": "still", "tool": "stop", "result": {"const": None}, "to": "shut"},
        ],
    }
)
ASKS = types.InputRequiredResult(
    request_state="s",
    input_requests={"roots": types.ListRootsRequest()},
)


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-stop"])
@pytest.mark.parametrize("how", ["errored", "a-question-refused", "a-time-past", "an-error-read"])
def test_a_call_that_ends_with_an_error_reached_no_result(how: str, *, beside: bool) -> None:
    """A walk its policy reads by its answer ends with none, a stop out beside it or not: the robot
    is not there, whatever kind of error it was."""
    now = 0.0
    gate = Gate(TOOLS, [Monitor(ARRIVES)], [], preempts=frozenset({"stop"}), clock=lambda: now)
    gate.forwards_elicitation = {"walk_to": Asking()}
    walk = _made(gate, "walk_to", {"place": "a"})
    stop = _made(gate, "stop", {}) if beside else None
    if how == "errored":
        gate.errored("walk_to", walk)
    elif how == "a-question-refused":
        refused: Any = gate.forwarded(walk, ASKS, frozenset({"form"}))
        assert refused.is_error
    elif how == "an-error-read":
        failed = types.CallToolResult(content=[], is_error=True)
        _read(gate, walk, failed, frozenset())
    else:
        gate.waits(walk)
        now = SEALED_SECONDS
        assert gate.question(walk.number) is None
    if stop is not None:
        gate.after("stop", ANSWERS["stop"], {}, stop)
    assert gate.monitors[0].held() == {"still"}


def test_a_reading_taken_while_a_walk_waits_for_a_person_is_fresh() -> None:
    """The walk may have acted as its first round was out, and no request of it is out now."""
    gate = _gate()
    gate.monitors = []
    gate.waits(_made(gate, "walk_to", {"place": "a"}))
    _answered(gate, "estimate_pose", POSE)
    assert gate.before("grasp", GRASP) is None


def test_a_reading_beside_a_call_that_only_reads_is_fresh() -> None:
    gate = _gate()
    first, second = (_made(gate, "estimate_pose", POSE) for _ in range(2))
    for call in (second, first):
        assert gate.after("estimate_pose", ANSWERS["estimate_pose"], POSE, call) is None
    assert first.fresh == second.fresh == {"measured"}
    assert gate.before("grasp", GRASP) is None


def test_a_call_is_held_by_the_fresh_rules_of_its_own_sink() -> None:
    """A later round of a grasp sends the values its first one was admitted with, for the rules
    that read when each was returned at a grasp and for no other."""
    fresh, sink = {**RULE, "fresh": True}, {"tool": "walk_to", "argument": "place"}
    rules = [
        read_flow({**fresh, "name": "fresh here"}),
        read_flow({**fresh, "name": "fresh elsewhere", "sink": sink}),
        read_flow({**RULE, "name": "at any time"}),
    ]
    gate = Gate(TOOLS, [], rules)
    _answered(gate, "estimate_pose", POSE)
    assert _made(gate, "grasp", GRASP).passed == {"fresh here"}


def test_a_result_is_refused_where_a_policy_that_does_not_read_its_call_lapsed() -> None:
    """The walk is to be stopped within a minute. A pose, which the policy does not read, is
    answered past it."""
    now = 0.0
    timed = read_policy(
        {
            "name": "a walk of a minute",
            "initial": "still",
            "bad": ["late"],
            "transitions": [
                {"from": "still", "tool": "walk_to", "to": "moving"},
                {"from": "moving", "after_s": 60, "to": "late"},
                {"from": "moving", "tool": "stop", "to": "still"},
            ],
        }
    )
    gate = Gate(TOOLS, [Monitor(timed, clock=lambda: now)], [])
    _answered(gate, "walk_to", {"place": "a"})
    pose = _made(gate, "estimate_pose", POSE)
    now = 60
    refused = gate.after("estimate_pose", ANSWERS["estimate_pose"], POSE, pose)
    assert refused == "a walk of a minute: a state lapsed into late"


@pytest.mark.parametrize("read", [True, False])
def test_an_outcome_of_a_call_not_admitted_is_read_by_its_arguments(*, read: bool) -> None:
    """A walk to `a` alone is read, by its answer, and by its annotation."""
    place = {"type": "object", "properties": {"place": {"const": "a"}}, "required": ["place"]}
    spec = {
        "name": "a walk to a",
        "initial": "still",
        "bad": [],
        "transitions": [
            {
                "from": "still",
                "hint": "idempotentHint",
                "arguments": place,
                "result": {"type": "object"},
                "to": "there",
            }
        ],
    }
    for to, held in (("a", {"there"}), ("b", {"still"})):
        gate = Gate(TOOLS, [Monitor(read_policy(spec))], [])
        if read:
            gate.after("walk_to", ANSWERS["walk_to"], {"place": to})
        else:
            gate.unread("walk_to", {"place": to})
        assert gate.monitors[0].held() == (held if read else held | {"still"})


def test_each_lost_call_withdraws_the_rules_that_name_it() -> None:
    """A rule names the walk and another the stop, and both timed out: neither rule takes a pose
    read since."""
    rules = [read_flow({**RULE, "name": tool, "fresh": [tool]}) for tool in ("walk_to", "stop")]
    gate = Gate(TOOLS, [], rules)
    for tool, arguments in (("walk_to", {"place": "a"}), ("stop", {})):
        gate.lost(_made(gate, tool, arguments))
    pose = _made(gate, "estimate_pose", POSE)
    assert pose.fresh == set()


def test_a_later_round_withdraws_what_its_first_one_did(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pose is read while the server works on a walk, and the walk's next round is sent after."""
    gate = _gate()
    gate.monitors = []

    async def pause(_: Any) -> None:
        _answered(gate, "estimate_pose", POSE)
        assert gate.before("grasp", GRASP) is None

    monkeypatch.setattr(Rounds, "pause", pause)
    _proxied(gate, [_state("s1"), ARRIVED])
    assert "since the last call to walk_to" in (gate.before("grasp", GRASP) or "")


def test_a_result_the_client_refuses_for_its_tool_is_an_answer() -> None:
    """The client says that the walk returned no structured content: the walk is over."""
    gate = _gate()
    gate.flows = []
    says = "Tool walk_to has an output schema but did not return structured content"
    _proxied(gate, [RuntimeError(says)])
    _answered(gate, "stop", {})
    assert gate.before("grasp", GRASP) is None


def test_a_proxy_s_rules_reach_its_gate() -> None:
    def clock() -> float:
        return 7.0

    gate = _gate_of(TOOLS, policies=[STILL], settles=ENDS_WALKS, clock=clock)
    assert (gate.settles, gate.clock) == (SETTLES, clock)
    assert _gate_of(TOOLS).settles == {}
    with pytest.raises(TypeError, match=r"^settles maps a tool's name to a list of tool names"):
        _gate_of(TOOLS, settles={"stop": "walk_to"})


#: A stop is read by its answer: it holds the robot, or it did not.
HOLDS = read_policy(
    {
        "name": "a stop that holds",
        "initial": "still",
        "bad": ["loose"],
        "transitions": [
            {"from": "still", "tool": "walk_to", "to": "moving"},
            {
                "from": "moving",
                "tool": "stop",
                "result": {"properties": {"stopped": {"const": False}}},
                "to": "loose",
            },
            {"from": "moving", "tool": "stop", "result": {"type": "object"}, "to": "still"},
            {"from": "still", "tool": "stop", "result": {"type": "object"}, "to": "held"},
        ],
    }
)


@pytest.mark.parametrize(
    ("stop", "why"),
    [
        ({"stopped": True}, None),
        ({"stopped": False}, Refusal("policy", "stop", lost="walk_to")),
        (ToolError("no motor"), Refusal("error", "stop", lost=None)),
    ],
    ids=["held", "loose", "an-error"],
)
def test_a_stop_past_a_lost_walk_is_read_by_its_own_answer(stop: Any, why: Refusal | None) -> None:
    """The walk may act yet as the stop is made. A stop that failed reached no result, so the policy
    does not break."""
    ran, _ = _ran(PICK, {"walk_to": [TIMED_OUT], "stop": [stop]}, policies=[HOLDS])
    assert ran.why == why


def test_no_call_after_a_stop_that_ends_a_lost_walk_is_read_beside_it() -> None:
    """The walk moves nothing once the stop is answered, however many calls follow."""
    source = PICK.replace("    return c3", "    c4 = grasp(distance_m=d)\n    return c4")
    ran, made = _ran(source, {"walk_to": [TIMED_OUT]}, policies=[STILL], settles=ENDS_WALKS)
    assert (ran.why, made) == (None, ["walk_to", "stop", "grasp", "grasp"])
    ran, made = _ran(source, {"walk_to": [TIMED_OUT]}, policies=[STILL])
    assert made == ["walk_to", "stop"]


def test_a_state_held_once_a_stop_ended_a_lost_walk_lapses_as_any_does() -> None:
    """A robot stopped for five seconds is cold, and a cold one grasps nothing."""
    cold = read_policy(
        {
            "name": "no cold grasp",
            "initial": "still",
            "bad": ["strained"],
            "transitions": [
                {"from": "still", "tool": "walk_to", "to": "moving"},
                {"from": "still", "tool": "stop", "to": "stopped"},
                {"from": "moving", "tool": "stop", "to": "stopped"},
                {"from": "stopped", "after_s": 5, "to": "cold"},
                {"from": "cold", "tool": "grasp", "to": "strained"},
            ],
        }
    )
    source = PICK.replace("    c3", "    c4 = estimate_pose(object_id=o)\n    c3")
    for seconds, why in ((4, None), (5, Refusal("policy", "grasp", lapsed=True))):
        now = [0]

        def looked(now: list[int] = now, seconds: int = seconds, **_: Any) -> Any:
            now[0] = seconds
            return ANSWERS["estimate_pose"]

        def walked(**_: Any) -> Any:
            raise TIMED_OUT

        tools = {name: (lambda name=name, **_: ANSWERS[name]) for name in ("stop", "grasp")}
        ran = run(
            read_program(source),
            TOOLS,
            TASK,
            GIVEN,
            tools | {"walk_to": walked, "estimate_pose": looked},
            policies=[cold],
            settles=ENDS_WALKS,
            clock=lambda now=now: float(now[0]),
        )
        assert ran.why == why


GRASPED = read_policy(
    {
        "name": "nothing is stopped with an object held",
        "initial": "empty",
        "bad": ["dropped"],
        "transitions": [
            {"from": "empty", "tool": "grasp", "result": {"type": "object"}, "to": "held"},
            {"from": "held", "tool": "stop", "to": "dropped"},
        ],
    }
)
NEVER = replace(GRASPED, transitions=(replace(GRASPED.transitions[0], target="dropped"),))


@pytest.mark.parametrize(
    ("grasp", "policy", "why", "calls"),
    [
        (ToolError("missed"), GRASPED, None, 3),
        (OVER, GRASPED, Refusal("policy", "stop", lost="walk_to"), 2),
        (ToolError("missed"), NEVER, None, 3),
        (OVER, NEVER, Refusal("policy", "grasp", lost="walk_to"), 2),
    ],
    ids=["an-error", "unread", "an-error-into-no-bad-state", "unread-into-a-bad-one"],
)
def test_a_grasp_that_fails_beside_a_lost_walk_is_over(
    grasp: Exception, policy: Any, why: Refusal | None, calls: int
) -> None:
    """The walk may act yet, and the grasp may not: one that answered with an error returned no
    grasp, and one whose outcome is not read may have, which refuses what follows or the grasp."""
    source = (
        "try:\n    c1 = walk_to(place=o)\nexcept ToolError:\n"
        "    try:\n        c2 = grasp(distance_m=d)\n    except ToolError:\n"
        "        c3 = stop()\n        stop(o)\n    return c2.grasp_id\nreturn o\n"
    )
    ran, made = _ran(source, {"walk_to": [TIMED_OUT], "grasp": [grasp]}, policies=[policy])
    assert (ran.why, len(made)) == (why, calls)


def test_a_stop_that_settles_a_walk_into_a_lapsed_state_is_the_one_refused() -> None:
    ran, _ = _ran(
        PICK,
        {"walk_to": [TIMED_OUT], "stop": [{"stopped": False}]},
        policies=[HOLDS],
        settles=ENDS_WALKS,
    )
    assert ran.why is not None
    assert (ran.why.check, ran.why.tool) == ("policy", "stop")


@pytest.mark.parametrize(
    ("fresh", "refused"), [(["walk_to"], True), (["grasp"], False)], ids=["named", "not-named"]
)
def test_a_settled_walk_outdates_the_readings_of_the_rules_that_name_it(
    fresh: list[str], *, refused: bool
) -> None:
    """The pose is read before the walk timed out, and the stop that ends the walk is answered."""
    source = (
        "c0 = estimate_pose(object_id=o)\n"
        "try:\n"
        "    c1 = walk_to(place=o)\n"
        "except ToolError:\n"
        "    c2 = stop()\n"
        "    c3 = grasp(distance_m=c0.distance_m)\n"
        "    return c3.grasp_id\n"
        "return o\n"
    )
    ran, _ = _ran(
        source,
        {"walk_to": [TIMED_OUT]},
        flows=[read_flow({**RULE, "fresh": fresh})],
        settles=ENDS_WALKS,
    )
    assert (ran.why == Refusal("flow", "grasp")) is refused


@pytest.mark.parametrize("last", [ToolError("blocked"), OVER, TIMED_OUT], ids=str)
def test_a_call_made_past_one_that_failed_in_a_later_round_is_read_apart(last: Exception) -> None:
    """The walk goes on in rounds and fails in its second. The stop made next is its own call."""

    def fails() -> Any:
        raise last

    ran, made = _ran(PICK, {"walk_to": [_orders.Unfinished(fails)]}, policies=[STILL])
    assert made == ["walk_to", "stop", *([] if last is TIMED_OUT else ["grasp"])]
    assert (ran.outcome == "returned") is (last is not TIMED_OUT)


def test_a_round_is_made_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The server's own client waits between two rounds: the run adds nothing to it."""
    slept: list[float] = []
    monkeypatch.setattr("valgebra_planning.run.time", SimpleNamespace(sleep=slept.append))
    going = _orders.Unfinished(lambda: ANSWERS["walk_to"])
    ran, _ = _ran("c1 = walk_to(place=o)\nreturn o\n", {"walk_to": [going]})
    assert (ran.outcome, slept) == ("returned", [0])


@pytest.mark.parametrize("over", [False, True])
@pytest.mark.parametrize("hint", ["idempotentHint", "destructiveHint"])
def test_a_call_that_may_have_answered_is_read_by_its_annotations(hint: str, *, over: bool) -> None:
    """The policy reads the answer of a walk by the hint its server gives, and no answer came."""
    spec = {
        "name": "a walk owes a report",
        "initial": "idle",
        "bad": ["owed"],
        "transitions": [{"from": "idle", "hint": hint, "result": {"type": "object"}, "to": "owed"}],
    }
    walked = "try:\n    c1 = walk_to(place=o)\nexcept ToolError:\n    return o\nreturn o\n"
    end = OVER if over else TIMED_OUT
    ran, _ = _ran(walked, {"walk_to": [end]}, policies=[read_policy(spec)])
    read = hint in TOOLS["walk_to"].hints
    assert ran.why == (Refusal("policy", "walk_to") if read else None)


def test_an_unanswered_error_says_what_it_is_given() -> None:
    assert [str(UnansweredError()), str(UnansweredError("none came"))] == ["", "none came"]


def _stuck(**rest: Any) -> Any:
    """Return the rule that nothing follows a walk that arrived nowhere, which its answer says."""
    nowhere = {"properties": {"arrived": {"const": False}}, "required": ["arrived"]}
    step = {"from": "ready", "tool": "walk_to", "result": nowhere, "to": "stuck"}
    spec = {"name": "stuck", "initial": "ready", "bad": ["stuck"], "transitions": [step]}
    return read_policy(spec | rest)


ALWAYS = {**TOOLS, "walk_to": _tool("walk_to", {"place": STRING}, {"arrived": {"const": True}})}


@pytest.mark.parametrize("ends", [{}, ENDS_WALKS], ids=["alone", "beside-others"])
def test_a_walk_no_result_is_read_of_may_have_answered_as_its_contract_says(
    ends: dict[str, list[str]],
) -> None:
    """A walk over with no result may have arrived nowhere, unless no walk of its tool does."""
    for contracts, stands in ((ALWAYS, True), (TOOLS, False)):
        ended, _ = _ran(
            PICK, {"walk_to": [OVER]}, policies=[_stuck()], settles=ends, contracts=contracts
        )
        assert (ended.refused is None) is stands


#: The same walk tried again on the one key each attempt carries.
RETRIED = PICK.replace("walk_to(place=o)", "retry(walk_to(place=o))")


@pytest.mark.parametrize(
    ("error", "returned", "stands"),
    [(ToolError("blocked"), YES, True), (OVER, YES, False), (OVER, {"const": True}, True)],
    ids=["an-error", "no-result", "no-result-of-one-that-always-arrives"],
)
def test_attempts_on_one_key_ended_as_the_last_of_them_did(
    error: Exception, returned: Any, *, stands: bool
) -> None:
    """A walk that answered an error arrived nowhere a rule reads, and one over with no result may
    have arrived anywhere its contract lists."""
    walk = replace(
        _tool("walk_to", {"place": STRING}, {"arrived": returned}), idempotency_key="place"
    )
    nowhere = {"properties": {"arrived": {"const": False}}, "required": ["arrived"]}
    steps = [
        {"from": "ready", "tool": "walk_to", "to": "walking"},
        {"from": "walking", "tool": "walk_to", "result": nowhere, "to": "stuck"},
    ]
    rule = {"name": "stuck", "initial": "ready", "bad": ["stuck"], "transitions": steps}
    fails = {"walk_to": [error] * ATTEMPTS}
    rules: dict[str, Any] = {
        "policies": [read_policy(rule)],
        "contracts": {**TOOLS, "walk_to": walk},
    }
    ended, made = _ran(RETRIED, fails, **rules)
    assert made[:ATTEMPTS] == ["walk_to"] * ATTEMPTS
    assert (ended.refused is None) is stands


def test_a_walk_a_stop_ended_moves_no_rule_past_a_later_call() -> None:
    """A lost walk may move the robot again past the pose that found it still, till a stop ends
    it, whatever the rule reads of a stop."""
    steps = [
        {"from": "still", "tool": "walk_to", "to": "moving"},
        {"from": "moving", "tool": "estimate_pose", "to": "still"},
        {"from": "moving", "tool": "grasp", "to": "dropped"},
    ]
    rule = {"name": "still", "initial": "still", "bad": ["dropped"], "transitions": steps}
    source = PICK.replace(
        "    c3 = grasp(distance_m=d)\n",
        "    c4 = estimate_pose(object_id=o)\n    c3 = grasp(distance_m=c4.distance_m)\n",
    )
    for ends, stands in ((ENDS_WALKS, True), ({"stop": ["grasp"]}, False)):
        fails = {"walk_to": [TIMED_OUT]}
        ended, _ = _ran(source, fails, policies=[read_policy(rule)], settles=ends)
        assert (ended.refused is None) is stands


def test_a_keyed_call_beside_a_lost_one_answers_its_error_as_any_other_does() -> None:
    """A grasp that answered an error returned no grasp, so none slipped."""
    slipped = {"properties": {"grasp_id": {"const": "slipped"}}, "required": ["grasp_id"]}
    steps = [
        {"from": "open", "tool": "grasp", "to": "closed"},
        {"from": "closed", "tool": "grasp", "result": slipped, "to": "dropped"},
    ]
    rule = {"name": "grip", "initial": "open", "bad": ["dropped"], "transitions": steps}
    grasp = replace(TOOLS["grasp"], idempotency_key="distance_m")
    fails = {"walk_to": [TIMED_OUT], "grasp": [ToolError("blocked")]}
    rules: dict[str, Any] = {
        "policies": [read_policy(rule)],
        "contracts": {**TOOLS, "grasp": grasp},
    }
    ended, made = _ran(PICK, fails, settles={}, **rules)
    assert made == ["walk_to", "stop", "grasp"]
    assert ended.outcome == "error"


@pytest.mark.parametrize("settles", [ENDS_WALKS, {}], ids=["ended", "lost"])
def test_a_rule_an_ended_walk_may_have_broken_is_logged_as_the_walk_ends(
    settles: dict[str, list[str]], caplog: pytest.LogCaptureFixture
) -> None:
    """A lost walk may have moved the robot past the pose that found it still, and no answer shows
    that the grasp after it was made as it moved."""
    steps = [
        {"from": "still", "tool": "walk_to", "to": "moving"},
        {"from": "moving", "tool": "estimate_pose", "to": "still"},
        {"from": "moving", "tool": "grasp", "to": "dropped"},
    ]
    rule = {"name": "still", "initial": "still", "bad": ["dropped"], "transitions": steps}
    source = PICK.replace(
        "    c2 = stop()\n    c3 = grasp(distance_m=d)\n",
        "    c4 = estimate_pose(object_id=o)\n    c3 = grasp(distance_m=d)\n    c2 = stop()\n",
    )
    fails = {"walk_to": [TIMED_OUT]}
    with caplog.at_level("WARNING"):
        _ran(source, fails, policies=[read_policy(rule)], settles=settles, enforce=False)
    said = [
        each.getMessage() for each in caplog.records if "no answer rules out" in each.getMessage()
    ]
    assert [one.partition(" may")[0] for one in said] == (["still"] if settles else [])


def test_an_input_is_older_than_the_first_call_a_run_makes() -> None:
    """The distance a task starts with was measured before the walk, the first call there is."""
    flow = read_flow({**RULE, "sources": ["d"], "fresh": ["walk_to"]})
    said = "flow measured: d from d was returned before walk_to, which the rule names"
    moved = "c1 = walk_to(place=o)\nc2 = grasp(distance_m=d)\nreturn c2.grasp_id\n"
    still = "c2 = grasp(distance_m=d)\nreturn c2.grasp_id\n"
    assert _ran(moved, {}, flows=[flow])[0].refused == said
    assert _ran(still, {}, flows=[flow])[0].ok


def test_a_run_that_is_ok_names_no_obligation() -> None:
    """A rule may come to hold one as the run ends, which is past the run's last reading of it."""
    source = "c1 = walk_to(place=o)\nreturn o\n"
    steps = [
        {"from": "still", "tool": "walk_to", "to": "moving"},
        {"from": "tired", "tool": "stop", "to": "still"},
    ]
    found = set()
    for seconds in range(1, 20):
        ticks = itertools.count()
        late = {"from": "moving", "after_s": seconds, "to": "tired"}
        spec = {"name": "rest", "initial": "still", "bad": [], "pending": ["tired"]}
        rule = read_policy(spec | {"transitions": [*steps, late]})
        ended, _ = _ran(source, {}, policies=[rule], clock=lambda ticks=ticks: float(next(ticks)))
        found.add(ended.ok)
        assert not (ended.ok and ended.pending)
    assert found == {True, False}


@pytest.mark.parametrize("echoes", [{}, {"went": "place"}], ids=["outside", "about-another"])
def test_a_walk_whose_result_is_refused_is_read_by_the_place_it_was_to(
    echoes: dict[str, str],
) -> None:
    """The rule has an instance a place, and the one the walk was to may be stuck."""
    walk = _tool("walk_to", {"place": STRING}, {"arrived": YES, "went": STRING})
    contracts = {
        **TOOLS,
        "walk_to": replace(walk, echoes=echoing(walk, echoes)) if echoes else walk,
    }
    answer = {"arrived": True, "went": "elsewhere"} if echoes else {"arrived": "late"}
    owing = _stuck(per="place", pending=["stuck"], bad=[])
    ended, made = _ran(PICK, {"walk_to": [answer]}, policies=[owing], contracts=contracts)
    assert made == ["walk_to"]
    assert ended.refused is not None
    assert [*ended.pending] == ['stuck for place "obj_1" may hold stuck']


#: A robot of two arms: each call takes the arm, and `measure` returns a distance.
ARM = {"enum": ["left", "right"]}
FIELDS = {"type": "object", "properties": {"arm": ARM, "distance": NUMBER}}
ARMS = {
    name: read_contract(
        {
            "name": name,
            "inputSchema": FIELDS,
            "outputSchema": FIELDS,
            "annotations": {"readOnlyHint": name == "measure"},
        }
    )
    for name in ("move_arm", "stop_arm", "measure", "grasp")
}
BESIDE = read_policy(
    {
        "name": "no grasp beside a motion",
        "initial": "still",
        "bad": ["crashed"],
        "transitions": [
            {"from": "still", "tool": "move_arm", "to": "moving"},
            {"from": "moving", "tool": "stop_arm", "to": "still"},
            {"from": "moving", "tool": "grasp", "to": "crashed"},
        ],
    }
)
MEASURED_SINCE = read_flow(
    {
        "name": "a distance measured since the last motion",
        "sources": ["measure"],
        "sink": {"tool": "grasp", "argument": "distance"},
        "only": True,
        "fresh": ["move_arm"],
    }
)
BY_ARM = {"stop_arm": {"move_arm": ["arm"]}}
LEFT, RIGHT, EITHER = {"arm": "left"}, {"arm": "right"}, {}


@pytest.mark.parametrize(
    ("lost", "stops", "ended"),
    [
        ([LEFT], [LEFT], True),
        ([LEFT], [RIGHT], False),
        ([LEFT], [EITHER], True),
        ([LEFT, RIGHT], [LEFT], False),
        ([LEFT, RIGHT], [RIGHT], False),
        ([LEFT, RIGHT], [RIGHT, LEFT], True),
        ([LEFT, RIGHT], [EITHER], True),
        ([EITHER], [LEFT, RIGHT], False),
        ([EITHER], [EITHER], True),
        ([LEFT, LEFT], [LEFT], True),
        ([LEFT, RIGHT], [], False),
        ([LEFT, RIGHT, LEFT], [LEFT], False),
    ],
)
@pytest.mark.parametrize("rules", [{"flows": [MEASURED_SINCE]}, {"policies": [BESIDE]}])
def test_a_stop_of_one_arm_ends_the_lost_motion_of_that_arm_alone(
    lost: list[dict[str, str]], stops: list[dict[str, str]], rules: dict[str, Any], *, ended: bool
) -> None:
    """A grasp waits for each arm's motion to be over, under a fresh rule and under a policy."""
    gate = _gate_of(ARMS, settles=BY_ARM, **rules)
    for given in lost:
        assert gate.before("move_arm", given) is None
        gate.lost(gate.made("move_arm"))
    for tool, given in [*(("stop_arm", given) for given in stops), ("measure", {})]:
        assert gate.before(tool, given) is None
        assert gate.after(tool, {"distance": 0.3}, given, gate.made(tool)) is None
    refused = gate.before("grasp", {"distance": 0.3})
    assert (refused is None) is ended
    if refused is not None:
        # Two motions still lost are said once, and no arm is named.
        end = "no answer came for may act yet: stop_arm with the same arm ends it"
        assert refused.count(f"a call to move_arm {end}") == refused.count("may act yet") == 1


def test_a_refusal_names_each_argument_a_stop_shares_with_the_motion_it_ends() -> None:
    gate = _gate_of(
        ARMS, settles={"stop_arm": {"move_arm": ["distance", "arm"]}}, policies=[BESIDE]
    )
    assert gate.before("move_arm", LEFT) is None
    gate.lost(gate.made("move_arm"))
    refused = gate.before("grasp", {"distance": 0.3})
    assert refused is not None
    assert refused.endswith("may act yet: stop_arm with the same arm and distance ends it")


@pytest.mark.parametrize(
    ("claim", "says"),
    [
        ({"stop_arm": {"move_arm": ["hand"]}}, "settles: stop_arm takes no argument 'hand'"),
        ({"stop_arm": {"walk": ["arm"]}}, "settles: 'walk' is no tool listed"),
        ({"stop_arm": {"home": ["arm"]}}, "settles: home takes no argument 'arm'"),
    ],
)
def test_a_claim_agreeing_on_an_argument_either_tool_does_not_take_is_refused(
    claim: dict[str, Any], says: str
) -> None:
    """Left out of every call, a name misspelled would have each stop end every motion."""
    tools = {**ARMS, "home": read_contract({"name": "home", "inputSchema": {"type": "object"}})}
    with pytest.raises(ValueError, match=f"^{re.escape(says)}$"):
        _gate_of(tools, settles=claim)


@pytest.mark.parametrize("both", [False, True], ids=["one-lost", "both-lost"])
@pytest.mark.parametrize("stopped", ["left", "right"])
def test_a_run_s_stop_of_one_arm_ends_the_lost_motion_of_that_arm_alone(
    stopped: str, *, both: bool
) -> None:
    ended, tried = stopped == "left" and not both, "try:\n    c1 = move_arm(arm=moved)\n"
    last = "c2 = stop_arm(arm=stopped)\n    c3 = grasp(arm=moved)\n    return moved\nreturn moved\n"
    if both:
        last = f"pass\ntry:\n    c0 = move_arm(arm=stopped)\nexcept ToolError:\n    {last}"
        last = last.replace("stop_arm(arm=stopped)", "stop_arm(arm='right')")
    program = read_program(f"{tried}except ToolError:\n    {last}")

    def moving(**_: Any) -> Any:
        raise TIMED_OUT

    ran = run(
        program,
        ARMS,
        read_task("pick", {"moved": ARM, "stopped": ARM}, ARM),
        {"moved": "left", "stopped": stopped},
        {"move_arm": moving, "stop_arm": dict, "grasp": dict},
        policies=[BESIDE],
        settles=BY_ARM,
    )
    assert (ran.refused is None) is ended
    assert ended or (ran.why is not None and ran.why.lost == "move_arm")
