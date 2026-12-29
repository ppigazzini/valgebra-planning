"""A call no answer came for may act at any later time, until a call its library says ends it.

A walk that timed out may walk yet: a run and a proxy hold each policy and each fresh reading to
it, and a stop the library says settles walks ends it once it is answered (Liu et al. 2026, §3.3:
a call that shows no effect may still be running, and commit).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import MCPError, types

from valgebra_planning import _orders
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Monitor, read_policy
from valgebra_planning.proxy import Call, Gate, _checked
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
    task = rules.pop("task", TASK)
    program = read_program(source)
    return run(program, TOOLS, task, GIVEN, tools, pause=lambda _: 0, **rules), made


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


@pytest.mark.parametrize(
    ("last", "how"),
    [(ToolError("blocked"), "lost"), (OVER, "lost"), (ANSWERS["walk_to"], "over")],
    ids=["then-an-error", "then-refused", "then-answered"],
)
def test_an_attempt_that_timed_out_may_act_yet_unless_a_retry_of_it_is_answered(
    last: Any, how: str
) -> None:
    """The last attempt's error says nothing of the one that timed out, and its result ends it: a
    retried tool is idempotent, so a replay adds no effect."""
    source = PICK.replace("walk_to(place=o)", "retry(walk_to(place=o))").replace(
        "return o\n", "c4 = stop()\nc5 = grasp(distance_m=d)\nreturn c5.grasp_id\n"
    )
    ran, made = _ran(source, {"walk_to": [TIMED_OUT, *[last] * ATTEMPTS]}, policies=[STILL])
    if how == "over":
        assert (ran.value, made) == ("g_1", ["walk_to", "walk_to", "stop", "grasp"])
    else:
        assert made == [*["walk_to"] * ATTEMPTS, "stop"]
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
        named = {tool: frozenset(ended) for tool, ended in rules["settles"].items()}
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


SETTLES = {"stop": frozenset({"walk_to"})}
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
        session=SimpleNamespace(call_tool=call_tool), input_required_max_rounds=10
    )
    params = types.CallToolRequestParams(name="walk_to", arguments={"place": "a"})
    return asyncio.run(_checked(gate, client, params, frozenset())), sent


def _state(name: str) -> types.InputRequiredResult:
    return types.InputRequiredResult(request_state=name)


ARRIVED = types.CallToolResult(content=[], structured_content=ANSWERS["walk_to"])


def test_a_proxy_makes_each_round_of_a_call_its_server_works_on() -> None:
    gate = _gate()
    answer, sent = _proxied(gate, [_state("s1"), _state("s2"), ARRIVED])
    assert (answer.is_error, sent) == (False, [None, "s1", "s2"])
    assert gate.monitors[0].held() == {"moving"}
    assert not gate._asked


@pytest.mark.parametrize(
    ("at_work", "held"), [(True, {"moving", "still"}), (False, {"still"})], ids=["yes", "no"]
)
def test_a_proxy_sends_no_round_of_a_walk_past_a_stop(
    monkeypatch: pytest.MonkeyPatch, held: set[str], *, at_work: bool
) -> None:
    """The server answers a walk with its state alone, and a stop is made before the next round:
    the walk is sent no more. It may have acted past a stop made as the server worked on it, and
    not past one made once its round was answered."""
    gate = _gate()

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
    assert gate.monitors[0].held() == held


@pytest.mark.parametrize(
    ("while_out", "waiting", "says"),
    [
        (40, 0, "holds violated: no call is made after it"),
        (0, 40, "walk_to reached violated"),
    ],
    ids=["at-work", "between-rounds"],
)
def test_a_proxy_sends_no_round_of_a_walk_whose_yes_lapsed(
    monkeypatch: pytest.MonkeyPatch, while_out: float, waiting: float, says: str
) -> None:
    """The yes stands a minute. A walk out as it lapses may have acted past it, and one waiting to
    be sent again did not."""
    now = 0.0

    def passes(seconds: float) -> None:
        nonlocal now
        now += seconds

    async def pause(_: Any) -> None:
        passes(waiting)

    monkeypatch.setattr(Rounds, "pause", pause)
    gate = Gate(TOOLS, [Monitor(ALLOWED, clock=lambda: now)], [], clock=lambda: now)
    answers = [_state("s1"), _state("s2"), ARRIVED]
    answer, sent = _proxied(gate, answers, lambda: passes(while_out))
    assert sent == [None, "s1"]
    assert says in answer.content[0].text
    assert gate.monitors[0].held() == {"lapsed"}


def test_a_call_not_done_in_the_rounds_its_client_makes_is_over() -> None:
    gate = _gate()
    answer, sent = _proxied(gate, [_state("s")] * 20)
    assert len(sent) == 11
    assert answer.content[0].text == (
        "walk_to did not answer: it was not done in as many rounds as the client makes"
    )
    assert gate.monitors[0].held() == {"still", "moving"}
    assert not gate._lost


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


def test_a_call_canceled_between_two_rounds_is_over(monkeypatch: pytest.MonkeyPatch) -> None:
    """No request of the walk is out as the proxy waits to send the next: it acts no more."""

    async def canceled(_: Any) -> None:
        raise asyncio.CancelledError

    gate = _gate()
    gate.flows = []
    monkeypatch.setattr(Rounds, "pause", canceled)
    with pytest.raises(asyncio.CancelledError):
        _proxied(gate, [_state("s1"), ARRIVED])
    _answered(gate, "stop", {})
    assert gate.before("grasp", GRASP) is None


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
