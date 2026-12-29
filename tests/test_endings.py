"""What a run leaves where it ends short of its return: each obligation a policy may hold open.

No gate makes the call an obligation waits for: a run that stops can only name what is left to do.
"""

from __future__ import annotations

import asyncio
import io
import itertools
import json
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from holding_server import LISTING, PLACED, called, listed
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp import Client, types
from mcp.server.lowlevel import Server
from reached_part import reached_part

from valgebra_planning import _sessions, cli, servers
from valgebra_planning import run as run_module
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.run import (
    CanceledRunError,
    Refusal,
    RefusedResultError,
    Run,
    ToolError,
    UnansweredError,
    UnsentCallError,
    arun,
    blame,
    run,
)
from valgebra_planning.servers import read_server, run_on_server

pytestmark = pytest.mark.usefixtures("_termination_is_taken")

STRING = {"type": "string"}


def _tool(name: str, returned: Mapping[str, Any], **given: Any) -> Any:
    def record(properties: Mapping[str, Any]) -> dict[str, Any]:
        return {"type": "object", "properties": properties, "required": sorted(properties)}

    listed = {"name": name, "inputSchema": record(given), "outputSchema": record(returned)}
    return read_contract(listed)


GRIP = {"type": "string", "pattern": "^g_"}
TOOLS = {
    "grasp": _tool("grasp", {"grip": GRIP}, mug=STRING),
    "walk": _tool("walk", {"at": {"type": "number"}}, x={"type": "number", "maximum": 5}),
    "place": _tool("place", {"placed": STRING}, grip=STRING),
}
RELEASED = "a grasp is followed by a place"
HOLDS = f"{RELEASED} may hold holding"
OWED = read_policy(
    {
        "name": RELEASED,
        "initial": "empty",
        "bad": [],
        "pending": ["holding"],
        "transitions": [
            {"from": "empty", "tool": "grasp", "to": "holding"},
            {"from": "holding", "tool": "place", "to": "empty"},
        ],
    }
)
#: Two walks in a row reach a bad state.
RESTED = read_policy(
    {
        "name": "one walk",
        "initial": "still",
        "bad": ["tired"],
        "transitions": [
            {"from": "still", "tool": "walk", "to": "walked"},
            {"from": "walked", "tool": "walk", "to": "tired"},
        ],
    }
)
TASK = read_task("move", {"mug": STRING}, STRING)
#: A task no value ends.
NONE = read_task("none", {"mug": STRING}, False)
#: Only a walk's reading is placed.
ELSEWHERE = read_flow(
    {
        "name": "a grip read off a walk",
        "sources": ["walk"],
        "sink": {"tool": "place", "argument": "grip"},
        "only": True,
    }
)
MUG = {"mug": "m_1"}


def _raises(error: Exception) -> Callable[..., Any]:
    def tool(**_: Any) -> Any:
        raise error

    return tool


ANSWERS: dict[str, Callable[..., Any]] = {
    "grasp": lambda **_: {"grip": "g_1"},
    "walk": lambda **_: {"at": 1.0},
    "place": lambda **_: {"placed": "p_1"},
}
CARRIED = "c1 = grasp(mug=mug)\nc2 = walk(x=2.0)\nc3 = place(grip=c1.grip)\nreturn c3.placed\n"


def _ran(
    program: str, answers: Mapping[str, Callable[..., Any]] | None = None, **rules: Any
) -> Run:
    policies = rules.pop("policies", [OWED])
    task = rules.pop("task", TASK)
    tools = {**ANSWERS, **(answers or {})}
    return run(read_program(program), TOOLS, task, MUG, tools, policies=policies, **rules)


@pytest.mark.parametrize(
    ("answer", "check"),
    [
        (_raises(ToolError("the floor is wet")), "error"),
        (_raises(UnansweredError("no answer", over=False)), "error"),
        (_raises(UnansweredError("no answer", over=True)), "error"),
        (_raises(OSError("unplugged")), "raised"),
        (_raises(UnsentCallError("a number its server reads as null")), "arguments"),
        (_raises(RefusedResultError("walk")), "result"),
        (_raises(RefusedResultError("walk", number="at: ")), "finite"),
        (lambda **_: {"at": "here"}, "result"),
        (None, "given"),
    ],
    ids=["error", "lost", "refused", "raised", "unsent", "client", "finite", "result", "ungiven"],
)
def test_a_run_a_call_ends_names_the_obligation_the_calls_before_it_left(
    answer: Callable[..., Any] | None, check: str
) -> None:
    """The walk ends the run whatever its answer, and the hand still holds the mug."""
    tools = {name: tool for name, tool in {**ANSWERS, "walk": answer}.items() if tool}
    ended = run(read_program(CARRIED), TOOLS, TASK, MUG, tools, policies=[OWED])
    assert ended.why is not None
    assert (ended.why.check, ended.why.tool, ended.pending) == (check, "walk", (HOLDS,))


@pytest.mark.parametrize(
    ("answer", "pending"),
    [
        (_raises(ToolError("it slipped")), (HOLDS,)),
        (_raises(UnansweredError("no answer", over=False)), (HOLDS,)),
        (_raises(OSError("unplugged")), (HOLDS,)),
        (lambda **_: {"grip": "loose"}, (HOLDS,)),
        (_raises(UnsentCallError("a number its server reads as null")), ()),
        (None, ()),
    ],
    ids=["error", "lost", "raised", "result", "unsent", "ungiven"],
)
def test_a_call_that_may_have_acted_leaves_what_it_may_have_done(
    answer: Callable[..., Any] | None, pending: tuple[str, ...]
) -> None:
    """A grasp answered with an error may have closed the hand; one that is not made did not."""
    tools = {name: tool for name, tool in {**ANSWERS, "grasp": answer}.items() if tool}
    ended = run(read_program(CARRIED), TOOLS, TASK, MUG, tools, policies=[OWED])
    assert ended.pending == pending


def test_a_call_a_policy_refuses_is_not_made_and_leaves_what_was_held() -> None:
    """The second walk is refused before the policy after it in the list reads it: the hand holds
    the mug, and the walk refused is no step of either policy."""
    twice = "c1 = grasp(mug=mug)\nc2 = walk(x=1.0)\nc3 = walk(x=2.0)\nreturn c1.grip\n"
    owes = read_policy(
        {
            "name": "a third walk is owed a rest",
            "initial": "0",
            "bad": [],
            "pending": ["1", "2"],
            "transitions": [
                {"from": "0", "tool": "walk", "to": "1"},
                {"from": "1", "tool": "walk", "to": "2"},
            ],
        }
    )
    for policies in ([RESTED, OWED, owes], [owes, OWED, RESTED]):
        ended = _ran(twice, policies=policies)
        assert ended.why == Refusal("policy", "walk")
        assert set(ended.pending) == {"a third walk is owed a rest may hold 1", HOLDS}


def test_a_result_a_policy_refuses_leaves_what_the_policies_after_it_read_of_it() -> None:
    """A grasp's result reaches a bad state of one policy, and an obligation of the next, which
    reads the same result: a run ended there names it."""

    def reading(name: str, bad: list[str], pending: list[str]) -> Policy:
        guard = {"required": ["result"], "properties": {"result": {"required": ["grip"]}}}
        step = {"from": "0", "tool": "grasp", "to": "1", "result": guard["properties"]["result"]}
        return read_policy(
            {
                "name": name,
                "initial": "0",
                "bad": bad,
                "pending": pending,
                "transitions": [step],
            }
        )

    ended = _ran(CARRIED, policies=[reading("no grip", ["1"], []), reading("owed", [], ["1"])])
    assert ended.why == Refusal("policy", "grasp")
    assert ended.pending == ("owed may hold 1",)


@pytest.mark.parametrize(
    ("program", "task", "rules", "check"),
    [
        (
            "c1 = grasp(mug=mug)\nreturn c1.grip\n",
            NONE,
            {},
            "goal",
        ),
        ("c1 = grasp(mug=mug)\nreturn c1.absent\n", TASK, {}, "read"),
        ("c1 = grasp(mug=mug)\nc2 = walk(x=9.0)\nreturn c1.grip\n", TASK, {}, "arguments"),
        (
            "c1 = grasp(mug=mug)\nc2 = place(grip=c1.grip)\nreturn c2.placed\n",
            TASK,
            {"flows": [ELSEWHERE]},
            "flow",
        ),
    ],
    ids=["goal", "read", "arguments", "flow"],
)
def test_a_check_that_ends_a_run_names_the_obligation_left(
    program: str, task: Any, rules: dict[str, Any], check: str
) -> None:
    ended = _ran(program, task=task, **rules)
    assert ended.why is not None
    assert (ended.why.check, ended.pending) == (check, (HOLDS,))


def test_a_run_that_returns_with_nothing_broken_names_none() -> None:
    ended = _ran(CARRIED)
    assert (ended.ok, ended.pending) == (True, ())
    # A return with the mug held breaks the policy, and names it.
    ended = _ran("c1 = grasp(mug=mug)\nreturn c1.grip\n")
    assert (ended.why, ended.pending) == (Refusal("policy"), (HOLDS,))
    ended = _ran("c1 = grasp(mug=mug)\nreturn c1.grip\n", enforce=False)
    assert (ended.outcome, ended.pending) == ("returned", (HOLDS,))


def test_an_obligation_of_one_value_names_the_value_and_one_a_lapse_ended_is_none() -> None:
    each = read_policy(
        {
            "name": RELEASED,
            "initial": "empty",
            "bad": [],
            "pending": ["holding"],
            "per": "mug",
            "transitions": [{"from": "empty", "tool": "grasp", "to": "holding"}],
        }
    )
    failing = {"walk": _raises(ToolError("the floor is wet"))}
    assert _ran(CARRIED, failing, policies=[each]).pending == (
        f'{RELEASED} for mug "m_1" may hold holding',
    )
    dropped = read_policy(
        {
            "name": "the hand opens in a minute",
            "initial": "empty",
            "bad": [],
            "pending": ["holding"],
            "transitions": [
                {"from": "empty", "tool": "grasp", "to": "holding"},
                {"from": "holding", "after_s": 60, "to": "empty"},
            ],
        }
    )
    for passed, pending in ((59.0, 1), (61.0, 0)):
        ended = _ran(CARRIED, failing, policies=[dropped], clock=_grasped(passed))
        assert len(ended.pending) == pending


def _grasped(passed: float) -> Callable[[], float]:
    """Return a clock at 0 as the grasp is made and answered, and at ``passed`` from then on."""
    read = itertools.chain((0.0, 0.0), itertools.repeat(passed))
    return lambda: next(read)


def test_a_policy_its_lapse_broke_is_left_where_the_lapse_took_it() -> None:
    """The mug is dropped before the walk is asked, so refusing the walk takes no lapse back."""
    slips = read_policy(
        {
            "name": "the mug is carried within a minute",
            "initial": "empty",
            "bad": ["dropped"],
            "pending": ["empty"],
            "transitions": [
                {"from": "empty", "tool": "grasp", "to": "holding"},
                {"from": "holding", "after_s": 60, "to": "dropped"},
            ],
        }
    )
    ended = _ran(CARRIED, policies=[slips], clock=_grasped(61.0))
    assert ended.why == Refusal("policy", "walk", lapsed=True)
    assert ended.pending == ()


#: How a drawn call ends: a result, an error, what no contract admits, or no tool to call.
_ENDS = ("0", "1", "error", "raised", "refused", "ungiven")
_NAMES = ("a", "b", "c")
_STATES = ("s", "t", "u", "bad")


@st.composite
def _policies(draw: st.DrawFn) -> dict[str, Any]:
    """Draw a policy of four states on three tools, some transitions reading the result."""
    steps = []
    for source in _STATES[:3]:
        for tool in _NAMES:
            guard = draw(st.sampled_from((None, None, 0, 1)))
            target = draw(st.sampled_from((source, *_STATES)))
            step: dict[str, Any] = {"from": source, "tool": tool, "to": target}
            if guard is not None:
                step["result"] = {"properties": {"n": {"const": guard}}, "required": ["n"]}
            steps.append(step)
    return {
        "name": draw(st.sampled_from(("p", "q", "r"))),
        "initial": "s",
        "bad": ["bad"],
        "pending": sorted(draw(st.sets(st.sampled_from(_STATES[:3]), min_size=1))),
        "transitions": steps,
    }


def _step(spec: Mapping[str, Any], states: set[str], tool: str, read: int | None) -> set[str]:
    """Return where a call leads each state by the file, or its result ``read`` where given."""
    after = set()
    for state in states:
        [one] = [
            each for each in spec["transitions"] if each["from"] == state and each["tool"] == tool
        ] or [{"to": state}]
        guard = one["result"]["properties"]["n"]["const"] if "result" in one else None
        after.add(one["to"] if guard == read else state)
    return after


def _left(
    specs: Sequence[Mapping[str, Any]], calls: Sequence[tuple[str, str]]
) -> list[set[str]] | None:
    """Return every state each policy may be in where a run of ``calls`` ends, None if it goes on.

    Read off the files alone: a call refused, or never made, leaves what was held; one that may
    have acted leaves that too, beside where the call, and any result of it, leads.
    """
    held = [{spec["initial"]} for spec in specs]
    for name, ends in calls:
        called = [_step(spec, one, name, None) for spec, one in zip(specs, held, strict=True)]
        if ends == "ungiven" or any("bad" in states for states in called):
            return held
        if ends in "01":
            held = [_step(s, one, name, int(ends)) for s, one in zip(specs, called, strict=True)]
            if any("bad" in states for states in held):
                return held
            continue
        read = () if ends == "error" else (0, 1)
        return [
            before.union(after, *(_step(spec, after, name, n) for n in read))
            for spec, before, after in zip(specs, held, called, strict=True)
        ]
    return None


@given(
    specs=st.lists(_policies(), min_size=1, max_size=3, unique_by=lambda spec: spec["name"]),
    results=st.lists(st.tuples(st.sampled_from(_NAMES), st.sampled_from(_ENDS[:2])), max_size=3),
    last=st.tuples(st.sampled_from(_NAMES), st.sampled_from(_ENDS)),
)
@settings(max_examples=400, deadline=None)
def test_what_a_run_leaves_is_every_state_its_calls_may_have_reached(
    specs: Sequence[dict[str, Any]], results: list[tuple[str, str]], last: tuple[str, str]
) -> None:
    """Where a run ends short of its return, each policy names exactly the pending states a run of
    its file, state by state, may be in there, whichever policy or answer ended it."""
    # A tool not given is asked for by the last call alone.
    calls = [(name, ends) for name, ends in results if last[1] != "ungiven" or name != last[0]]
    calls.append(last)
    held = _left(specs, calls)
    if held is None:
        return
    answers = iter(calls)

    def tool(**_: Any) -> Any:
        ends = next(answers)[1]
        if ends == "error":
            raise ToolError(ends)
        if ends == "raised":
            raise OSError(ends)
        return {"n": 2 if ends == "refused" else int(ends)}

    program = "".join(f"c{at} = {name}()\n" for at, (name, _) in enumerate(calls))
    ended = run(
        read_program(f"{program}return c0.n\n"),
        {name: _tool(name, {"n": {"enum": [0, 1]}}) for name in _NAMES},
        read_task("t", {}, True),
        {},
        {name: tool for name in _NAMES if last != (name, "ungiven")},
        policies=[read_policy(reached_part(spec)) for spec in specs],
    )
    assert not ended.ok
    assert list(ended.pending) == [
        f"{spec['name']} may hold {state}"
        for spec, states in zip(specs, held, strict=True)
        for state in sorted(states & set(spec["pending"]))
    ]


def _canceled(program: str, answers: Mapping[str, Callable[..., Any]], **rules: Any) -> Run:
    """Return the run a cancel ends, on each interpreter the cause or the cancel itself."""

    async def running() -> BaseException:
        with pytest.raises(asyncio.CancelledError) as canceled:
            await arun(
                read_program(program),
                TOOLS,
                TASK,
                MUG,
                {**ANSWERS, **answers},
                policies=[OWED],
                **rules,
            )
        return canceled.value

    cancel = asyncio.run(running())
    ended = cancel if isinstance(cancel, CanceledRunError) else cancel.__cause__
    assert isinstance(ended, CanceledRunError)
    return ended.run


def _cancel() -> None:
    task = asyncio.current_task()
    assert task is not None
    task.cancel()


@pytest.mark.parametrize("plain", [False, True], ids=["a-coroutine", "a-plain-tool"])
def test_a_tool_that_answers_a_cancel_ends_the_run_too(*, plain: bool) -> None:
    """A driver may catch the cancel to stop its motors and answer: no later call is made."""
    made: list[str] = []

    async def awaited(**_: Any) -> Any:
        made.append("walk")
        try:
            _cancel()
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            return {"at": 0.5}

    def answered(**_: Any) -> Any:
        made.append("walk")
        _cancel()
        return {"at": 0.5}

    def place(**_: Any) -> Any:
        made.append("place")
        return {"placed": "p_1"}

    ended = _canceled(CARRIED, {"walk": answered if plain else awaited, "place": place})
    assert made == ["walk"]
    assert ended.stopped == f"canceled at walk: {HOLDS}"
    assert ended.pending == (HOLDS,)


def test_a_cancel_while_a_call_is_checked_ends_the_run_before_the_call_is_made() -> None:
    """A signal's handler runs between two steps of the interpreter, the clock's reading here."""
    made: list[str] = []

    def clock() -> float:
        if made == ["grasp"]:
            made.append("the signal")
            _cancel()
        return 0.0

    timed = read_policy(
        {
            "name": "timed",
            "initial": "0",
            "bad": [],
            "transitions": [
                {"from": "0", "tool": "walk", "to": "1"},
                {"from": "1", "after_s": 60, "to": "0"},
            ],
        }
    )

    def named(name: str) -> Callable[..., Any]:
        def tool(**given: Any) -> Any:
            made.append(name)
            return ANSWERS[name](**given)

        return tool

    async def running() -> None:
        with pytest.raises(asyncio.CancelledError):
            await arun(
                read_program(CARRIED),
                TOOLS,
                TASK,
                MUG,
                {name: named(name) for name in ANSWERS},
                policies=[timed],
                clock=clock,
            )

    asyncio.run(running())
    assert made == ["grasp", "the signal"]


#: How many grasps were made, and whether the last returned a grip.
COUNTED = read_policy(
    {
        "name": "grasps",
        "initial": "0",
        "bad": [],
        "pending": ["1", "2", "held"],
        "transitions": [
            {"from": "0", "tool": "grasp", "to": "1"},
            {"from": "1", "tool": "grasp", "to": "2"},
            {"from": "1", "tool": "grasp", "to": "held", "result": {"required": ["grip"]}},
        ],
    }
)


@pytest.mark.parametrize(
    ("error", "keyed", "held"),
    [
        (ToolError("it slipped"), False, ["1"]),
        (UnansweredError("no answer", over=False), False, ["1", "held"]),
        (UnansweredError("no answer", over=False), True, ["1", "held"]),
    ],
    ids=["a-call", "a-call-lost", "one-call-lost"],
)
def test_a_cancel_in_the_wait_of_a_retry_names_the_call_and_what_its_attempt_left(
    error: ToolError, held: list[str], *, keyed: bool
) -> None:
    """The attempt before the wait may have closed the hand once, whether or not a key makes it and
    the next one call, and no second grasp was asked for. One with no answer may have returned."""
    listed = {
        "name": "grasp",
        "inputSchema": {"type": "object", "properties": {"mug": STRING}, "required": ["mug"]},
        "outputSchema": {"type": "object", "properties": {"grip": GRIP}, "required": ["grip"]},
        "annotations": {"idempotentHint": True},
    }
    contract = read_contract(listed, idempotency_key="mug" if keyed else None)
    made: list[str] = []

    def grasp(**_: Any) -> Any:
        made.append("grasp")
        raise error

    def pause(_: int) -> float:
        _cancel()
        return 60.0

    async def running() -> BaseException:
        with pytest.raises(asyncio.CancelledError) as canceled:
            await arun(
                read_program("c1 = retry(grasp(mug=mug))\nreturn c1.grip\n"),
                {**TOOLS, "grasp": contract},
                TASK,
                MUG,
                {**ANSWERS, "grasp": grasp},
                policies=[COUNTED],
                pause=pause,
            )
        return canceled.value

    cancel = asyncio.run(running())
    ended = cancel if isinstance(cancel, CanceledRunError) else cancel.__cause__
    assert isinstance(ended, CanceledRunError)
    assert made == ["grasp"]
    assert ended.run.pending == tuple(f"grasps may hold {state}" for state in held)
    assert ended.run.stopped == f"canceled at grasp: {'; '.join(ended.run.pending)}"
    assert ended.run.why == Refusal("canceled", "grasp")


def test_a_number_past_the_float_range_is_refused_where_the_server_answers_it() -> None:
    """A run on a server refuses the result a proxy refuses, naming where and never the value."""

    ended = _ran(CARRIED, {"walk": _raises(RefusedResultError("walk", number="at: "))})
    assert ended.refused == (
        "walk returned a value its client reads as another (at: a number read as null)"
    )
    assert blame(ended, TOOLS, proven=True) == (
        "walk returned a number past the float range, which JSON writes no text for: its server's"
    )


@pytest.fixture
def hand(tmp_path: Path) -> tuple[list[str], Path]:
    """Return the command that runs a task on a hand whose place never answers, and what it made."""
    library = tmp_path / "library"
    library.mkdir()
    policy = {
        "name": RELEASED,
        "initial": "empty",
        "bad": [],
        "pending": ["holding"],
        "transitions": [
            {"from": "empty", "tool": "grasp", "to": "holding"},
            {
                "from": "holding",
                "tool": "place",
                "to": "empty",
                "result": {"properties": {"placed": PLACED}},
            },
        ],
    }
    task = {
        "name": "move",
        "inputs": {"mug": STRING},
        "goal": PLACED,
        "policies": [RELEASED],
    }
    for name, held in (
        ("tools", {"tools": LISTING}),
        ("policies", {"policies": [policy]}),
        ("tasks", {"tasks": [task]}),
    ):
        (library / f"{name}.json").write_text(json.dumps(held), encoding="utf-8")
    made = tmp_path / "made"
    server = shlex.join(
        [sys.executable, str(Path(__file__).parent / "holding_server.py"), str(made)]
    )
    inputs = ["--task", "move", "--inputs", '{"mug": "m_1"}']
    return ["run", str(library), *inputs, "--server", server], made


def test_a_run_on_a_server_canceled_at_a_call_names_the_obligation_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["holding_server.py", str(tmp_path / "made")])
    program = read_program("c1 = grasp(mug=mug)\nc2 = place(grip=c1.grip)\nreturn c2.placed\n")

    async def canceled() -> BaseException:
        placing = asyncio.Event()

        async def answered(context: Any, params: types.CallToolRequestParams) -> Any:
            if params.name == "place":
                placing.set()
            return await called(context, params)

        async with Client(Server("hand", on_list_tools=listed, on_call_tool=answered)) as client:
            tools = await read_server(client)
            running = asyncio.create_task(
                run_on_server(program, tools, TASK, MUG, client, policies=[OWED])
            )
            await placing.wait()
            running.cancel()
            with pytest.raises(asyncio.CancelledError) as stopped:
                await running
        return stopped.value

    cancel = asyncio.run(canceled())
    ended = cancel if isinstance(cancel, CanceledRunError) else cancel.__cause__
    assert isinstance(ended, CanceledRunError)
    assert ended.run.stopped == f"canceled at place: {HOLDS}"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows sends a process no such signal")
@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize(
    ("sent", "status"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)], ids=["ctrl-c", "terminate"]
)
def test_a_signal_ends_the_command_with_what_the_run_left(
    hand: tuple[list[str], Path], sent: signal.Signals, status: int, *, as_json: bool
) -> None:
    argv, made = hand
    entry = "from valgebra_planning.cli import main; raise SystemExit(main())"
    running = subprocess.Popen(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-c", entry, *argv, *(["--json"] if as_json else [])],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    with running:
        for _ in range(600):
            if made.exists() and made.read_text(encoding="utf-8") == "grasp place":
                break
            time.sleep(0.1)
        running.send_signal(sent)
        out, err = running.communicate(timeout=60)
    assert (running.returncode, err) == (status, "")
    stopped = f"canceled at place: {HOLDS}"
    cause = "the run was canceled at place: the caller's"
    if as_json:
        row = json.loads(out)
        assert (row["outcome"], row["stopped"], row["pending"], row["blame"]) == (
            "canceled",
            stopped,
            [HOLDS],
            cause,
        )
    else:
        assert out.splitlines()[-2:] == [stopped, f"cause: {cause}"]
    assert made.read_text(encoding="utf-8") == "grasp place"


def test_a_signal_while_the_plan_is_made_ends_the_command_before_the_first_call(
    hand: tuple[list[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv, made = hand
    planned = cli._planned

    def interrupted(*args: Any) -> Any:
        signal.raise_signal(signal.SIGINT)
        return planned(*args)

    monkeypatch.setattr(cli, "_planned", interrupted)
    assert cli.main(argv) == 130
    assert capsys.readouterr() == ("", "interrupted\n")
    assert not made.exists()


def test_the_command_hands_back_the_handler_it_found(
    hand: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """The run's call to `place` waits half a second and fails, and SIGTERM ends a process again."""
    before = signal.getsignal(signal.SIGTERM)
    argv, _ = hand
    assert cli.main([*argv, "--timeout", "0.5"]) == 1
    assert signal.getsignal(signal.SIGTERM) is before
    out = capsys.readouterr().out.splitlines()
    assert out[-4:] == [
        "stopped on an error of place",
        "place answered with an error nothing handles",
        f"left pending: {HOLDS}",
        "cause: an error of place the program does not handle",
    ]


def test_a_second_termination_signal_is_the_system_s(
    hand: tuple[list[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The first is taken to end the run, which a check that never ends would keep from ending."""
    before, found = signal.getsignal(signal.SIGTERM), []
    ran = servers.run_on_server

    async def stopped(*args: Any, **rules: Any) -> Any:
        assert signal.getsignal(signal.SIGTERM) is not before
        signal.raise_signal(signal.SIGTERM)
        found.append(signal.getsignal(signal.SIGTERM))
        return await ran(*args, **rules)

    monkeypatch.setattr(servers, "run_on_server", stopped)
    assert cli.main(hand[0]) == 143
    assert found == [before]
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"canceled at grasp: {HOLDS}",
        "cause: the run was canceled at grasp: the caller's",
    ]


@pytest.mark.parametrize("subclass", [True, False], ids=["3.13-on", "3.11-and-3.12"])
def test_a_ctrl_c_ends_the_command_with_the_run_whichever_cancel_carries_it(
    hand: tuple[list[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    subclass: bool,
) -> None:
    ran = servers.run_on_server

    async def stopped(*args: Any, **rules: Any) -> Any:
        signal.raise_signal(signal.SIGINT)
        return await ran(*args, **rules)

    monkeypatch.setattr(run_module, "_SUBCLASS_CANCELS", subclass)
    monkeypatch.setattr(servers, "run_on_server", stopped)
    assert cli.main(hand[0]) == 130
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"canceled at grasp: {HOLDS}",
        "cause: the run was canceled at grasp: the caller's",
    ]


def test_a_run_is_begun_once_the_loop_has_read_a_signal_and_waits_for_nothing_else() -> None:
    async def session() -> bool:
        begun = asyncio.Event()

        async def ran(_: object) -> Run:
            begun.set()
            return Run(1, None, ())

        going = asyncio.create_task(_sessions.stoppable(ran))
        for _ in range(5):
            await asyncio.sleep(0)
        at_once = begun.is_set()
        assert (await going)[1] == 0
        return at_once

    assert asyncio.run(session())


def test_what_a_run_left_is_written_out_before_its_session_closes(
    hand: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second signal ends the process there, with what no one flushed."""

    class Out(io.StringIO):
        written = ""

        def flush(self) -> None:
            self.written = self.getvalue()

    out = Out()
    monkeypatch.setattr(sys, "stdout", out)
    assert cli.main([*hand[0], "--timeout", "0.5"]) == 1
    assert f"left pending: {HOLDS}" in out.written


def test_a_run_off_the_main_thread_takes_no_signal(
    hand: tuple[list[str], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    argv, _ = hand
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(cli.main, [*argv, "--timeout", "0.5"]).result() == 1
    assert f"left pending: {HOLDS}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("inputs", "says"),
    [
        ('{"mug": 1e999}', "--inputs: mug: a number past the float range"),
        ('{"mug": [NaN]}', "--inputs: mug[0]: a number past the float range"),
    ],
    ids=["infinity", "nan"],
)
def test_an_input_no_json_text_writes_is_refused_before_the_server_is_started(
    hand: tuple[list[str], Path], inputs: str, says: str, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, _ = hand
    argv[argv.index("--inputs") + 1] = inputs
    argv[-1] = "no such command"
    assert cli.main(argv) == 2
    assert capsys.readouterr().err == f"{argv[1]}: {says}\n"
