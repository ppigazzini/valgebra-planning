from __future__ import annotations

import asyncio
import inspect
import json
import random
import sys
from collections.abc import Callable
from dataclasses import replace
from enum import IntEnum
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import run as run_module
from valgebra_planning._valgebra import Sampler
from valgebra_planning.contracts import Contract, Task, read_contract, read_postcondition, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.library import read_library
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import Block, Call, Next, Ref, Return
from valgebra_planning.run import (
    CanceledRunError,
    Refusal,
    RefusedResultError,
    Run,
    RunRules,
    ToolError,
    UnansweredError,
    arun,
    blame,
    paced,
    run,
)
from valgebra_planning.verify import verify

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
TOOLS = {
    contract.name: contract
    for contract in map(
        read_contract, json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
    )
}
TASKS = {
    spec["name"]: read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
}
RUNS = 40


def _random_tools(rng: random.Random) -> dict[str, Callable[..., Any]]:
    """Return tools answering with values drawn from their own output schemas."""

    def answering(contract: Contract) -> Callable[..., Any]:
        def tool(**_: Any) -> Any:
            if contract.returns is None:
                return None
            whole = contract.result()
            return rng.choice(Sampler(whole.root, rng).draw(whole.schema, 8))

        return tool

    return {name: answering(contract) for name, contract in TOOLS.items()}


def _inputs(task: Task, rng: random.Random) -> dict[str, Any]:
    drawn = {}
    for var, slots in task.held.items():
        whole = next(slot for slot in slots if slot.path == ())
        drawn[var] = rng.choice(Sampler(whole.root, rng).draw(whole.schema, 8))
    return drawn


def test_a_strong_program_breaks_no_contract_whatever_the_tools_return() -> None:
    task = TASKS["settle a parcel"]
    found = plan(TOOLS, task)
    assert found.strong
    assert found.program is not None
    rng = random.Random(0)
    for _ in range(RUNS):
        result = run(found.program, TOOLS, task, _inputs(task, rng), _random_tools(rng))
        assert result.broken == ()
        assert result.stopped is None
        assert task.goal.is_valid(result.value)


def test_a_weak_program_returns_or_stops_on_a_value_it_names() -> None:
    task = TASKS["return a parcel"]
    found = plan(TOOLS, task)
    assert found.program is not None
    named = {value for gap in found.uncovered for value in gap.examples}
    rng = random.Random(1)
    for _ in range(RUNS):
        result = run(found.program, TOOLS, task, _inputs(task, rng), _random_tools(rng))
        assert result.broken == ()
        if result.stopped is None:
            assert task.goal.is_valid(result.value)
        else:
            assert result.value in named


def test_the_naive_chain_is_refuted_and_breaks_a_contract_when_run() -> None:
    task = TASKS["return a parcel"]
    naive = Block(
        (
            Call("find_parcel", (("tracking", Ref("tracking")),), "c1"),
            Call(
                "book_return",
                (
                    ("parcel_id", Ref("c1", ("parcel", "parcel_id"))),
                    ("state", Ref("c1", ("parcel", "state"))),
                    ("weight_g", Ref("c1", ("parcel", "weight_g"))),
                ),
                "c2",
            ),
        ),
        Return(Ref("c2", ("label_id",))),
    )
    refuted = {link.claim for link in verify(naive, TOOLS, task).links if link.verdict == "refuted"}
    assert refuted == {
        "c1.parcel.state <= book_return.state",
        "c1.parcel.weight_g <= book_return.weight_g",
    }
    rng = random.Random(2)
    broken = [
        run(naive, TOOLS, task, _inputs(task, rng), _random_tools(rng)).broken for _ in range(RUNS)
    ]
    assert any(broken)


NAIVE = Block(
    (
        Call("find_parcel", (("tracking", Ref("tracking")),), "c1"),
        Call(
            "book_return",
            (
                ("parcel_id", Ref("c1", ("parcel", "parcel_id"))),
                ("state", Ref("c1", ("parcel", "state"))),
                ("weight_g", Ref("c1", ("parcel", "weight_g"))),
            ),
            "c2",
        ),
    ),
    Return(Ref("c2", ("label_id",))),
)
PARCEL = {
    "parcel_id": "pcl_1",
    "state": "lost",
    "weight_g": 500,
    "country": "IT",
    "contact": "a@b.c",
}


def _recording(answers: dict[str, Any], made: list[str]) -> dict[str, Callable[..., Any]]:
    """Return tools answering fixed values, each call recorded in ``made``."""

    def answering(name: str) -> Callable[..., Any]:
        def tool(**_: Any) -> Any:
            made.append(name)
            return answers[name]

        return tool

    return {name: answering(name) for name in answers}


def test_an_argument_record_outside_the_input_set_is_never_sent() -> None:
    made: list[str] = []
    tools = _recording(
        {"find_parcel": {"parcel": PARCEL}, "book_return": {"label_id": "lbl_1"}}, made
    )
    task = TASKS["return a parcel"]
    result = run(NAIVE, TOOLS, task, {"tracking": "AB123456789IT"}, tools)
    assert made == ["find_parcel"]
    assert result.value is None
    assert result.refused is not None
    assert result.refused.startswith("book_return refuses its arguments")
    assert result.broken == (result.refused,)


def test_a_result_outside_its_contract_is_never_bound() -> None:
    made: list[str] = []
    delivered = {**PARCEL, "state": "delivered"}
    tools = _recording(
        {"find_parcel": {"parcel": delivered}, "book_return": {"label_id": "not a label"}}, made
    )
    task = TASKS["return a parcel"]
    result = run(NAIVE, TOOLS, task, {"tracking": "AB123456789IT"}, tools)
    assert made == ["find_parcel", "book_return"]
    assert result.value is None
    assert result.refused is not None
    assert "outside its contract" in result.refused


def test_without_enforcement_every_break_is_recorded_and_the_run_goes_on() -> None:
    made: list[str] = []
    tools = _recording(
        {"find_parcel": {"parcel": PARCEL}, "book_return": {"label_id": "not a label"}}, made
    )
    task = TASKS["return a parcel"]
    result = run(NAIVE, TOOLS, task, {"tracking": "AB123456789IT"}, tools, enforce=False)
    assert made == ["find_parcel", "book_return"]
    assert result.refused is None
    assert result.value == "not a label"
    assert len(result.broken) == 3


def test_a_constant_is_passed_to_the_tool_as_written() -> None:
    made: list[str] = []
    seen: list[dict[str, Any]] = []
    delivered = {**PARCEL, "state": "delivered"}

    def book_return(**arguments: Any) -> Any:
        seen.append(arguments)
        return {"label_id": "lbl_2"}

    tools = _recording({"find_parcel": {"parcel": delivered}}, made) | {"book_return": book_return}
    program = read_program(
        "c1 = find_parcel(tracking=tracking)\n"
        'c2 = book_return(parcel_id=c1.parcel.parcel_id, state="delivered", weight_g=500)\n'
        "return c2.label_id\n"
    )
    result = run(program, TOOLS, TASKS["return a parcel"], {"tracking": "AB123456789IT"}, tools)
    assert result.value == "lbl_2"
    assert seen == [{"parcel_id": "pcl_1", "state": "delivered", "weight_g": 500}]


#: Text no schema below declares and no code spells: in a message, a part of the value refused.
SECRETS = st.text(min_size=1, max_size=40).map(lambda text: f"secret:{text}")

#: A tool taking an `id` of three letters and returning a closed record of a string `v`.
GET = read_contract(
    {
        "name": "get",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string", "pattern": "^[a-f]{3}$"}},
            "required": ["id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"v": {"type": "string"}},
            "required": ["v"],
            "additionalProperties": False,
        },
    }
)


@given(secret=SECRETS)
@settings(max_examples=40, deadline=None)
def test_no_message_of_the_runner_holds_a_part_of_the_value_it_refused(secret: str) -> None:
    # An argument outside its pattern, a result holding a key its schema closes out, and a
    # returned value outside the goal: each refused, each named without the value.
    program = read_program("c1 = get(id=id)\nreturn c1.v\n")
    task = read_task("get one", {"id": {"type": "string"}}, {"enum": ["abc"]})
    runs = [
        run(program, {"get": GET}, task, {"id": secret}, {"get": lambda **_: {"v": "abc"}}),
        run(program, {"get": GET}, task, {"id": "abc"}, {"get": lambda **_: {"v": "a", secret: 1}}),
        run(program, {"get": GET}, task, {"id": "abc"}, {"get": lambda **_: {"v": secret}}),
    ]
    assert [ran.why.check for ran in runs if ran.why] == ["arguments", "result", "goal"]
    assert all(secret not in message for ran in runs for message in ran.broken), runs


#: A tool listing no output set, and one listing it.
LOOSE = {
    contract.name: contract
    for contract in map(
        read_contract,
        [
            {"name": "ask", "inputSchema": {"type": "object"}},
            {
                "name": "act",
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            },
        ],
    )
}
ACT = read_task("act", {}, {"type": "string"})
ASK_THEN_ACT = read_program("c1 = ask()\nc2 = act()\nreturn c2.id\n")


@pytest.mark.parametrize("answer", [(1, 2), {"answer": (1,)}, float("nan"), object()])
def test_a_result_no_output_set_declares_is_held_to_the_json_values(answer: Any) -> None:
    made: list[str] = []
    tools = {"ask": lambda: answer, "act": lambda: made.append("act") or {"id": "x"}}
    ended = run(ASK_THEN_ACT, LOOSE, ACT, {}, tools)
    assert ended.refused is not None
    assert ended.refused.startswith("ask returned a value outside the JSON values (")
    assert made == []
    assert blame(ended, LOOSE, proven=True) == (
        "ask returned a value that is no JSON value, which no contract admits"
    )
    json_value = {"ask": lambda: {"answer": [1, "x", None]}, "act": lambda: {"id": "x"}}
    assert run(ASK_THEN_ACT, LOOSE, ACT, {}, json_value).value == "x"


def test_a_coroutine_handed_back_unawaited_is_refused_and_never_runs() -> None:
    ran: list[str] = []
    handed: list[Any] = []

    async def confirm() -> Any:
        ran.append("confirm")
        return {"confirmed": True}

    def ask() -> Any:
        handed.append(confirm())
        return handed[-1]

    made: list[str] = []
    tools = {"ask": ask, "act": lambda: made.append("act") or {"id": "x"}}
    ended = run(ASK_THEN_ACT, LOOSE, ACT, {}, tools)
    assert ended.refused is not None
    assert ended.refused.startswith("ask returned a value outside the JSON values (")
    assert (ran, made) == ([], [])
    assert handed[0].cr_frame is None


FOUND = {**PARCEL, "state": "delivered"}
GUARDED = read_program(
    "c1 = find_parcel(tracking=tracking)\n"
    "try:\n"
    "    c2 = book_return(parcel_id=c1.parcel.parcel_id, state=c1.parcel.state,"
    " weight_g=c1.parcel.weight_g)\n"
    "except ToolError:\n"
    "    c3 = open_claim(parcel_id=c1.parcel.parcel_id)\n"
    "    return c3.claim_id\n"
    "return c2.label_id\n"
)
INPUTS = {"tracking": "AB123456789IT"}


def test_an_exception_a_tool_raises_ends_the_run_named_and_no_error_block_runs() -> None:
    made: list[str] = []

    def book_return(**_: Any) -> Any:
        made.append("book_return")
        message = "over-current at 41.7 A, joint secret-7"
        raise RuntimeError(message)

    tools = _recording(
        {"find_parcel": {"parcel": FOUND}, "open_claim": {"claim_id": "clm_1"}}, made
    )
    ended = run(
        GUARDED, TOOLS, TASKS["return a parcel"], INPUTS, {**tools, "book_return": book_return}
    )
    assert ended.refused == "book_return raised RuntimeError"
    assert ended.why == Refusal("raised", "book_return")
    assert made == ["find_parcel", "book_return"]
    assert "secret" not in repr(ended)
    assert blame(ended, TOOLS, proven=True) == (
        "book_return raised an exception, which no contract admits: the tool's"
    )


def test_a_retried_call_raising_an_exception_is_attempted_once() -> None:
    made: list[str] = []

    def find_parcel(**_: Any) -> Any:
        made.append("find_parcel")
        raise ValueError

    retried = read_program(
        "c1 = retry(find_parcel(tracking=tracking))\nreturn c1.parcel.parcel_id\n"
    )
    ended = run(retried, TOOLS, TASKS["return a parcel"], INPUTS, {"find_parcel": find_parcel})
    assert ended.refused == "find_parcel raised ValueError"
    assert made == ["find_parcel"]


def _busy_twice() -> Callable[..., Any]:
    """Return a `find_parcel` that answers with an error twice, then with a parcel."""
    calls: list[int] = []

    def find_parcel(**_: Any) -> Any:
        calls.append(1)
        if len(calls) < 3:
            busy = "busy"
            raise ToolError(busy)
        parcel = {"parcel_id": "pcl_123", "state": "delivered", "weight_g": 900}
        return {"parcel": {**parcel, "country": "IT", "contact": "a@b.it"}}

    return find_parcel


RETRIED = read_program("c1 = retry(find_parcel(tracking=tracking))\nreturn c1.parcel.parcel_id\n")
#: A parcel's id, read from its tracking number.
AN_ID = read_task(
    "a parcel's id", {"tracking": {"type": "string"}}, {"type": "string", "pattern": "^pcl_[0-9]+$"}
)


def test_a_call_made_again_waits_first_doubling_each_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    # A server rate limits its tools' calls, so a call made again at once keeps its refusal true.
    assert [paced(attempt) for attempt in range(1, 9)] == [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 5.0, 5.0]
    waited: list[float] = []
    monkeypatch.setattr("valgebra_planning.run.time.sleep", waited.append)
    ended = run(RETRIED, TOOLS, AN_ID, INPUTS, {"find_parcel": _busy_twice()})
    assert ended.outcome == "returned"
    assert waited == [0.1, 0.2]


def test_a_run_waits_as_its_pause_says_and_arun_alike() -> None:
    asked: list[int] = []

    def pause(attempt: int) -> float:
        asked.append(attempt)
        return 0.0

    ended = run(RETRIED, TOOLS, AN_ID, INPUTS, {"find_parcel": _busy_twice()}, pause=pause)
    assert (ended.outcome, asked) == ("returned", [1, 2])
    asked.clear()
    tools = {"find_parcel": _busy_twice()}
    awaited = asyncio.run(
        arun(RETRIED, TOOLS, AN_ID, INPUTS, tools, pause=lambda a: asked.append(a) or 0.001)
    )
    assert (awaited.outcome, asked) == ("returned", [1, 2])


def _robot_call(name: str, inputs: dict[str, Any], outputs: dict[str, Any], *, acts: bool) -> Any:
    return read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": inputs,
                "required": [key for key in inputs if key != "object_id"],
            },
            "outputSchema": {"type": "object", "properties": outputs, "required": [*outputs]},
            "annotations": {"readOnlyHint": not acts},
        }
    )


#: A pose that reads the distance to an object, a walk that may change it, and a grasp.
PICKING = {
    "pose": _robot_call(
        "pose", {"object_id": {"type": "string"}}, {"distance": {"type": "number"}}, acts=False
    ),
    "walk_to": _robot_call("walk_to", {}, {"arrived": {"type": "boolean"}}, acts=True),
    "grasp": _robot_call(
        "grasp",
        {"distance": {"type": "number"}, "hand": {"enum": ["left", "right"]}},
        {"status": {"const": "grasped"}},
        acts=True,
    ),
}
PICKED = {"const": "grasped"}
OBJECT = {"object_id": {"type": "string"}}


def _picking(made: list[str]) -> dict[str, Callable[..., Any]]:
    answers = {
        "pose": {"distance": 0.4},
        "walk_to": {"arrived": True},
        "grasp": {"status": "grasped"},
    }
    return {name: (lambda name=name, **_: made.append(name) or answers[name]) for name in answers}


@pytest.mark.parametrize(
    ("task", "source", "refused", "made", "tool"),
    [
        (
            read_task("pick", OBJECT, PICKED, fresh={"grasp": ["distance"]}),
            (
                "c1 = pose(object_id=object_id)\nc2 = walk_to()\n"
                'c3 = grasp(distance=c1.distance, hand="left")\nreturn c3.status\n'
            ),
            "grasp.distance reads c1.distance, returned before walk_to",
            ["pose", "walk_to"],
            "grasp",
        ),
        (
            read_task("pick", OBJECT, PICKED, fresh={"grasp": ["distance"]}),
            'c3 = grasp(distance=0.4, hand="left")\nreturn c3.status\n',
            "grasp.distance is a constant, no reading",
            [],
            "grasp",
        ),
        (
            read_task("pick", OBJECT, PICKED, constants={"grasp": {"hand": "left"}}),
            (
                "c1 = pose(object_id=object_id)\n"
                'c3 = grasp(distance=c1.distance, hand="right")\nreturn c3.status\n'
            ),
            "grasp.hand is not the task's 'left'",
            ["pose"],
            "grasp",
        ),
        (
            read_task("pick", OBJECT, PICKED, reads=["object_id"]),
            'c1 = pose()\nc3 = grasp(distance=c1.distance, hand="left")\nreturn c3.status\n',
            "return c3.status is not read from object_id",
            ["pose", "grasp"],
            None,
        ),
    ],
)
def test_a_run_holds_the_rules_its_task_names(
    task: Task, source: str, refused: str, made: list[str], tool: str | None
) -> None:
    # The critic refutes each program on the same rule, and a run holds it on the values.
    program = read_program(source)
    assert not verify(program, PICKING, task).verified
    calls: list[str] = []
    ended = run(program, PICKING, task, {"object_id": "mug"}, _picking(calls))
    assert ended.refused == refused
    assert ended.why is not None
    # A call breaking a rule names its tool; a return breaking one is no call's.
    assert (ended.why.check, ended.why.tool) == ("task", tool)
    assert calls == made
    assert blame(ended, PICKING, proven=False) == (
        "a rule of the task no link of the program proves broke"
    )
    assert blame(ended, PICKING, proven=True) == (
        "a rule of the task the verification proved broke: a defect to report"
    )
    calls.clear()
    awaited = asyncio.run(arun(program, PICKING, task, {"object_id": "mug"}, _picking(calls)))
    assert (awaited.refused, calls) == (refused, made)


def test_an_interrupt_a_tool_raises_propagates() -> None:
    def find_parcel(**_: Any) -> Any:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(GUARDED, TOOLS, TASKS["return a parcel"], INPUTS, {"find_parcel": find_parcel})


def test_a_call_to_a_tool_the_run_was_not_given_ends_the_run_there() -> None:
    made: list[str] = []
    tools = _recording({"find_parcel": {"parcel": FOUND}}, made)
    ended = run(GUARDED, TOOLS, TASKS["return a parcel"], INPUTS, tools)
    assert ended.refused == "book_return is no tool the run was given"
    assert ended.why == Refusal("given", "book_return")
    assert ended.broken == ("book_return is no tool the run was given",)
    assert made == ["find_parcel"]
    assert (
        blame(ended, TOOLS, proven=True) == "no tool book_return was given to the run: the caller's"
    )


@pytest.mark.parametrize(
    ("inputs", "refused"),
    [
        (
            {"tracking": "nope"},
            "the input tracking lies outside the task's (pattern)",
        ),
        ({}, "the input tracking the task names is not given"),
    ],
)
def test_an_input_outside_the_task_ends_the_run_before_any_call(
    inputs: dict[str, Any], refused: str
) -> None:
    made: list[str] = []
    tools = _recording({"find_parcel": {"parcel": FOUND}}, made)
    ended = run(GUARDED, TOOLS, TASKS["return a parcel"], inputs, tools)
    assert ended.refused == refused
    assert ended.why == Refusal("inputs")
    assert made == []
    assert blame(ended, TOOLS, proven=True) == (
        "an input outside the task's input set: the caller's, before any call"
    )


def _ending(answers: dict[str, Any], program: Any = GUARDED, **options: Any) -> Any:
    tools = _recording(answers, [])
    return run(program, TOOLS, TASKS["return a parcel"], INPUTS, tools, **options)


def test_how_a_run_ends_is_its_outcome_and_only_a_clean_return_is_ok() -> None:
    booked = {"find_parcel": {"parcel": FOUND}, "book_return": {"label_id": "lbl_1"}}
    returned = _ending(booked)
    assert (returned.outcome, returned.ok, returned.value) == ("returned", True, "lbl_1")

    stopping = read_program(
        'c1 = find_parcel(tracking=tracking)\nif c1.parcel.state in ("delivered",):\n'
        "    return c1.parcel.parcel_id\nstop(c1.parcel.state)\n"
    )
    stopped = _ending({"find_parcel": {"parcel": PARCEL}}, stopping)
    # A stop holds the value it stopped on: a caller reading `value` alone reads a stop as a return.
    assert (stopped.outcome, stopped.ok, stopped.value) == ("stopped", False, "lost")

    refused = _ending({"find_parcel": {"parcel": FOUND}, "book_return": {"label_id": "no"}})
    assert (refused.outcome, refused.ok, refused.value) == ("refused", False, None)

    def unanswered(**_: Any) -> Any:
        raise ToolError

    errored = run(
        read_program("c1 = find_parcel(tracking=tracking)\nreturn c1.parcel.parcel_id\n"),
        TOOLS,
        TASKS["return a parcel"],
        INPUTS,
        {"find_parcel": unanswered},
    )
    assert (errored.outcome, errored.ok, errored.value) == ("error", False, None)

    broken = _ending(
        {"find_parcel": {"parcel": FOUND}, "book_return": {"label_id": "no"}}, enforce=False
    )
    assert (broken.outcome, broken.ok) == ("returned", False)
    assert broken.broken

    looping = run(Block((), Next()), TOOLS, TASKS["return a parcel"], INPUTS, {})
    assert (looping.outcome, looping.ok) == ("ended", False)
    assert looping.stopped == "the end of an iteration"
    assert looping.broken == ("the program ends an iteration outside a loop",)
    assert blame(looping, TOOLS, proven=True) == (
        "the program ends an iteration outside a loop: the program's"
    )


def _async(tools: dict[str, Callable[..., Any]]) -> dict[str, Callable[..., Any]]:
    """Return the same tools as coroutine functions, each awaiting nothing but its answer."""

    def awaited(tool: Callable[..., Any]) -> Callable[..., Any]:
        async def answer(**arguments: Any) -> Any:
            return tool(**arguments)

        return answer

    return {name: awaited(tool) for name, tool in tools.items()}


@pytest.mark.parametrize("name", ["settle a parcel", "return a parcel"])
def test_arun_makes_the_checks_of_run_in_run_s_order(name: str) -> None:
    task = TASKS[name]
    found = plan(TOOLS, task)
    assert found.program is not None
    for seed in range(RUNS):
        inputs = _inputs(task, random.Random(f"inputs:{seed}"))
        sync = run(found.program, TOOLS, task, inputs, _random_tools(random.Random(seed)))
        tools = _async(_random_tools(random.Random(seed)))
        assert asyncio.run(arun(found.program, TOOLS, task, inputs, tools)) == sync


def test_arun_refuses_what_run_refuses_and_hands_an_error_to_its_block() -> None:
    task = TASKS["settle a parcel"]
    program = read_program(
        "c1 = find_parcel(tracking=tracking)\n"
        "try:\n"
        "    c2 = notify(email=c1.parcel.contact)\n"
        "except ToolError:\n"
        "    stop(c1.parcel)\n"
        "return c2.notice_id\n"
    )
    inputs = {"tracking": "AB123456789IT"}

    def failing(**_: Any) -> Any:
        message = "notify"
        raise ToolError(message)

    tools: dict[str, Callable[..., Any]] = {
        "find_parcel": lambda **_: {"parcel": PARCEL},
        "notify": failing,
    }
    sync = run(program, TOOLS, task, inputs, tools)
    assert sync.outcome == "stopped"
    assert asyncio.run(arun(program, TOOLS, task, inputs, _async(tools))) == sync


OWED = read_policy(
    {
        "name": "every notice is answered",
        "initial": "clear",
        "bad": [],
        "pending": ["owed"],
        "transitions": [{"from": "clear", "tool": "find_parcel", "to": "owed"}],
    }
)


def test_a_cancel_ends_the_run_naming_the_obligations_it_leaves() -> None:
    task = TASKS["settle a parcel"]
    program = read_program(
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = notify(email=c1.parcel.contact)\n"
        "return c2.notice_id\n"
    )

    async def find_parcel(**_: Any) -> Any:
        return {"parcel": PARCEL}

    async def canceled() -> asyncio.CancelledError:
        asked = asyncio.Event()

        async def notify(**_: Any) -> Any:
            asked.set()
            await asyncio.sleep(3600)

        running = asyncio.create_task(
            arun(
                program,
                TOOLS,
                task,
                {"tracking": "AB123456789IT"},
                {"find_parcel": find_parcel, "notify": notify},
                policies=[OWED],
            )
        )
        await asked.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as stopped:
            await running
        return stopped.value

    cancel = asyncio.run(canceled())
    left = "canceled at notify: every notice is answered may hold owed"
    if sys.version_info < (3, 13):
        # The timeouts of 3.11 and 3.12 read no subclass as their cancel: the cancel is raised.
        assert type(cancel) is asyncio.CancelledError
        assert cancel.__notes__ == [left]
        return
    assert isinstance(cancel, CanceledRunError)
    assert cancel.run.outcome == "canceled"
    assert cancel.run.stopped == left
    # The cancel is raised naming what the run left, and the run broke no check.
    assert str(cancel) == left
    assert cancel.run.broken == ()
    assert blame(cancel.run, TOOLS, proven=True) == "the run was canceled at notify: the caller's"


RELEASE = read_policy(
    {
        "name": "release what you grasp",
        "initial": "free",
        "bad": [],
        "pending": ["holding"],
        "transitions": [
            {"from": "free", "tool": "grasp", "result": {"required": ["grasp_id"]}, "to": "holding"}
        ],
    }
)


def test_a_cancel_holds_every_state_the_call_may_have_reached() -> None:
    # A grasp canceled in flight may have grasped and answered: the state its result reaches
    # is one the run may be in, an obligation a cancel read as an error would leave unnamed.
    problem = ROBOT.problem("pick")
    program = read_program("c1 = grasp(object_id=o, distance_m=d)\nreturn c1.grasp_id\n")

    async def canceled() -> asyncio.CancelledError:
        asked = asyncio.Event()

        async def grasp(**_: Any) -> Any:
            asked.set()
            await asyncio.sleep(3600)

        running = asyncio.create_task(
            arun(program, ROBOT.tools, problem.task, GIVEN, {"grasp": grasp}, policies=[RELEASE])
        )
        await asked.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as stopped:
            await running
        return stopped.value

    cancel = asyncio.run(canceled())
    left = "canceled at grasp: release what you grasp may hold holding"
    if sys.version_info < (3, 13):
        assert cancel.__notes__ == [left]
        return
    assert isinstance(cancel, CanceledRunError)
    assert cancel.run.stopped == left


@pytest.mark.parametrize("bound", ["timeout", "wait_for"])
def test_a_timeout_reads_a_canceled_run_as_the_cancel_it_is(bound: str) -> None:
    task = TASKS["settle a parcel"]
    program = read_program("c1 = find_parcel(tracking=tracking)\nreturn c1.parcel.parcel_id\n")

    async def find_parcel(**_: Any) -> Any:
        await asyncio.sleep(3600)

    async def bounded() -> None:
        running = arun(
            program, TOOLS, task, {"tracking": "AB123456789IT"}, {"find_parcel": find_parcel}
        )
        if bound == "wait_for":
            await asyncio.wait_for(running, 0.01)
            return
        async with asyncio.timeout(0.01):
            await running

    with pytest.raises(TimeoutError):
        asyncio.run(bounded())


ROBOT = read_library(Path(__file__).parent.parent / "examples" / "robot-skills")
GIVEN = {"o": "obj_1", "p": "obj_2", "a": "mug", "b": "bottle", "d": 0.4}
#: The robot's answers: a pose read per object, a detection per label, a scan near an object.
POSES = {"obj_1": 0.25, "obj_2": 0.5}
SEEN = {"mug": "obj_1", "bottle": "obj_2"}


def _robot(fails: dict[str, int] | None = None, *, found: bool = True) -> dict[str, Any]:
    """Return the robot's tools; ``fails`` names the call of a tool, counted from 1, that errs."""
    count: dict[str, int] = {}

    def answer(name: str, arguments: dict[str, Any]) -> Any:
        count[name] = count.get(name, 0) + 1
        if (fails or {}).get(name) == count[name]:
            message = "lost track"
            raise ToolError(message)
        target = arguments.get("object_id", "")
        return {
            "detect": lambda: {"object_id": SEEN[arguments["label"]], "found": found},
            "estimate_pose": lambda: {"distance_m": POSES[target]},
            "walk_to": lambda: {"object_id": target, "arrived": True},
            "grasp": lambda: {"grasp_id": "g_1"},
            "scan": lambda: {"items": [{"object_id": target, "distance_m": POSES[target]}]},
        }[name]()

    return {name: (lambda name=name, **a: answer(name, a)) for name in ROBOT.tools}


def _held(source: str, task: str = "pick, measured", **options: Any) -> Any:
    """Run a program on the robot under a task's flow rules."""
    problem = ROBOT.problem(task)
    tools = _robot(options.pop("fails", None), found=options.pop("found", True))
    flows = options.pop("flows", problem.flows)
    return run(
        read_program(source), ROBOT.tools, problem.task, GIVEN, tools, flows=flows, **options
    )


#: The grasps the verifier's names admit and the values refuse, each with the run's reason.
_STALE_AND_ELSEWHERE = [
    (
        "an error block grasps at the reading made before the walk",
        (
            "c1 = estimate_pose(object_id=o)\nc2 = walk_to(object_id=o)\ntry:\n"
            "    c1 = estimate_pose(object_id=o)\nexcept ToolError:\n"
            "    c3 = grasp(object_id=o, distance_m=c1.distance_m)\n    return c3.grasp_id\n"
            "c4 = grasp(object_id=o, distance_m=c1.distance_m)\nreturn c4.grasp_id\n"
        ),
        {"fails": {"estimate_pose": 2}},
        "c1.distance_m from estimate_pose was returned before walk_to, which may act",
    ),
    (
        "an error block grasps one object at another's reading",
        (
            "c1 = estimate_pose(object_id=o)\ntry:\n    c1 = estimate_pose(object_id=p)\n"
            "except ToolError:\n    c3 = grasp(object_id=p, distance_m=c1.distance_m)\n"
            "    return c3.grasp_id\nc4 = grasp(object_id=p, distance_m=c1.distance_m)\n"
            "return c4.grasp_id\n"
        ),
        {"fails": {"estimate_pose": 2}},
        "c1.distance_m from estimate_pose was returned for another object_id than grasp takes",
    ),
    (
        "a grasp reads a detection the program has since replaced",
        (
            "c1 = detect(label=a)\nc2 = estimate_pose(object_id=c1.object_id)\n"
            "c1 = detect(label=b)\n"
            "c3 = grasp(object_id=c1.object_id, distance_m=c2.distance_m)\nreturn c3.grasp_id\n"
        ),
        {},
        "c2.distance_m from estimate_pose was returned for another object_id than grasp takes",
    ),
    (
        "a branch rebinds the reading the other side grasps at",
        (
            "c1 = estimate_pose(object_id=o)\nc2 = detect(label=a)\nif c2.found in (True,):\n"
            "    c1 = estimate_pose(object_id=p)\n"
            "    c3 = grasp(object_id=p, distance_m=c1.distance_m)\n"
            "    return c3.grasp_id\nc4 = grasp(object_id=p, distance_m=c1.distance_m)\n"
            "return c4.grasp_id\n"
        ),
        {"found": False},
        "c1.distance_m from estimate_pose was returned for another object_id than grasp takes",
    ),
]


@pytest.mark.parametrize(
    ("source", "options", "reason"),
    [case[1:] for case in _STALE_AND_ELSEWHERE],
    ids=[case[0] for case in _STALE_AND_ELSEWHERE],
)
def test_a_run_refuses_the_grasp_a_flow_rule_refuses(
    source: str, options: dict[str, Any], reason: str
) -> None:
    """A run binds each name to the call that returned its value, on its own path.

    So it reads a fresh and keyed rule on the values: a reading made before a call that may act,
    or for another object than the grasp's, reaches the grasp on no path, the grasp is never made,
    and the run names the rule.
    """
    ran = _held(source, **options)
    assert ran.outcome == "refused"
    assert ran.why == Refusal("flow", "grasp")
    assert ran.refused == f"flow measured: {reason}"


def test_a_run_admits_a_value_from_a_source_fresh_and_keyed() -> None:
    # The controls: the branch's other side, the error block not entered, a reading made last.
    sides = (
        "c1 = estimate_pose(object_id=o)\nc2 = detect(label=a)\nif c2.found in (True,):\n"
        "    c1 = estimate_pose(object_id=p)\n"
        "    c3 = grasp(object_id=p, distance_m=c1.distance_m)\n"
        "    return c3.grasp_id\nc4 = grasp(object_id=p, distance_m=c1.distance_m)\n"
        "return c4.grasp_id\n"
    )
    assert _held(sides).value == "g_1"
    assert _held(_STALE_AND_ELSEWHERE[0][1]).value == "g_1"
    walked = (
        "c1 = walk_to(object_id=o)\nc2 = estimate_pose(object_id=c1.object_id)\n"
        "c3 = grasp(object_id=o, distance_m=c2.distance_m)\nreturn c3.grasp_id\n"
    )
    assert _held(walked).value == "g_1"


def test_a_source_that_acts_answers_with_a_fresh_value() -> None:
    # A call that may act reports the world after its own act, as the proxy keeps its answer.
    arrived = read_flow(
        {
            "name": "arrived",
            "sources": ["walk_to"],
            "sink": {"tool": "grasp", "argument": "object_id"},
            "only": True,
            "fresh": True,
        }
    )
    walked = "c1 = walk_to(object_id=o)\nc2 = grasp(object_id=c1.object_id, distance_m=d)\n"
    assert _held(walked + "return c2.grasp_id\n", flows=[arrived]).value == "g_1"
    again = walked.replace("c2 = grasp", "c3 = walk_to(object_id=p)\nc2 = grasp")
    assert _held(again + "return c2.grasp_id\n", flows=[arrived]).refused == (
        "flow arrived: c1.object_id from walk_to was returned before walk_to, which may act"
    )


def test_a_scanned_item_is_keyed_by_the_scan_that_returned_it() -> None:
    near = (
        "c1 = scan(object_id={})\nfor it in c1.items:\n"
        "    c2 = grasp(object_id=o, distance_m=it.distance_m)\nstop(c1)\n"
    )
    assert _held(near.format("o"), "pick, scanned").outcome == "stopped"
    other = _held(near.format("p"), "pick, scanned")
    assert other.refused == (
        "flow scanned: it.distance_m from scan was returned for another object_id than grasp takes"
    )


def test_a_rule_holds_every_origin_it_names_and_admits_its_endorsed_set() -> None:
    plain = "c1 = grasp(object_id=o, distance_m={})\nreturn c1.grasp_id\n"
    measured = ROBOT.flows["measured"]
    assert _held(plain.format("d")).refused == "flow measured: d from d reaches grasp.distance_m"
    assert _held(plain.format("0.4")).refused == (
        "flow measured: the literal 0.4 reaches grasp.distance_m"
    )
    endorsed = read_flow(
        {
            "name": "near",
            "sources": ["estimate_pose"],
            "sink": {"tool": "grasp", "argument": "distance_m"},
            "only": True,
            "endorsed": {"maximum": 0.5},
        }
    )
    assert _held(plain.format("0.4"), flows=[endorsed]).value == "g_1"
    assert _held(plain.format("0.6"), flows=[endorsed]).outcome == "refused"
    # A rule naming its sources alone refuses their values, and admits every other.
    untrusted = read_flow(
        {
            "name": "untrusted",
            "sources": ["estimate_pose"],
            "sink": {"tool": measured.tool, "argument": measured.argument},
        }
    )
    read = (
        "c1 = estimate_pose(object_id=o)\n"
        "c2 = grasp(object_id=o, distance_m=c1.distance_m)\nreturn c2.grasp_id\n"
    )
    assert _held(read, flows=[untrusted]).refused == (
        "flow untrusted: c1.distance_m from estimate_pose reaches grasp.distance_m"
    )
    assert _held(plain.format("d"), flows=[untrusted]).value == "g_1"
    assert _held(plain.format("0.4"), flows=[untrusted]).value == "g_1"


def test_an_implicit_rule_refuses_a_sink_under_a_test_on_its_source() -> None:
    implicit = read_flow(
        {
            "name": "steered",
            "sources": ["detect"],
            "sink": {"tool": "grasp", "argument": "object_id"},
            "implicit": True,
        }
    )
    tested = (
        "c1 = detect(label=a)\nif c1.found in (True,):\n    c2 = grasp(object_id=o, distance_m=d)\n"
        "    return c2.grasp_id\nstop(c1)\n"
    )
    assert (
        _held(tested, flows=[implicit]).refused == "flow steered: grasp runs under a test on detect"
    )
    # A rule on another tool's sink is passed over, and each origin tested is named.
    walked = read_flow(
        {
            "name": "walked",
            "sources": ["detect"],
            "sink": {"tool": "walk_to", "argument": "object_id"},
            "implicit": True,
        }
    )
    both = read_flow(
        {
            "name": "steered",
            "sources": ["detect", "a"],
            "sink": {"tool": "grasp", "argument": "object_id"},
            "implicit": True,
        }
    )
    nested = (
        'c1 = detect(label=a)\nif a in ("mug",):\n    if c1.found in (True,):\n'
        "        c2 = grasp(object_id=o, distance_m=d)\n        return c2.grasp_id\n"
        "    stop(c1)\nstop(c1)\n"
    )
    assert _held(nested, flows=[walked, both]).refused == (
        "flow steered: grasp runs under a test on a, detect"
    )
    # What follows a loop runs only where no iteration ended the run: under each test a path of
    # the body ending the run is under, the array's among them, as the verifier reads it.
    scanned = read_flow(
        {
            "name": "steered",
            "sources": ["scan"],
            "sink": {"tool": "grasp", "argument": "object_id"},
            "implicit": True,
        }
    )
    after = "c3 = grasp(object_id=o, distance_m=d)\nreturn c3.grasp_id\n"
    scanning = "c1 = scan(object_id=o)\nfor it in c1.items:\n"
    ending = f"{scanning}    if it.distance_m in (0,):\n        stop(c1)\n{after}"
    assert _held(ending, flows=[scanned]).refused == "flow steered: grasp runs under a test on scan"
    assert _held(ending, flows=[implicit]).value == "g_1"
    # A body no path of which ends the run tells nothing of the array by being run out, and an
    # item, an object, is never 0: no run stops there.
    looped = f"{scanning}    c2 = detect(label=a)\n{after}"
    assert _held(looped, flows=[scanned]).value == "g_1"
    unreached = f"{scanning}    if it in (0,):\n        stop(c1)\n{after}"
    assert _held(unreached, flows=[scanned]).value == "g_1"


def test_an_awaited_run_holds_the_same_rules() -> None:
    problem = ROBOT.problem("pick, measured")
    source, reason = _STALE_AND_ELSEWHERE[0][1], _STALE_AND_ELSEWHERE[0][3]
    tools = _robot({"estimate_pose": 2})
    ran = asyncio.run(
        arun(read_program(source), ROBOT.tools, problem.task, GIVEN, tools, flows=problem.flows)
    )
    assert ran.refused == f"flow measured: {reason}"


def test_a_run_not_enforced_records_each_broken_rule_and_goes_on() -> None:
    ran = _held(_STALE_AND_ELSEWHERE[0][1], fails={"estimate_pose": 2}, enforce=False)
    assert ran.outcome == "returned"
    assert ran.broken == (f"flow measured: {_STALE_AND_ELSEWHERE[0][3]}",)


def test_a_broken_flow_rule_is_blamed_on_the_proof_it_breaks() -> None:
    ran = _held(_STALE_AND_ELSEWHERE[2][1])
    assert blame(ran, ROBOT.tools, proven=True) == (
        "a flow rule the verification proved broke: a defect to report"
    )
    assert (
        blame(ran, ROBOT.tools, proven=False) == "a flow rule no link of the program proves broke"
    )


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (ToolError("dropped"), "stopped"),
        (UnansweredError("grasp did not answer: timed out"), "refused"),
    ],
    ids=["answered", "unanswered"],
)
def test_a_call_no_result_answered_may_have_reached_any_state(
    error: ToolError, outcome: str
) -> None:
    """A grasp that timed out may have grasped and answered, its result lost.

    An error the tool answered with is no result, so no transition reading one is taken; a call
    no result answered holds every state it may have reached, and the stop it falls into leaves
    `holding` owed, which ends the run.
    """
    problem = ROBOT.problem("pick")
    program = read_program(
        "try:\n    c1 = grasp(object_id=o, distance_m=d)\nexcept ToolError:\n    stop(o)\n"
        "return c1.grasp_id\n"
    )

    def grasp(**_: Any) -> Any:
        raise error

    ran = run(program, ROBOT.tools, problem.task, GIVEN, {"grasp": grasp}, policies=[RELEASE])
    assert ran.outcome == outcome
    if outcome == "refused":
        assert ran.why == Refusal("policy", lost="grasp")
        assert "holding" in (ran.refused or "")


def test_a_call_no_result_answered_into_a_bad_state_ends_the_run() -> None:
    dropped = read_policy(
        {
            "name": "never drop",
            "initial": "free",
            "bad": ["dropped"],
            "transitions": [
                {
                    "from": "free",
                    "tool": "grasp",
                    "result": {"required": ["grasp_id"]},
                    "to": "dropped",
                }
            ],
        }
    )
    program = read_program(
        "try:\n    c1 = grasp(object_id=o, distance_m=d)\nexcept ToolError:\n    stop(o)\n"
        "return c1.grasp_id\n"
    )

    def grasp(**_: Any) -> Any:
        message = "grasp did not answer"
        raise UnansweredError(message)

    task = ROBOT.problem("pick").task
    ran = run(program, ROBOT.tools, task, GIVEN, {"grasp": grasp}, policies=[dropped])
    assert ran.why == Refusal("policy", "grasp")
    assert ran.refused == "never drop: grasp may have returned into dropped"


REFUND = read_contract(
    {
        "name": "get_refund",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"amount": {"type": "integer"}},
            "required": ["amount"],
        },
    }
)
REFUNDED = read_task("refund", {"order_id": {"type": "string"}}, {"type": "integer"})


@pytest.mark.parametrize(
    ("raised", "texts", "kept"),
    [
        (
            ToolError("order 0 has no refund"),
            {"get_refund": {"enum": ["order 0 has no refund"]}},
            True,
        ),
        (ToolError("order 0 has no refund"), None, False),
        (
            ToolError("token sk-123 expired"),
            {"get_refund": {"enum": ["order 0 has no refund"]}},
            False,
        ),
        (
            UnansweredError("order 0 has no refund"),
            {"get_refund": {"enum": ["order 0 has no refund"]}},
            False,
        ),
    ],
    ids=["listed", "no-set", "outside", "unanswered"],
)
def test_a_run_keeps_an_error_s_text_inside_its_set(
    raised: ToolError, texts: dict[str, Any] | None, *, kept: bool
) -> None:
    """An error no block handles ends the run with its text where the library lists it.

    No contract bounds what a server writes in an error, so the text is kept as a proxy passes
    one on: only inside the set ``"errorTexts"`` names for the tool, and never for a call no
    result answered, whose message is the client's.
    """
    program = read_program("c1 = get_refund(order_id=order_id)\nreturn c1.amount\n")

    def get_refund(**_: Any) -> Any:
        raise raised

    ran = run(
        program,
        {"get_refund": REFUND},
        REFUNDED,
        {"order_id": "0"},
        {"get_refund": get_refund},
        error_texts=texts,
    )
    assert ran.outcome == "error"
    assert ran.error == ("order 0 has no refund" if kept else None)


def test_a_run_s_flow_refusal_carries_the_rule_s_reason() -> None:
    reasoned = read_flow(
        {
            "name": "measured",
            "sources": ["estimate_pose"],
            "sink": {"tool": "grasp", "argument": "distance_m"},
            "only": True,
            "reason": "grasp only at a distance the pose measured",
        }
    )
    ran = _held("c1 = grasp(object_id=o, distance_m=d)\nreturn c1.grasp_id\n", flows=[reasoned])
    assert ran.refused == (
        "flow measured: d from d reaches grasp.distance_m: grasp only at a distance the pose "
        "measured"
    )


#: A robot that asks before it walks, and a yes held for 120 seconds.
WALKING = {
    contract.name: contract
    for contract in map(
        read_contract,
        [
            {
                "name": name,
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {"status": {"enum": answers}},
                    "required": ["status"],
                },
            }
            for name, answers in (("confirm", ["yes"]), ("look", ["ok"]), ("walk", ["walked"]))
        ],
    )
}
CONSENT: dict[str, Any] = {
    "name": "consent",
    "initial": "unasked",
    "bad": ["violated"],
    "transitions": [
        {
            "from": "unasked",
            "tool": "confirm",
            "result": {"properties": {"status": {"const": "yes"}}},
            "to": "yes",
        },
        {"from": "unasked", "tool": "walk", "to": "violated"},
        {"from": "yes", "after_s": 120, "to": "unasked"},
    ],
}
ASKED = "c1 = confirm()\nc2 = look()\nc3 = walk()\nreturn c3\n"
ANYTHING = read_task("t", {}, True)


class _Waiting:
    """Tools whose `look` takes ``seconds`` by a clock of their own."""

    def __init__(self, seconds: float) -> None:
        self.now, self.seconds = 0.0, seconds
        self.tools = {"confirm": self.confirm, "look": self.look, "walk": self.walk}

    def clock(self) -> float:
        return self.now

    def confirm(self) -> dict[str, str]:
        return {"status": "yes"}

    def look(self) -> dict[str, str]:
        self.now += self.seconds
        return {"status": "ok"}

    def walk(self) -> dict[str, str]:
        return {"status": "walked"}


def _awaited(*given: Any, **rules: Any) -> Run:
    return asyncio.run(arun(*given, **rules))


@pytest.mark.parametrize("runner", [run, _awaited])
def test_a_walk_after_the_yes_lapsed_is_refused_by_the_policy(runner: Callable[..., Run]) -> None:
    policy, program = read_policy(CONSENT), read_program(ASKED)
    assert verify(program, WALKING, ANYTHING, policies=[policy]).verified

    def ran(seconds: float) -> Run:
        waiting = _Waiting(seconds)
        rules: RunRules = {"policies": [policy], "clock": waiting.clock}
        return runner(program, WALKING, ANYTHING, {}, waiting.tools, **rules)

    assert ran(119).ok
    late = ran(120)
    assert late.refused == "consent: walk reached violated"
    assert late.why == Refusal("policy", "walk", lapsed=True)
    assert blame(late, WALKING, proven=True) == (
        "the run reached the call to walk after the lapse its proof assumed: the caller's timing"
    )


def test_a_policy_its_own_calls_break_is_no_lapse_s() -> None:
    program = read_program("c1 = walk()\nreturn c1\n")
    waiting = _Waiting(0)
    ran = run(
        program,
        WALKING,
        ANYTHING,
        {},
        waiting.tools,
        policies=[read_policy(CONSENT)],
        clock=waiting.clock,
    )
    assert ran.why == Refusal("policy", "walk")
    assert blame(ran, WALKING, proven=False) == "a policy no link of the program proves broke"


def test_a_policy_broken_from_either_state_an_error_leaves_is_no_lapse_s() -> None:
    # The confirmation may not have acted, so the walk breaks the policy with no lapse read.
    told = {
        **CONSENT,
        "transitions": [
            {"from": "unasked", "tool": "confirm", "to": "yes"},
            *CONSENT["transitions"][1:],
        ],
    }

    def failing() -> Any:
        raise ToolError

    ran = run(
        read_program(
            "try:\n    c1 = confirm()\nexcept ToolError:\n    c2 = walk()\n    return c2\n"
            "return c1\n"
        ),
        WALKING,
        ANYTHING,
        {},
        _Waiting(0).tools | {"confirm": failing},
        policies=[read_policy(told)],
        clock=lambda: 0.0,
    )
    assert ran.why == Refusal("policy", "walk")


def test_a_run_that_ends_past_a_deadline_is_the_caller_s_timing() -> None:
    due = {
        **CONSENT,
        "transitions": [
            *CONSENT["transitions"][:2],
            {"from": "yes", "after_s": 5, "to": "violated"},
        ],
    }
    waiting = _Waiting(0)

    def slow() -> float:
        waiting.now += 2
        return waiting.now

    ran = run(
        read_program("c1 = confirm()\nc2 = look()\nreturn c2\n"),
        WALKING,
        ANYTHING,
        {},
        waiting.tools,
        policies=[read_policy(due)],
        clock=slow,
        enforce=True,
    )
    assert ran.why is not None
    assert ran.why.lapsed
    assert ran.refused == "consent: a state lapsed into violated"
    cause = blame(ran, WALKING, proven=True)
    assert cause is not None
    assert cause.endswith("after the lapse its proof assumed: the caller's timing")


def test_a_rule_a_run_does_not_take_is_refused_by_its_name() -> None:
    misspelled: Any = {"policy": [read_policy(CONSENT)]}
    with pytest.raises(TypeError, match="policy"):
        run(read_program(ASKED), WALKING, ANYTHING, {}, _Waiting(0).tools, **misspelled)


def test_the_rules_a_runner_reads_are_the_rules_a_run_takes() -> None:
    # A run's rules are named twice, as the keywords a caller passes and with their defaults.
    assert set(inspect.signature(run_module._ruled).parameters) == RunRules.__optional_keys__


#: Two policies a parcel's lookup breaks.
UNFOUND = [
    read_policy(
        {
            "name": name,
            "initial": "start",
            "bad": ["violated"],
            "transitions": [{"from": "start", "tool": "find_parcel", "to": "violated"}],
        }
    )
    for name in ("parcels are not looked up", "tracking numbers are not read")
]


def test_a_run_not_enforced_records_every_policy_a_call_breaks_and_goes_on() -> None:
    made: list[str] = []
    tools = _recording(
        {"find_parcel": {"parcel": FOUND}, "book_return": {"label_id": "lbl_1"}}, made
    )
    ran = run(
        GUARDED, TOOLS, TASKS["return a parcel"], INPUTS, tools, policies=UNFOUND, enforce=False
    )
    assert ran.broken == tuple(f"{policy.name}: find_parcel reached violated" for policy in UNFOUND)
    assert (ran.outcome, ran.value, made) == ("returned", "lbl_1", ["find_parcel", "book_return"])


def test_a_run_not_enforced_records_each_bad_input_and_ends_reading_one_not_given() -> None:
    # Each input is checked before any call, and the call reading the one not given ends the run.
    inputs = {"tracking": {"type": "string"}, "note": {"type": "string"}}
    task = read_task("a parcel's id", inputs, {"type": "string"})
    made: list[str] = []
    tools = _recording({"find_parcel": {"parcel": FOUND}}, made)
    program = read_program("c1 = find_parcel(tracking=tracking)\nreturn c1.parcel.parcel_id\n")
    ran = run(program, TOOLS, task, {"note": 5}, tools, enforce=False)
    assert ran.broken == (
        "the input tracking the task names is not given",
        "the input note lies outside the task's (type string)",
        "tracking is no value the run holds",
    )
    assert (ran.refused, ran.why, made) == (
        "tracking is no value the run holds",
        Refusal("read"),
        [],
    )
    assert (
        blame(ran, TOOLS, proven=False)
        == "a value the program reads no link of the program proves broke"
    )


def test_a_run_not_enforced_records_every_input_its_return_is_not_read_from() -> None:
    task = read_task(
        "pick", OBJECT | {"label": {"type": "string"}}, PICKED, reads=["object_id", "label"]
    )
    program = read_program(
        'c1 = pose()\nc3 = grasp(distance=c1.distance, hand="left")\nreturn c3.status\n'
    )
    calls: list[str] = []
    ran = run(
        program, PICKING, task, {"object_id": "mug", "label": "cup"}, _picking(calls), enforce=False
    )
    assert ran.broken == (
        "return c3.status is not read from label",
        "return c3.status is not read from object_id",
    )
    assert (ran.outcome, ran.ok, ran.value, calls) == (
        "returned",
        False,
        "grasped",
        ["pose", "grasp"],
    )


def test_a_run_not_enforced_records_every_rule_of_its_task_a_call_breaks() -> None:
    task = read_task(
        "pick", OBJECT, PICKED, constants={"grasp": {"hand": "left"}}, fresh={"grasp": ["distance"]}
    )
    program = read_program(
        "c1 = pose(object_id=object_id)\nc2 = walk_to()\n"
        'c3 = grasp(distance=c1.distance, hand="right")\nreturn c3.status\n'
    )
    calls: list[str] = []
    ran = run(program, PICKING, task, {"object_id": "mug"}, _picking(calls), enforce=False)
    assert ran.broken == (
        "grasp.hand is not the task's 'left'",
        "grasp.distance reads c1.distance, returned before walk_to",
    )
    assert (ran.outcome, calls) == ("returned", ["pose", "walk_to", "grasp"])


def test_a_reading_made_after_the_last_call_that_may_act_is_fresh() -> None:
    task = read_task("pick", OBJECT, PICKED, fresh={"grasp": ["distance"]})
    program = read_program(
        "c2 = walk_to()\nc1 = pose(object_id=object_id)\n"
        'c3 = grasp(distance=c1.distance, hand="left")\nreturn c3.status\n'
    )
    calls: list[str] = []
    ran = run(program, PICKING, task, {"object_id": "mug"}, _picking(calls))
    assert (ran.outcome, ran.broken, calls) == ("returned", (), ["walk_to", "pose", "grasp"])
    assert blame(ran, PICKING, proven=True) is None


#: The picking tools with a walk to an object.
ARRIVING = PICKING | {
    "walk_to": _robot_call("walk_to", OBJECT, {"arrived": {"type": "boolean"}}, acts=True)
}
#: After a walk that arrived, the pose of the object walked to is within reach.
REACHED = read_postcondition(
    {
        "after": "walk_to",
        "when": {"properties": {"arrived": {"const": True}}, "required": ["arrived"]},
        "read": "pose",
        "with": {"object_id": "object_id"},
        "shows": {"properties": {"distance": {"maximum": 0.6}}, "required": ["distance"]},
    },
    ARRIVING,
)


@pytest.mark.parametrize("enforce", [True, False], ids=["enforced", "not-enforced"])
def test_a_read_outside_what_a_postcondition_shows_is_recorded(*, enforce: bool) -> None:
    task = read_task("a distance", OBJECT, {"type": "number"})
    program = read_program(
        "c1 = walk_to(object_id=object_id)\nc2 = pose(object_id=object_id)\nreturn c2.distance\n"
    )
    answers = {"walk_to": {"arrived": True}, "pose": {"distance": 5.0}}
    tools = {name: (lambda name=name, **_: answers[name]) for name in answers}
    rules: RunRules = {"postconditions": [REACHED], "enforce": enforce}
    ran = run(program, ARRIVING, task, {"object_id": "mug"}, tools, **rules)
    broken = f"pose returned a value outside {REACHED.name} (distance: maximum 0.6)"
    assert ran.broken == (broken,)
    if enforce:
        assert (ran.refused, ran.why) == (broken, Refusal("postcondition", "pose"))
    else:
        assert (ran.outcome, ran.value) == ("returned", 5.0)


@pytest.mark.parametrize("subclass", [True, False], ids=["3.13-on", "3.11-and-3.12"])
def test_a_canceled_run_raises_the_cancel_its_interpreter_s_timeouts_read(
    monkeypatch: pytest.MonkeyPatch, *, subclass: bool
) -> None:
    # Where timeouts read no subclass of the cancel as theirs, the cancel itself is raised, its
    # note naming what the run left; elsewhere the subclass carries the run. Each reading is held
    # on every interpreter, whichever its own timeouts take.
    monkeypatch.setattr(run_module, "_SUBCLASS_CANCELS", subclass)
    program = read_program("c1 = find_parcel(tracking=tracking)\nreturn c1.parcel.parcel_id\n")

    async def canceled() -> asyncio.CancelledError:
        asked = asyncio.Event()

        async def find_parcel(**_: Any) -> Any:
            asked.set()
            await asyncio.Event().wait()

        running = asyncio.create_task(
            arun(program, TOOLS, AN_ID, INPUTS, {"find_parcel": find_parcel}, policies=[OWED])
        )
        await asked.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as stopped:
            await running
        return stopped.value

    cancel = asyncio.run(canceled())
    left = "canceled at find_parcel: every notice is answered may hold owed"
    if subclass:
        assert isinstance(cancel, CanceledRunError)
        assert cancel.run.stopped == left
        return
    assert type(cancel) is asyncio.CancelledError
    assert cancel.__notes__ == [left]


@pytest.mark.parametrize(
    ("goal", "asserted", "keywords"),
    [
        ({"enum": ["abc"]}, False, 'enum ["abc"]'),
        ({"type": "string", "pattern": "^a", "minLength": 5}, False, "minLength 5; pattern"),
        ({"type": "string", "format": "email"}, True, "format email"),
        ({"type": "string", "format": "uri"}, True, "format uri"),
    ],
    ids=["enum", "length-and-pattern", "format-asserted", "uri-asserted"],
)
def test_a_value_returned_outside_the_goal_is_refused_by_each_keyword_it_fails(
    goal: dict[str, Any], *, asserted: bool, keywords: str
) -> None:
    program = read_program("c1 = get(id=id)\nreturn c1.v\n")
    task = read_task("get one", {"id": {"type": "string"}}, goal, assert_format=asserted)
    ran = run(program, {"get": GET}, task, {"id": "abc"}, {"get": lambda **_: {"v": "zz"}})
    assert ran.refused == f"returned a value outside the goal ({keywords})"


@pytest.mark.parametrize(
    ("result", "detail"),
    [
        ({"v": 5}, "v: type string"),
        ({"w": "x"}, "v: required; *: additionalProperties"),
        (7, "type object"),
    ],
    ids=["a-field-of-another-type", "a-key-it-closes-out", "no-record"],
)
def test_a_result_outside_its_contract_is_refused_by_each_keyword_at_its_place(
    result: Any, detail: str
) -> None:
    """Each failure names its keyword at its place, a key the contract does not name written
    `*`."""
    program = read_program("c1 = get(id=id)\nreturn c1.v\n")
    task = read_task("get one", {"id": {"type": "string"}}, {"type": "string"})
    ran = run(program, {"get": GET}, task, {"id": "abc"}, {"get": lambda **_: result})
    assert ran.refused == f"get returned a value outside its contract ({detail})"


def test_a_fresh_rule_naming_what_withdraws_names_it_in_its_refusal() -> None:
    """Under a rule naming `walk_to` as what withdraws a reading, a grasp at a reading made
    before a walk is refused for the walk the rule names, not for a call that may act."""
    problem = ROBOT.problem("pick, measured")
    named = [
        replace(flow, withdrawn_by=frozenset({"walk_to"})) if flow.fresh else flow
        for flow in problem.flows
    ]
    source = (
        "c1 = estimate_pose(object_id=o)\nc2 = walk_to(object_id=o)\n"
        "c4 = grasp(object_id=o, distance_m=c1.distance_m)\nreturn c4.grasp_id\n"
    )
    ran = _held(source, flows=named)
    assert ran.refused == (
        "flow measured: c1.distance_m from estimate_pose was returned before walk_to, "
        "which the rule names"
    )


@pytest.mark.parametrize(
    ("inputs", "asserted", "refused"),
    [
        (
            {"a": {"k": "x"}, "b": "s"},
            False,
            "the input a lies outside the task's (k: type integer)",
        ),
        ({"a": "not-mail", "b": "s"}, True, "the input a lies outside the task's (format email)"),
        ({"a": {"k": 1}, "b": 5}, False, "the input b lies outside the task's (type string)"),
    ],
    ids=["a-field-of-another-type", "a-format-asserted", "past-an-input-inside"],
)
def test_an_input_outside_the_task_s_set_is_refused_by_each_keyword_at_its_place(
    inputs: dict[str, Any], *, asserted: bool, refused: str
) -> None:
    held = {"type": "object", "properties": {"k": {"type": "integer"}}}
    first = {"type": "string", "format": "email"} if asserted else held
    task = read_task(
        "t", {"a": first, "b": {"type": "string"}}, {"type": "string"}, assert_format=asserted
    )
    assert run(read_program("return b\n"), {}, task, inputs, {}).refused == refused


def test_a_run_holds_each_fresh_argument_of_each_call_past_those_of_other_tools() -> None:
    """`pose`'s fresh argument is another tool's at the grasp, and the distance was read
    before the walk; the hand passed is the task's own constant, which breaks nothing."""
    task = read_task(
        "pick",
        OBJECT,
        PICKED,
        constants={"grasp": {"hand": "left"}},
        fresh={"pose": ["object_id"], "grasp": ["distance"]},
    )
    program = read_program(
        "c1 = pose(object_id=object_id)\nc2 = walk_to()\n"
        'c3 = grasp(distance=c1.distance, hand="left")\nreturn c3.status\n'
    )
    calls: list[str] = []
    ran = run(program, PICKING, task, {"object_id": "mug"}, _picking(calls), enforce=False)
    assert ran.broken == ("grasp.distance reads c1.distance, returned before walk_to",)


def test_each_fresh_argument_a_call_passes_a_constant_is_named_no_reading() -> None:
    task = read_task("pick", OBJECT, PICKED, fresh={"grasp": ["distance", "hand"]})
    program = read_program('c3 = grasp(distance=0.4, hand="left")\nreturn c3.status\n')
    calls: list[str] = []
    ran = run(program, PICKING, task, {"object_id": "mug"}, _picking(calls), enforce=False)
    assert ran.broken == (
        "grasp.distance is a constant, no reading",
        "grasp.hand is a constant, no reading",
    )


def test_a_fresh_argument_of_one_tool_holds_no_call_to_another_taking_one_of_its_name() -> None:
    """`pose.x` is read fresh; `take` takes an `x` too, which the task reads at no time, so a
    take on a reading made before the act breaks nothing."""
    tools = {
        "look": _robot_call("look", {}, {"v": {"type": "string"}}, acts=False),
        "act": _robot_call("act", {}, {"done": {"type": "boolean"}}, acts=True),
        "pose": _robot_call(
            "pose", {"x": {"type": "string"}}, {"d": {"type": "number"}}, acts=False
        ),
        "take": _robot_call(
            "take", {"x": {"type": "string"}}, {"ok": {"type": "boolean"}}, acts=True
        ),
    }
    answers = {"look": {"v": "a"}, "act": {"done": True}, "pose": {"d": 1.0}, "take": {"ok": True}}
    drivers = {name: (lambda name=name, **_: answers[name]) for name in answers}
    task = read_task("t", {}, {"type": "boolean"}, fresh={"pose": ["x"]})
    program = read_program("c1 = look()\nc2 = act()\nc3 = take(x=c1.v)\nreturn c3.ok\n")
    ran = run(program, tools, task, {}, drivers, enforce=False)
    assert (ran.outcome, ran.broken) == ("returned", ())


@pytest.mark.skipif(sys.version_info < (3, 13), reason="3.11 and 3.12 raise the cancel itself")
@pytest.mark.parametrize(
    ("named", "left"),
    [
        ((), "no obligation left pending"),
        (
            ("every notice is answered", "every notice is read"),
            "every notice is answered may hold owed; every notice is read may hold owed",
        ),
    ],
    ids=["no-policy", "two-policies"],
)
def test_a_cancel_names_each_obligation_it_leaves_pending_or_none(
    named: tuple[str, ...], left: str
) -> None:
    task = TASKS["settle a parcel"]
    program = read_program(
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = notify(email=c1.parcel.contact)\n"
        "return c2.notice_id\n"
    )

    async def find_parcel(**_: Any) -> Any:
        return {"parcel": PARCEL}

    async def canceled() -> BaseException:
        asked = asyncio.Event()

        async def notify(**_: Any) -> Any:
            asked.set()
            await asyncio.sleep(3600)

        drivers = {"find_parcel": find_parcel, "notify": notify}
        inputs = {"tracking": "AB123456789IT"}
        policies = [replace(OWED, name=name) for name in named]
        running = asyncio.create_task(
            arun(program, TOOLS, task, inputs, drivers, policies=policies)
        )
        await asked.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as stopped:
            await running
        return stopped.value

    cancel = asyncio.run(canceled())
    assert isinstance(cancel, CanceledRunError)
    assert cancel.run.stopped == f"canceled at notify: {left}"


def test_a_cancel_a_tool_answers_ends_the_run_at_once() -> None:
    """A tool that answers in place of raising the cancel again leaves none to raise."""
    program = read_program("c1 = find_parcel(tracking=tracking)\nreturn c1.parcel.parcel_id\n")

    async def canceled() -> bool:
        asked = asyncio.Event()

        async def find_parcel(**_: Any) -> Any:
            asked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return {"parcel": PARCEL}

        running = asyncio.create_task(
            arun(program, TOOLS, AN_ID, INPUTS, {"find_parcel": find_parcel})
        )
        await asked.wait()
        running.cancel()
        for _ in range(10):
            await asyncio.sleep(0)
        at_once = running.done()
        with pytest.raises(asyncio.CancelledError):
            await running
        return at_once

    assert asyncio.run(canceled())


def test_a_run_no_task_drives_is_run_as_one_nothing_cancels() -> None:
    program = read_program("c1 = find_parcel(tracking=tracking)\nreturn c1.parcel.parcel_id\n")

    async def session() -> Run:
        ended: asyncio.Future[Run] = asyncio.get_running_loop().create_future()

        def driven() -> None:
            drivers = {"find_parcel": lambda **_: {"parcel": PARCEL}}
            with pytest.raises(StopIteration) as stopped:
                arun(program, TOOLS, AN_ID, INPUTS, drivers).send(None)
            ended.set_result(stopped.value.value)

        asyncio.get_running_loop().call_soon(driven)
        return await ended

    ran = asyncio.run(session())
    assert (ran.outcome, ran.value) == ("returned", PARCEL["parcel_id"])


def test_a_lapse_reached_at_the_run_s_end_is_the_caller_s_timing() -> None:
    ended = Run(None, None, (), "a lapse came due", Refusal("policy", None, lapsed=True))
    assert blame(ended, TOOLS, proven=True) == (
        "the run reached its end after the lapse its proof assumed: the caller's timing"
    )


def test_a_retried_call_no_result_answered_once_may_have_reached_any_state() -> None:
    """The first grasp times out and the retries are answered with errors: the grasp may have
    held the object all along, so the stop leaves `holding` owed, which ends the run."""
    problem = ROBOT.problem("pick")
    program = read_program(
        "try:\n    c1 = retry(grasp(object_id=o, distance_m=d))\nexcept ToolError:\n    stop(o)\n"
        "return c1.grasp_id\n"
    )
    errors: list[ToolError] = [UnansweredError("grasp did not answer: timed out")]

    def grasp(**_: Any) -> Any:
        raise errors.pop() if errors else ToolError("dropped")

    tools = {"grasp": grasp}
    ran = run(
        program, ROBOT.tools, problem.task, GIVEN, tools, policies=[RELEASE], pause=lambda _: 0
    )
    assert (ran.outcome, ran.why) == ("refused", Refusal("policy", lost="grasp"))
    assert ran.refused == "release what you grasp: the run ended in holding"


def test_a_zero_pause_between_tries_takes_no_turn_of_the_event_loop() -> None:
    """Two runs retry a call with no pause between tries: the first makes all its calls before
    the second makes any, since a run awaits nothing it is not given to await."""
    made: list[str] = []

    def busy(name: str) -> Callable[..., Any]:
        inner = _busy_twice()

        def find_parcel(**arguments: Any) -> Any:
            made.append(name)
            return inner(**arguments)

        return find_parcel

    async def both() -> list[Run]:
        return list(
            await asyncio.gather(
                *(
                    arun(
                        RETRIED,
                        TOOLS,
                        AN_ID,
                        INPUTS,
                        {"find_parcel": busy(name)},
                        pause=lambda _: 0,
                    )
                    for name in "ab"
                )
            )
        )

    ended = asyncio.run(both())
    assert [one.outcome for one in ended] == ["returned", "returned"]
    assert made == ["a", "a", "a", "b", "b", "b"]


def test_a_result_its_caller_refused_is_the_run_s_one_broken_check() -> None:
    def find_parcel(**_: Any) -> Any:
        tool = "find_parcel"
        raise RefusedResultError(tool)

    ended = run(RETRIED, TOOLS, AN_ID, INPUTS, {"find_parcel": find_parcel}, pause=lambda _: 0)
    refused = "find_parcel returned a value outside its contract, refused by its caller"
    assert (ended.refused, ended.broken) == (refused, (refused,))
    assert ended.why == Refusal("result", "find_parcel")


def test_a_run_names_the_format_an_argument_breaks_where_its_contract_asserts_formats() -> None:
    email = {"type": "string", "format": "email"}
    send = read_contract(
        {
            "name": "send",
            "inputSchema": {"type": "object", "properties": {"to": email}, "required": ["to"]},
            "outputSchema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
        },
        assert_format=True,
    )
    task = read_task("send", {"to": {"type": "string"}}, {"type": "boolean"})
    program = read_program("c1 = send(to=to)\nreturn c1.ok\n")
    ended = run(program, {"send": send}, task, {"to": "plain"}, {"send": lambda **_: {"ok": True}})
    assert ended.refused == "send refuses its arguments (to: format email)"
    assert ended.why == Refusal("arguments", "send")


def _act(*, asserted: bool = False) -> dict[str, Contract]:
    """Return `act`, taking nothing and returning `to`, an email, annotated as nothing."""
    output = {
        "type": "object",
        "properties": {"to": {"type": "string", "format": "email"}},
        "required": ["to"],
    }
    spec = {"name": "act", "inputSchema": {"type": "object"}, "outputSchema": output}
    return {"act": read_contract(spec, assert_format=asserted)}


#: A destructive call's result, read or lost, leads to `harmed`.
HARMING = read_policy(
    {
        "name": "harm",
        "initial": "s",
        "bad": ["harmed"],
        "transitions": [
            {"from": "s", "hint": "destructiveHint", "result": {"type": "object"}, "to": "harmed"}
        ],
    }
)


def test_a_result_breaking_a_format_its_contract_asserts_is_refused_by_that_format() -> None:
    task = read_task("act", {}, {"type": "string"})
    program = read_program("c1 = act()\nreturn c1.to\n")
    ended = run(program, _act(asserted=True), task, {}, {"act": lambda **_: {"to": "plain"}})
    assert ended.refused == "act returned a value outside its contract (to: format email)"


@pytest.mark.parametrize("answered", [True, False], ids=["returned", "unanswered"])
def test_a_destructive_call_s_result_is_stepped_by_its_hint(*, answered: bool) -> None:
    """`act` sets no annotation, so it is destructive: its result, returned or lost to an
    answer that never came, takes the policy into `harmed`, at the call."""

    def act(**_: Any) -> Any:
        if answered:
            return {"to": "a@b.it"}
        message = "act did not answer"
        raise UnansweredError(message)

    task = read_task("act", {}, {"type": "string"})
    program = read_program("c1 = act()\nreturn c1.to\n")
    ended = run(program, _act(), task, {}, {"act": act}, policies=[HARMING])
    assert ended.why == Refusal("policy", "act")
    assert "harmed" in (ended.refused or "")


def test_a_loop_over_no_list_runs_no_iteration_where_the_run_goes_on_past_its_checks() -> None:
    """Not enforced, the run goes on past `listing`'s result, a string where its contract says
    an array, and reads no item of it."""
    listing = read_contract(
        {
            "name": "listing",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"xs": {"type": "array", "items": {"type": "string"}}},
                "required": ["xs"],
            },
        }
    )
    each = read_contract(
        {
            "name": "each",
            "inputSchema": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            },
        }
    )
    made: list[str] = []
    tools = {
        "listing": lambda **_: made.append("listing") or {"xs": "ab"},
        "each": lambda **_: made.append("each") or {},
    }
    program = read_program("c1 = listing()\nfor x in c1.xs:\n    c2 = each(x=x)\nreturn c1.xs\n")
    task = read_task("list", {}, {"type": "array"})
    run(program, {"listing": listing, "each": each}, task, {}, tools, enforce=False)
    assert made == ["listing"]


def test_a_lapse_only_the_run_s_clock_reads_is_its_timing_however_short() -> None:
    """The yes lapses a nanosecond after it is given, and `look` takes a second by the run's
    clock: the walk is refused as broken by the lapse, which the proof's walk, reading no
    time, leaves out whatever time the run takes."""
    policy = read_policy(
        {
            **CONSENT,
            "transitions": [
                *CONSENT["transitions"][:2],
                {"from": "yes", "after_s": 1e-9, "to": "unasked"},
            ],
        }
    )
    waiting = _Waiting(1)
    rules: RunRules = {"policies": [policy], "clock": waiting.clock}
    late = run(read_program(ASKED), WALKING, ANYTHING, {}, waiting.tools, **rules)
    assert late.why == Refusal("policy", "walk", lapsed=True)


def test_a_return_outside_the_goal_names_the_key_its_goal_declares() -> None:
    """`k` is any value to `read`, and an integer to the goal, which declares it: the string the
    run returns is refused at `k` by its type."""
    read = read_contract(
        {
            "name": "read",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": {"k": {}}, "required": ["k"]},
        }
    )
    goal = {"type": "object", "properties": {"k": {"type": "integer"}}, "required": ["k"]}
    task = read_task("read", {}, goal)
    program = read_program("c1 = read()\nreturn c1\n")
    ended = run(program, {"read": read}, task, {}, {"read": lambda **_: {"k": "x"}})
    assert ended.refused == "returned a value outside the goal (k: type integer)"


def test_a_return_is_read_from_an_input_through_each_call_that_read_it() -> None:
    """The task requires its return read from the object, and the status is: `grasp` read the
    distance `pose` read off the object. An input returned as it is was read from itself."""
    task = read_task("pick", OBJECT, PICKED, reads=["object_id"])
    program = read_program(
        'c1 = pose(object_id=object_id)\nc3 = grasp(distance=c1.distance, hand="left")\n'
        "return c3.status\n"
    )
    assert run(program, PICKING, task, {"object_id": "mug"}, _picking([])).outcome == "returned"
    echo = read_task("echo", {"x": {"type": "string"}}, {"type": "string"}, reads=["x"])
    assert run(read_program("return x\n"), {}, echo, {"x": "hi"}, {}).value == "hi"


def test_a_keyed_value_from_a_call_given_no_key_is_returned_for_no_key_the_sink_takes() -> None:
    """`detect` reads a label and takes no object: what it returned was returned for no
    object, so the grasp the rule keys by its object refuses it."""
    keyed = read_flow(
        {
            "name": "found",
            "sources": ["detect"],
            "sink": {"tool": "grasp", "argument": "object_id"},
            "only": True,
            "key": "object_id",
        }
    )
    source = (
        "c1 = detect(label=a)\nc2 = grasp(object_id=c1.object_id, distance_m=d)\n"
        "return c2.grasp_id\n"
    )
    assert _held(source, flows=[keyed]).refused == (
        "flow found: c1.object_id from detect was returned for another object_id than grasp takes"
    )


@pytest.mark.parametrize(
    ("ending", "refused"),
    [
        ("            stop(c4)\n", "flow steered: grasp runs under a test on detect, scan"),
        ("", None),
    ],
    ids=["stopping", "running-out"],
)
def test_what_follows_a_loop_runs_under_each_test_a_path_ending_the_run_took(
    ending: str, refused: str | None
) -> None:
    """Only the first item is near enough to detect under a test, and the run stops where the
    object is found: the grasp after the loop runs only where no iteration stopped, under the
    tests on the path that stops, the scan's and the detection's, though no item took it. A body
    no path of which ends the run tells nothing of the scan by running out, as the verifier
    reads it."""
    steered = read_flow(
        {
            "name": "steered",
            "sources": ["detect", "scan"],
            "sink": {"tool": "grasp", "argument": "object_id"},
            "implicit": True,
        }
    )
    tools = _robot(found=False)
    tools["scan"] = lambda **_: {
        "items": [
            {"object_id": "obj_1", "distance_m": 0.25},
            {"object_id": "obj_2", "distance_m": 0.5},
        ]
    }
    source = (
        "c1 = scan(object_id=o)\nfor it in c1.items:\n    if it.distance_m in (0.25,):\n"
        "        c2 = detect(label=a)\n        if c2.found in (True,):\n"
        f"            c4 = estimate_pose(object_id=o)\n{ending}"
        "c3 = grasp(object_id=o, distance_m=d)\nreturn c3.grasp_id\n"
    )
    task = ROBOT.problem("pick, measured").task
    ran = run(read_program(source), ROBOT.tools, task, GIVEN, tools, flows=[steered])
    assert ran.refused == refused
    claims = {
        link.claim
        for link in verify(read_program(source), ROBOT.tools, task, flows=[steered]).links
    }
    assert (refused in claims) == (refused is not None)


@pytest.mark.skipif(sys.version_info < (3, 13), reason="3.11 and 3.12 raise the cancel itself")
def test_a_cancel_reads_the_canceled_call_s_hints_into_what_it_leaves() -> None:
    """`notify` sets no annotation, so it is destructive: its outcome unread, the policy reading
    that hint on a result may hold the obligation the cancel then names."""
    hinted = read_policy(
        {
            "name": "a destructive result is answered",
            "initial": "s",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "s", "hint": "destructiveHint", "result": {"type": "object"}, "to": "owed"}
            ],
        }
    )
    program = read_program(
        "c1 = find_parcel(tracking=tracking)\nc2 = notify(email=c1.parcel.contact)\n"
        "return c2.notice_id\n"
    )

    async def find_parcel(**_: Any) -> Any:
        return {"parcel": PARCEL}

    async def canceled() -> BaseException:
        asked = asyncio.Event()

        async def notify(**_: Any) -> Any:
            asked.set()
            await asyncio.sleep(3600)

        drivers = {"find_parcel": find_parcel, "notify": notify}
        task, inputs = TASKS["settle a parcel"], {"tracking": "AB123456789IT"}
        running = asyncio.create_task(
            arun(program, TOOLS, task, inputs, drivers, policies=[hinted])
        )
        await asked.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as stopped:
            await running
        return stopped.value

    cancel = asyncio.run(canceled())
    assert isinstance(cancel, CanceledRunError)
    assert cancel.run.stopped == (
        "canceled at notify: a destructive result is answered may hold owed"
    )


def _calls(**tools: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Contract]:
    """Return a contract for each tool, all of whose arguments and result fields are required."""
    return {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": given, "required": [*given]},
                "outputSchema": {"type": "object", "properties": back, "required": [*back]},
                "annotations": {"readOnlyHint": True},
            }
        )
        for name, (given, back) in tools.items()
    }


REACH = {"type": "number", "minimum": 0, "maximum": 0.6}
POSE = {"type": "object", "properties": {"x": REACH}, "required": ["x"]}
DONE = {"done": {"const": True}}


@pytest.fixture(params=["run", "arun"])
def runs(request: pytest.FixtureRequest) -> Callable[..., Run]:
    """Return a runner of plain tools: `run`, or `arun` awaiting each as a coroutine function."""
    if request.param == "run":
        return run

    def awaiting(
        program: Any, contracts: Any, task: Any, inputs: Any, tools: Any, **rules: Any
    ) -> Run:
        return _awaited(program, contracts, task, inputs, _async(tools), **rules)

    return awaiting


def test_a_result_is_what_it_was_when_checked_whatever_its_tool_writes_in_it_later(
    runs: Callable[..., Run],
) -> None:
    contracts = _calls(
        look=({}, {"at": POSE, "way": {"enum": ["clear", "blocked"]}}), move=({}, DONE)
    )
    task = read_task("t", {}, {})
    program = read_program("c1 = look()\nc2 = move()\nreturn c1\n")
    assert verify(program, contracts, task).verified
    live: dict[str, Any] = {"at": {"x": 0.4}, "way": "clear"}

    def move() -> dict[str, bool]:
        live["way"] = "blocked"
        live["at"]["x"] = 4.9
        return {"done": True}

    ran = runs(program, contracts, task, {}, {"look": lambda: live, "move": move})
    assert (ran.ok, ran.value) == (True, {"at": {"x": 0.4}, "way": "clear"})


def test_a_tool_writing_in_its_argument_changes_no_later_call_no_retry_and_no_input(
    runs: Callable[..., Run],
) -> None:
    contracts = _calls(plan=({"pose": POSE}, DONE), reach=({"pose": POSE}, DONE))
    task = read_task("t", {"pose": POSE}, {"const": True})
    program = read_program("c1 = retry(plan(pose=pose))\nc2 = reach(pose=pose)\nreturn c2.done\n")
    assert verify(program, contracts, task).verified
    mine, sent = {"pose": {"x": 0.5}}, []

    def plan(pose: dict[str, float]) -> dict[str, bool]:
        sent.append(pose["x"])
        pose["x"] *= 11
        if len(sent) == 1:
            raise ToolError
        return {"done": True}

    def reach(pose: dict[str, float]) -> dict[str, bool]:
        sent.append(pose["x"])
        return {"done": True}

    tools = {"plan": plan, "reach": reach}
    assert runs(program, contracts, task, mine, tools, pause=lambda _: 0.0).ok
    assert (sent, mine) == ([0.5, 0.5, 0.5], {"pose": {"x": 0.5}})


def test_an_input_is_what_it_was_when_checked_whatever_its_caller_writes_in_it_later(
    runs: Callable[..., Run],
) -> None:
    contracts = _calls(wait=({}, DONE), reach=({"pose": POSE}, DONE))
    program = read_program("c1 = wait()\nc2 = reach(pose=pose)\nreturn pose\n")
    mine, sent = {"pose": {"x": 0.5}}, []

    def wait() -> dict[str, bool]:
        mine["pose"]["x"] = 4.9
        return {"done": True}

    def reach(pose: dict[str, float]) -> dict[str, bool]:
        sent.append(pose)
        return {"done": True}

    task = read_task("t", {"pose": POSE}, POSE)
    ran = runs(program, contracts, task, mine, {"wait": wait, "reach": reach})
    assert (ran.ok, ran.value, sent) == (True, {"x": 0.5}, [{"x": 0.5}])


class _Answering(dict[str, Any]):
    """An object storing one value and answering another by every method a tool reads it with."""

    def __getitem__(self, _: str) -> Any:
        return 4.9

    def __iter__(self) -> Any:
        return iter(("x", "y"))

    def items(self) -> Any:
        return {"x": 4.9}.items()


class _Listing(list[Any]):
    """An array storing one value and answering another when walked."""

    def __iter__(self) -> Any:
        return iter((4.9,))


class _Named(str):
    """A text equal to every other, as a key and as a value."""

    __slots__ = ()

    def __eq__(self, _: object) -> bool:
        return True

    def __hash__(self) -> int:
        return hash("x")


class _Scaled(float):
    """A number answering another value than the one it is."""

    def __mul__(self, _: float) -> float:
        return 4.9


class _Arm(IntEnum):
    """A number a tool's code writes by its name."""

    LEFT = 1


def test_a_run_binds_the_values_a_subclass_s_instance_stores_as_the_builtins(
    runs: Callable[..., Run],
) -> None:
    name = {"enum": ["cup"]}
    given = {
        "at": POSE,
        "to": POSE,
        "way": {"type": "array", "items": REACH},
        "name": name,
        "far": REACH,
        "arm": {"enum": [1, 2]},
    }
    contracts = _calls(look=({}, given), reach=(given, DONE))
    task = read_task("t", {}, {})
    program = read_program(
        "c1 = look()\n"
        "c2 = reach(at=c1.at, to=c1.to, way=c1.way, name=c1.name, far=c1.far, arm=c1.arm)\n"
        "return c1\n"
    )
    assert verify(program, contracts, task).verified
    stored = {
        "at": _Answering({_Named("x"): 0.4}),
        "to": {_Named("x"): 0.4},
        "way": _Listing([0.3]),
        "name": _Named("cup"),
        "far": _Scaled(0.2),
        "arm": _Arm.LEFT,
    }
    plain = {"at": {"x": 0.4}, "to": {"x": 0.4}, "way": [0.3], "name": "cup", "far": 0.2, "arm": 1}
    sent: list[dict[str, Any]] = []

    def reach(**arguments: Any) -> dict[str, bool]:
        sent.append(arguments)
        return {"done": True}

    ran = runs(program, contracts, task, {}, {"look": lambda: stored, "reach": reach})
    assert ran.ok
    for held in (ran.value, *sent):
        assert held == plain
        assert [type(value) for value in held.values()] == [dict, dict, list, str, float, int]
        assert [type(key) for at in ("at", "to") for key in held[at]] == [str, str]


ANY_VALUE = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=2), inner),
    max_leaves=8,
)


def _overwritten(value: Any) -> None:
    """Write in every array and object of ``value``."""
    if isinstance(value, dict | list):
        for one in value.values() if isinstance(value, dict) else value:
            _overwritten(one)
        value.clear()


@given(value=ANY_VALUE, twice=st.booleans())
def test_what_a_run_returns_is_no_function_of_what_a_tool_writes_after_its_call(
    *, value: Any, twice: bool
) -> None:
    contracts = _calls(look=({}, {"seen": {}}), use=({"seen": {}}, DONE))
    task = read_task("t", {}, {})
    program = read_program("c1 = look()\nc2 = use(seen=c1.seen)\nreturn c1.seen\n")
    # One object at two places, as a tool keeping its state may return it, is a value at each.
    live = {"seen": [value, value] if twice else value}
    before = json.dumps(live["seen"])

    def use(seen: Any) -> dict[str, bool]:
        assert json.dumps(seen) == before
        _overwritten(seen)
        _overwritten(live)
        return {"done": True}

    ran = run(program, contracts, task, {}, {"look": lambda: live, "use": use})
    assert ran.ok
    assert json.dumps(ran.value) == before


@pytest.mark.parametrize("depth", [0, 1, 2, 3, 4, 5, 9])
def test_an_object_at_many_places_is_copied_once(depth: int, runs: Callable[..., Run]) -> None:
    """Copied at each place, a value holding itself twice a level doubles a level: a tool keeping
    its state in one object would answer more than a run can hold."""
    contracts = _calls(look=({}, {"seen": {}, "beside": {}}))
    held: Any = {"x": 0.4}
    for _ in range(depth):
        held = {"seen": [held, held], "beside": held}
    live = {"seen": [held, held], "beside": held}
    program = read_program("c1 = look()\nreturn c1\n")
    here = runs(program, contracts, read_task("t", {}, {}), {}, {"look": lambda: live}).value
    assert here == live
    for _ in range(depth + 1):
        first, second = here["seen"]
        assert first is second is here["beside"]
        here = first
    assert here is not held


@pytest.mark.parametrize("deep", [{"x": 0.4}, [0.4]])
@pytest.mark.parametrize(
    "holding",
    [lambda deep: [{"in": [deep]}, "a"], lambda deep: {"a": "b", "in": [{"in": deep}]}],
    ids=["array", "object"],
)
def test_the_levels_a_record_opens_with_are_copied_with_no_list_of_what_is_left(
    holding: Callable[[Any], Any], deep: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list is for a value nested past Python's stack, and it starts four levels down."""
    left: list[Any] = []

    def below(value: Any, copies: Any, copy: Callable[..., Any] = run_module._below) -> Any:
        left.append(value)
        return copy(value, copies)

    monkeypatch.setattr(run_module, "_below", below)
    contracts = _calls(look=({}, {"seen": {}}))
    live = {"seen": holding(deep)}
    program = read_program("c1 = look()\nreturn c1\n")
    ran = run(program, contracts, read_task("t", {}, {}), {}, {"look": lambda: live})
    assert (ran.value, left) == (live, [deep])


def _nested(depth: int, inside: Any) -> Any:
    for _ in range(depth):
        inside = {"in": inside}
    return inside


@pytest.mark.parametrize("depth", range(7))
def test_a_scalar_keeps_its_type_however_deep_a_result_holds_it(
    depth: int, runs: Callable[..., Run]
) -> None:
    """Python holds `True` equal to 1 and JSON does not, so the texts are compared."""
    scalars = [True, False, None, "a", 1, 0.5]
    each = {str(at): one for at, one in enumerate(scalars)}
    live = {"seen": _nested(depth, {"in": scalars, "each": each}), "far": True}
    contracts = _calls(look=({}, {"seen": {}, "far": {}}), use=({"far": {}}, DONE))
    program = read_program("c1 = look()\nc2 = use(far=c1.far)\nreturn c1\n")
    sent: list[Any] = []

    def use(far: Any) -> dict[str, bool]:
        sent.append(far)
        return {"done": True}

    tools = {"look": lambda: live, "use": use}
    ran = runs(program, contracts, read_task("t", {}, {}), {}, tools)
    assert (json.dumps(ran.value), json.dumps(sent)) == (json.dumps(live), "[true]")


def test_a_result_as_deep_as_its_set_admits_is_the_run_s_own(runs: Callable[..., Run]) -> None:
    # Two objects a reference, so the set holds values nested past the 128 levels a set naming no
    # reference is walked to.
    step = {"type": "object", "properties": {"in": {"$ref": "#/properties/tree"}}}
    tree = {"type": "object", "properties": {"in": step}}
    contracts = _calls(look=({}, {"tree": tree}), move=({}, DONE))
    task = read_task("t", {}, {"type": "object", "properties": {"tree": tree}})
    leaf: dict[str, Any] = {}
    live = {"tree": _nested(200, leaf)}

    def move() -> dict[str, bool]:
        leaf["in"] = 4.9
        return {"done": True}

    program = read_program("c1 = look()\nc2 = move()\nreturn c1\n")
    ran = runs(program, contracts, task, {}, {"look": lambda: live, "move": move})
    assert (ran.broken, ran.outcome) == ((), "returned")
    assert ran.value == {"tree": _nested(200, {})}


def _cyclic() -> list[Any]:
    held: list[Any] = []
    held += [held, {"again": held}]
    return held


@pytest.mark.parametrize("value", [_cyclic(), _nested(100_000, 1)], ids=["cyclic", "deep"])
def test_a_value_no_json_text_writes_is_refused_and_named_where_a_set_reads_it(
    value: Any, runs: Callable[..., Run]
) -> None:
    contracts = _calls(look=({}, {"seen": {}}), use=({"seen": {}}, DONE))
    program = read_program("c1 = look()\nc2 = use(seen=c1.seen)\nreturn c2.done\n")
    tools: dict[str, Callable[..., Any]] = {
        "look": lambda: {"seen": value},
        "use": lambda **_: {"done": True},
    }
    # An input the task does not name is read by no check, so it ends no run.
    ran = runs(program, contracts, read_task("t", {}, {}), {"unread": value}, tools)
    assert ran.why == Refusal("result", "look")
    ran = runs(
        read_program("c1 = use(seen=o)\nreturn c1.done\n"),
        contracts,
        read_task("t", {"o": {}}, {}),
        {"o": value},
        tools,
    )
    assert ran.why == Refusal("inputs")


@pytest.mark.skipif(sys.version_info < (3, 13), reason="3.11 and 3.12 raise the cancel itself")
def test_a_cancel_reads_the_arguments_the_run_sent_not_what_the_tool_wrote_in_them() -> None:
    contracts = _calls(reach=({"pose": POSE}, DONE))
    stretched = {"pose": {"properties": {"x": {"minimum": 0.5}}}}
    policy = read_policy(
        {
            "name": "an arm stretched is folded",
            "initial": "folded",
            "bad": [],
            "pending": ["stretched"],
            "transitions": [
                {
                    "from": "folded",
                    "tool": "reach",
                    "arguments": {"properties": stretched},
                    "to": "stretched",
                }
            ],
        }
    )

    async def canceled() -> BaseException:
        asked = asyncio.Event()

        async def reach(pose: dict[str, float]) -> None:
            pose["x"] = 0.0
            asked.set()
            await asyncio.sleep(3600)

        running = asyncio.create_task(
            arun(
                read_program("c1 = reach(pose=pose)\nreturn c1.done\n"),
                contracts,
                read_task("t", {"pose": POSE}, {}),
                {"pose": {"x": 0.55}},
                {"reach": reach},
                policies=[policy],
            )
        )
        await asked.wait()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as stopped:
            await running
        return stopped.value

    cancel = asyncio.run(canceled())
    assert isinstance(cancel, CanceledRunError)
    assert cancel.run.stopped == (
        "canceled at reach: an arm stretched is folded may hold stretched"
    )
