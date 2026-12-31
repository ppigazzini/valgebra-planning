"""A call made again is held as its attempts written out, unless its tool takes a key.

An attempt that answered with an error may have acted, so the one after it spends a yes of its own
and reads anew. Where a library names the argument that is the operation's key, the server acts once
for each value of it, and the attempts are one call (Liu et al. 2026, §3.2).
"""

from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp import types
from reached_part import reached_part

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.library import read_library
from valgebra_planning.planner import plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import render
from valgebra_planning.run import ATTEMPTS, Refusal, Run, ToolError, UnansweredError, run
from valgebra_planning.servers import read_server
from valgebra_planning.verify import verify

STRING, NUMBER = {"type": "string"}, {"type": "number"}


def _listed(name: str, given: Mapping[str, Any], returned: Mapping[str, Any], **hints: bool) -> Any:
    def record(properties: Mapping[str, Any]) -> dict[str, Any]:
        return {"type": "object", "properties": properties, "required": sorted(properties)}

    schemas = {"inputSchema": record(given), "outputSchema": record(returned)}
    return {"name": name, **schemas, "annotations": hints}


RECEIPT = {"type": "string", "pattern": "^r_"}
PAY = _listed("pay", {"amount": NUMBER, "order": STRING}, {"receipt": RECEIPT}, idempotentHint=True)
LISTED = [
    _listed("quote", {"order": STRING}, {"amount": NUMBER}, readOnlyHint=True),
    _listed("approve", {"order": STRING}, {"by": STRING}),
    PAY,
]
TOOLS = {listed["name"]: read_contract(listed) for listed in LISTED}
KEYED = {**TOOLS, "pay": read_contract(PAY, idempotency_key="order")}
TASK = read_task("settle", {"order": STRING, "amount": NUMBER}, RECEIPT)
ANSWERS = {"quote": {"amount": 12.0}, "approve": {"by": "ann"}, "pay": {"receipt": "r_1"}}
PAID = "c1 = approve(order=order)\nc2 = retry(pay(amount=amount, order=order))\nreturn c2.receipt\n"
NEEDS = "each pay needs a yes of its own"


def _yes(count: int = 1, **more: Any) -> Policy:
    """Return the policy under which one approval admits ``count`` payments."""
    states = [f"yes {left}" for left in range(count, 0, -1)]
    steps = [
        {"from": "asked", "tool": "approve", "to": states[0]},
        {"from": "asked", "tool": "pay", "to": "violated"},
        *(
            {"from": before, "tool": "pay", "to": after}
            for before, after in zip(states, [*states[1:], "asked"], strict=True)
        ),
    ]
    lapses = [
        {"from": state, "after_s": 60, "to": "asked"} for state in states if more.get("lapse")
    ]
    known = {"name": NEEDS, "initial": "asked", "bad": ["violated"]}
    per = {"per": more["per"]} if "per" in more else {}
    return read_policy({**known, **per, "transitions": [*steps, *lapses]})


def _ran(
    tools: Mapping[str, Any], pays: Sequence[Exception], source: str = PAID, **rules: Any
) -> tuple[Run, list[str]]:
    """Run ``source``, ``pay`` raising each of ``pays`` before it answers; return its calls."""
    made: list[str] = []
    left = list(pays)

    def call(name: str) -> Any:
        def answer(**_: Any) -> Any:
            made.append(name)
            if name == "pay" and left:
                raise left.pop(0)
            return ANSWERS[name]

        return answer

    given = {"order": "o_1", "amount": 12.0}
    task, pause = rules.pop("task", TASK), rules.pop("pause", lambda _: 0)
    calls = {name: call(name) for name in tools}
    return run(read_program(source), tools, task, given, calls, pause=pause, **rules), made


BUSY = ToolError("busy")


@pytest.mark.parametrize("per", [{}, {"per": "order"}], ids=["one", "per"])
@pytest.mark.parametrize("yes", [1, ATTEMPTS - 1, ATTEMPTS])
def test_eight_tries_need_eight_admissions_or_a_stated_key(yes: int, per: dict[str, str]) -> None:
    rules: dict[str, Any] = {"policies": [_yes(yes, **per)]}
    program = read_program(PAID)
    assert verify(program, TOOLS, TASK, **rules).verified == (yes == ATTEMPTS)
    assert verify(program, KEYED, TASK, **rules).verified
    fails = [BUSY] * (ATTEMPTS - 1)
    ran, made = _ran(TOOLS, fails, **rules)
    assert made == ["approve", *["pay"] * yes]
    if yes == ATTEMPTS:
        assert ran.value == "r_1"
    else:
        of = ' for order "o_1"' if per else ""
        assert ran.refused == f"{NEEDS}{of}: pay reached violated"
        assert ran.why == Refusal("policy", "pay")
    ran, made = _ran(KEYED, fails, **rules)
    assert (ran.value, made) == ("r_1", ["approve", *["pay"] * ATTEMPTS])


@pytest.mark.parametrize("tools", [TOOLS, KEYED], ids=["plain", "keyed"])
def test_a_key_excuses_no_lapse(tools: Mapping[str, Any]) -> None:
    now = [0.0]

    def pause(_: int) -> float:
        now[0] += 25
        return 0

    rules: dict[str, Any] = {"policies": [_yes(ATTEMPTS, lapse=True)]}
    ran, made = _ran(tools, [BUSY] * 7, pause=pause, clock=lambda: now[0], **rules)
    assert made == ["approve", "pay", "pay", "pay"]
    assert ran.refused == f"{NEEDS}: pay reached violated"
    assert ran.why == Refusal("policy", "pay", lapsed=True)
    links = verify(read_program(PAID), tools, TASK, **rules).links
    (assumed,) = [link.assumed for link in links if link.claim == f"policy {NEEDS} holds"]
    assert f"the run reaches each attempt of pay within 60 s of entering yes {ATTEMPTS}" in assumed


QUOTED = (
    "c1 = quote(order=order)\nc2 = retry(pay(amount=c1.amount, order=order))\nreturn c2.receipt\n"
)
FRESH = read_task("settle", {"order": STRING}, RECEIPT, fresh={"pay": ["amount"]})
GIVEN_ORDER = read_task("settle", {"order": STRING}, RECEIPT)
RULE = {"name": "quoted", "sources": ["quote"], "sink": {"tool": "pay", "argument": "amount"}}
QUOTES = read_flow({**RULE, "only": True, "fresh": True})


@pytest.mark.parametrize(
    "rules",
    [{"task": FRESH}, {"flows": [QUOTES]}],
    ids=["task", "flow"],
)
def test_an_attempt_past_the_first_reads_anew_or_states_a_key(rules: dict[str, Any]) -> None:
    program, task = read_program(QUOTED), rules.get("task", TASK)
    held = {name: rule for name, rule in rules.items() if name != "task"}
    assert not verify(program, TOOLS, task, **held).verified
    assert verify(program, KEYED, task, **held).verified
    ran, made = _ran(TOOLS, [BUSY], QUOTED, **rules)
    assert made == ["quote", "pay"]
    assert ran.why is not None
    assert ran.why.check in {"flow", "task"}
    ran, made = _ran(KEYED, [BUSY], QUOTED, **rules)
    assert (ran.value, made) == ("r_1", ["quote", "pay", "pay"])


def test_an_attempt_no_answer_came_for_may_act_yet_but_under_a_key() -> None:
    """The last attempt answered, and an earlier one is lost: under a key they are one payment."""
    source = PAID.replace("return", "c3 = approve(order=order)\nreturn")
    once = {"name": "a yes is for what comes after it", "initial": "clear", "bad": ["violated"]}
    steps = [
        {"from": "clear", "tool": "approve", "to": "yes"},
        {"from": "yes", "tool": "pay", "to": "paid"},
        {"from": "paid", "tool": "approve", "to": "closed"},
        {"from": "closed", "tool": "pay", "to": "violated"},
    ]
    rules: dict[str, Any] = {"policies": [read_policy({**once, "transitions": steps})]}
    lost = [UnansweredError("timed out")]
    assert _ran(KEYED, lost, source, **rules)[0].value == "r_1"
    ran, made = _ran(TOOLS, lost, source, **rules)
    assert made == ["approve", "pay", "pay"]
    assert ran.why == Refusal("policy", "approve", lost="pay")


HELD = ("asked", "one", "two", "violated")


@settings(max_examples=300, deadline=None)
@given(
    steps=st.lists(
        st.tuples(st.sampled_from(HELD[:3]), st.sampled_from(["approve", "pay"])),
        min_size=2,
        max_size=6,
        unique=True,
    ).flatmap(
        lambda at: st.tuples(
            st.just(at), st.lists(st.sampled_from(HELD), min_size=len(at), max_size=len(at))
        )
    ),
    again=st.tuples(st.booleans(), st.booleans(), st.booleans()),
    keyed=st.booleans(),
)
def test_a_program_is_proven_exactly_where_no_run_of_it_breaks(
    steps: tuple[list[tuple[str, str]], list[str]], again: tuple[bool, ...], *, keyed: bool
) -> None:
    """Over every count of failed attempts: the walk's least fixed point is what the runs reach."""
    moves = [{"from": a, "tool": tool, "to": to} for (a, tool), to in zip(*steps, strict=True)]
    policy = read_policy(
        reached_part({"name": "p", "initial": "asked", "bad": ["violated"], "transitions": moves})
    )
    approving = read_contract({**LISTED[1], "annotations": {"idempotentHint": True}})
    tools = {**(KEYED if keyed else TOOLS), "approve": approving}
    calls = (
        "pay(amount=amount, order=order)",
        "approve(order=order)",
        "pay(amount=1, order=order)",
    )
    source = "".join(
        f"c{at} = retry({call})\n" if more else f"c{at} = {call}\n"
        for at, (call, more) in enumerate(zip(calls, again, strict=True), 1)
    )
    program = read_program(f"{source}return c3.receipt\n")

    def ran(fails: Sequence[int]) -> Run:
        answers = [
            iter([*[BUSY] * failed, ANSWERS[tool]])
            for failed, tool in zip(fails, ("pay", "approve", "pay"), strict=True)
        ]
        made = iter(answers)
        current: list[Any] = [next(made)]

        def call(**_: Any) -> Any:
            answer = next(current[0])
            if isinstance(answer, Exception):
                # One error raised in every run would keep each run's frames in its traceback.
                raise answer.with_traceback(None)
            current[0] = next(made, None)
            return answer

        given_ = {"order": "o_1", "amount": 12.0}
        both = dict.fromkeys(tools, call)
        return run(program, tools, TASK, given_, both, pause=lambda _: 0, policies=[policy])

    counts = [range(ATTEMPTS if more else 1) for more in again]
    breaks = any(ran(fails).refused is not None for fails in itertools.product(*counts))
    assert verify(program, tools, TASK, policies=[policy]).verified == (not breaks)


@pytest.mark.parametrize(
    ("first", "stops"), [(BUSY, False), (UnansweredError("timed out"), True)], ids=["over", "lost"]
)
def test_under_a_key_a_lost_attempt_alone_may_act_in_the_wait(
    first: Exception, *, stops: bool
) -> None:
    """For ten seconds within the wait no payment may be made: one that ended made none then."""
    now = [0.0]

    def pause(_: int) -> float:
        now[0] += 25
        return 0

    moves = [
        {"from": "open", "tool": "approve", "to": "yes"},
        {"from": "yes", "after_s": 10, "to": "shut"},
        {"from": "shut", "after_s": 10, "to": "open"},
        {"from": "shut", "tool": "pay", "to": "violated"},
    ]
    policy = {"name": "the desk is open", "initial": "open", "bad": ["violated"]}
    rules: dict[str, Any] = {"policies": [read_policy({**policy, "transitions": moves})]}
    ran, made = _ran(KEYED, [first], pause=pause, clock=lambda: now[0], **rules)
    if stops:
        assert made == ["approve", "pay"]
        assert ran.refused == "the desk is open: pay reached violated"
    else:
        assert (ran.value, made) == ("r_1", ["approve", "pay", "pay"])


@pytest.mark.parametrize("tools", [TOOLS, KEYED], ids=["plain", "keyed"])
def test_an_attempt_that_ended_past_a_time_limit_is_the_last(tools: Mapping[str, Any]) -> None:
    """A payment is over in ten seconds, and the first attempt failed after 25: none follows it."""
    now, made = 0.0, []

    def pay(**_: Any) -> Any:
        nonlocal now
        now += 25
        made.append("pay")
        raise BUSY

    moves = [{"from": "none", "tool": "pay", "to": "paying"}]
    moves += [{"from": "paying", "tool": "pay", "to": "paying"}]
    late = {"from": "paying", "after_s": 10, "to": "late"}
    policy = {"name": "ten seconds", "initial": "none", "bad": ["late"]}
    held = [read_policy({**policy, "transitions": [*moves, late]})]
    calls = {"approve": lambda **_: ANSWERS["approve"], "pay": pay}
    given, program = {"order": "o_1", "amount": 12.0}, read_program(PAID)
    rules: dict[str, Any] = {"policies": held, "clock": lambda: now, "pause": lambda _: 0}
    ran = run(program, tools, TASK, given, calls, **rules)
    assert (made, ran.refused) == (["pay"], "ten seconds: a state lapsed into late")
    assert ran.why == Refusal("policy", "pay", lapsed=True)


def test_an_attempt_that_ended_after_a_lost_one_is_not_lost_too() -> None:
    """One payment may be made late, and the policy breaks at the second past the approval."""
    source = (
        "try:\n    c1 = retry(pay(amount=amount, order=order))\nexcept ToolError:\n"
        "    c2 = approve(order=order)\n    stop(order)\nreturn c1.receipt\n"
    )
    moves = [
        {"from": "before", "tool": "approve", "to": "none"},
        {"from": "none", "tool": "pay", "to": "one"},
        {"from": "one", "tool": "pay", "to": "violated"},
    ]
    policy = {"name": "one after", "initial": "before", "bad": ["violated"], "transitions": moves}
    lost = UnansweredError("timed out")
    for later, refused in ((BUSY, None), (lost, "one after: approve reached violated")):
        fails = [lost, *[later] * (ATTEMPTS - 1)]
        ran, made = _ran(TOOLS, fails, source, policies=[read_policy(policy)])
        assert made == [*["pay"] * ATTEMPTS, *["approve"] * (refused is None)]
        assert ran.refused == refused


def test_an_attempt_the_server_answered_unread_may_have_broken_the_policy() -> None:
    moves = [{"from": "open", "tool": "pay", "result": {"required": ["receipt"]}, "to": "violated"}]
    policy = {"name": "no payment", "initial": "open", "bad": ["violated"], "transitions": moves}
    unread = UnansweredError("the headers are stale", over=True)
    ran, made = _ran(TOOLS, [unread], policies=[read_policy(policy)])
    assert made == ["approve", "pay"]
    assert ran.refused == "no payment: pay may have returned into violated"


BLOCK, AGAIN = "try:\n    c2 = pay(", "c2 = retry(pay("


@pytest.mark.parametrize(
    ("tools", "yes", "written"),
    [
        (TOOLS, 1, BLOCK),
        (TOOLS, ATTEMPTS - 1, BLOCK),
        (TOOLS, ATTEMPTS, AGAIN),
        (KEYED, 1, AGAIN),
    ],
    ids=["one", "one-short", "each", "keyed"],
)
def test_the_planner_writes_a_block_where_a_rule_admits_fewer_attempts(
    tools: Mapping[str, Any], yes: int, written: str
) -> None:
    rules: dict[str, Any] = {"policies": [_yes(yes)], "errors": True}
    found = plan(tools, TASK, **rules)
    assert found.program is not None
    assert written in render(found.program)
    assert verify(found.program, tools, TASK, **rules).verified
    assert ("retry pay: pay acts once for each order" in found.assumed) == (tools is KEYED)


@pytest.mark.parametrize(
    "rules", [{"task": FRESH}, {"task": GIVEN_ORDER, "flows": [QUOTES]}], ids=["task", "flow"]
)
def test_the_planner_makes_no_second_attempt_on_an_outdated_reading(rules: dict[str, Any]) -> None:
    held: dict[str, Any] = {"errors": True, **{at: rules[at] for at in rules if at != "task"}}
    for tools, written in ((TOOLS, BLOCK), (KEYED, AGAIN)):
        found = plan(tools, rules["task"], **held)
        assert found.program is not None
        assert written in render(found.program)
        assert verify(found.program, tools, rules["task"], **held).verified


@pytest.mark.parametrize(
    ("listed", "key", "says"),
    [
        (PAY, "memo", "pay requires no argument 'memo'"),
        (
            {**PAY, "inputSchema": {**PAY["inputSchema"], "required": ["amount"]}},
            "order",
            "pay requires no argument 'order'",
        ),
        (
            {**PAY, "annotations": {}},
            "order",
            "the annotations of pay do not say calling it again acts as calling it once",
        ),
    ],
    ids=["unknown", "optional", "unhinted"],
)
def test_a_key_is_a_required_argument_of_an_idempotent_tool(
    listed: dict[str, Any], key: str, says: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=f"^{says}$"):
        read_contract(listed, idempotency_key=key)
    document = {"tools": [listed], "idempotencyKeys": {"pay": key}}
    (tmp_path / "tools.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"^tools\.json: 'idempotencyKeys': {says}$"):
        read_library(tmp_path)


def test_a_library_and_a_listing_name_each_tool_s_key(tmp_path: Path) -> None:
    document: dict[str, Any] = {"tools": LISTED, "idempotencyKeys": {"pay": "order"}}
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert read_library(tmp_path).tools["pay"].idempotency_key == "order"
    assert read_library(tmp_path).tools["quote"].idempotency_key == ""
    path.write_text(json.dumps({**document, "idempotencyKeys": {"py": "order"}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"^tools\.json: 'idempotencyKeys' names no tool: 'py'$"):
        read_library(tmp_path)
    tools = [types.Tool.model_validate(listed) for listed in LISTED]
    client: Any = SimpleNamespace()
    read = asyncio.run(read_server(client, listing=tools, idempotency_keys={"pay": "order"}))
    assert {name: contract.idempotency_key for name, contract in read.items()} == {
        "quote": "",
        "approve": "",
        "pay": "order",
    }
    with pytest.raises(
        ValueError, match=r"^idempotency_keys names no tool the server lists: 'py'$"
    ):
        asyncio.run(read_server(client, listing=tools, idempotency_keys={"py": "order"}))
